//! Command line program: `prisma --i job.inp --o result` runs an Abaqus input
//! file and, with `--vtk`, writes every converged increment to a VTK series.
//!
//! A `*STATIC` step uses Newton's method with a line search. Without `DIRECT`, increments
//! that do not converge are halved, down to the smallest size on `*STATIC`; `DIRECT` keeps
//! the initial increment size fixed. The linear solver is SA-AMG-PCG, or GMRES with an
//! incomplete LU if the material has an unsymmetric tangent (Mohr-Coulomb, hardening soil,
//! metals with voids). Assembly runs on the GPU, or on the CPU if there is none.
//!
//! The loads of a step with `*GEOSTATIC` act in full from the start. If they do not balance
//! the initial stress, that state is found first, in one increment.
//!
//! Dynamic steps use CPU assembly, with adaptive implicit Newmark or explicit central
//! difference.

#[path = "../examples/common/amg_pcg.rs"]
mod amg_pcg;

use amg_pcg::Solver;
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{UserLibrary, umat};
use prisma::model::NodeComponent;
use prisma::newton::Criterion;
use prisma::nurbs::NurbsPart;
use prisma::statics::{Statics, StaticsOptions};
use prisma::*;
use std::ffi::OsString;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

const USAGE: &str = "\
Usage: prisma --i <file.inp> [--o <name>] [--umat <file.f>] [--vtk]
              [--el-print <selector>[:<vars>]] [--node-print <selector>[:<vars>]]
              [--cpu] [--gpu-solve] [--umat-parallel] [--umat-cpu]
              [--umat-verbose]

  --i, --input <file>  Abaqus input file to run
  --o, --output <name> VTK series base name (`<name>_000.vtk` and
                       `<name>.vtk.series`); `.vtk` is added if missing; a
                       folder is possible too [default: input file name]
      --umat <file>    user subroutine UMAT for *USER MATERIAL: a Fortran file
                       (.f, .for, .f90), compiled with gfortran or the
                       compiler in FC, or a library (.so, .dylib, .dll)
      --umat-parallel  call the UMAT from several threads at once; it must
                       not change SAVE variables or COMMON blocks
      --umat-verbose   print the checks for the NVIDIA GPU, the commands and
                       messages of nvfortran, and keep the generated files
      --umat-cpu       keep the UMAT on the CPU. Otherwise it runs on an NVIDIA
                       GPU if nvfortran and the GPU pass a test, and it can be
                       compiled for it
      --cpu            assemble on the CPU even if there is a GPU
      --gpu-solve      solve the linear systems on the GPU too, not for an
                       unsymmetric stiffness
      --node-print <selector>[:<vars>]
                       write static nodal results to <name>.node.csv
                       (default ALL, e.g. TIP:U3 or ROOT:RF). Repeat to add
                       sets or variables to the deck requests.
      --el-print <selector>[:<vars>]
                       write static solid integration points to <name>.ip.csv
                       (default ALL, e.g. BEAM:S11,E11,MISES). Repeat to add
                       sets or variables to the deck requests.
      --vtk            write every converged increment as a VTK series, like
                       Abaqus field output with FREQUENCY=1
  -h, --help           show this help
  -V, --version        show the version

Print selectors accept a set name, deck labels (11,22 or 1-3), or zero-based
indices in input order (@0 or @0,2-4). Examples: --node-print 11,22:U3
and --el-print @0:MISES. Ranges include both ends.

-i and -o mean the same as --i and --o.

The GPU is chosen automatically. WGPU_BACKEND (vulkan, metal, dx12, gl) and
WGPU_ADAPTER_NAME select another one.";

#[derive(Debug)]
struct Args {
    input: PathBuf,
    output: PathBuf,
    umat: Option<PathBuf>,
    umat_parallel: bool,
    umat_cpu: bool,
    umat_verbose: bool,
    gpu_solve: bool,
    cpu: bool,
    vtk: bool,
    el_print: Vec<String>,
    node_print: Vec<String>,
}

/// `Ok(None)`: help or version was printed.
fn parse_args(args: impl Iterator<Item = OsString>) -> std::result::Result<Option<Args>, String> {
    let (mut input, mut output, mut umat) = (None, None, None);
    let (mut cpu, mut vtk) = (false, false);
    let (mut umat_parallel, mut umat_cpu, mut gpu_solve) = (false, false, false);
    let mut umat_verbose = false;
    let mut el_print = Vec::new();
    let mut node_print = Vec::new();
    let mut args = args;
    while let Some(a) = args.next() {
        let a = a.to_string_lossy().into_owned();
        let slot = match a.as_str() {
            "--i" | "-i" | "--input" => &mut input,
            "--o" | "-o" | "--output" => &mut output,
            "--umat" => &mut umat,
            "--el-print" | "--node-print" => {
                let value = args
                    .next()
                    .and_then(|v| v.into_string().ok())
                    .filter(|v| !v.starts_with('-') && !v.trim().is_empty())
                    .ok_or_else(|| format!("{a} needs a value"))?;
                if let Some((set, vars)) = value.split_once(':')
                    && (set.trim().is_empty() || vars.trim().is_empty())
                {
                    return Err(format!("{a} expects SELECTOR or SELECTOR:VARIABLES"));
                }
                if a == "--node-print" {
                    node_print.push(value);
                } else {
                    el_print.push(value);
                }
                continue;
            }
            "--cpu" => {
                cpu = true;
                continue;
            }
            "--umat-parallel" => {
                umat_parallel = true;
                continue;
            }
            "--umat-verbose" => {
                umat_verbose = true;
                continue;
            }
            "--umat-cpu" => {
                umat_cpu = true;
                continue;
            }
            "--gpu-solve" => {
                gpu_solve = true;
                continue;
            }
            "--vtk" => {
                vtk = true;
                continue;
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("prisma {}", env!("CARGO_PKG_VERSION"));
                return Ok(None);
            }
            _ => return Err(format!("unknown argument '{a}'")),
        };
        match args.next() {
            Some(v) if !v.is_empty() && !v.to_string_lossy().starts_with('-') => {
                if slot.replace(PathBuf::from(v)).is_some() {
                    return Err(format!("{a} is given twice"));
                }
            }
            _ => return Err(format!("{a} needs a value")),
        }
    }
    for (given, name) in [
        (umat_parallel, "parallel"),
        (umat_cpu, "cpu"),
        (umat_verbose, "verbose"),
    ] {
        if given && umat.is_none() {
            return Err(format!("--umat-{name} needs --umat"));
        }
    }
    let input = input.ok_or("no input file, use --i <file.inp>")?;
    let output = output_path(&input, output);
    Ok(Some(Args {
        input,
        output,
        umat,
        umat_parallel,
        umat_cpu,
        umat_verbose,
        gpu_solve,
        cpu,
        vtk,
        el_print,
        node_print,
    }))
}

/// Series path for `--o`. Dots in the name are kept: `run.1` gives `run.1.vtk`.
fn output_path(input: &Path, output: Option<PathBuf>) -> PathBuf {
    let mut path = output.unwrap_or_default();
    let is_folder = path.as_os_str().is_empty()
        || path.is_dir()
        || path.to_string_lossy().ends_with(std::path::is_separator);
    if is_folder {
        path.push(input.file_stem().unwrap_or("result".as_ref()));
    } else if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("vtk"))
    {
        return path;
    }
    path.as_mut_os_string().push(".vtk");
    path
}

/// Create missing folders and make sure the result can be written, before
/// spending time on the solution. An existing result is left alone until then.
fn check_writable(path: &Path) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let existed = path.exists();
    File::options().create(true).append(true).open(path)?;
    if !existed {
        std::fs::remove_file(path)?;
    }
    Ok(())
}

struct ReactionCsv {
    path: PathBuf,
    writer: BufWriter<File>,
}

impl ReactionCsv {
    fn new(path: PathBuf, sets: &[(String, Vec<u32>)], ndof: usize) -> Result<Self> {
        check_writable(&path)
            .map_err(|e| Error::Input(format!("cannot write {}: {e}", path.display())))?;
        let file = File::create(&path)
            .map_err(|e| Error::Input(format!("cannot write {}: {e}", path.display())))?;
        let mut writer = BufWriter::new(file);
        let mut header = String::from("time");
        for (set, _) in sets {
            for component in 1..=ndof {
                let name = format!("{set}_RF{component}");
                header.push(',');
                header.push_str(&csv_field(&name));
            }
        }
        header.push('\n');
        writer
            .write_all(header.as_bytes())
            .map_err(|e| Error::Input(format!("cannot write {}: {e}", path.display())))?;
        writer
            .flush()
            .map_err(|e| Error::Input(format!("cannot write {}: {e}", path.display())))?;
        Ok(Self { path, writer })
    }

    fn row(
        &mut self,
        time: f64,
        residual: &[f64],
        prescribed: &[bool],
        sets: &[(String, Vec<u32>)],
        ndof: usize,
    ) -> Result<()> {
        let mut row = format!("{time:.16e}");
        for (_, nodes) in sets {
            for component in 0..ndof {
                let mut total = 0.0;
                for &node in nodes {
                    let dof = node as usize * ndof + component;
                    match (residual.get(dof), prescribed.get(dof)) {
                        (Some(&force), Some(&true)) => total += force,
                        (Some(_), Some(&false)) => {}
                        _ => {
                            return Err(Error::Input(
                                "reaction output references an invalid degree of freedom".into(),
                            ));
                        }
                    }
                }
                row.push_str(&format!(",{total:.16e}"));
            }
        }
        row.push('\n');
        self.writer
            .write_all(row.as_bytes())
            .map_err(|e| Error::Input(format!("cannot write {}: {e}", self.path.display())))?;
        self.writer
            .flush()
            .map_err(|e| Error::Input(format!("cannot write {}: {e}", self.path.display())))
    }

    fn finish(&mut self) -> Result<()> {
        self.writer
            .flush()
            .map_err(|e| Error::Input(format!("cannot write {}: {e}", self.path.display())))
    }
}

/// Open on the first accepted increment so a failed solve leaves no empty file.
struct NodeCsv {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    needs_reactions: bool,
}

impl NodeCsv {
    fn write(
        &mut self,
        time: f64,
        model: &Model,
        node_map: &[Option<u32>],
        data: &GlobalData,
        reactions: Option<&[f64]>,
        prescribed: &[bool],
    ) -> Result<()> {
        let path = &self.path;
        let error = |e| Error::Input(format!("cannot write {}: {e}", path.display()));
        if self.writer.is_none() {
            let mut writer = BufWriter::new(File::create(path).map_err(error)?);
            writeln!(writer, "time,nset,node,variable,value,x,y,z").map_err(error)?;
            self.writer = Some(writer);
        }
        let writer = self.writer.as_mut().unwrap();
        let displacement = data.field(names::DISPLACEMENT)?;
        for (set, vars) in &model.node_output {
            let escaped = csv_field(set);
            for &input in &model.node_sets[set] {
                let input = input as usize;
                let Some(node) = node_map[input] else {
                    continue;
                };
                let label = model.node_labels[input];
                let [x, y, z] = model.coords[input];
                for &var in vars {
                    let dof = data.dof(node as usize, var.dof());
                    let value = match var {
                        NodeComponent::Displacement(_) => displacement.data[dof],
                        NodeComponent::Reaction(_) if prescribed[dof] => {
                            reactions.expect("requested reactions")[dof]
                        }
                        NodeComponent::Reaction(_) => 0.0,
                    };
                    writeln!(writer, "{time},{escaped},{label},{var},{value},{x},{y},{z}")
                        .map_err(error)?;
                }
            }
        }
        writer.flush().map_err(error)
    }
}

fn write_points(
    writer: &mut BufWriter<File>,
    model: &Model,
    elem_map: &[u32],
    solids: &std::collections::BTreeMap<String, elements::Solid>,
    data: &GlobalData,
    time: f64,
    path: &Path,
) -> Result<()> {
    const STRAINS: [&str; 6] = ["E11", "E22", "E33", "E12", "E23", "E13"];
    const COMPONENTS: [&str; 6] = ["S11", "S22", "S33", "S12", "S23", "S13"];
    let error = |e| Error::Input(format!("cannot write {}: {e}", path.display()));
    for (set, vars) in &model.point_output {
        let escaped = csv_field(set);
        let requested = |name: &str| vars.iter().any(|v| v == "ALL" || v == name);
        let strains = vars.iter().any(|v| v == "ALL" || v.starts_with('E'));
        for &input in &model.elem_sets[set] {
            let label = model.elem_labels[input as usize];
            let e = elem_map[input as usize] as usize;
            let block = data
                .blocks
                .iter()
                .find(|b| b.elems.contains(&e))
                .ok_or_else(|| Error::Input(format!("missing element block for {label}")))?;
            let kernel = &block.kernels[0];
            let solid = &solids[kernel];
            let global = solid.integration_points(data, e);
            let stress = data.field(&format!("{kernel}_ip_stress"))?.entity(e);
            let strain = if strains {
                Some(data.field(&format!("{kernel}_ip_strain"))?.entity(e))
            } else {
                None
            };
            let names = solid.history_names();
            let history = if requested("SDV") && !names.is_empty() {
                Some(data.field(&format!("{kernel}_state"))?.entity(e))
            } else {
                None
            };
            for (q, ([x, y, z], [xi, eta, zeta])) in global
                .into_iter()
                .zip(solid.local_integration_points())
                .enumerate()
            {
                let s = &stress[6 * q..6 * q + 6];
                let mut output = |name: &str, value: f64| {
                    writeln!(
                        writer,
                        "{time},{escaped},{label},{},{name},{value},{x},{y},{z},{xi},{eta},{zeta}",
                        q + 1
                    )
                    .map_err(error)
                };
                for (i, name) in COMPONENTS.iter().enumerate() {
                    if requested("S") || requested(name) {
                        output(name, s[i])?;
                    }
                }
                if let Some(strain) = strain {
                    for (i, name) in STRAINS.iter().enumerate() {
                        if requested("E") || requested(name) {
                            output(name, strain[6 * q + i])?;
                        }
                    }
                }
                if let Some(history) = history {
                    for (i, name) in names.iter().enumerate() {
                        output(name, history[q * names.len() + i])?;
                    }
                }
                if requested("MISES") {
                    let normal =
                        (s[0] - s[1]).powi(2) + (s[1] - s[2]).powi(2) + (s[2] - s[0]).powi(2);
                    let shear = s[3..].iter().map(|v| v * v).sum::<f64>();
                    output("MISES", (0.5 * normal + 3.0 * shear).sqrt())?;
                }
            }
        }
    }
    writer.flush().map_err(error)
}

fn csv_field(value: &str) -> String {
    if value.chars().any(|c| matches!(c, ',' | '"' | '\r' | '\n')) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

/// A time series named `result_000.vtk`, `result_001.vtk`, ... and
/// `result.vtk.series`, which ParaView opens as one.
struct VtkSeries {
    prefix: String,
    directory: PathBuf,
    index: PathBuf,
    times: Vec<f64>,
}

impl VtkSeries {
    fn new(path: &Path) -> Self {
        let prefix = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let directory = path.parent().unwrap_or_else(|| Path::new("")).to_path_buf();
        let index = path.with_extension("vtk.series");
        Self {
            prefix,
            directory,
            index,
            times: Vec::new(),
        }
    }

    fn index(&self) -> &Path {
        &self.index
    }

    fn write(&mut self, data: &GlobalData, surfaces: &[NurbsPart], time: f64) -> Result<()> {
        let name = format!("{}_{:03}.vtk", self.prefix, self.times.len());
        let path = self.directory.join(&name);
        match surfaces.is_empty() {
            true => io::write_vtk(data, &path),
            false => io::write_vtk_nurbs(data, surfaces, &path),
        }
        .map_err(|e| Error::Input(format!("cannot write {}: {e}", path.display())))?;

        self.times.push(time);
        let files = self
            .times
            .iter()
            .enumerate()
            .map(|(i, t)| {
                format!(
                    "    {{ \"name\": {:?}, \"time\": {t:?} }}",
                    format!("{}_{i:03}.vtk", self.prefix)
                )
            })
            .collect::<Vec<_>>()
            .join(",\n");
        let index =
            format!("{{\n  \"file-series-version\": \"1.0\",\n  \"files\": [\n{files}\n  ]\n}}\n");
        std::fs::write(&self.index, index)
            .map_err(|e| Error::Input(format!("cannot write {}: {e}", self.index.display())))
    }

    fn print(&self) {
        println!(
            "series  : {} ({} files)",
            self.index.display(),
            self.times.len()
        );
    }
}

/// An increment is halved at most this often in a row.
const MAX_CUTS: usize = 8;

const PLASTIC_STRAIN: &str = "equivalent_plastic_strain";
const POROSITY: &str = "porosity";
/// Results of hardening soil.
const SHEAR_STRAIN: &str = "plastic_shear_strain";
const PRECONSOLIDATION: &str = "preconsolidation_pressure";
/// Element fields to fetch from the GPU at the end.
const RESULTS: [&str; 9] = [
    "stress",
    "stress_top",
    "stress_bottom",
    "von_mises",
    PLASTIC_STRAIN,
    POROSITY,
    "temperature_rise",
    SHEAR_STRAIN,
    PRECONSOLIDATION,
];

/// Where element residuals and stiffness matrices are computed.
#[allow(clippy::large_enum_variant)] // there is only one
enum Assembler<'c> {
    Gpu(GpuAssembler<'c>),
    Cpu,
}

impl<'c> Assembler<'c> {
    fn gpu(&self) -> Option<&GpuAssembler<'c>> {
        match self {
            Assembler::Gpu(asm) => Some(asm),
            Assembler::Cpu => None,
        }
    }
    /// Accept the history of the last assembly as the start of the next increment.
    fn commit(&self, data: &mut GlobalData, plugins: &PluginManager) -> Result<()> {
        match self {
            Assembler::Gpu(asm) => asm.commit(data, plugins)?,
            Assembler::Cpu => {
                let mut kernels = data.blocks.iter().flat_map(|b| &b.kernels);
                if kernels.any(|k| plugins.kernel(k).is_ok_and(|k| k.stage() == COMMIT_STATE)) {
                    cpu::run_stage(data, plugins, COMMIT_STATE)?;
                }
            }
        }
        Ok(())
    }
    /// `R` for the last displacement of Newton's method: at prescribed dofs, the reaction.
    fn residual(&self, data: &mut GlobalData, plugins: &PluginManager) -> Result<Vec<f64>> {
        match self {
            Assembler::Gpu(asm) => {
                asm.assemble_state(data, plugins)?;
                asm.download_residual()
            }
            Assembler::Cpu => Ok(cpu::assemble(data, plugins)?.1),
        }
    }
    /// Stress, von Mises stress and history at the solution.
    fn post_process(&self, data: &mut GlobalData, plugins: &PluginManager) -> Result<()> {
        match self {
            Assembler::Cpu => {
                cpu::assemble(data, plugins)?;
                cpu::run_stage(data, plugins, Stage::PostProcess).map(|_| ())
            }
            Assembler::Gpu(asm) => {
                asm.assemble_state(data, plugins)?;
                asm.run_stage(Stage::PostProcess);
                let written = |n: &str| {
                    RESULTS.contains(&n) || n.ends_with("_state") || n.ends_with("_state_old")
                };
                let on_device = data.fields.iter().filter(|(_, f)| !f.spec.host_only);
                let names = on_device.map(|(_, f)| f.spec.name.clone());
                for name in names.filter(|n| written(n)).collect::<Vec<_>>() {
                    asm.download_field(data, &name)?;
                }
                Ok(())
            }
        }
    }
}

fn write_static_frame(
    data: &mut GlobalData,
    plugins: &PluginManager,
    asm: &Assembler<'_>,
    shells: bool,
    prescribed: &[(usize, f64)],
    surfaces: &[NurbsPart],
    series: &mut VtkSeries,
    time: f64,
) -> Result<()> {
    asm.post_process(data, plugins)?;
    if shells {
        elements::shell::add_von_mises(data)?;
    }
    let residual = asm.residual(data, plugins)?;
    let reaction = &mut data.field_mut("reaction_force")?.data;
    reaction.fill(0.0);
    prescribed
        .iter()
        .for_each(|&(d, _)| reaction[d] = residual[d]);
    series.write(data, surfaces, time)
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// Make numeric selectors available to the same output path as named sets.
/// Indices refer to the parsed input, before unused nodes are removed or elements regrouped.
fn select_output_members(
    selector: &str,
    kind: &str,
    labels: &[u32],
    sets: &mut std::collections::BTreeMap<String, Vec<u32>>,
) -> Result<()> {
    let selector = selector.trim();
    let indices = selector.strip_prefix('@');
    let list = indices.unwrap_or(selector);
    if sets.contains_key(selector)
        || (indices.is_none()
            && !list
                .chars()
                .all(|c| c.is_ascii_digit() || c.is_whitespace() || matches!(c, ',' | '-')))
    {
        return Ok(());
    }

    let invalid = || Error::Input(format!("invalid {kind} selector '{selector}'"));
    let number = |s: &str| s.trim().parse::<u32>().map_err(|_| invalid());
    let mut requested = std::collections::BTreeSet::new();
    for item in list.split(',') {
        let (start, end) = item.split_once('-').unwrap_or((item, item));
        let (start, end) = (number(start)?, number(end)?);
        if start > end {
            return Err(invalid());
        }
        if indices.is_some() && end as usize >= labels.len() {
            return Err(Error::Input(format!(
                "{kind} index {end} out of bounds ({} {kind}s)",
                labels.len()
            )));
        }
        // Reject impossible ranges before expanding them.
        if (end - start) as usize >= labels.len() {
            return Err(Error::Input(format!(
                "{kind} range '{item}' exceeds the number of {kind}s"
            )));
        }
        requested.extend(start..=end);
    }

    let members = if indices.is_some() {
        requested.into_iter().collect()
    } else {
        let mut members = Vec::with_capacity(requested.len());
        for (i, label) in labels.iter().enumerate() {
            if requested.remove(label) {
                members.push(i as u32);
                if requested.is_empty() {
                    break;
                }
            }
        }
        if let Some(label) = requested.first() {
            return Err(Error::Input(format!("{kind} label {label} is not defined")));
        }
        members
    };
    sets.insert(selector.to_owned(), members);
    Ok(())
}

fn run(args: &Args) -> Result<()> {
    let mut model = io::abaqus::read(&args.input)?;
    for request in &args.node_print {
        let (set, vars) = request.split_once(':').unwrap_or((request, "ALL"));
        select_output_members(set, "node", &model.node_labels, &mut model.node_sets)?;
        io::abaqus::request_node_output(&mut model, set, vars)?;
    }
    for request in &args.el_print {
        let (set, vars) = request.split_once(':').unwrap_or((request, "ALL"));
        select_output_members(set, "element", &model.elem_labels, &mut model.elem_sets)?;
        io::abaqus::request_element_output(&mut model, set, vars)?;
    }
    if let Some(path) = &args.umat {
        if model.materials.values().all(|m| m.user.is_none()) {
            let file = args.input.display();
            return Err(Error::Input(format!(
                "--umat is given, but {file} has no *USER MATERIAL"
            )));
        }
        let library = UserLibrary::open(path)?;
        model.user_library = Some(Arc::new(match args.umat_parallel {
            true => library.parallel(),
            false => library,
        }));
    }
    let model = model;
    let Analysis {
        mut data,
        plugins,
        prescribed,
        amplitudes,
        ties,
        surfaces,
        geostatic,
        elem_map,
        point_solids,
        node_map,
        mass,
        warnings,
        ..
    } = model.build()?;
    let title = model.title.lines().next().unwrap_or("");
    println!("input   : {} {title}", args.input.display());
    for w in &warnings {
        println!("warning : {w}");
    }
    println!(
        "mesh    : {} nodes, {} elements in {} section(s), {} prescribed dofs",
        data.num_nodes(),
        data.num_elements(),
        model.sections.len(),
        prescribed.len()
    );
    let cannot_write = |path: &Path, e: std::io::Error| {
        Error::Input(format!("cannot write {}: {e}", path.display()))
    };
    let reaction_force_sets: Vec<_> = model
        .reaction_force_sets
        .iter()
        .map(|set| {
            let input_nodes = model.node_sets.get(set).ok_or_else(|| {
                Error::Input(format!("reaction output node set '{set}' is not defined"))
            })?;
            let mut nodes = Vec::with_capacity(input_nodes.len());
            for &node in input_nodes {
                let mapped = node_map.get(node as usize).ok_or_else(|| {
                    Error::Input(format!(
                        "reaction output node set '{set}' has an invalid node index"
                    ))
                })?;
                if let Some(node) = mapped {
                    nodes.push(*node);
                }
            }
            Ok((set.clone(), nodes))
        })
        .collect::<Result<_>>()?;
    let mut reaction_csv = if reaction_force_sets.is_empty() {
        None
    } else {
        let path = args.output.with_extension("csv");
        let csv = ReactionCsv::new(path.clone(), &reaction_force_sets, data.ndof_per_node)?;
        println!("reaction CSV: {}", path.display());
        Some(csv)
    };
    let mut node_csv = if model.node_output.is_empty() {
        None
    } else {
        let path = args.output.with_extension("node.csv");
        check_writable(&path).map_err(|e| cannot_write(&path, e))?;
        let needs_reactions = model
            .node_output
            .values()
            .flatten()
            .any(|v| matches!(v, NodeComponent::Reaction(_)));
        println!("node CSV: {}", path.display());
        Some(NodeCsv {
            path,
            writer: None,
            needs_reactions,
        })
    };
    let point_path = args.output.with_extension("ip.csv");
    let mut point_csv = if model.point_output.is_empty() {
        None
    } else {
        check_writable(&point_path).map_err(|e| cannot_write(&point_path, e))?;
        let mut writer =
            BufWriter::new(File::create(&point_path).map_err(|e| cannot_write(&point_path, e))?);
        writeln!(
            writer,
            "time,elset,element,ip,variable,value,x,y,z,xi,eta,zeta"
        )
        .map_err(|e| cannot_write(&point_path, e))?;
        println!("integration point CSV: {}", point_path.display());
        Some(writer)
    };
    let mut vtk = if args.vtk {
        let series = VtkSeries::new(&args.output);
        check_writable(series.index()).map_err(|e| cannot_write(series.index(), e))?;
        Some(series)
    } else {
        None
    };

    if let Some(step) = model
        .step
        .as_ref()
        .filter(|s| !matches!(s.procedure, StepProcedure::Static))
    {
        let method = match step.procedure {
            StepProcedure::DynamicExplicit => DynamicsMethod::Explicit,
            StepProcedure::DynamicImplicit => DynamicsMethod::Implicit,
            StepProcedure::Static => unreachable!(),
        };
        println!("device  : CPU [F64] (dynamics assembly)");
        let options = DynamicsOptions {
            method,
            load: step.load_history.unwrap_or_default(),
            increments: step.increments,
            newton: newton::NewtonOptions {
                tol: 1e-8,
                ..Default::default()
            },
            ..Default::default()
        };
        let stats = {
            let mut dynamics = Dynamics::new(&mut data, &plugins, &mass, &prescribed)?;
            match &mut vtk {
                Some(series) => dynamics.solve_with_state(&options, |state| {
                    let time = state.stats.time;
                    let data = state.results(&[])?;
                    series.write(data, &surfaces, time)
                })?,
                None => dynamics.solve(&options)?,
            }
        };
        cpu::assemble(&mut data, &plugins)?;
        cpu::run_stage(&mut data, &plugins, Stage::PostProcess)?;
        println!("\n================ solver summary ================\n");
        println!("method             : {method:?}");
        println!("accepted time steps: {}", stats.steps);
        println!("rejected attempts  : {}", stats.rejected_steps);
        println!("final time         : {:.6e}", stats.final_time);
        println!(
            "accepted dt range  : {:.6e} .. {:.6e}",
            stats.smallest_step, stats.largest_step
        );
        if method == DynamicsMethod::Implicit {
            println!("Newton iterations  : {}", stats.newton_iterations);
            println!("linear solves      : {}", stats.linear_solves);
            println!("PCG iterations     : {}", stats.linear_iterations);
            println!("max Newton/step    : {}", stats.max_newton_iterations);
        }
        if stats.amg_setups > 0 {
            println!(
                "AMG setups         : {}, {:.2} s; hierarchy of the last one:",
                stats.amg_setups, stats.amg_setup_seconds
            );
            for line in stats.amg_report.lines() {
                println!("  {line}");
            }
        }
        let data_bytes = data.memory_report().total(memory::MemSpace::Host);
        let mut memory = data.memory_report();
        memory.title = "Dynamics memory footprint (host estimate)".into();
        memory.add(
            "lumped mass",
            memory::MemSpace::Host,
            mass.capacity() * std::mem::size_of::<f64>(),
            format!("f64 × {} dofs", mass.len()),
        );
        memory.add(
            "rollback snapshot",
            memory::MemSpace::Host,
            data_bytes,
            "GlobalData clone during time-step attempts",
        );
        memory.add(
            "peak assembly/solver",
            memory::MemSpace::Host,
            stats.peak_solver_bytes,
            match method {
                DynamicsMethod::Implicit => "CSR, AMG and work vectors (estimate)",
                DynamicsMethod::Explicit => "CSR and assembly residual",
            },
        );
        println!("\n{memory}");
        if let Some((rss, peak)) = memory::process_rss() {
            println!(
                "  process RSS: current {}, peak {}",
                memory::fmt_bytes(rss),
                memory::fmt_bytes(peak)
            );
        }
        println!(
            "result  : max |u_i| = {:.6e}, max von Mises (element average) = {:.4e}",
            max_abs(&data.field(names::DISPLACEMENT)?.data),
            max_abs(&data.field("von_mises")?.data)
        );
        if let Some(series) = &vtk {
            series.print();
        }
        return Ok(());
    }

    let mut kernels = data.blocks.iter().flat_map(|b| &b.kernels);
    let host_only = kernels.any(|k| {
        let kernel = plugins.kernel(k);
        kernel.is_ok_and(|k| k.stage() == Stage::Assemble && !k.on_device())
    });
    if host_only && !args.cpu {
        println!("warning : a UMAT in elements with incompatible modes; using the CPU");
    }
    let mut gpu = match args.cpu || host_only {
        true => None,
        false => GpuContext::new()
            .inspect_err(|e| println!("warning : {e}; using the CPU"))
            .ok(),
    };
    let shells = model.elem_types.first().is_some_and(|t| t.is_shell());
    data.register_field(FieldSpec::node("reaction_force", data.ndof_per_node))?;
    if shells {
        data.register_field(FieldSpec::element("von_mises", 1))?;
    }
    if shells && gpu.as_ref().is_some_and(|c| !c.supports_f64()) {
        println!("warning : the GPU has no f64, which thin shells need; using the CPU");
        gpu = None;
    }
    if let Some(library) = &model.user_library {
        // everything is checked before the analysis
        let why = match (&gpu, args.umat_cpu) {
            (Some(_), false) => {
                let materials: Vec<_> = (model.materials.iter())
                    .filter_map(|(name, m)| Some((name.as_str(), m.user.as_ref()?)))
                    .collect();
                (library.use_nvidia(data.dim, &materials, args.umat_verbose)).err()
            }
            _ => None,
        };
        let path = library.path().display();
        if library.is_on_nvidia() {
            println!("umat    : {path}; on the NVIDIA GPU, compiled with nvfortran");
        } else {
            let threads = match library.is_parallel() {
                true => rayon::current_num_threads(),
                false => 1,
            };
            println!("umat    : {path}; on the CPU, {threads} thread(s)");
        }
        if let Some(why) = why {
            println!("umat    : not on an NVIDIA GPU: {why}");
        }
    }
    let (asm, tol): (_, f64) = match &gpu {
        None => {
            println!("device  : CPU [F64]");
            (Assembler::Cpu, 1e-8)
        }
        Some(ctx) => {
            let (precision, tol) = match ctx.supports_f64() {
                true => (Precision::F64, 1e-8),
                false => (Precision::F32, 1e-4),
            };
            println!("device  : {} [{precision:?}]", ctx.describe());
            let asm = GpuAssembler::with_precision(ctx, &data, &plugins, precision)?;
            (Assembler::Gpu(asm), tol)
        }
    };

    // round-off limits the displacement of thin shells
    let tol = if shells { tol.max(1e-7) } else { tol };
    let unsymmetric = model.is_unsymmetric();
    let fixed_increments = model
        .step
        .as_ref()
        .is_some_and(|step| step.fixed_increments);
    let plastic =
        data.fields.contains(PLASTIC_STRAIN) || unsymmetric || model.user_library.is_some();
    let device = (asm.gpu().zip(gpu.as_ref())).filter(|_| args.gpu_solve);
    if args.gpu_solve && (device.is_none() || unsymmetric) {
        println!("warning : --gpu-solve needs a GPU and a symmetric K; solving on the CPU");
    }
    let mut solver = match unsymmetric {
        true => Solver::gmres(true, prescribed.len()),
        false => Solver::new(
            device.map(|(asm, ctx)| (ctx, asm.precision())),
            prescribed.len(),
        ),
    };
    solver.shared = device.map(|(asm, _)| asm.stiffness_buffer());
    let method = if unsymmetric { "GMRES" } else { "CG" };
    let options = match unsymmetric {
        // there is no potential energy
        true => StaticsOptions {
            tol: tol.max(1e-7),
            max_iter: 15,
            max_iter_line_search: 30,
            criterion: Criterion::Residual,
            ..Default::default()
        },
        false => StaticsOptions {
            tol,
            ..Default::default()
        },
    };
    let load = data.field(names::EXTERNAL_FORCE)?.data.clone();
    let step = model.step.as_ref().map(|s| s.increments);
    let increments = step.map_or(1, |s| s.count());
    let period = step.map_or(1.0, |s| s.period);
    let smallest = step.map_or(1.0, |s| s.min / s.period);
    let (dim, ndof) = (data.dim, data.ndof_per_node);
    let mut prescribed_dofs = vec![false; data.num_dofs()];
    prescribed
        .iter()
        .for_each(|&(d, _)| prescribed_dofs[d] = true);
    let moved: Vec<usize> = (prescribed.iter())
        .filter(|(d, v)| (*v != 0.0 || amplitudes.contains_key(d)) && d % ndof < dim)
        .map(|p| p.0)
        .collect();

    // forces and displacements at the start of the step
    let mut load0 = vec![0.0; load.len()];
    let mut commit = false; // there is history to accept
    if let Some(g) = geostatic {
        load0 = g.external_force;
        data.field_mut(names::EXTERNAL_FORCE)?.data = load0.clone();
        if let Some(asm) = asm.gpu() {
            asm.upload_field(&data, names::EXTERNAL_FORCE)?;
        }
        let r = asm.residual(&mut data, &plugins)?;
        let mut free = r.clone();
        g.fixed.iter().for_each(|&d| free[d] = 0.0);
        let error = max_abs(&free) / max_abs(&r).max(max_abs(&load0)).max(f64::MIN_POSITIVE);
        print!("geostat.: {error:.1e} of the largest force is out of balance");
        // the input file has rounded numbers
        if error > tol.max(1e-6) {
            let bc: Vec<_> = g.fixed.iter().map(|&d| (d, 0.0)).collect();
            let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
                solver.solve(k, d, rhs, du)
            };
            let stats = Statics::new(&mut data, &plugins, &bc)
                .ties(&ties)
                .gpu(asm.gpu())
                .linear_solver(&mut linear)
                .solve(&options)
                .map_err(|e| {
                    let hint =
                        "the loads of the geostatic step are too far from the initial stress";
                    Error::Solver(format!("{e}; {hint}"))
                })?;
            commit = true;
            print!(
                "; balanced in {} Newton iteration(s), {} {method}, largest displacement {:.4e}",
                stats.newton.iterations,
                stats.newton.linear_iterations,
                max_abs(&data.field(names::DISPLACEMENT)?.data)
            );
        }
        println!();
    }
    if commit && let Some(series) = &mut vtk {
        write_static_frame(
            &mut data,
            &plugins,
            &asm,
            shells,
            &prescribed,
            &surfaces,
            series,
            0.0,
        )?;
    }
    let u0 = data.field(names::DISPLACEMENT)?.data.clone();

    let mut done = 0.0; // fraction of the load
    let mut accepted = 0; // increments, also parts of halved ones
    let number = if model.geostatic.is_some() { 2.0 } else { 1.0 }; // of the step
    let mut last: Option<(f64, Vec<f64>)> = None; // increment and its displacement
    let full = match step {
        Some(step) if fixed_increments => step.initial / period,
        _ => 1.0 / increments as f64,
    };
    println!(
        "\nStatic solve columns\n\
         increment = current/total, time = end time, min_dt = smallest accepted time step\n\
         Newton = nonlinear iterations, {method} = linear solver iterations\n\
         LS = substeps using line search, min_alpha = smallest step fraction (- if unused)\n\
         discard = Newton iterations discarded before retrying with line search\n\
         cuts = time step halvings, parts = accepted substeps"
    );
    if !moved.is_empty() {
        println!(
            "force components = reactions summed by axis over {} DOFs with nonzero prescribed displacement",
            moved.len()
        );
    }
    print!(
        "\n{:>11} {:>12} {:>11} {:>6} {method:>7} {:>5} {:>9} {:>7} {:>5} {:>5}",
        "increment", "time", "min_dt", "Newton", "LS", "min_alpha", "discard", "cuts", "parts"
    );
    if !moved.is_empty() {
        for label in ["force_x", "force_y", "force_z"].iter().take(dim) {
            print!(" {label:>12}");
        }
    }
    println!();
    let mut size = full;
    for i in 1..=increments {
        let end = match fixed_increments {
            true => (i as f64 * full).min(1.0),
            false => i as f64 / increments as f64,
        };
        let (mut newton, mut linear, mut searches, mut discarded) = (0, 0, 0, 0);
        let (mut shortest, mut parts, mut cuts) = (1.0f64, 0, 0);
        let mut min_dt = f64::INFINITY;
        while done < end {
            // Accept the history of the last increment. Not right after it: the
            // stress is evaluated again after the last one, from the same history.
            if commit {
                asm.commit(&mut data, &plugins)?;
            }
            let start = data.field(names::DISPLACEMENT)?.data.clone();
            let mut tries = 0;
            let (t, stats) = loop {
                // no tiny rest
                let t = match done + 1.001 * size < end {
                    true => done + size,
                    false => end,
                };
                size = t - done;
                if let (true, Some((s, du))) = (plastic, &last) {
                    // the same material goes on yielding
                    let u = &mut data.field_mut(names::DISPLACEMENT)?.data;
                    (u.iter_mut().zip(du)).for_each(|(u, d)| *u += d * size / s);
                }
                data.field_mut(names::EXTERNAL_FORCE)?.data = load0
                    .iter()
                    .zip(&load)
                    .map(|(a, b)| a + t * (b - a))
                    .collect();
                if let Ok(dt) = data.field_mut("time_increment") {
                    dt.fill(size * period);
                    if let Some(asm) = asm.gpu() {
                        asm.upload_field(&data, "time_increment")?;
                    }
                }
                if let Ok(f) = data.field_mut(umat::INCREMENT) {
                    let time = done * period;
                    f.data = vec![time, time, accepted as f64 + 1.0, number];
                }
                let bc: Vec<_> = (prescribed.iter())
                    .map(|&(d, v)| match amplitudes.get(&d) {
                        Some((value, amplitude)) => (d, value * amplitude.at(t * period)),
                        None => (d, u0[d] + t * (v - u0[d])),
                    })
                    .collect();
                let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
                    solver.solve(k, d, rhs, du)
                };
                let result = Statics::new(&mut data, &plugins, &bc)
                    .ties(&ties)
                    .gpu(asm.gpu())
                    .linear_solver(&mut linear)
                    .solve(&options);
                match result {
                    Ok(stats) => {
                        let residual = (reaction_csv.is_some()
                            || node_csv.as_ref().is_some_and(|csv| csv.needs_reactions))
                        .then(|| asm.residual(&mut data, &plugins))
                        .transpose()?;
                        if let Some(csv) = &mut node_csv {
                            csv.write(
                                t * period,
                                &model,
                                &node_map,
                                &data,
                                residual.as_deref(),
                                &prescribed_dofs,
                            )?;
                        }
                        if let Some(csv) = &mut reaction_csv {
                            csv.row(
                                t * period,
                                residual.as_deref().expect("requested totals"),
                                &prescribed_dofs,
                                &reaction_force_sets,
                                ndof,
                            )?;
                        }
                        break (t, stats);
                    }
                    Err(e) if fixed_increments => {
                        return Err(Error::Solver(format!(
                            "fixed increment {i} of {increments}, time {:.4e}: {e}",
                            t * period
                        )));
                    }
                    Err(e) if tries == MAX_CUTS || 0.5 * size < smallest => {
                        let hint = "use a smaller initial or minimum increment on *STATIC";
                        return Err(Error::Solver(format!(
                            "increment {i} of {increments}, time {:.4e}: {e}; {hint}",
                            t * period
                        )));
                    }
                    Err(_) => {}
                }
                data.field_mut(names::DISPLACEMENT)?.data = start.clone();
                tries += 1;
                size *= 0.5;
            };
            let u = &data.field(names::DISPLACEMENT)?.data;
            let du = u.iter().zip(&start).map(|(u, s)| u - s).collect();
            last = Some((size, du));
            done = t;
            commit = true;
            min_dt = min_dt.min(size * period);
            accepted += 1;
            parts += 1;
            cuts += tries;
            if tries == 0 && !fixed_increments {
                size = (2.0 * size).min(full);
            }
            if let Some(series) = &mut vtk {
                write_static_frame(
                    &mut data,
                    &plugins,
                    &asm,
                    shells,
                    &prescribed,
                    &surfaces,
                    series,
                    done * period,
                )?;
            }
            if let Some(writer) = &mut point_csv {
                // Assemble at the accepted displacement before committing history.
                if vtk.is_none() {
                    match &asm {
                        Assembler::Cpu => {
                            cpu::assemble(&mut data, &plugins)?;
                        }
                        Assembler::Gpu(gpu) => {
                            gpu.assemble_state(&mut data, &plugins)?;
                        }
                    }
                }
                if let Some(gpu) = asm.gpu() {
                    let fields: Vec<_> = data
                        .fields
                        .iter()
                        .filter(|(_, f)| !f.spec.host_only)
                        .map(|(_, f)| &f.spec.name)
                        .filter(|n| {
                            n.ends_with("_ip_stress")
                                || n.ends_with("_ip_strain")
                                || n.ends_with("_state")
                        })
                        .cloned()
                        .collect();
                    for field in fields {
                        gpu.download_field(&mut data, &field)?;
                    }
                }
                write_points(
                    writer,
                    &model,
                    &elem_map,
                    &point_solids,
                    &data,
                    done * period,
                    &point_path,
                )?;
            }
            newton += stats.newton.iterations;
            linear += stats.newton.linear_iterations;
            if stats.line_search {
                searches += 1;
                discarded += stats.discarded;
                shortest = stats.newton.steps.iter().copied().fold(shortest, f64::min);
            }
        }
        let increment = format!("{i}/{increments}");
        let time = done * period;
        let alpha = if searches > 0 {
            format!("{shortest:.2e}")
        } else {
            "-".to_owned()
        };
        print!(
            "{increment:>11} {time:>12.4e} {min_dt:>11.3e} {newton:>6} {linear:>7} \
             {searches:>5} {alpha:>9} {discarded:>7} {cuts:>5} {parts:>5}"
        );
        if !moved.is_empty() {
            let r = asm.residual(&mut data, &plugins)?;
            let mut force = vec![0.0; dim];
            moved.iter().for_each(|&d| force[d % ndof] += r[d]);
            for f in force {
                print!(" {f:>12.4e}");
            }
        }
        println!();
    }

    if let Some(n) = (model.user_library.as_ref().map(|l| l.refused())).filter(|n| *n > 0) {
        println!("umat    : asked for a smaller increment (PNEWDT < 1) in {n} call(s)");
    }
    asm.post_process(&mut data, &plugins)?;
    if shells {
        elements::shell::add_von_mises(&mut data)?;
    }
    let u = &data.field(names::DISPLACEMENT)?.data;
    let largest = u
        .chunks(ndof)
        .fold(0.0, |m: f64, u| m.max(max_abs(&u[..dim])));
    println!(
        "result  : max |u_i| = {:.6e}, max von Mises ({}) = {:.4e}",
        largest,
        if shells { "faces" } else { "element average" },
        max_abs(&data.field("von_mises")?.data)
    );
    if let Ok(p) = data.field(PLASTIC_STRAIN) {
        let max = max_abs(&p.data);
        println!("result  : max equivalent plastic strain (element average) = {max:.4e}");
    }
    if let Ok(f) = data.field(POROSITY) {
        let max = max_abs(&f.data);
        println!("result  : max porosity (element average) = {max:.4e}");
    }
    if let Ok(g) = data.field(SHEAR_STRAIN) {
        let max = max_abs(&g.data);
        println!(
            "result  : max plastic shear strain of hardening soil (element average) = {max:.4e}"
        );
    }
    let r = asm.residual(&mut data, &plugins)?;
    let reaction = &mut data.field_mut("reaction_force")?.data;
    reaction.fill(0.0);
    prescribed.iter().for_each(|&(d, _)| reaction[d] = r[d]);
    if let Some(csv) = &mut reaction_csv {
        csv.finish()?;
    }
    if let Some(series) = &vtk {
        series.print();
    }
    if let (Some(asm), Some(library)) = (asm.gpu(), &model.user_library) {
        let seconds = asm.host_seconds();
        println!("umat    : {seconds:.2} s, with sending stress and tangent to the assembler");
        if library.nvidia_calls() > 0 {
            let calls = library.nvidia_calls();
            let (seconds, batches) = library.nvidia_time();
            println!(
                "umat    : {calls} calls on the NVIDIA GPU, started {batches} times, {seconds:.2} s \
                 with the transfer"
            );
        }
        if let Some(why) = library.nvidia_failure() {
            println!("warning : {why}; the UMAT went on on the CPU");
        }
    }
    solver.print_summary();
    solver.print_memory(&data, asm.gpu());
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args(std::env::args_os().skip(1)) {
        Ok(Some(a)) => a,
        Ok(None) => return ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
