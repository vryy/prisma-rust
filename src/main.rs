//! Command line program: `prisma -i job.inp -o result` runs an Abaqus input
//! file and writes every field to `result.vtk`.
//!
//! The load is applied in equal increments of the size given on `*STATIC`,
//! each solved with Newton's method and SA-AMG-PCG, with a line search if it
//! does not converge otherwise. Assembly runs on the GPU, or on the CPU if
//! there is none.

use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::statics::{Statics, StaticsOptions};
use prisma::*;
use std::ffi::OsString;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "\
Usage: prisma -i <file.inp> [-o <name>] [--cpu]

  -i, --input <file>   Abaqus input file
  -o, --output <name>  result file, `.vtk` is added if missing; a folder is
                       possible too [default: name of the input file, in the
                       current folder]
      --cpu            assemble on the CPU even if there is a GPU
  -h, --help           show this help
  -V, --version        show the version

The GPU is chosen automatically. WGPU_BACKEND (vulkan, metal, dx12, gl) and
WGPU_ADAPTER_NAME select another one.";

#[derive(Debug)]
struct Args {
    input: PathBuf,
    output: PathBuf,
    cpu: bool,
}

/// `Ok(None)`: help or version was printed.
fn parse_args(args: impl Iterator<Item = OsString>) -> std::result::Result<Option<Args>, String> {
    let (mut input, mut output, mut cpu) = (None, None, false);
    let mut args = args;
    while let Some(a) = args.next() {
        let a = a.to_string_lossy().into_owned();
        let slot = match a.as_str() {
            "-i" | "--input" => &mut input,
            "-o" | "--output" => &mut output,
            "--cpu" => {
                cpu = true;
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
    let input = input.ok_or("no input file, use -i <file.inp>")?;
    let output = output_path(&input, output);
    Ok(Some(Args { input, output, cpu }))
}

/// Result file for `-o`. Dots in the name are kept: `run.1` gives `run.1.vtk`.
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

const PLASTIC_STRAIN: &str = "equivalent_plastic_strain";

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
            Assembler::Gpu(asm) => asm.run_stage(COMMIT_STATE),
            Assembler::Cpu => {
                let mut kernels = data.blocks.iter().flat_map(|b| &b.kernels);
                if kernels.any(|k| plugins.kernel(k).is_ok_and(|k| k.stage() == COMMIT_STATE)) {
                    cpu::run_stage(data, plugins, COMMIT_STATE)?;
                }
            }
        }
        Ok(())
    }
    /// Stress, von Mises stress and history at the solution.
    fn post_process(&self, data: &mut GlobalData, plugins: &PluginManager) -> Result<()> {
        match self {
            Assembler::Cpu => {
                cpu::assemble(data, plugins)?;
                cpu::run_stage(data, plugins, Stage::PostProcess).map(|_| ())
            }
            Assembler::Gpu(asm) => {
                asm.upload_field(data, names::DISPLACEMENT)?;
                asm.assemble();
                asm.run_stage(Stage::PostProcess);
                let written = |n: &str| {
                    ["stress", "von_mises", PLASTIC_STRAIN, "temperature_rise"].contains(&n)
                        || n.ends_with("_state")
                        || n.ends_with("_state_old")
                };
                let names = data.fields.iter().map(|(_, f)| f.spec.name.clone());
                for name in names.filter(|n| written(n)).collect::<Vec<_>>() {
                    asm.download_field(data, &name)?;
                }
                Ok(())
            }
        }
    }
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn run(args: &Args) -> Result<()> {
    let model = io::abaqus::read(&args.input)?;
    let Analysis {
        mut data,
        plugins,
        prescribed,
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
    let cannot_write =
        |e: std::io::Error| Error::Input(format!("cannot write {}: {e}", args.output.display()));
    check_writable(&args.output).map_err(cannot_write)?;

    let gpu = match args.cpu {
        true => None,
        false => GpuContext::new()
            .inspect_err(|e| println!("warning : {e}; using the CPU"))
            .ok(),
    };
    let (asm, tol) = match &gpu {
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

    let options = StaticsOptions {
        tol,
        ..Default::default()
    };
    let load = data.field(names::EXTERNAL_FORCE)?.data.clone();
    let increments = (model.step.as_ref()).map_or(1, |s| s.increments.count());
    for i in 1..=increments {
        // Accept the history of the last increment. Not right after it: the
        // stress is evaluated again after the last one, from the same history.
        if i > 1 {
            asm.commit(&mut data, &plugins)?;
        }
        let t = i as f64 / increments as f64;
        data.field_mut(names::EXTERNAL_FORCE)?.data = load.iter().map(|f| t * f).collect();
        let bc: Vec<_> = prescribed.iter().map(|&(d, v)| (d, t * v)).collect();
        let stats = Statics::new(&mut data, &plugins, &bc)
            .gpu(asm.gpu())
            .solve(&options)
            .map_err(|e| {
                let hint = "use a smaller initial increment on *STATIC";
                Error::Solver(format!("increment {i} of {increments}: {e}; {hint}"))
            })?;
        let n = &stats.newton;
        print!(
            "solve   : increment {i}/{increments}, {} Newton iteration(s)",
            n.iterations
        );
        if stats.line_search {
            let shortest = n.steps.iter().copied().fold(1.0, f64::min);
            print!(
                " with line search (shortest step {shortest:.2}), after {} without",
                stats.discarded
            );
        }
        println!();
    }

    asm.post_process(&mut data, &plugins)?;
    println!(
        "result  : max |u_i| = {:.6e}, max von Mises (element average) = {:.4e}",
        max_abs(&data.field(names::DISPLACEMENT)?.data),
        max_abs(&data.field("von_mises")?.data)
    );
    if let Ok(p) = data.field(PLASTIC_STRAIN) {
        let max = max_abs(&p.data);
        println!("result  : max equivalent plastic strain (element average) = {max:.4e}");
    }
    io::write_vtk(&data, &args.output).map_err(cannot_write)?;
    println!("output  : {}", args.output.display());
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
