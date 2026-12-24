//! Command line program: `prisma -i job.inp -o result` runs an Abaqus input
//! file and writes every field to `result.vtk`.
//!
//! The load is applied in equal increments of the size given on `*STATIC`,
//! each solved with Newton's method and SA-AMG-PCG. Assembly runs on the GPU,
//! or on the CPU if there is none.

use prisma::gpu::{GpuAssembler, GpuContext, Precision};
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

/// Where element residuals and stiffness matrices are computed.
#[allow(clippy::large_enum_variant)] // there is only one
enum Assembler<'c> {
    Gpu(GpuAssembler<'c>),
    Cpu,
}

impl Assembler<'_> {
    /// `K` and `R` for the current displacement and external force.
    fn assemble(
        &self,
        data: &mut GlobalData,
        plugins: &PluginManager,
    ) -> Result<(CsrMatrix, Vec<f64>)> {
        match self {
            Assembler::Cpu => cpu::assemble(data, plugins),
            Assembler::Gpu(asm) => {
                asm.upload_field(data, names::EXTERNAL_FORCE)?;
                asm.upload_field(data, names::DISPLACEMENT)?;
                asm.assemble();
                Ok((asm.download_stiffness()?, asm.download_residual()?))
            }
        }
    }
    /// Stress and von Mises stress at the solution.
    fn post_process(&self, data: &mut GlobalData, plugins: &PluginManager) -> Result<()> {
        self.assemble(data, plugins)?;
        match self {
            Assembler::Cpu => cpu::run_stage(data, plugins, Stage::PostProcess).map(|_| ()),
            Assembler::Gpu(asm) => {
                asm.run_stage(Stage::PostProcess);
                asm.download_field(data, "stress")?;
                asm.download_field(data, "von_mises")
            }
        }
    }
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}
fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// Newton's method for one load increment; returns the number of iterations.
fn solve_increment(
    data: &mut GlobalData,
    plugins: &PluginManager,
    asm: &Assembler,
    prescribed: &[(usize, f64)],
    tol: f64,
) -> Result<usize> {
    for iter in 1..=20 {
        let (mut k, r) = asm.assemble(data, plugins)?;
        let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
        let u = &data.field(names::DISPLACEMENT)?.data;
        let bc: Vec<_> = prescribed.iter().map(|&(d, v)| (d, v - u[d])).collect();
        solver::apply_dirichlet(&mut k, &mut rhs, &bc);
        let mut du = vec![0.0; data.num_dofs()];
        solver::amg_pcg(&k, data, &rhs, &mut du, 1e-10, 2000)?;
        let u = &mut data.field_mut(names::DISPLACEMENT)?.data;
        u.iter_mut().zip(&du).for_each(|(u, d)| *u += d);
        let change = norm(&du);
        if !change.is_finite() {
            break;
        }
        if change <= tol * norm(u) {
            return Ok(iter);
        }
    }
    Err(Error::Solver(
        "Newton's method did not converge; use a smaller initial increment on *STATIC".into(),
    ))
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

    let load = data.field(names::EXTERNAL_FORCE)?.data.clone();
    let increments = model.step.as_ref().map_or(1, |s| {
        // 1 / 0.1 must not become 11 increments
        (s.increments.period / s.increments.initial - 1e-9).ceil() as usize
    });
    for i in 1..=increments {
        let t = i as f64 / increments as f64;
        data.field_mut(names::EXTERNAL_FORCE)?.data = load.iter().map(|f| t * f).collect();
        let bc: Vec<_> = prescribed.iter().map(|&(d, v)| (d, t * v)).collect();
        let n = solve_increment(&mut data, &plugins, &asm, &bc, tol)
            .map_err(|e| Error::Solver(format!("increment {i} of {increments}: {e}")))?;
        println!("solve   : increment {i}/{increments}, {n} Newton iteration(s)");
    }

    asm.post_process(&mut data, &plugins)?;
    println!(
        "result  : max |u_i| = {:.6e}, max von Mises (element average) = {:.4e}",
        max_abs(&data.field(names::DISPLACEMENT)?.data),
        max_abs(&data.field("von_mises")?.data)
    );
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
