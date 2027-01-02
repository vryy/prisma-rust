//! What the arc-length examples share: command line, assembly on the GPU or the CPU,
//! and the output of a path.

#[path = "export.rs"]
mod export;
#[path = "host.rs"]
mod host;
#[path = "lagrangian.rs"]
mod lagrangian;
#[path = "mesh_args.rs"]
mod mesh_args;
#[path = "output.rs"]
mod output;
#[path = "precision.rs"]
mod precision;

use lagrangian::Strain;
use prisma::arc_length::{ArcLengthOptions, PathStep};
use prisma::elements::{Integration, Shape, Shell, Solid};
use prisma::gpu::GpuAssembler;
use prisma::materials::StVenantKirchhoff;
use prisma::memory::{MemSpace, fmt_bytes, process_rss};
use prisma::model::{ElementType, Increments, Law, Material, Step, StepProcedure};
use prisma::statics::{self, LoadPath, PathSolver};
use prisma::*;
use std::io::Write;

/// `[--total-lagrangian | --updated-lagrangian] [--f32 | --f64] [--cpu] [--minres] [--vtk] [--out <folder>] [--e <file>] [--shape <name>] [--name <value>]... [--cells <n>]`
pub struct Args {
    /// 0 if not given.
    pub cells: usize,
    pub shape: Shape,
    strain: Strain,
    /// Assemble on the CPU even if there is a GPU.
    cpu: bool,
    /// Solve with MINRES and SA-AMG instead of the direct solver, on the GPU if it
    /// is used.
    minres: bool,
    /// Write a VTK file for every step.
    vtk: bool,
}

impl Args {
    /// `shapes` are those that `--shape` takes, the default first.
    /// `extra` takes the value of an argument that is not one of the common ones, and
    /// returns false if it does not know it. Ends the program for wrong arguments.
    pub fn parse(shapes: &[Shape], mut extra: impl FnMut(&str, f64) -> bool) -> Self {
        let strain = Strain::from_args(&[Strain::Total, Strain::Updated]);
        let strain = strain.and_then(|s| match s.mean_dilatation()? {
            true => Err(Error::Input(
                "--fbar is for q4 in plane strain and h8; this example has quadratic \
                 elements, plane stress or shells, which do not need it"
                    .into(),
            )),
            false => Ok(s),
        });
        let mut s = Self {
            cells: 0,
            shape: shapes[0],
            strain: strain.unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(2);
            }),
            cpu: false,
            minres: false,
            vtk: false,
        };
        let wrong = |message: &str| -> ! {
            eprintln!("error: {message}");
            std::process::exit(2)
        };
        if let Err(e) = export::file() {
            wrong(&e.to_string());
        }
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            let ok = match a.as_str() {
                "--cpu" => {
                    s.cpu = true;
                    true
                }
                "--minres" => {
                    s.minres = true;
                    true
                }
                "--vtk" => {
                    s.vtk = true;
                    true
                }
                "--cells" => {
                    s.cells = mesh_args::count(&a, &mut args).unwrap_or_else(|e| wrong(&e));
                    true
                }
                // read by `output::folder` and `export::file`
                "--out" | "--e" => args.next().is_some(),
                "--shape" => {
                    let name = args.next().unwrap_or_default().to_lowercase();
                    let names: Vec<&str> = shapes.iter().map(|s| s.name()).collect();
                    match names.iter().position(|n| *n == name) {
                        Some(i) => s.shape = shapes[i],
                        None => {
                            eprintln!("error: --shape needs one of {}", names.join(", "));
                            std::process::exit(2);
                        }
                    }
                    true
                }
                _ if Strain::FLAGS.contains(&a.as_str()) => true,
                _ if precision::FLAGS.contains(&a.as_str()) => match precision::wanted() {
                    Ok(_) => true,
                    Err(e) => wrong(&e),
                },
                _ if a.starts_with("--") => {
                    let value = args.next().and_then(|v| v.parse().ok());
                    value.is_some_and(|v: f64| v > 0.0 && v.is_finite() && extra(&a, v))
                }
                _ => wrong(&mesh_args::unknown(&a, "--cells <n>")),
            };
            if !ok {
                wrong(&format!("wrong argument or value: {a}"));
            }
        }
        s
    }
    /// Reissner-Mindlin shell for finite strain with the St. Venant-Kirchhoff material: three
    /// nodes for [`Shape::T3`], or four.
    #[allow(dead_code)] // not every example needs it
    pub fn shell(&self) -> Result<Shell> {
        let shell = Shell::finite_strain(StVenantKirchhoff::Material)?;
        let shell = match self.shape {
            Shape::T3 => shell.triangle(),
            _ => shell,
        };
        Ok(match self.strain {
            Strain::Updated => shell.updated_lagrangian(),
            _ => shell,
        })
    }
    /// Element for finite rotation, with the St. Venant-Kirchhoff material.
    pub fn solid(&self) -> Result<Solid> {
        let shape = self.shape;
        match self.strain {
            Strain::Updated => {
                Solid::with_kinematics(shape, UpdatedLagrangian, StVenantKirchhoff::Spatial)
            }
            _ => Solid::with_kinematics(shape, TotalLagrangian, StVenantKirchhoff::Material),
        }
    }
}

/// One point of the path: load, and the displacements that `follow` was asked for.
pub struct Point {
    pub load: f64,
    pub u: Vec<f64>,
}

/// The problem of [`follow`] for an input file.
fn model(
    name: &str,
    args: &Args,
    data: &GlobalData,
    fixed: &[(usize, f64)],
    opts: &ArcLengthOptions,
) -> Result<Model> {
    let (shape, shell) = (args.shape, data.ndof_per_node == 6);
    let element = match (shell, shape) {
        (true, Shape::Q4) => ElementType::Shell,
        (true, _) => {
            let message = "--e needs --shape q4; input files have no shells with three nodes";
            return Err(Error::Input(message.into()));
        }
        (false, _) => export::solid_type(shape, Integration::Full),
    };
    let element = match data.dim {
        2 => export::plane_stress(element),
        _ => element,
    };
    let value = |name: &str| data.field(name).map(|f| f.data[0]);
    let law = Law::Elastic {
        young: value("youngs_modulus")?,
        poisson: value("poisson_ratio")?,
    };
    let body = export::Body {
        name: "BODY",
        elems: 0..data.num_elements(),
        element,
        material: Material {
            law: Some(law),
            ..Default::default()
        },
    };
    let mut m = export::bodies(data, vec![body]);
    m.title = format!(
        "{name}: a load followed with the arc-length method\n\
         Written by the example {name} with --e"
    );
    if shell || data.dim == 2 {
        m.sections[0].thickness = value("thickness")?;
    }
    if shell {
        let directors = data.field("director")?;
        for e in 0..data.num_elements() {
            let normals = directors.entity(e).chunks(3);
            for (&n, d) in data.element_nodes(e).iter().zip(normals) {
                m.normals.insert(n, [d[0], d[1], d[2]]);
            }
        }
    }
    export::supports(&mut m, data, fixed);
    let ndof = data.ndof_per_node;
    let loads = data.field(names::EXTERNAL_FORCE)?.data.iter().enumerate();
    let point_loads = (loads.filter(|l| *l.1 != 0.0))
        .map(|(d, &f)| ((d / ndof) as u32, d % ndof, f))
        .collect();
    let first = opts.first_load;
    m.step = Some(Step {
        procedure: StepProcedure::Riks,
        nlgeom: true,
        increments: Increments {
            initial: first,
            period: 1.0,
            min: opts.min_step * first,
            max: opts.max_step * first,
        },
        point_loads,
        max_increments: Some(10_000), // 100 would be the default
        ..Default::default()
    });
    Ok(m)
}

/// Follow the path until the load factor is 1. The load is `λ unit`. Displacements in
/// the output are those of `dofs`, with a name and a sign. Prints a table and the limit
/// points, and writes `path.csv`, `path.vtk` for the last point, and with `--vtk` a file for
/// every point, to `output/<name>` or the folder of `--out`. With `--e <file>` it only exports the
/// problem and returns no points.
#[allow(clippy::too_many_arguments)] // only the examples call it
pub fn follow(
    name: &str,
    args: &Args,
    data: &mut GlobalData,
    plugins: &PluginManager,
    fixed: &[(usize, f64)],
    unit: f64,
    dofs: &[(&str, usize, f64)],
    opts: &ArcLengthOptions,
) -> Result<Vec<Point>> {
    let io_error = |e: std::io::Error| Error::Input(format!("cannot write the result: {e}"));
    if let Some(file) = export::file()? {
        export::write(&model(name, args, data, fixed, opts)?, &file)?;
        return Ok(Vec::new());
    }
    let folder = output::folder(name)?;
    let mut csv = std::fs::File::create(folder.join("path.csv")).map_err(io_error)?;
    let header: Vec<&str> = dofs.iter().map(|d| d.0).collect();
    writeln!(
        csv,
        "load,{},negative_eigenvalues,minres_iterations",
        header.join(",")
    )
    .map_err(io_error)?;

    // f32 is inaccurate for thin structures, so not by default
    let (ctx, precision) = precision::device(args.cpu, precision::Default::F64OrCpu)?;
    precision::warn_if_thin(precision);
    let opts = &ArcLengthOptions {
        tol: precision::tolerance(precision, opts.tol, opts.tol.max(1e-4)),
        ..*opts
    };
    let device = (ctx.as_ref()).map_or("CPU".to_string(), |c| c.describe());
    let asm = match &ctx {
        Some(ctx) => Some(GpuAssembler::with_precision(ctx, data, plugins, precision)?),
        None => None,
    };
    println!(
        "model     : {} {}, {} dofs",
        data.num_elements(),
        args.shape.name().to_uppercase(),
        data.num_dofs()
    );
    println!("strain    : {}", args.strain.describe());
    println!("assembly  : {device} [{precision:?}]");
    host::print(10);
    println!(
        "solver    : {}",
        match (args.minres, &ctx) {
            (true, Some(_)) => "MINRES with SA-AMG on the GPU, AMG setup on the CPU",
            (true, None) => "MINRES with SA-AMG on the CPU",
            (false, _) => "direct (LDL) on the CPU",
        }
    );
    println!(
        "
Every step starts along the tangent of the path, with a given length. That is not yet
an equilibrium, so Newton's method corrects displacement and load together.
  negative     negative eigenvalues of K: 0 is a stable state, 1 or more an unstable
               one; `-` if the solver does not count them
  corrections  Newton corrections until the last one is below {:.0e} of the displacement;
               each needs a new K. The next step is longer after fewer than {}, and
               shorter after more, up to {} times the first step
  cuts         how often the step was halved and tried again, because there was no
               convergence in {} corrections or the path turned by more than {} degrees;
               0 if the first try succeeded",
        opts.tol, opts.target_iter, opts.max_step, opts.max_iter, opts.max_turn
    );
    if args.minres {
        println!(
            "  minres       MINRES iterations in the step, all linear systems together: two for
               each correction, one for the tangent at the new point, and those of
               failed tries. In brackets the mean for one system"
        );
    }
    print!("\nstep        load");
    header.iter().for_each(|h| print!("  {h:>10}"));
    let minres = if args.minres { "  minres" } else { "" };
    println!("  negative  corrections  cuts{minres}");

    let timer = std::time::Instant::now();
    let mut points = vec![Point {
        load: 0.0,
        u: vec![0.0; dofs.len()],
    }];
    let mut steps: Vec<PathStep> = Vec::new();
    let mut solver: Box<PathSolver> = match (args.minres, &ctx) {
        (true, Some(ctx)) => Box::new(statics::solve_amg_minres_gpu(ctx, precision)),
        (true, None) => Box::new(statics::solve_amg_minres),
        (false, _) => Box::new(statics::solve_direct),
    };
    let mut path = LoadPath::new(data, plugins, fixed)?
        .gpu(asm.as_ref())
        .linear_solver(&mut *solver);
    while path.load() < 1.0 {
        let s = path.step(opts)?;
        let u = &path.data().field(names::DISPLACEMENT)?.data;
        let point = Point {
            load: s.load * unit,
            u: dofs.iter().map(|&(_, d, sign)| sign * u[d]).collect(),
        };
        let negative = s.negative.map_or("-".to_string(), |n| n.to_string());
        let values: Vec<String> = point.u.iter().map(|u| format!("{u:10.4}")).collect();
        println!(
            "{:4}  {:10.4}  {}  {negative:>8}  {:11}  {:4}{}",
            steps.len() + 1,
            point.load,
            values.join("  "),
            s.iterations,
            s.cuts,
            match args.minres {
                true => format!(
                    "  {:6} ({})",
                    s.linear_iterations,
                    s.linear_iterations / s.systems
                ),
                false => String::new(),
            }
        );
        let values: Vec<String> = point.u.iter().map(|u| u.to_string()).collect();
        let its = s.linear_iterations;
        let values = values.join(",");
        writeln!(csv, "{},{values},{negative},{its}", point.load).map_err(io_error)?;
        steps.push(s);
        points.push(point);
        if args.vtk {
            let file = folder.join(format!("step_{:04}.vtk", steps.len()));
            io::write_vtk(path.data(), file).map_err(io_error)?;
        }
    }
    io::write_vtk(path.data(), folder.join("path.vtk")).map_err(io_error)?;

    let sum = |f: fn(&PathStep) -> usize| steps.iter().map(f).sum::<usize>();
    println!(
        "\nsolve     : {} steps, {} corrections, {} cuts",
        steps.len(),
        sum(|s| s.iterations),
        sum(|s| s.cuts)
    );
    println!(
        "            {} matrices (one per correction, one for the tangent at every point, \
         and those of failed tries){}, {:.1} s",
        sum(|s| s.solves),
        match sum(|s| s.linear_iterations) {
            0 => String::new(),
            n => format!(", {n} MINRES iterations"),
        },
        timer.elapsed().as_secs_f64()
    );
    for load in steps.iter().filter_map(|s| s.limit) {
        println!("limit load: {:.4}", load * unit);
    }
    println!("output    : {}", folder.display());

    if let Some((count, seconds, report)) = path.preconditioner_report() {
        println!("\nAMG       : {count} setups, {seconds:.2} s in total. The last one:");
        report.lines().for_each(|line| println!("  {line}"));
    }
    let memory = path.memory_report();
    print!("\n{memory}");
    let n = path.data().num_dofs();
    let per_dof = |space| fmt_bytes(memory.total(space) / n);
    print!("  per dof: host {}", per_dof(MemSpace::Host));
    if asm.is_some() {
        print!(", GPU {}", per_dof(MemSpace::Device));
    }
    println!();
    if let Some((_, peak)) = process_rss() {
        let driver = if ctx.is_some() {
            " and the GPU driver"
        } else {
            ""
        };
        println!(
            "  peak of the process: {}, with the program{driver}",
            fmt_bytes(peak)
        );
    }
    Ok(points)
}
