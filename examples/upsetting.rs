//! Upsetting of a steel cylinder between two rigid plates: large plastic strain
//! with the Johnson-Cook model, its dependence on speed, and the heat of the
//! plastic work.
//!
//! The plates stick to the cylinder, so that it
//! bulges, or slide without friction (`--slide`), so that it stays a cylinder.
//! The latter has the closed form printed as `uniform`, the force
//! `sigma_y(p) A h0 / h` at the strain `p = ln(h0 / h)`.
//!
//! `--shape` is `q8r` (default), `t3`, `t6`, `t6m`, `t15`, `q4`, `q4i`, `q8`, `q9`, `q9r`, which are axisymmetric,
//! or in 3-D, for a quarter of the bar, `h8`, `h8r`, `h8i`, `h20`, `h20r`, `h27`,
//! `h27r`, `t4`, `t10`, `t10r`, `t10m`, `w6`, `w15`, `p5`, `p13`. `r` is reduced integration, `i` incompatible modes and
//! `m` modified for contact (`Solid::modified`).
//! Fully integrated linear elements (`t3`, `q4`, `h8`, `t4`, `w6`, `p5`) and `t10r` are too stiff in
//! plastic flow. `q4i` and `h8i` fail at the rim of a sticking plate,
//! also with small increments: they solve for their modes from zero every time, which
//! no longer converges where the strain concentrates.
//!
//! `--fbar`, or `--bbar` with `--small-strain`, cures `q4` (then the default) and `h8` of
//! being too stiff in plastic flow: all points get the average volume change of the element.
//!
//! `--small-strain` uses small strain: the strain is `1 - h / h0` and the growing area
//! does not count, so `uniform` is `sigma_y(1 - h / h0) A`. The default is finite strain,
//! as `--updated-lagrangian`. `--total-lagrangian` gives the same results, but the output
//! `stress` is then the second Piola-Kirchhoff stress, so von Mises is left out.
//!
//! There is no contact: in reality the bulging side rolls onto the plate and makes
//! the face larger. Here it does not, which is noticeable from a reduction of about
//! 20 % on (sticking then lowers the force instead of raising it), and beyond 30 %
//! the side passes through the plate.
//!
//! The simulation is quasi-static. The speed enters through the yield stress
//! only, there is no inertia. The heat stays where it is produced (adiabatic).
//!
//! Run: `cargo run --release --example upsetting -- [--cells <n>] [--shape <name>] [--updated-lagrangian | --total-lagrangian | --small-strain] [--fbar | --bbar] [--rate <1/s>] [--reduction <fraction>] [--steps <n>] [--slide] [--isothermal] [--mises] [--no-line-search] [--f32 | --f64] [--cpu | --matrix-free] [--out <folder>] [--e <file>]`
//!
//! `--cells` are those along the radius, default 8, in 3-D 3, and twice that for linear elements.
//! `--rate` is the nominal strain rate, plate speed over height; default 1000.
//! `--reduction` is that of the height, default 0.2, in `--steps` (40) increments.
//! `--isothermal` turns the heating off. `--mises` uses classical von Mises
//! plasticity instead, with a table of the Johnson-Cook curve at the reference
//! rate and temperature.
//!
//! `--e <file>` only exports the model as an Abaqus input file, which `prisma --i <file>` runs.
//! Input files have no heating, so this needs `--isothermal` or `--mises`.
//!
//! Increments are solved with Newton's method with line search (turned off by
//! `--no-line-search`) and SA-AMG-preconditioned CG, assembled and solved on the GPU,
//! or with `--cpu` on the CPU. `--matrix-free` solves on the GPU without the stiffness
//! matrix, which needs a fraction of the memory. Prints the residual, the step length and the CG
//! iterations of every Newton iteration, and at the end the results, a summary of the
//! solvers and the memory footprint. Writes `upsetting.vtk` to
//! `output/upsetting` or the folder of `--out`.

#[path = "common/amg_pcg.rs"]
mod amg_pcg;
#[path = "common/cylinder.rs"]
mod cylinder;
#[path = "common/export.rs"]
mod export;
#[path = "common/host.rs"]
mod host;
#[path = "common/lagrangian.rs"]
mod lagrangian;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/newton_log.rs"]
mod newton_log;
#[path = "common/output.rs"]
mod output;
#[path = "common/precision.rs"]
mod precision;

use amg_pcg::Solver;
use cylinder::Element;
use lagrangian::Strain;
use newton_log::NewtonLog;
use prisma::elements::SolidPlugin;
use prisma::gpu::{GpuAssembler, GpuMatrixFree, Precision};
use prisma::materials::{IsotropicHardening, JohnsonCook, JohnsonCookParameters};
use prisma::model::{Increments, Law, Material, Plasticity, Step, StepProcedure};
use prisma::statics::{LineSearch, Statics, StaticsOptions};
use prisma::*;
use std::time::Instant;

/// Radius and half the height, mm.
const RADIUS: f64 = 5.0;
const HEIGHT: f64 = 7.5;
/// 4340 steel (Johnson and Cook, 1983) in mm, N, s, K, t; stresses in MPa.
const STEEL: JohnsonCookParameters = JohnsonCookParameters {
    a: 792.0,
    b: 510.0,
    n: 0.26,
    c: 0.014,
    rate0: 1.0,
    m: 1.03,
    reference_temperature: 293.0,
    melting_temperature: 1793.0,
};
const YOUNG: f64 = 200e3;
const POISSON: f64 = 0.29;
const DENSITY: f64 = 7.83e-9;
const SPECIFIC_HEAT: f64 = 477e6;

fn flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}
fn option(name: &str, default: f64) -> Result<f64> {
    let mut args = std::env::args().skip_while(|a| a != name);
    if args.next().is_none() {
        return Ok(default);
    }
    let value = args.next().and_then(|v| v.parse().ok());
    (value.filter(|v| *v > 0.0))
        .ok_or_else(|| Error::Input(format!("{name} needs a positive number")))
}
/// The number of cells, if given. Fails for options that do not exist.
fn cells() -> Result<Option<usize>> {
    let values = [
        "--shape",
        "--rate",
        "--reduction",
        "--steps",
        "--out",
        "--e",
    ];
    let flags = [
        "--slide",
        "--isothermal",
        "--mises",
        "--no-line-search",
        "--matrix-free",
        "--cpu",
    ];
    let mut cells = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let name = a.as_str();
        if name == "--cells" {
            cells = Some(mesh_args::count(name, &mut args).map_err(Error::Input)?);
        } else if values.contains(&name) {
            args.next();
        } else if !flags.contains(&name)
            && !precision::FLAGS.contains(&name)
            && !Strain::FLAGS.contains(&name)
            && !Strain::MEAN_DILATATION_FLAGS.contains(&name)
        {
            return Err(Error::Input(mesh_args::unknown(name, "--cells <n>")));
        }
    }
    precision::wanted().map_err(Error::Input)?;
    Ok(cells)
}
fn max(data: &GlobalData, field: &str) -> f64 {
    data.field(field)
        .map_or(0.0, |f| f.data.iter().copied().fold(0.0, f64::max))
}

/// Points of the table for `--mises`: yield stress and plastic strain at the reference rate and
/// temperature, closely spaced at the start, where the curve is steep.
const POINTS: usize = 40;
fn curve() -> Vec<(f64, f64)> {
    (0..POINTS)
        .map(|i| 3.0 * (i as f64 / (POINTS - 1) as f64).powi(5))
        .map(|p| (STEEL.a + STEEL.b * p.powf(STEEL.n), p))
        .collect()
}

/// The cylinder as a model for an input file (`--e`), compressed in `period` seconds. `fixed`
/// are the dofs that stay zero, and `plate` the nodes that move.
fn model(
    shape: Element,
    data: &GlobalData,
    [fixed, plate]: [&[usize]; 2],
    [reduction, period]: [f64; 2],
    steps: usize,
) -> Result<Model> {
    let mises = flag("--mises");
    if !mises && !flag("--isothermal") {
        let m = "--e: input files have no heating; add --isothermal or --mises";
        return Err(Error::Input(m.into()));
    }
    let steel = Material {
        law: Some(Law::Elastic {
            young: YOUNG,
            poisson: POISSON,
        }),
        plasticity: Some(match mises {
            true => Plasticity::Mises(curve()),
            // no effect of temperature
            false => Plasticity::JohnsonCook(JohnsonCookParameters {
                m: 1.0,
                reference_temperature: 0.0,
                melting_temperature: 0.0,
                ..STEEL
            }),
        }),
        ..Default::default()
    };
    let (dim, x) = (shape.dim(), &data.coords().data);
    let element = shape.element_type();
    let steel = ("STEEL", steel);
    let mut m = export::model(element, x, &data.connectivity, "CYLINDER", steel, 1.0);
    for c in 0..dim {
        let nodes = fixed.iter().filter(|&d| d % dim == c);
        let nodes = nodes.map(|d| (d / dim) as u32).collect();
        export::prescribe(&mut m, &format!("FIX{}", c + 1), nodes, c, 0.0);
    }
    let nodes = plate.iter().map(|&i| i as u32).collect();
    export::prescribe(&mut m, "PLATE", nodes, dim - 1, -reduction * HEIGHT);
    let option = if mises { "--mises" } else { "--isothermal" };
    let part = match dim {
        2 => "Upper half, axisymmetric. The force is the vertical reaction of the plate.",
        _ => {
            "A quarter of the upper half. The force is 4 times the vertical reaction of the plate."
        }
    };
    let size = period / steps as f64;
    Ok(Model {
        title: format!(
            "Upsetting of a steel cylinder (mm, N, s, MPa)\n{part}\n\
             Written by the example upsetting with {option} --e"
        ),
        step: Some(Step {
            name: "STEP-1".into(),
            procedure: StepProcedure::Static,
            fixed_increments: false,
            nlgeom: !shape.strain.is_small(),
            increments: Increments {
                initial: size,
                period,
                min: 1e-3 * size,
                max: size,
            },
            load_history: None,
            point_loads: Vec::new(),
            gravity: Vec::new(),
        }),
        ..m
    })
}

#[path = "common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "Upsetting of a steel cylinder between two rigid plates: large plastic strain with the Johnson-Cook model, its dependence on speed, and the heat of the plastic work.",
        "[--cells <n>] [--shape <name>]
         [--updated-lagrangian | --total-lagrangian | --small-strain] [--fbar | --bbar]
         [--rate <1/s>] [--reduction <fraction>] [--steps <n>] [--slide] [--isothermal]
         [--mises] [--no-line-search] [--f32 | --f64] [--cpu | --matrix-free]
         [--out <folder>] [--e <file>]",
    ) {
        return Ok(());
    }
    let shape = Element::from_args()?;
    let n = cells()?.unwrap_or(match (shape.dim(), shape.default_cells()) {
        (2, 5) => 8,
        (2, _) => 16,
        (_, n) => n,
    });
    let rate = option("--rate", 1000.0)?;
    let reduction = option("--reduction", 0.2)?;
    let steps = option("--steps", 40.0)? as usize;
    let (slide, mises) = (flag("--slide"), flag("--mises"));
    if reduction >= 1.0 || steps == 0 {
        return Err(Error::Input("no steps, or nothing left".into()));
    }

    // material and element
    let table = IsotropicHardening::table(POINTS);
    let element = match mises {
        true => shape.build(table)?,
        false => shape.build(JohnsonCook)?,
    };
    let kernel = ElementKernel::name(&element).to_string();

    let (rows, dim) = ((n as f64 * HEIGHT / RADIUS).round() as usize, shape.dim());
    let height = |row: f64| HEIGHT * row / rows as f64;
    let (coords, conn) = shape.mesh(n, rows, height, |_| RADIUS);
    let mut data = GlobalData::new(dim, dim, coords)?;
    let commit = format!("{kernel}_commit"); // accepts the plastic strain after each step
    let mut kernels = vec![kernel.as_str(), &commit];
    // of the Cauchy stress, which only the others have
    if shape.strain != Strain::Total {
        kernels.push("von_mises");
    }
    let elems = data.add_block("cylinder", shape.num_nodes(), &conn, &kernels)?;
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element))?;
    if shape.strain != Strain::Total {
        plugins.add(plugins::VonMisesPlugin)?;
    }
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(YOUNG);
    data.field_mut("poisson_ratio")?.fill(POISSON);
    let dt = reduction / steps as f64 / rate;
    if mises {
        table.set_curve(&mut data, elems, &curve())?;
    } else {
        STEEL.apply(&mut data, elems)?;
        data.field_mut("temperature")?
            .fill(STEEL.reference_temperature);
        data.field_mut("time_increment")?.fill(dt);
        data.field_mut("density")?.fill(DENSITY);
        data.field_mut("specific_heat")?.fill(SPECIFIC_HEAT);
        let beta = if flag("--isothermal") { 0.0 } else { 0.9 };
        data.field_mut("inelastic_heat_fraction")?.fill(beta);
    }

    // symmetry plane and plate
    let on = |c: usize, x: f64| {
        let coords = data.coords();
        (0..data.num_nodes())
            .filter(|&i| (coords.get(i, c) - x).abs() < 1e-9)
            .collect::<Vec<_>>()
    };
    let up = dim - 1; // direction of the axis
    let (middle, plate) = (on(up, 0.0), on(up, HEIGHT));
    // dofs that stay zero
    let mut fixed = shape.symmetry(&data);
    fixed.extend(middle.iter().map(|&i| dim * i + up));
    if !slide {
        fixed.extend((plate.iter()).flat_map(|&i| (0..up).map(move |c| dim * i + c)));
        fixed.sort_unstable();
        fixed.dedup();
    }

    if let Some(file) = export::file()? {
        let model = model(
            shape,
            &data,
            [&fixed, &plate],
            [reduction, reduction / rate],
            steps,
        )?;
        return export::write(&model, &file);
    }
    let file = output::folder("upsetting")?.join("upsetting.vtk");

    // device
    let (ctx, precision) = precision::device(flag("--cpu"), precision::Default::F64)?;
    let matrix_free = flag("--matrix-free");
    if matrix_free && ctx.is_none() {
        return Err(Error::Input("--matrix-free needs a GPU".into()));
    }
    let asm = (ctx.as_ref())
        .map(|c| match matrix_free {
            true => GpuAssembler::matrix_free(c, &data, &plugins, precision),
            false => GpuAssembler::with_precision(c, &data, &plugins, precision),
        })
        .transpose()?;
    let device = (ctx.as_ref()).map_or("CPU".to_string(), |c| c.describe());
    println!("device  : {device} [{precision:?}]");
    host::print(8);
    println!(
        "mesh    : {} {kernel} elements, {} dofs",
        data.num_elements(),
        data.num_dofs()
    );
    println!("strain  : {}", shape.strain.describe());
    if let Some(note) = shape.note() {
        println!("note    : {note}");
    }
    let line_search = match flag("--no-line-search") {
        true => LineSearch::Never,
        false => LineSearch::Always,
    };
    let options = StaticsOptions {
        tol: if precision == Precision::F64 {
            1e-8
        } else {
            1e-4
        },
        line_search,
        ..Default::default()
    };

    println!(
        "solver  : Newton, line search {}, SA-AMG-PCG on the {}",
        if line_search == LineSearch::Never {
            "off"
        } else {
            "on"
        },
        if matrix_free {
            "GPU, matrix-free (AMG setup on the CPU)"
        } else if ctx.is_some() {
            "GPU (AMG setup on the CPU)"
        } else {
            "CPU"
        }
    );
    let num_bc = fixed.len() + plate.len();
    let mut solver = Solver::new(ctx.as_ref().map(|c| (c, precision)), num_bc);
    solver.shared = asm.as_ref().map(|a| a.stiffness_buffer());
    let mut free = match &asm {
        Some(asm) if matrix_free => {
            let ctx = ctx.as_ref().expect("the assembler has a device");
            let pre = solver.free_preconditioner();
            Some(GpuMatrixFree::new(ctx, asm, &data, &plugins, pre)?)
        }
        _ => None,
    };
    let mut newton = NewtonLog::default();
    let mut table = Vec::new(); // printed at the end
    let time = Instant::now();
    let (mut p, mut rise) = (0.0, 0.0); // of the uniform solution
    for step in 1..=steps {
        let height = 1.0 - reduction * step as f64 / steps as f64;
        let bc: Vec<(usize, f64)> = (fixed.iter().map(|&d| (d, 0.0)))
            .chain((plate.iter()).map(|&i| (dim * i + up, (height - 1.0) * HEIGHT)))
            .collect();
        newton.start(&format!("reduction {:.1} %", 100.0 * (1.0 - height)));
        let stats = if let Some(operator) = &mut free {
            let mut linear = |d: &GlobalData, rhs: &[f64], bc: &[(usize, f64)], du: &mut [f64]| {
                newton.solve(rhs, || solver.solve_free(operator, d, rhs, bc, du))
            };
            Statics::new(&mut data, &plugins, &bc)
                .gpu(asm.as_ref())
                .matrix_free(&mut linear)
                .solve(&options)
        } else {
            let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
                newton.solve(rhs, || solver.solve(k, d, rhs, du))
            };
            Statics::new(&mut data, &plugins, &bc)
                .gpu(asm.as_ref())
                .linear_solver(&mut linear)
                .solve(&options)
        };
        let stats = stats.inspect_err(|e| newton.failed(e, true))?.newton;
        newton.converged(&stats);

        // force on the plate, before the history moves on
        let r = match &asm {
            Some(asm) => {
                asm.assemble();
                asm.download_residual()?
            }
            None => cpu::assemble(&mut data, &plugins)?.1,
        };
        let reaction: f64 = plate.iter().map(|&i| r[dim * i + up]).sum();
        let force = -shape.sectors() * reaction;
        for field in ["equivalent_plastic_strain", "temperature_rise", "stress"] {
            if let Some(asm) = asm.as_ref().filter(|_| data.fields.contains(field)) {
                asm.download_field(&mut data, field)?;
            }
        }
        cpu::run_stage(&mut data, &plugins, Stage::PostProcess)?;
        match &asm {
            Some(asm) => asm.run_stage(COMMIT_STATE),
            None => cpu::run_stage(&mut data, &plugins, COMMIT_STATE).map(|_| ())?,
        }

        // the same integration in time for a cylinder that stays one
        let (strain, area) = match shape.strain.is_small() {
            true => (1.0 - height, 1.0),
            false => (-height.ln(), 1.0 / height),
        };
        let dp = strain - p;
        p += dp;
        let mut sigma = STEEL.a + STEEL.b * p.powf(STEEL.n);
        if !mises {
            sigma *= 1.0 + STEEL.c * (dp / dt / STEEL.rate0).max(1.0).ln();
            let span = STEEL.melting_temperature - STEEL.reference_temperature;
            sigma *= 1.0 - (rise / span).powf(STEEL.m);
            let beta = data.field("inelastic_heat_fraction")?.get(0, 0);
            rise += beta * sigma * dp / (DENSITY * SPECIFIC_HEAT);
        }
        let uniform = sigma * std::f64::consts::PI * RADIUS * RADIUS * area;
        if step % steps.div_ceil(10) == 0 || step == steps {
            table.push(format!(
                "{:8.1} %  {:8.2}  {:8.2}  {:6.3}  {:6.1}  {:6}",
                100.0 * (1.0 - height),
                force / 1000.0,
                uniform / 1000.0,
                max(&data, "equivalent_plastic_strain"),
                max(&data, "temperature_rise"),
                stats.iterations
            ));
        }
    }
    println!("\nreduction  force kN   uniform   max p   max dT  Newton");
    table.iter().for_each(|row| println!("{row}"));
    println!("\nsolve   : {:.1} s", time.elapsed().as_secs_f64());
    newton.print_summary();
    solver.print_summary();
    io::write_vtk(&data, &file).map_err(|e| Error::Input(e.to_string()))?;
    println!("output  : {}", file.display());
    solver.print_memory(&data, asm.as_ref());
    Ok(())
}
