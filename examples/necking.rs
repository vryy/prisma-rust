//! Necking of a round steel bar in tension, the usual benchmark for plasticity
//! at finite strain: a bar with a free surface that is pulled beyond its largest
//! force stops deforming uniformly and forms a neck.
//!
//! Dimensions and material are those of Simo and co-workers: length 53.334 mm,
//! radius 6.413 mm, reduced by 1.8 % in the middle and linearly in between, so
//! that the neck forms there; von Mises plasticity with the hardening
//! `sigma_y = s0 + h p + (s1 - s0) (1 - exp(-d p))`. The mesh is finer
//! towards the neck. The ends move apart and are free to contract.
//!
//! `--shape` is `q8r` (default), `q4`, `q4i`, `q8`, `q9`, `q9r`, which are axisymmetric,
//! or in 3-D, for a quarter of the bar, `hex8`, `hex8r`, `h8i`, `h20`, `h20r`, `h27`,
//! `h27r`, `t4`, `t10`, `t10r`. `r` is reduced integration and `i` incompatible modes.
//! Fully integrated linear elements (`q4`, `hex8`, `t4`) and `t10r` are too stiff in
//! plastic flow. `q4i` and `h8i` fail when the neck has formed (not in small strain),
//! also with small increments: they solve for their modes from zero every time, which
//! no longer converges where the strain concentrates.
//!
//! `--small-strain` uses small strain. The equilibrium then ignores that the bar
//! becomes thinner, so there is no largest force and no neck, and the force goes on
//! rising with the hardening. The result is compared with a 1-D bar.
//!
//! Increments are solved with Newton's method with line search and
//! SA-AMG-preconditioned CG, assembled and solved on the GPU, or with `--cpu` on
//! the CPU. Each starts from the motion of the last one. The deformed shape alone
//! says nothing about where the bar keeps yielding and where it unloads, and with
//! the wrong guess `K` is not positive definite once the neck forms. An increment
//! that fails is halved.
//!
//! The line search shortens steps in the increments where the bar starts to yield
//! and where the neck forms, because most of the bar then changes from yielding to
//! unloading and a full step overshoots. With the default mesh and increments full
//! steps converge as well (`--no-line-search`).
//!
//! Two references are printed in finite strain:
//!
//! * `CalculiX`: the mesh of the default, 100 `q8r`, and 100 increments in CalculiX
//!   2.21, with `CAX8R` and `NLGEOM`. Its yield stress is the Cauchy stress and not
//!   the Kirchhoff stress, which makes the force about 0.15 % larger.
//! * Considère's criterion for the largest force, where the hardening no longer
//!   makes up for the loss of area, `d sigma_y / d p = sigma_y`. It is exact for
//!   a uniform rigid-plastic bar.
//!
//! Beyond an elongation of about 10 mm the result depends on the size of the
//! increments and on the mesh: with ever smaller increments the force at 14 mm is
//! 23.3 kN (CalculiX: 23.5 kN) instead of 22.5 kN.
//!
//! Literature (quoted from memory, please check): J. C. Simo, CMAME 68, 1-31
//! (1988); J. C. Simo and F. Armero, IJNME 33, 1413-1449 (1992); experiments by
//! D. M. Norris et al., J. Mech. Phys. Solids 26, 1-19 (1978); A. Considère,
//! Annales des Ponts et Chaussées 9, 574-775 (1885).
//!
//! Run: `cargo run --release --example necking [cells] [--shape <name>] [--small-strain] [--elongation <mm>] [--steps <n>] [--no-line-search] [--f32] [--cpu]`
//!
//! `cells` along the radius, four times as many along half the length. The default is 5,
//! in 3-D 3, and twice that for linear elements.
//! Prints the residual, the step length and the CG iterations of every Newton
//! iteration, and at the end the results, a summary of the solvers and the memory
//! footprint. Writes `necking.csv`, the force and the neck in every increment, and
//! `necking.vtk`.

#[path = "common/amg_pcg.rs"]
mod amg_pcg;
#[path = "common/cylinder.rs"]
mod cylinder;
#[path = "common/newton_log.rs"]
mod newton_log;

use amg_pcg::Solver;
use cylinder::Element;
use newton_log::NewtonLog;
use prisma::elements::SolidPlugin;
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::IsotropicHardening;
use prisma::statics::{LineSearch, Statics, StaticsOptions};
use prisma::*;
use std::f64::consts::PI;
use std::fmt::Write;
use std::time::Instant;

/// mm; the radius in the middle is `NECK * RADIUS`.
const HALF_LENGTH: f64 = 26.667;
const RADIUS: f64 = 6.413;
const NECK: f64 = 0.982;
/// MPa
const YOUNG: f64 = 206_900.0;
const POISSON: f64 = 0.29;
const S0: f64 = 450.0;
const S1: f64 = 715.0;
const H: f64 = 129.24;
const D: f64 = 16.93;
/// Points of the hardening curve, up to where only the linear part is left.
const POINTS: usize = 60;
const SATURATED: f64 = 1.0;

const DEFAULT_ELONGATION: f64 = 14.0;
const DEFAULT_STEPS: usize = 100;
/// CalculiX: elongation (mm), force (kN) and radius of the neck over `RADIUS`.
const CALCULIX: [[f64; 3]; 10] = [
    [1.4, 66.760, 0.9684],
    [2.8, 72.906, 0.9550],
    [4.2, 76.133, 0.9404],
    [5.6, 77.376, 0.9191],
    [7.0, 75.213, 0.8694],
    [8.4, 69.177, 0.7983],
    [9.8, 60.787, 0.7113],
    [11.2, 50.142, 0.6084],
    [12.6, 36.977, 0.4880],
    [14.0, 22.803, 0.3508],
];

fn yield_stress(p: f64) -> f64 {
    S0 + H * p + (S1 - S0) * (1.0 - (-D * p).exp())
}

/// Strain and stress, by Considère's criterion, at the largest force.
fn considere() -> (f64, f64) {
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..60 {
        let p = 0.5 * (lo + hi);
        let slope = H + (S1 - S0) * D * (-D * p).exp();
        if slope > yield_stress(p) {
            lo = p;
        } else {
            hi = p;
        }
    }
    (lo, yield_stress(lo))
}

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

/// Radius of the undeformed bar at the distance `z` from the middle.
fn initial_radius(z: f64) -> f64 {
    RADIUS * (NECK + (1.0 - NECK) * z / HALF_LENGTH)
}

/// Force (kN) for an elongation of the bar in small strain, if every cross-section
/// is under uniform tension: the elongation for a given force follows from the
/// stress `F / A` along the bar, and the force by bisection.
fn small_strain_force(elongation: f64) -> f64 {
    let bisect = |mut lo: f64, mut hi: f64, below: &dyn Fn(f64) -> bool| {
        for _ in 0..60 {
            let x = 0.5 * (lo + hi);
            if below(x) {
                lo = x;
            } else {
                hi = x;
            }
        }
        lo
    };
    let strain = |sigma: f64| {
        let plastic = match sigma > S0 {
            true => bisect(0.0, 10.0, &|p| yield_stress(p) < sigma),
            false => 0.0,
        };
        sigma / YOUNG + plastic
    };
    let elongation_at = |force: f64| {
        let n = 100;
        let z = (0..n).map(|i| HALF_LENGTH * (i as f64 + 0.5) / n as f64);
        let stress = z.map(|z| force / (PI * initial_radius(z).powi(2)));
        2.0 * HALF_LENGTH / n as f64 * stress.map(strain).sum::<f64>()
    };
    let largest = 2.0 * S1 * PI * RADIUS * RADIUS;
    bisect(0.0, largest, &|force| elongation_at(force) < elongation) / 1000.0
}

fn max_plastic_strain(data: &GlobalData) -> Result<f64> {
    let p = &data.field("equivalent_plastic_strain")?.data;
    Ok(p.iter().copied().fold(0.0, f64::max))
}

fn main() -> Result<()> {
    let shape = Element::from_args()?;
    let n: usize = (std::env::args().nth(1))
        .and_then(|a| a.parse().ok())
        .unwrap_or(shape.default_cells());
    let elongation = option("--elongation", DEFAULT_ELONGATION)?;
    let steps = option("--steps", DEFAULT_STEPS as f64)? as usize;
    if n == 0 || steps == 0 {
        return Err(Error::Input("no cells or steps".into()));
    }

    // element, mesh and material
    let table = IsotropicHardening::table(POINTS);
    let element = shape.build(table)?;
    let kernel = ElementKernel::name(&element).to_string();
    let commit = format!("{kernel}_commit"); // accepts the plastic strain after each step
    let (rows, dim) = (4 * n, shape.dim());
    // the last row is about seven times as high as the first
    let height = |row: f64| {
        let t = row / rows as f64;
        HALF_LENGTH * t * (0.25 + 0.75 * t)
    };
    let (coords, conn) = shape.mesh(n, rows, height, initial_radius);
    let mut data = GlobalData::new(dim, dim, coords)?;
    let elems = data.add_block(
        "bar",
        shape.num_nodes(),
        &conn,
        &[&kernel, &commit, "von_mises"],
    )?;
    let mut plugins = PluginManager::new();
    plugins
        .add(SolidPlugin::from(element))?
        .add(plugins::VonMisesPlugin)?;
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(YOUNG);
    data.field_mut("poisson_ratio")?.fill(POISSON);
    let curve: Vec<(f64, f64)> = (0..POINTS)
        .map(|i| SATURATED * (i as f64 / (POINTS - 1) as f64).powi(2))
        .map(|p| (yield_stress(p), p))
        .collect();
    table.set_curve(&mut data, elems, &curve)?;
    data.field_mut("hardening_modulus")?.fill(H); // beyond the table

    // device
    let ctx = match flag("--cpu") {
        true => None,
        false => GpuContext::new()
            .inspect_err(|e| println!("{e}; using the CPU"))
            .ok(),
    };
    let precision = match &ctx {
        Some(c) if !c.supports_f64() || flag("--f32") => Precision::F32,
        _ => Precision::F64,
    };
    let asm = (ctx.as_ref())
        .map(|c| GpuAssembler::with_precision(c, &data, &plugins, precision))
        .transpose()?;
    let device = (ctx.as_ref()).map_or("CPU".to_string(), |c| c.describe());
    println!("device    : {device} [{precision:?}]");
    let (elements, dofs) = (data.num_elements(), data.num_dofs());
    println!("mesh      : {elements} {kernel} elements, {dofs} dofs");
    if let Some(note) = shape.note() {
        println!("note      : {note}");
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

    // middle and end of the bar, and the surface of the neck
    let on = |c: usize, x: f64| -> Vec<usize> {
        let coords = data.coords();
        (0..data.num_nodes())
            .filter(|&i| (coords.get(i, c) - x).abs() < 1e-9)
            .collect()
    };
    let up = dim - 1; // direction of the bar
    let symmetry = shape.symmetry(&data);
    let (middle, end) = (on(up, 0.0), on(up, HALF_LENGTH));
    let radius = |data: &GlobalData, i: usize| -> f64 {
        data.coords().get(i, 0) + data.field(names::DISPLACEMENT).unwrap().get(i, 0)
    };
    let surface = *(middle.iter())
        .max_by(|&&a, &&b| radius(&data, a).total_cmp(&radius(&data, b)))
        .expect("the mesh has nodes in the middle");

    println!(
        "solver    : Newton, line search {}, SA-AMG-PCG on the {}",
        if line_search == LineSearch::Never {
            "off"
        } else {
            "on"
        },
        if ctx.is_some() {
            "GPU (AMG setup on the CPU)"
        } else {
            "CPU"
        }
    );
    let num_bc = symmetry.len() + middle.len() + end.len();
    let mut solver = Solver::new(ctx.as_ref().map(|c| (c, precision)), num_bc);
    let mut newton = NewtonLog::default();

    let mut csv = String::from("elongation_mm,force_kN,neck_radius_ratio,max_plastic_strain\n");
    let mut table = Vec::new(); // printed at the end
    let mut largest = (0.0, 0.0);
    let time = Instant::now();
    let mut u = 0.0; // elongation reached
    let mut last = vec![0.0; data.num_dofs()]; // displacement in the last increment
    let mut last_du = 0.0;
    for step in 1..=steps {
        let target = elongation * step as f64 / steps as f64;
        let mut du = target - u;
        // Newton iterations and shortest step for this line of the table
        let (mut iterations, mut shortest) = (0, 1.0f64);
        while target - u > 1e-9 * elongation {
            let next = if target - u < 1.001 * du {
                target
            } else {
                u + du
            };
            let bc: Vec<(usize, f64)> = (symmetry.iter().map(|&d| (d, 0.0)))
                .chain(middle.iter().map(|&i| (dim * i + up, 0.0)))
                .chain(end.iter().map(|&i| (dim * i + up, 0.5 * next)))
                .collect();
            // start from the motion of the last increment
            let now = data.field(names::DISPLACEMENT)?.data.clone();
            if last_du > 0.0 {
                let ratio = (next - u) / last_du;
                let x = &mut data.field_mut(names::DISPLACEMENT)?.data;
                (x.iter_mut().zip(&last)).for_each(|(x, d)| *x += ratio * d);
            }
            newton.start(&format!("elongation {next:.2} mm"));
            let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
                newton.solve(rhs, || solver.solve(k, d, rhs, du))
            };
            let result = Statics::new(&mut data, &plugins, &bc)
                .gpu(asm.as_ref())
                .linear_solver(&mut linear)
                .solve(&options);
            let stats = match result {
                Ok(stats) => stats.newton,
                Err(e) => {
                    newton.failed(&e, last_du == 0.0);
                    println!("{:>20}  retry with half the increment", "");
                    data.field_mut(names::DISPLACEMENT)?.data = now;
                    du *= 0.5;
                    if du < 1e-3 * elongation / steps as f64 {
                        return Err(Error::Solver("the increment became too small".into()));
                    }
                    continue;
                }
            };
            iterations += stats.iterations;
            shortest = stats.steps.iter().copied().fold(shortest, f64::min);
            newton.converged(&stats);
            let x = &data.field(names::DISPLACEMENT)?.data;
            last = x.iter().zip(&now).map(|(x, now)| x - now).collect();
            last_du = next - u;
            u = next;

            // force on the end, before the history moves on
            let r = match &asm {
                Some(asm) => {
                    asm.assemble();
                    for field in ["equivalent_plastic_strain", "stress"] {
                        asm.download_field(&mut data, field)?;
                    }
                    asm.download_residual()?
                }
                None => cpu::assemble(&mut data, &plugins)?.1,
            };
            match &asm {
                Some(asm) => asm.run_stage(COMMIT_STATE),
                None => cpu::run_stage(&mut data, &plugins, COMMIT_STATE).map(|_| ())?,
            }
            let force =
                shape.sectors() * end.iter().map(|&i| r[dim * i + up]).sum::<f64>() / 1000.0;
            let (neck, p) = (radius(&data, surface) / RADIUS, max_plastic_strain(&data)?);
            if force > largest.0 {
                largest = (force, u);
            }
            writeln!(csv, "{u},{force},{neck},{p}").expect("writing to a string");
            if u == target && (step % steps.div_ceil(10) == 0 || step == steps) {
                let mut row = format!(
                    "{u:7.2} mm  {force:8.3}  {neck:8.4}  {p:6.3}  {iterations:6}  {shortest:6.3}"
                );
                if shape.small_strain {
                    write!(row, "    {:8.3}", small_strain_force(u)).expect("writing to a string");
                } else if let Some(c) = CALCULIX.iter().find(|c| (c[0] - u).abs() < 1e-9) {
                    write!(row, "    {:8.3}  {:8.4}", c[1], c[2]).expect("writing to a string");
                }
                table.push(row);
            }
        }
    }
    let time = time.elapsed().as_secs_f64();
    cpu::run_stage(&mut data, &plugins, Stage::PostProcess)?;

    let [title, columns] = match shape.small_strain {
        true => ["1-D bar", "force kN"],
        false => ["CalculiX, CAX8R", "force kN  neck r/R"],
    };
    println!("\n                                              shortest    {title}");
    println!("elongation  force kN  neck r/R   max p  Newton    step    {columns}");
    table.iter().for_each(|row| println!("{row}"));
    println!(
        "\nlargest force       : {:.2} kN at {:.2} mm",
        largest.0, largest.1
    );
    if !shape.small_strain {
        let (p, sigma) = considere();
        let area = PI * (NECK * RADIUS).powi(2);
        println!(
            "Considère, thinnest : {:.2} kN at a strain of {p:.3}",
            sigma * area * (-p).exp() / 1000.0
        );
    }
    println!("\nsolve   : {time:.1} s");
    newton.print_summary();
    solver.print_summary();
    let write = |e: std::io::Error| Error::Input(e.to_string());
    std::fs::write("necking.csv", csv).map_err(write)?;
    io::write_vtk(&data, "necking.vtk").map_err(write)?;
    println!("output  : necking.csv, necking.vtk");
    solver.print_memory(&data, asm.as_ref());
    Ok(())
}
