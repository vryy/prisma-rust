//! Necking of a round steel bar in tension, the usual benchmark for plasticity
//! at finite strain: a bar with a free surface that is pulled beyond its largest
//! force stops deforming uniformly and forms a neck.
//!
//! Dimensions and material are those of Simo and co-workers: length 53.334 mm,
//! radius 6.413 mm, reduced by 1.8 % in the middle and linearly in between, so
//! that the neck forms there; von Mises plasticity with the hardening
//! `sigma_y = s0 + h p + (s1 - s0) (1 - exp(-d p))`. A quarter of the section is
//! meshed with axisymmetric Q8 elements with reduced integration, finer towards
//! the neck. The ends move apart and are free to contract.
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
//! unloading and a full step overshoots. These increments are listed. With the
//! default increments full steps converge as well (`--no-line-search`).
//!
//! Two references are printed:
//!
//! * `CalculiX`: the same mesh, material and increments in CalculiX 2.21, with
//!   `CAX8R` and `NLGEOM`. For the default mesh and increments only. Its yield
//!   stress is the Cauchy stress and not the Kirchhoff stress, which makes the
//!   force about 0.15 % larger.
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
//! Run: `cargo run --release --example necking [cells] [--elongation <mm>] [--steps <n>] [--no-line-search] [--f32] [--cpu]`
//!
//! `cells` along the radius, default 5; four times as many along half the length.
//! At the end it prints a summary of the solvers and the memory footprint. Writes
//! `necking.csv`, the force and the neck in every increment, and `necking.vtk`.

#[path = "common/amg_pcg.rs"]
mod amg_pcg;

use amg_pcg::Solver;
use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{IsotropicHardening, MetalPlasticity};
use prisma::newton::NewtonStats;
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

const DEFAULT_CELLS: usize = 5;
const DEFAULT_ELONGATION: f64 = 14.0;
const DEFAULT_STEPS: usize = 100;
/// Elongation (mm), force (kN) and radius of the neck over `RADIUS`.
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

/// A quarter of the section, `n` by `4 n` elements. The neck is at y = 0.
fn mesh(n: usize) -> (Vec<f64>, Vec<u32>) {
    let rows = 4 * n;
    let (mut coords, conn) = mesh_gen::box_mesh(Shape::Q8, [n, rows, 1], [1.0, rows as f64, 1.0]);
    // the last row is about seven times as high as the first
    let height = |row: f64| {
        let t = row / rows as f64;
        HALF_LENGTH * t * (0.25 + 0.75 * t)
    };
    for x in coords.chunks_mut(2) {
        // midside nodes stay in the middle
        let y = 0.5 * (height(x[1].floor()) + height(x[1].ceil()));
        x[0] *= RADIUS * (NECK + (1.0 - NECK) * y / HALF_LENGTH);
        x[1] = y;
    }
    (coords, conn)
}

fn max_plastic_strain(data: &GlobalData) -> Result<f64> {
    let p = &data.field("equivalent_plastic_strain")?.data;
    Ok(p.iter().copied().fold(0.0, f64::max))
}

/// Newton's method over all increments.
#[derive(Default)]
struct NewtonTotals {
    increments: usize,
    failed: usize,
    iterations: usize,
    most: usize,
    /// Iterations whose step the line search shortened, how often, and the
    /// shortest step.
    shortened: usize,
    backtracks: usize,
    shortest: Option<f64>,
}

impl NewtonTotals {
    fn add(&mut self, s: &NewtonStats) {
        self.increments += 1;
        self.iterations += s.iterations;
        self.most = self.most.max(s.iterations);
        self.backtracks += s.backtracks;
        for &step in s.steps.iter().filter(|&&s| s < 1.0) {
            self.shortened += 1;
            self.shortest = Some(self.shortest.map_or(step, |s| s.min(step)));
        }
    }
    fn print(&self) {
        println!(
            "Newton  : {} increments, {} failed and halved",
            self.increments, self.failed
        );
        println!(
            "          {} iterations ({:.1} per increment, at most {})",
            self.iterations,
            self.iterations as f64 / self.increments as f64,
            self.most
        );
        print!("          line search shortened {} steps", self.shortened);
        match self.shortest {
            Some(s) => println!(", {} times in total, shortest step {s:.3}", self.backtracks),
            None => println!(),
        }
    }
}

fn main() -> Result<()> {
    let n: usize = (std::env::args().nth(1))
        .and_then(|a| a.parse().ok())
        .unwrap_or(DEFAULT_CELLS);
    let elongation = option("--elongation", DEFAULT_ELONGATION)?;
    let steps = option("--steps", DEFAULT_STEPS as f64)? as usize;
    if n == 0 || steps == 0 {
        return Err(Error::Input("no cells or steps".into()));
    }

    // element, mesh and material
    let table = IsotropicHardening::table(POINTS);
    let law = MetalPlasticity::finite_strain(table);
    let element = Solid::with_kinematics(Shape::Q8, UpdatedLagrangian, law)?;
    let element = element.reduced()?.axisymmetric()?;
    let kernel = ElementKernel::name(&element).to_string();
    let commit = format!("{kernel}_commit"); // accepts the plastic strain after each step
    let (coords, conn) = mesh(n);
    let mut data = GlobalData::new(2, 2, coords)?;
    let elems = data.add_block("bar", 8, &conn, &[&kernel, &commit, "von_mises"])?;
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

    // axis, middle and end of the bar, and the surface of the neck
    let on = |c: usize, x: f64| -> Vec<usize> {
        let coords = data.coords();
        (0..data.num_nodes())
            .filter(|&i| (coords.get(i, c) - x).abs() < 1e-9)
            .collect()
    };
    let (axis, middle, end) = (on(0, 0.0), on(1, 0.0), on(1, HALF_LENGTH));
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
    let num_bc = axis.len() + middle.len() + end.len();
    let mut solver = Solver::new(ctx.as_ref().map(|c| (c, precision)), num_bc);
    let mut newton = NewtonTotals::default();

    let compare = n == DEFAULT_CELLS && steps == DEFAULT_STEPS && elongation == DEFAULT_ELONGATION;
    println!("\n                                              shortest    CalculiX");
    println!("elongation  force kN  neck r/R   max p  Newton    step    force kN  neck r/R");
    let mut csv = String::from("elongation_mm,force_kN,neck_radius_ratio,max_plastic_strain\n");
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
            let bc: Vec<(usize, f64)> = (axis.iter().map(|&i| (2 * i, 0.0)))
                .chain(middle.iter().map(|&i| (2 * i + 1, 0.0)))
                .chain(end.iter().map(|&i| (2 * i + 1, 0.5 * next)))
                .collect();
            // start from the motion of the last increment
            let now = data.field(names::DISPLACEMENT)?.data.clone();
            if last_du > 0.0 {
                let ratio = (next - u) / last_du;
                let x = &mut data.field_mut(names::DISPLACEMENT)?.data;
                (x.iter_mut().zip(&last)).for_each(|(x, d)| *x += ratio * d);
            }
            let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
                solver.solve(k, d, rhs, du)
            };
            let result = Statics::new(&mut data, &plugins, &bc)
                .gpu(asm.as_ref())
                .linear_solver(&mut linear)
                .solve(&options);
            let stats = match result {
                Ok(stats) => stats.newton,
                Err(e) => {
                    println!("{next:7.2} mm  {e}: retry with half the increment");
                    data.field_mut(names::DISPLACEMENT)?.data = now;
                    newton.failed += 1;
                    du *= 0.5;
                    if du < 1e-3 * elongation / steps as f64 {
                        return Err(Error::Solver("the increment became too small".into()));
                    }
                    continue;
                }
            };
            iterations += stats.iterations;
            shortest = stats.steps.iter().copied().fold(shortest, f64::min);
            newton.add(&stats);
            if stats.backtracks > 0 {
                let shortest = stats.steps.iter().copied().fold(1.0, f64::min);
                println!(
                    "{next:7.2} mm  line search: {} iterations, shortest step {shortest:.3}",
                    stats.iterations
                );
            }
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
            let force = end.iter().map(|&i| r[2 * i + 1]).sum::<f64>() / 1000.0;
            let (neck, p) = (radius(&data, surface) / RADIUS, max_plastic_strain(&data)?);
            if force > largest.0 {
                largest = (force, u);
            }
            writeln!(csv, "{u},{force},{neck},{p}").expect("writing to a string");
            if u == target && (step % steps.div_ceil(10) == 0 || step == steps) {
                print!(
                    "{u:7.2} mm  {force:8.3}  {neck:8.4}  {p:6.3}  {iterations:6}  {shortest:6.3}"
                );
                match CALCULIX.iter().find(|c| compare && (c[0] - u).abs() < 1e-9) {
                    Some(c) => println!("    {:8.3}  {:8.4}", c[1], c[2]),
                    None => println!(),
                }
            }
        }
    }
    let time = time.elapsed().as_secs_f64();
    cpu::run_stage(&mut data, &plugins, Stage::PostProcess)?;

    let (p, sigma) = considere();
    let area = PI * (NECK * RADIUS).powi(2);
    println!(
        "\nlargest force       : {:.2} kN at {:.2} mm",
        largest.0, largest.1
    );
    println!(
        "Considère, thinnest : {:.2} kN at a strain of {p:.3}",
        sigma * area * (-p).exp() / 1000.0
    );
    println!("\nsolve   : {time:.1} s");
    newton.print();
    solver.print_summary();
    let write = |e: std::io::Error| Error::Input(e.to_string());
    std::fs::write("necking.csv", csv).map_err(write)?;
    io::write_vtk(&data, "necking.vtk").map_err(write)?;
    println!("output  : necking.csv, necking.vtk");
    solver.print_memory(&data, asm.as_ref());
    Ok(())
}
