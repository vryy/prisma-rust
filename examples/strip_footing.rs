//! Bearing capacity of a strip footing on soil: Mohr-Coulomb plasticity with
//! nonassociated flow.
//!
//! A long, rigid footing is pushed into the ground until the soil below fails and is
//! squeezed out sideways. The soil has cohesion and friction but no weight. For
//! associated flow (dilatancy angle = friction angle) the pressure at failure is exactly
//! that of Prandtl (1921),
//!
//! ```text
//! q = c Nc,   Nc = (tan(45 + phi/2)^2 exp(pi tan(phi)) - 1) / tan(phi)
//! ```
//!
//! Real soil dilates less than that (nonassociated flow) and then carries less. There is
//! no exact solution; the estimate of Davis (1968) puts reduced strength parameters
//! into Prandtl's formula,
//!
//! ```text
//! c* = b c,   tan(phi*) = b tan(phi),   b = cos(psi) cos(phi) / (1 - sin(psi) sin(phi))
//! ```
//!
//! The model is one half of the ground in plane strain, 6 footing widths to the side and
//! 4 deep, with rollers at the sides and a fixed base. The settlement of the footing is
//! prescribed, not its load, because `K` is singular at failure. An increment that does
//! not converge is halved.
//!
//! **Limits.** With much less dilation than friction the equilibrium is not unique, and
//! Newton's method has trouble at failure, the more so the finer the mesh. With 20 degrees
//! of friction and less than 10 of dilation, expect many halved increments and long runs,
//! and with more friction also errors. This is a property of nonassociated plasticity without
//! regularisation, not of the element. Associated flow has no such problem.
//!
//! Run: `cargo run --release --example strip_footing [cells] [options]`, with `cells`
//! below half the footing, default 6.
//!
//! | option | | default |
//! |---|---|---|
//! | `--friction <deg>` | friction angle | 20 |
//! | `--dilatancy <deg>` | dilatancy angle, up to the friction angle, which is associated flow; also `--dilation` | 10 |
//! | `--cohesion <kPa>` | | 10 |
//! | `--poisson <nu>` | Poisson's ratio, below 0.5 | 0.3 |
//! | `--young <kPa>` | Young's modulus | 50000 |
//! | `--shape <name>` | shape functions, see below | `q8r` |
//! | `--settlement <mm>`, `--steps <n>` | of the footing, and in how many increments | 60, 60 |
//! | `--rough` | glue the soil to the footing | slides without friction |
//! | `--amg` | SA-AMG instead of an incomplete LU | |
//! | `--f32`, `--cpu` | assemble in f32, on the CPU | GPU, f64 if it can |
//!
//! `--shape` is `q4`, `q8`, `q9`, or in 3-D `h8`, `h20`, `h27`, `t4`, `t10`: a slice of
//! one cell without strain across it, which is the same problem. Append `r` for reduced
//! integration (not `q4`, `t4`). `q8r`, `q9r`, `h20r`, `h27r` and `t10` are the best here;
//! linear elements are too stiff by far. Incompatible modes do not work with this law.
//!
//! Newton's method takes full steps, and if that fails starts again with line search. `K`
//! is unsymmetric, so the linear systems are solved with GMRES on the CPU, preconditioned
//! by an incomplete LU, which needs far fewer iterations here than SA-AMG (`--amg`). Assembly runs on the GPU, or with
//! `--cpu` on the CPU. Writes `strip_footing.vtk` and the curve `strip_footing.csv`.

#[path = "common/amg_pcg.rs"]
mod amg_pcg;

use amg_pcg::Solver;
use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{MohrCoulomb, MohrCoulombParameters};
use prisma::newton::Criterion;
use prisma::statics::{LineSearch, Statics, StaticsOptions};
use prisma::*;
use std::cell::Cell;
use std::time::Instant;

/// Footing width and size of the ground, m.
const WIDTH: f64 = 2.0;
const SIDE: f64 = 6.0 * WIDTH;
const DEPTH: f64 = 4.0 * WIDTH;
/// Options with a value, and those without.
const OPTIONS: [&str; 9] = [
    "--friction",
    "--dilatancy",
    "--dilation",
    "--cohesion",
    "--poisson",
    "--young",
    "--shape",
    "--settlement",
    "--steps",
];
const FLAGS: [&str; 4] = ["--rough", "--amg", "--f32", "--cpu"];
/// Every cell is larger than its neighbour by this factor, away from the footing.
const GROWTH: f64 = 1.12;
/// An increment is halved at most this often.
const MAX_CUTS: usize = 8;

/// The number of cells. Fails for options that do not exist.
fn arguments() -> Result<usize> {
    let mut cells = 6;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if OPTIONS.contains(&a.as_str()) {
            args.next();
        } else if !FLAGS.contains(&a.as_str()) {
            cells = (a.parse().ok().filter(|&n| n > 0))
                .ok_or_else(|| Error::Input(format!("unknown argument '{a}'")))?;
        }
    }
    Ok(cells)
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
    (value.filter(|v| *v >= 0.0))
        .ok_or_else(|| Error::Input(format!("{name} needs a number that is not negative")))
}
fn element() -> Result<(Solid, Shape)> {
    let mut args = std::env::args().skip_while(|a| a != "--shape");
    let name = match args.next() {
        None => "q8r".to_string(),
        Some(_) => args.next().unwrap_or_default().to_lowercase(),
    };
    let base = name.trim_end_matches('r');
    let shape = match base {
        "q4" => Shape::Q4,
        "q8" => Shape::Q8,
        "q9" => Shape::Q9,
        "h8" => Shape::H8,
        "h20" => Shape::H20,
        "h27" => Shape::H27,
        "t4" => Shape::T4,
        "t10" => Shape::T10,
        _ => return Err(Error::Input(format!("--shape: unknown element '{name}'"))),
    };
    let e = Solid::new(shape, MohrCoulomb);
    let e = match &name[base.len()..] {
        "" => e,
        "r" => e.reduced()?,
        _ => return Err(Error::Input(format!("--shape: unknown element '{name}'"))),
    };
    Ok((e, shape))
}

/// Edges of cells from `start` to `end`, the first one about `size` long.
fn graded(start: f64, end: f64, size: f64) -> Vec<f64> {
    let length = end - start;
    let n = (1.0 + length / size * (GROWTH - 1.0)).ln() / GROWTH.ln();
    let n = (n.round() as i32).max(1);
    let total = GROWTH.powi(n) - 1.0;
    (0..=n)
        .map(|i| start + length * (GROWTH.powi(i) - 1.0) / total)
        .collect()
}

/// Prandtl's bearing capacity for the cohesion `c` and `tan(phi)`.
fn prandtl(c: f64, tan_phi: f64) -> f64 {
    if tan_phi < 1e-9 {
        return c * (2.0 + std::f64::consts::PI);
    }
    let n = (std::f64::consts::FRAC_PI_4 + 0.5 * tan_phi.atan()).tan();
    c * (n * n * (std::f64::consts::PI * tan_phi).exp() - 1.0) / tan_phi
}

fn main() -> Result<()> {
    let n = arguments()?;
    let soil = MohrCoulombParameters {
        cohesion: option("--cohesion", 10.0)?,
        friction_angle: option("--friction", 20.0)?,
        dilation_angle: option("--dilatancy", option("--dilation", 10.0)?)?,
    };
    let young = option("--young", 50e3)?;
    let poisson = option("--poisson", 0.3)?;
    if young == 0.0 || poisson >= 0.5 {
        let e = "needs --young above 0 and --poisson below 0.5";
        return Err(Error::Input(e.into()));
    }
    let settlement = option("--settlement", 60.0)? / 1000.0;
    let steps = option("--steps", 60.0)?;
    if steps < 1.0 || settlement == 0.0 {
        return Err(Error::Input("no steps or settlement".into()));
    }

    // mesh: box with unit cells, then moved to the graded positions
    let (element, shape) = element()?;
    let dim = shape.dim();
    let size = 0.5 * WIDTH / n as f64;
    let mut xs: Vec<f64> = (0..n).map(|i| i as f64 * size).collect();
    xs.extend(graded(0.5 * WIDTH, SIDE, size));
    let ys: Vec<f64> = (graded(0.0, DEPTH, size).iter().rev())
        .map(|d| -d)
        .collect();
    let zs = vec![0.0, size]; // only in 3-D
    let (nx, ny) = (xs.len() - 1, ys.len() - 1);
    let (mut coords, conn) = mesh_gen::box_mesh(shape, [nx, ny, 1], [nx as f64, ny as f64, 1.0]);
    for x in coords.chunks_mut(dim) {
        // midside nodes stay in the middle
        for (x, at) in x.iter_mut().zip([&xs, &ys, &zs]) {
            let i = (*x + 1e-6).floor() as usize;
            let j = (*x - 1e-6).ceil() as usize;
            *x = 0.5 * (at[i] + at[j]);
        }
    }

    // model
    let kernel = ElementKernel::name(&element).to_string();
    let commit = format!("{kernel}_commit"); // accepts the plastic strain after each step
    let mut data = GlobalData::new(dim, dim, coords)?;
    let elems = data.add_block("soil", shape.num_nodes(), &conn, &[&kernel, &commit])?;
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element))?;
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(young);
    data.field_mut("poisson_ratio")?.fill(poisson);
    soil.apply(&mut data, elems)?;

    // boundary conditions
    let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
    let mut fixed = Vec::new();
    let mut footing = Vec::new(); // vertical dofs
    for i in 0..data.num_nodes() {
        let (x, y) = (data.coords().get(i, 0), data.coords().get(i, 1));
        let below = near(y, 0.0) && x < 0.5 * WIDTH + 1e-9;
        let base = near(y, -DEPTH);
        if near(x, 0.0) || near(x, SIDE) || base || (below && flag("--rough")) {
            fixed.push((data.dof(i, 0), 0.0));
        }
        if dim == 3 {
            fixed.push((data.dof(i, 2), 0.0)); // plane strain
        }
        if base {
            fixed.push((data.dof(i, 1), 0.0));
        }
        if below {
            footing.push(data.dof(i, 1));
        }
    }

    let area = 0.5 * WIDTH * if dim == 3 { size } else { 1.0 };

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
    let options = StaticsOptions {
        tol: match precision {
            Precision::F64 => 1e-7,
            Precision::F32 => 1e-4,
        },
        line_search: LineSearch::WhenNeeded,
        max_iter: 15,
        max_iter_line_search: 30,
        criterion: Criterion::Residual, // there is no potential energy
    };

    let (sin_phi, cos_phi) = soil.friction_angle.to_radians().sin_cos();
    let (sin_psi, cos_psi) = soil.dilation_angle.to_radians().sin_cos();
    let davis = cos_psi * cos_phi / (1.0 - sin_psi * sin_phi);
    let exact = prandtl(soil.cohesion, sin_phi / cos_phi);
    let estimate = prandtl(davis * soil.cohesion, davis * sin_phi / cos_phi);
    let associated = soil.dilation_angle == soil.friction_angle;
    println!(
        "device    : {} [{precision:?}]",
        (ctx.as_ref()).map_or("CPU".to_string(), |c| c.describe())
    );
    println!(
        "mesh      : {} {kernel} elements, {} dofs, {n} cells below half the footing",
        data.num_elements(),
        data.num_dofs()
    );
    println!(
        "soil      : c = {} kPa, phi = {} deg, psi = {} deg ({}), E = {young} kPa, nu = {poisson}",
        soil.cohesion,
        soil.friction_angle,
        soil.dilation_angle,
        if associated {
            "associated"
        } else {
            "nonassociated"
        }
    );
    println!(
        "footing   : {WIDTH} m wide, rigid, {}",
        if flag("--rough") { "rough" } else { "smooth" }
    );
    println!(
        "solver    : Newton, with line search if needed; GMRES with {} on the CPU",
        if flag("--amg") {
            "SA-AMG"
        } else {
            "an incomplete LU (SA-AMG if that fails)"
        }
    );
    println!(
        "
  settlement  of the footing, prescribed
  pressure    mean pressure below the footing, from the reactions
  q/Prandtl   the same relative to Prandtl's solution for associated flow, {exact:.2} kPa
  max p       largest equivalent plastic strain (element average)
  Newton      iterations of Newton's method in this increment
  short       those whose step the line search shortened; 0 if full steps converged
  GMRES       iterations of the linear solver, all Newton iterations together
  cuts        how often the increment was halved because there was no convergence

step  settlement mm  pressure kPa  q/Prandtl    max p  Newton  short  GMRES  cuts"
    );

    let mut solver = Solver::gmres(!flag("--amg"), fixed.len() + footing.len());
    let mut csv = String::from("settlement_mm,pressure_kpa\n0,0\n");
    let time = Instant::now();
    let full = settlement / steps.round();
    let (mut done, mut increment, mut step) = (0.0, full, 0);
    let mut last: Option<(f64, Vec<f64>)> = None; // increment and its displacement
    let (mut newton, mut discarded, mut cuts, mut pressure) = (0, 0, 0, 0.0);
    while done < settlement * (1.0 - 1e-9) {
        let start = data.field(names::DISPLACEMENT)?.data.clone();
        let mut tries = 0;
        let solves = Cell::new(0);
        let stats = loop {
            increment = increment.min(settlement - done);
            // start with the last increment: the same soil goes on yielding
            if let Some((size, du)) = &last {
                let u = &mut data.field_mut(names::DISPLACEMENT)?.data;
                (u.iter_mut().zip(du)).for_each(|(u, d)| *u += d * increment / size);
            }
            let mut bc = fixed.clone();
            bc.extend(footing.iter().map(|&d| (d, -(done + increment))));
            let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
                solves.set(solves.get() + 1);
                solver.solve(k, d, rhs, du)
            };
            solves.set(0);
            let result = Statics::new(&mut data, &plugins, &bc)
                .gpu(asm.as_ref())
                .linear_solver(&mut linear)
                .solve(&options);
            match result {
                Ok(stats) => {
                    discarded += stats.discarded;
                    break stats.newton;
                }
                Err(e) if tries == MAX_CUTS => return Err(e),
                Err(_) => discarded += solves.get(),
            }
            data.field_mut(names::DISPLACEMENT)?.data = start.clone();
            tries += 1;
            increment *= 0.5;
        };
        done += increment;
        step += 1;
        newton += stats.iterations;
        cuts += tries;
        let u = &data.field(names::DISPLACEMENT)?.data;
        let du = u.iter().zip(&start).map(|(u, s)| u - s).collect();
        last = Some((increment, du));

        // the last assembly of Newton's method was at the solution
        let r = match &asm {
            Some(asm) => {
                asm.assemble();
                let r = asm.download_residual()?;
                for field in ["stress", "equivalent_plastic_strain"] {
                    asm.download_field(&mut data, field)?;
                }
                asm.run_stage(COMMIT_STATE);
                r
            }
            None => {
                let r = cpu::assemble(&mut data, &plugins)?.1;
                cpu::run_stage(&mut data, &plugins, COMMIT_STATE)?;
                r
            }
        };
        pressure = -footing.iter().map(|&d| r[d]).sum::<f64>() / area;
        let p = &data.field("equivalent_plastic_strain")?.data;
        println!(
            "{step:4}  {:13.3}  {pressure:12.2}  {:9.4}  {:7.4}  {:6}  {:5}  {:5}  {tries:4}",
            1000.0 * done,
            pressure / exact,
            p.iter().copied().fold(0.0, f64::max),
            stats.iterations,
            stats.steps.iter().filter(|&&s| s < 1.0).count(),
            stats.linear_iterations,
        );
        csv += &format!("{},{pressure}\n", 1000.0 * done);
        if tries == 0 {
            increment = (2.0 * increment).min(full);
        }
    }

    println!("\npressure at the end        : {pressure:8.2} kPa");
    println!(
        "Prandtl, associated flow   : {exact:8.2} kPa  (Nc = {:.2}), ratio {:.4}",
        exact / soil.cohesion,
        pressure / exact
    );
    if !associated {
        println!(
            "Davis' estimate for psi = {:<2}: {estimate:7.2} kPa, ratio {:.4}",
            soil.dilation_angle,
            pressure / estimate
        );
    }
    println!(
        "\nsolve   : {step} increments, {cuts} cuts, {newton} Newton iterations \
         and {discarded} more in tries that failed, {:.1} s",
        time.elapsed().as_secs_f64()
    );
    solver.print_summary();
    let io_error = |e: std::io::Error| Error::Input(format!("cannot write the result: {e}"));
    io::write_vtk(&data, "strip_footing.vtk").map_err(io_error)?;
    std::fs::write("strip_footing.csv", csv).map_err(io_error)?;
    println!("output  : strip_footing.vtk, strip_footing.csv");
    solver.print_memory(&data, asm.as_ref());
    Ok(())
}
