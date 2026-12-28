//! The bar of the example `necking` with voids, until it breaks (`--gtn`).
//!
//! In small strain the equilibrium ignores that the bar gets thinner. It still necks, but
//! later and only because the voids soften the steel.
//!
//! The strain concentrates in the row of elements in the middle, so after the first
//! failure its height decides how fast the force drops. Before that the results do not
//! depend on the mesh. The size of the increments shifts the fracture a little, too.
//!
//! Newton's method takes full steps, and if that fails starts again with line search; an
//! increment that still fails is halved. `K` is unsymmetric and, once the bar softens,
//! indefinite, so the linear systems are solved with GMRES on the CPU, preconditioned by an
//! incomplete LU. The run ends when the bar is broken, at the prescribed elongation, or when
//! also tiny increments fail. In small strain the last is usual during the fracture itself,
//! probably because the bar, which shortens elastically by about 0.2 mm when it breaks, then
//! has no equilibrium close by at the prescribed elongation.

use crate::amg_pcg::Solver;
use crate::cylinder::Element;
use crate::steel_bar::*;
use crate::{flag, option};
use prisma::elements::SolidPlugin;
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{Gtn, GtnParameters, IsotropicHardening};
use prisma::newton::Criterion;
use prisma::statics::{LineSearch, Statics, StaticsOptions};
use prisma::*;
use std::cell::Cell;
use std::time::Instant;

/// An increment is halved at most this often.
const MAX_CUTS: usize = 10;
/// The bar counts as broken when the force is this fraction of the largest one.
const BROKEN: f64 = 0.05;

/// The voids chosen on the command line.
pub fn voids() -> Result<GtnParameters> {
    let defaults = GtnParameters::default();
    let mut voids = GtnParameters {
        initial_porosity: option("--porosity", defaults.initial_porosity)?,
        nucleated_porosity: option("--nucleation", defaults.nucleated_porosity)?,
        ..defaults
    };
    if flag("--no-coalescence") {
        voids.coalescence = None;
    }
    if flag("--no-voids") {
        (voids.initial_porosity, voids.nucleated_porosity) = (0.0, 0.0);
    }
    Ok(voids)
}

/// `n` cells along the radius, pulled to `elongation` in `steps` increments.
pub fn run(shape: Element, n: usize, elongation: f64, steps: usize) -> Result<()> {
    let voids = voids()?;

    // element, mesh and material
    let table = IsotropicHardening::table(POINTS);
    let element = shape.build_with(match shape.small_strain {
        true => Gtn::small_strain(table),
        false => Gtn::finite_strain(table),
    })?;
    let kernel = ElementKernel::name(&element).to_string();
    let commit = format!("{kernel}_commit"); // accepts the history after each step
    let (rows, dim) = (4 * n, shape.dim());
    let (coords, conn) = shape.mesh(n, rows, |row| height(row / rows as f64), initial_radius);
    let mut data = GlobalData::new(dim, dim, coords)?;
    let kernels = [&kernel, &commit, "von_mises"];
    let elems = data.add_block("bar", shape.num_nodes(), &conn, &kernels)?;
    let mut plugins = PluginManager::new();
    plugins
        .add(SolidPlugin::from(element))?
        .add(plugins::VonMisesPlugin)?;
    plugins.setup(&mut data)?;
    set_steel(&table, &mut data, elems.clone())?;
    voids.apply(&mut data, elems)?;

    // middle and end of the bar, and the surface of the neck
    let up = dim - 1; // direction of the bar
    let on = |c: usize, x: f64| -> Vec<usize> {
        let coords = data.coords();
        (0..data.num_nodes())
            .filter(|&i| (coords.get(i, c) - x).abs() < 1e-9)
            .collect()
    };
    let (middle, end) = (on(up, 0.0), on(up, HALF_LENGTH));
    let mut fixed: Vec<(usize, f64)> = (shape.symmetry(&data).iter().map(|&d| (d, 0.0))).collect();
    fixed.extend(middle.iter().map(|&i| (dim * i + up, 0.0)));
    let radius = |data: &GlobalData, i: usize| -> f64 {
        data.coords().get(i, 0) + data.field(names::DISPLACEMENT).unwrap().get(i, 0)
    };
    let surface = *(middle.iter())
        .max_by(|&&a, &&b| radius(&data, a).total_cmp(&radius(&data, b)))
        .expect("the mesh has nodes in the middle");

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
        max_iter: 12,
        max_iter_line_search: 25,
        criterion: Criterion::Residual, // K is unsymmetric, and there is no potential
    };

    println!(
        "device    : {} [{precision:?}]",
        (ctx.as_ref()).map_or("CPU".to_string(), |c| c.describe())
    );
    println!(
        "mesh      : {} {kernel} elements, {} dofs",
        data.num_elements(),
        data.num_dofs()
    );
    if let Some(note) = shape.note() {
        println!("note      : {note}");
    }
    println!(
        "strain    : {}",
        match shape.small_strain {
            true => "small; the bar does not get thinner for the equilibrium",
            false => "finite (updated Lagrangian)",
        }
    );
    println!(
        "voids     : f0 = {}, nucleation of {} at a strain of {} +- {}, {}",
        voids.initial_porosity,
        voids.nucleated_porosity,
        voids.nucleation_strain,
        voids.nucleation_deviation,
        match voids.coalescence {
            Some((c, f)) => format!("coalescence from {c}, failure at {f}"),
            None => "no coalescence".into(),
        }
    );
    println!(
        "solver    : Newton, with line search if needed; GMRES with {} on the CPU",
        match flag("--amg") {
            true => "SA-AMG",
            false => "an incomplete LU (SA-AMG if that fails)",
        }
    );
    println!(
        "
  elongation  of the whole bar, prescribed
  force       at its ends
  neck r/R    radius in the middle over the initial one of the bar
  max p, f    largest equivalent plastic strain of the matrix, and porosity (element averages)
  failed      elements with a porosity beyond that of failure
  Newton      iterations of Newton's method in this increment
  GMRES       iterations of the linear solver, all Newton iterations together
  cuts        how often the increment was halved because there was no convergence{}

elongation mm  force kN  neck r/R   max p   max f  failed  Newton  GMRES  cuts  no voids",
        match shape.small_strain {
            true => "\n  no voids    force of a 1-D bar in small strain",
            false => "\n  no voids    force without voids, by CalculiX (CAX8R, NLGEOM)",
        },
    );

    let mut solver = Solver::gmres(!flag("--amg"), fixed.len() + end.len());
    let mut csv = String::from(
        "elongation_mm,force_kN,neck_radius_ratio,max_plastic_strain,max_porosity\n0,0,1,0,0\n",
    );
    let time = Instant::now();
    let full = elongation / steps as f64;
    let (mut done, mut increment, mut step) = (0.0, full, 0);
    let mut last: Option<(f64, Vec<f64>)> = None; // increment and its displacement
    let (mut newton, mut discarded, mut cuts) = (0, 0, 0);
    let mut largest = (0.0f64, 0.0);
    let mut first_failure = None;
    let mut stopped = None;
    let failure = voids.coalescence.map_or(1.0, |c| c.1);
    'load: while done < elongation * (1.0 - 1e-9) {
        let start = data.field(names::DISPLACEMENT)?.data.clone();
        let mut tries = 0;
        let solves = Cell::new(0);
        // meet the elongations of the full increments again after a cut
        let grid = ((done / full + 1e-6).floor() + 1.0) * full;
        let stats = loop {
            increment = increment.min(grid - done);
            // start with the last increment: the same material goes on yielding
            if let Some((size, du)) = &last {
                let u = &mut data.field_mut(names::DISPLACEMENT)?.data;
                (u.iter_mut().zip(du)).for_each(|(u, d)| *u += d * increment / size);
            }
            let mut bc = fixed.clone();
            let u = 0.5 * (done + increment);
            bc.extend(end.iter().map(|&i| (dim * i + up, u)));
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
                Err(e) => {
                    discarded += solves.get();
                    data.field_mut(names::DISPLACEMENT)?.data = start.clone();
                    if tries == MAX_CUTS || increment < 1e-4 * full {
                        cuts += tries;
                        stopped = Some(e);
                        break 'load;
                    }
                }
            }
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

        // force on the end, before the history moves on
        let r = match &asm {
            Some(asm) => {
                asm.assemble();
                let r = asm.download_residual()?;
                for field in ["stress", "equivalent_plastic_strain", "porosity"] {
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
        let force = shape.sectors() * end.iter().map(|&i| r[dim * i + up]).sum::<f64>() / 1000.0;
        let max = |name: &str| -> Result<f64> {
            Ok(data.field(name)?.data.iter().copied().fold(0.0, f64::max))
        };
        let (p, f) = (max("equivalent_plastic_strain")?, max("porosity")?);
        let failed = data
            .field("porosity")?
            .data
            .iter()
            .filter(|&&f| f >= failure)
            .count();
        let neck = radius(&data, surface) / RADIUS;
        let reference = match shape.small_strain {
            true => format!("  {:8.3}", small_strain_force(done)),
            false => (CALCULIX.iter().find(|c| (c[0] - done).abs() < 1e-9))
                .map_or(String::new(), |c| format!("  {:8.3}", c[1])),
        };
        println!(
            "{done:13.4}  {force:8.3}  {neck:8.4}  {p:6.3}  {f:6.4}  {failed:6}  {:6}  {:5}  {tries:4}{reference}",
            stats.iterations, stats.linear_iterations,
        );
        csv += &format!("{done},{force},{neck},{p},{f}\n");
        if force > largest.0 {
            largest = (force, done);
        }
        if failed > 0 && first_failure.is_none() {
            first_failure = Some((done, force));
        }
        if force < BROKEN * largest.0 {
            println!(
                "the bar is broken: the force is below {} % of the largest one",
                100.0 * BROKEN
            );
            break;
        }
        if tries == 0 {
            increment = (2.0 * increment).min(full);
        }
    }
    cpu::run_stage(&mut data, &plugins, Stage::PostProcess)?;

    if let Some(e) = &stopped {
        println!("STOPPED at {done:.4} mm, the bar is not broken; also tiny increments fail: {e}");
    }
    println!(
        "\nlargest force : {:.2} kN at {:.2} mm",
        largest.0, largest.1
    );
    match first_failure {
        Some((u, f)) => println!("first failure : at {u:.2} mm, {f:.2} kN"),
        None => println!("first failure : none"),
    }
    println!(
        "\nsolve   : {step} increments, {cuts} cuts, {newton} Newton iterations \
         and {discarded} more in tries that failed, {:.1} s",
        time.elapsed().as_secs_f64()
    );
    solver.print_summary();
    let io_error = |e: std::io::Error| Error::Input(format!("cannot write the result: {e}"));
    std::fs::write("necking_gtn.csv", csv).map_err(io_error)?;
    io::write_vtk(&data, "necking_gtn.vtk").map_err(io_error)?;
    println!("output  : necking_gtn.csv, necking_gtn.vtk");
    solver.print_memory(&data, asm.as_ref());
    Ok(())
}
