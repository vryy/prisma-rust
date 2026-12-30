//! Finite strain or plasticity: the load is raised in steps with the arc-length method,
//! which also follows the shell where it snaps through.

use crate::lagrangian::Strain;
use crate::solve::{Model, Options, max_von_mises};
use prisma::arc_length::{ArcLengthOptions, PathStep};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::memory::{MemSpace, fmt_bytes, process_rss};
use prisma::statics::{self, LoadPath, PathSolver};
use prisma::*;
use std::time::Instant;

/// Follow the path up to the load factor `opts.load`. Prints a table, a summary, the
/// preconditioner and the memory. Returns the data at the last point, with stresses.
pub fn run(opts: &Options, model: Model) -> Result<GlobalData> {
    let Model {
        mut data,
        plugins,
        element,
        bc,
        ties,
        monitors,
        ..
    } = model;
    let target = opts.load.expect("set for nonlinear problems");
    let force = &mut data.field_mut(names::EXTERNAL_FORCE)?.data;
    force.iter_mut().for_each(|f| *f *= target);

    // f32 is too inaccurate for thin shells
    let ctx = match opts.cpu {
        true => None,
        false => GpuContext::new().ok().filter(|c| c.supports_f64()),
    };
    let asm = match &ctx {
        Some(c) => Some(GpuAssembler::with_precision(
            c,
            &data,
            &plugins,
            Precision::F64,
        )?),
        None => None,
    };
    println!("problem   : {}", opts.problem.title());
    println!(
        "element   : {element}, thickness {}",
        opts.problem.section()[2]
    );
    println!("strain    : {}", opts.strain.describe());
    match opts.plasticity {
        Some([y, h]) => println!("material  : von Mises, yield stress {y}, hardening modulus {h}"),
        None if opts.strain.is_small() => println!("material  : linear elastic"),
        None => println!("material  : St. Venant-Kirchhoff"),
    }
    println!(
        "mesh      : {0} x {0} = {1} elements, {2} nodes, {3} dofs",
        opts.n,
        data.num_elements(),
        data.num_nodes(),
        data.num_dofs()
    );
    println!("load      : up to {target} times that of the linear problem");
    println!(
        "assembly  : {} in f64",
        (ctx.as_ref()).map_or("CPU".into(), |c| c.describe())
    );
    crate::host::print(10);
    println!(
        "solver    : {}",
        match (opts.minres, &ctx) {
            (true, Some(_)) => "MINRES with SA-AMG on the GPU, AMG setup on the CPU",
            (true, None) => "MINRES with SA-AMG on the CPU",
            (false, _) => "direct (LDL) on the CPU",
        }
    );
    let options = ArcLengthOptions {
        first_load: opts.first_load,
        // a thin shell is limited by round-off, about 1e-16 (radius / thickness)^2
        tol: 1e-7,
        max_step: 0.1 / opts.first_load,
        ..Default::default()
    };
    println!(
        "
Every step starts along the tangent of the path, with a given length. Newton's method then
corrects displacement and load together.
  load         factor on the load of the linear problem
{}  negative     negative eigenvalues of K: 0 is a stable state, 1 or more an unstable one;
               `-` if the solver does not count them
  corrections  Newton corrections until the last one is below {:.0e} of the displacement
  cuts         how often the step was halved and tried again",
        monitors
            .iter()
            .map(|(name, _, _, what)| format!("  {name:<11}  {what}\n"))
            .collect::<String>(),
        options.tol,
    );
    if opts.minres {
        println!(
            "  minres       MINRES iterations of all linear systems in the step, in brackets the
               mean for one; two systems for each correction, one for the tangent"
        );
    }
    print!("\nstep        load");
    monitors.iter().for_each(|m| print!("  {:>11}", m.0));
    let minres = if opts.minres { "  minres" } else { "" };
    println!("  negative  corrections  cuts{minres}");

    let timer = Instant::now();
    let mut solver: Box<PathSolver> = match (opts.minres, &ctx) {
        (true, Some(c)) => Box::new(statics::solve_amg_minres_gpu(c, Precision::F64)),
        (true, None) => Box::new(statics::solve_amg_minres),
        (false, _) => Box::new(statics::solve_direct),
    };
    let mut path = LoadPath::new(&mut data, &plugins, &bc)?
        .ties(&ties)?
        .gpu(asm.as_ref())
        .linear_solver(&mut *solver);
    let mut steps: Vec<PathStep> = Vec::new();
    while path.load() < 1.0 {
        let s = path.step(&options)?;
        if opts.plasticity.is_some() {
            match &asm {
                Some(asm) => asm.run_stage(COMMIT_STATE),
                None => {
                    cpu::run_stage(path.data_mut(), &plugins, COMMIT_STATE)?;
                }
            }
        }
        steps.push(s);
        let u = &path.data().field(names::DISPLACEMENT)?.data;
        print!("{:4}  {:10.4}", steps.len(), s.load * target);
        (monitors.iter()).for_each(|&(_, dof, sign, _)| print!("  {:11.4e}", sign * u[dof]));
        let negative = s.negative.map_or("-".into(), |n| n.to_string());
        print!("  {negative:>8}  {:11}  {:4}", s.iterations, s.cuts);
        if opts.minres {
            let its = s.linear_iterations;
            print!("  {its:6} ({})", its / s.systems);
        }
        println!();
    }
    let sum = |f: fn(&PathStep) -> usize| steps.iter().map(f).sum::<usize>();
    println!("\n================ summary ================\n");
    println!(
        "solve     : {} steps, {} corrections, {} cuts, {} matrices, {:.1} s",
        steps.len(),
        sum(|s| s.iterations),
        sum(|s| s.cuts),
        sum(|s| s.solves),
        timer.elapsed().as_secs_f64()
    );
    if opts.minres {
        println!(
            "            {} MINRES iterations",
            sum(|s| s.linear_iterations)
        );
    }
    for load in steps.iter().filter_map(|s| s.limit) {
        println!("limit load: {:.4}", load * target);
    }
    let setups = path.preconditioner_report();
    if let Some((count, seconds, report)) = setups {
        println!("AMG       : {count} setups, {seconds:.2} s in total. The last one:");
        report
            .lines()
            .for_each(|line| println!("            {line}"));
    }
    let memory = path.memory_report();
    drop(path);
    if let Some(asm) = &asm {
        let mut fields = vec!["stress_top", "stress_bottom"];
        fields.extend(opts.plasticity.map(|_| "equivalent_plastic_strain"));
        for name in fields {
            asm.download_field(&mut data, name)?;
        }
    }
    let measure = match opts.strain {
        Strain::Total => ", of the second Piola-Kirchhoff stress",
        _ => "",
    };
    println!(
        "stress    : max von Mises {:.4e} on the faces{measure}",
        max_von_mises(&data)?
    );
    if opts.plasticity.is_some() {
        let p = &data.field("equivalent_plastic_strain")?.data;
        println!(
            "plastic   : largest equivalent plastic strain {:.3e} (mean of an element)",
            p.iter().fold(0.0, |m: f64, p| m.max(*p))
        );
    }
    print!("\n{memory}");
    let per_dof = |space| fmt_bytes(memory.total(space) / data.num_dofs());
    print!("  per dof: host {}", per_dof(MemSpace::Host));
    if asm.is_some() {
        print!(", device {}", per_dof(MemSpace::Device));
    }
    println!();
    if let Some((_, peak)) = process_rss() {
        let driver = if ctx.is_some() {
            ", with the GPU driver"
        } else {
            ""
        };
        println!("  process: peak {} resident{driver}", fmt_bytes(peak));
    }
    Ok(data)
}
