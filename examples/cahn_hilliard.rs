//! Spinodal decomposition in the unit square or cube: a mixture with small random
//! fluctuations separates into two phases, whose domains then coarsen.
//!
//! Solves the Cahn-Hilliard equation with backward Euler and Newton's method
//! with line search. The time step follows how fast the solution changes and how
//! easily Newton converges. A step is repeated with half the size if Newton
//! fails, if `c` changes too much, or if the free energy, which can only fall,
//! rises.
//!
//! Run: `cargo run --release --example cahn_hilliard -- [--cells <nx> <ny> [<nz>]] [--dim <2|3>]
//! [--shape <name>] [--mean <c>] [--interface <width>] [--end <t>]
//! [--dt <first step>] [--f32 | --f64] [--cpu] [--no-line-search] [--verbose]
//! [--out <folder>] [--vtk]`
//!
//! | `--dim` | `--shape` | `--cells` | `--interface` | `--end` |
//! |---|---|---|---|---|
//! | 2 (default) | `q4`, `q8`, `q9`, `t3`, `t6` | 128x128 | 0.015 | 0.1 |
//! | 3 | `h8`, `h20`, `h27` | 32x32x32 | 0.06 | 0.5 |
//!
//! The first shape and the numbers are the defaults; `t3` and `t6` have two triangles in each
//! cell, and quadratic shapes use half as many cells. `--interface` is the width `sqrt(2 kappa / W)`. Keep it at about two
//! elements or more: in 3-D it is wider by default because the mesh is coarser. All
//! times are proportional to its square.
//!
//! `--mean` is the mean concentration
//! between -1 and 1: 0 (default) gives a labyrinth, 0.4 droplets. Without a GPU
//! the CPU assembles; `--cpu` forces that. The GPU uses f32 (`--f32`), or with `--f64` f64.
//!
//! # Energy
//!
//! The free energy measures how far the mixture is from its separated state:
//!
//! ```text
//! E = integral  W/4 (c^2 - 1)^2  +  kappa/2 |grad c|^2
//!               mixing              interfaces
//! ```
//!
//! The first term is zero in the pure phases `c = -1` and `c = 1` and largest
//! where they are fully mixed, `c = 0`. The second makes every interface cost
//! energy. The equation moves material so that `E` falls, while the total amount
//! of each phase, `integral c`, stays the same. In the default run in 2-D:
//!
//! * **Start:** `E = 0.25`, almost fully mixed (`W/4` times the area).
//! * **Separation**, until about `t = 0.005`: `c` moves towards -1 and 1, and `E`
//!   falls quickly to 0.18.
//! * **Coarsening:** domains merge or vanish, which shortens the interfaces. Nearly
//!   all energy is now in them, `sqrt(8 kappa W) / 3 = 0.01` per unit length, so
//!   `E = 0.074` at `t = 0.1` means a total length of about 7. This gets ever slower,
//!   because material has to diffuse further between larger domains. In 3-D the energy
//!   is in the area of the interfaces, 0.04 per unit area with the default width.
//!
//! This also checks the solution: `E` must never rise, and `mass change`, the
//! change of `integral c`, must stay zero up to round-off and the tolerance of the
//! solver.
//!
//! # Line search
//!
//! Every Newton iteration first tries the full step. If that does not lower the
//! residual `|R|` enough, the line search shortens the step until it does; each
//! shortening is a backtrack. If no step helps, the time step fails and is
//! repeated with half the size.
//!
//! In the default runs there are no backtracks. The line search is on, but the time
//! steps are so small that the last state is a good initial guess, and all full
//! steps are accepted. To see it act, use `32 32 --cpu --end 1` (about a minute),
//! where some time steps are too large.
//!
//! # Output
//!
//! The table has a line for every time step that writes a file, needs the line
//! search or is rejected, so step numbers are skipped. `backtracks` counts how
//! often a Newton step was shortened, and `shortest` is the shortest step taken, 1
//! being a full one. Where the line search acted, every Newton iteration is listed.
//! `--verbose` lists all time steps and iterations.
//!
//! `--vtk` requests VTK output files (`output/cahn_hilliard/ch_*.vtk`) and removal of any
//! from earlier runs. Without it, no VTK files are written; `history.csv` is still produced.

#[path = "common/host.rs"]
mod host;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/precision.rs"]
mod precision;

use prisma::cahn_hilliard::CahnHilliard;
use prisma::elements::{CahnHilliardPlugin, Shape};
use prisma::memory::{fmt_bytes, process_rss};
use prisma::newton::NewtonStats;
use prisma::{MemSpace, *};
use std::io::Write;
use std::time::Instant;

/// Largest change of `c` at a node aimed at in a time step. Steps with more than
/// twice as much are repeated.
const CHANGE: f64 = 0.15;
const NOISE: f64 = 0.05;

struct Args {
    cells: [usize; 3],
    shape: Shape,
    mean: f64,
    /// Width of an interface, `sqrt(2 kappa / W)`, with `W = 1`.
    interface: f64,
    end: f64,
    dt: Option<f64>,
    out: std::path::PathBuf,
    cpu: bool,
    line_search: bool,
    verbose: bool,
    vtk: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        cells: [0; 3],
        shape: Shape::Q4,
        mean: 0.0,
        interface: 0.0,
        end: 0.0,
        dt: None,
        out: "output/cahn_hilliard".into(),
        cpu: false,
        line_search: true,
        verbose: false,
        vtk: false,
    };
    let mut cells = Vec::new();
    let (mut dim, mut shape, mut interface, mut end) = (None, None, None, None);
    let mut args = std::env::args().skip(1).peekable();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        let number = |v: String| v.parse::<f64>().map_err(|_| format!("{v}: not a number"));
        match arg.as_str() {
            "--dim" => {
                dim = match value()?.as_str() {
                    "2" => Some(2),
                    "3" => Some(3),
                    s => return Err(format!("--dim is 2 or 3, not {s}")),
                }
            }
            "--shape" => {
                let name = value()?;
                let mut all = Shape::ALL.into_iter();
                let found = all.find(|s| s.name() == name);
                shape = Some(found.ok_or(format!("unknown shape {name}"))?);
            }
            "--cells" => cells = mesh_args::counts(&arg, &mut args)?,
            "--interface" => interface = Some(number(value()?)?),
            "--mean" => a.mean = number(value()?)?,
            "--end" => end = Some(number(value()?)?),
            "--dt" => a.dt = Some(number(value()?)?),
            "--out" => a.out = value()?.into(),
            flag if precision::FLAGS.contains(&flag) => _ = precision::wanted()?,
            "--cpu" => a.cpu = true,
            "--no-line-search" => a.line_search = false,
            "--verbose" => a.verbose = true,
            "--vtk" => a.vtk = true,
            _ => return Err(mesh_args::unknown(&arg, "--cells <nx> <ny> [<nz>]")),
        }
    }
    let dim = dim.or(shape.map(Shape::dim)).unwrap_or(2);
    a.shape = shape.unwrap_or(if dim == 2 { Shape::Q4 } else { Shape::H8 });
    if a.shape.dim() != dim {
        return Err(format!("{} is not a {dim}-D shape", a.shape.name()));
    }
    // 3-D is coarser, with wider interfaces to match
    let (n, width, time) = if dim == 2 {
        (128, 0.015, 0.1)
    } else {
        (32, 0.06, 0.5)
    };
    // the same number of nodes per length
    let n = if a.shape.is_quadratic() { n / 2 } else { n };
    a.cells = match cells[..] {
        [] if dim == 2 => [n, n, 0],
        [] => [n; 3],
        [nx, ny] if dim == 2 => [nx, ny, 0],
        [nx, ny, nz] if dim == 3 => [nx, ny, nz],
        _ => return Err(format!("--cells needs {dim} numbers in {dim}-D")),
    };
    a.interface = interface.unwrap_or(width);
    if a.interface.is_nan() || a.interface <= 0.0 {
        return Err("--interface must be positive".into());
    }
    a.end = end.unwrap_or(time);
    Ok(a)
}

/// Uniform random number in [-1, 1) from a position (SplitMix64), the same on
/// every machine.
fn noise(x: &[f64]) -> f64 {
    let mut z = x.iter().fold(0x9e37_79b9_7f4a_7c15u64, |h, x| {
        let mut z = h ^ x.to_bits();
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    });
    z >>= 11;
    z as f64 / (1u64 << 52) as f64 - 1.0
}

/// Residual and step length of every Newton iteration of a time step.
fn print_newton(s: &NewtonStats) {
    for (i, step) in s.steps.iter().enumerate() {
        let (r0, r1) = (s.residuals[i], s.residuals[i + 1]);
        let how = if *step < 1.0 { "shortened" } else { "full" };
        println!(
            "           Newton {:2}: |R| {r0:.1e} -> {r1:.1e}, step length {step:.3} ({how})",
            i + 1
        );
    }
    if s.iterations > s.steps.len() {
        println!("           Newton {:2}: no step taken", s.iterations);
    }
}

#[path = "common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "Spinodal decomposition in the unit square or cube: a mixture with small random fluctuations separates into two phases, whose domains then coarsen.",
        "[--cells <nx> <ny> [<nz>]] [--dim <2|3>] [--shape <name>] [--mean <c>]
         [--interface <width>] [--end <t>] [--dt <first step>] [--f32 | --f64] [--cpu]
         [--no-line-search] [--verbose] [--out <folder>] [--vtk]",
    ) {
        return Ok(());
    }
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });

    let kernel = format!("{}_cahn_hilliard", args.shape.name());
    let (coords, conn) = mesh_gen::box_mesh(args.shape, args.cells, [1.0; 3]);
    let mut data = GlobalData::new(args.shape.dim(), 2, coords)?;
    data.add_block("alloy", args.shape.num_nodes(), &conn, &[&kernel])?;
    let mut plugins = PluginManager::new();
    plugins.add(CahnHilliardPlugin::new(args.shape)?)?;
    plugins.setup(&mut data)?;
    data.field_mut("gradient_energy")?
        .fill(0.5 * args.interface * args.interface);

    let (ctx, precision) = precision::device(args.cpu, precision::Default::F32)?;
    match &ctx {
        Some(ctx) => println!("device    : {}  [{precision:?}]", ctx.describe()),
        None => println!("device    : CPU  [F64]"),
    }
    host::print(10);
    println!(
        "model     : {kernel}, {} elems, {} dofs",
        data.num_elements(),
        data.num_dofs()
    );
    let mut ch = CahnHilliard::new(data, plugins, ctx.as_ref().map(|c| (c, precision)))?;
    ch.newton.line_search = args.line_search;
    ch.newton.max_iter = 12;
    ch.set_concentration(|x| args.mean + NOISE * noise(x))?;
    println!(
        "solver    : backward Euler, Newton {} line search, GMRES with AMG block preconditioner",
        if args.line_search { "with" } else { "without" }
    );

    let dir = &args.out;
    let io_error = |e: std::io::Error| Error::Input(format!("{}: {e}", dir.display()));
    std::fs::create_dir_all(dir).map_err(io_error)?;
    if args.vtk {
        // files of a longer earlier run would continue the series of this one
        for entry in std::fs::read_dir(dir).map_err(io_error)? {
            let path = entry.map_err(io_error)?.path();
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let number = (name.strip_prefix("ch_")).and_then(|n| n.strip_suffix(".vtk"));
            if number.is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit())) {
                std::fs::remove_file(&path).map_err(io_error)?;
            }
        }
    }
    let mut history = std::fs::File::create(dir.join("history.csv")).map_err(io_error)?;
    writeln!(
        history,
        "t,dt,energy,mass,newton,gmres,backtracks,shortest_step"
    )
    .map_err(io_error)?;

    let timer = Instant::now();
    let mass = ch.concentration_integral();
    let mut dt = args.dt.unwrap_or(0.25 * ch.unique_time_step());
    let (mut t, mut steps, mut rejected, mut frame) = (0.0, 0, 0, 0);
    let (mut newton, mut gmres) = (0, 0);
    // of the line search, in all time steps and in the rejected ones
    let (mut taken, mut full, mut backtracks, mut in_rejected) = (0, 0, 0, 0);
    let mut next_frame = ch.unique_time_step();
    if args.vtk {
        ch.write_vtk(dir.join("ch_000.vtk"))?;
    }
    println!(
        "\n   step         t        dt  Newton  GMRES  backtracks  shortest     energy  mass change"
    );
    while t < args.end * (1.0 - 1e-9) {
        // do not leave a tiny last step
        let left = args.end - t;
        dt = match left / dt {
            r if r <= 1.0 => left,
            r if r < 2.0 => 0.5 * left,
            _ => dt,
        };
        let before = (ch.free_energy(), ch.data().clone());
        let result = ch.step(dt);
        let search = ch.last_newton().clone();
        taken += search.steps.len();
        full += search.steps.iter().filter(|s| **s == 1.0).count();
        backtracks += search.backtracks;
        let details = args.verbose || search.backtracks > 0;
        let why = match result {
            Err(e) => e.to_string(),
            Ok(s) if s.max_change > 2.0 * CHANGE => format!("c changes by {:.2}", s.max_change),
            Ok(_) if ch.free_energy() > before.0 * (1.0 + 1e-6) => "the energy rises".into(),
            Ok(s) => {
                t += dt;
                steps += 1;
                let n = &s.newton;
                newton += n.iterations;
                gmres += n.linear_iterations;
                let shortest = n.steps.iter().fold(1.0, |m: f64, s| m.min(*s));
                let (energy, m) = (ch.free_energy(), ch.concentration_integral());
                let line = format!(
                    "{steps:7}  {t:8.2e}  {dt:8.2e}  {:6}  {:5}  {:10}  {shortest:8.3}  {energy:9.6}  {:11.1e}",
                    n.iterations,
                    n.linear_iterations,
                    n.backtracks,
                    m - mass
                );
                writeln!(
                    history,
                    "{t},{dt},{energy},{m},{},{},{},{shortest}",
                    n.iterations, n.linear_iterations, n.backtracks
                )
                .map_err(io_error)?;
                let mut wrote_vtk = false;
                if t >= next_frame || t >= args.end * (1.0 - 1e-9) {
                    frame += 1;
                    while next_frame <= t {
                        next_frame *= 1.5;
                    }
                    if args.vtk {
                        ch.write_vtk(dir.join(format!("ch_{frame:03}.vtk")))?;
                        wrote_vtk = true;
                    }
                }
                println!(
                    "{line}{}",
                    if wrote_vtk {
                        format!("  -> ch_{frame:03}.vtk")
                    } else {
                        String::new()
                    }
                );
                if details {
                    print_newton(n);
                }
                // smooth control of the change, slower if Newton has to work
                let limit = if n.iterations <= 5 { 1.5 } else { 0.8 };
                dt *= (0.9 * CHANGE / s.max_change).clamp(0.5, limit);
                continue;
            }
        };
        rejected += 1;
        in_rejected += search.backtracks;
        println!(
            "         {:8.2e}  {dt:8.2e}  {why}: retry with half the step",
            t + dt
        );
        if details {
            print_newton(&search);
        }
        *ch.data_mut() = before.1;
        dt *= 0.5;
        if dt < 1e-6 * ch.unique_time_step() {
            return Err(Error::Solver("the time step became too small".into()));
        }
    }
    println!(
        "\n{steps} steps ({rejected} rejected), {newton} Newton and {gmres} GMRES iterations, \
         {:.1} s",
        timer.elapsed().as_secs_f64()
    );
    println!(
        "line search {}: {full} of {taken} Newton steps taken in full, {backtracks} backtracks \
         ({in_rejected} in rejected time steps)",
        if args.line_search { "on" } else { "off" }
    );
    // ---- solver summary (always printed) ----
    let n = ch.last_newton();
    println!("\n=== solver summary ===");
    println!(
        "final Newton iteration: {iters} iterations, {li} GMRES total, residual {res:.2e}",
        iters = n.iterations,
        li = n.linear_iterations,
        res = n.residuals.last().copied().unwrap_or(f64::INFINITY)
    );
    if !n.steps.is_empty() {
        println!(
            "  step lengths: {} shortest {:.3}",
            n.steps.len(),
            n.steps.iter().fold(f64::INFINITY, |m, &s| f64::min(m, s))
        );
    }

    // ---- AMG summary (always printed) ----
    let amg_reports = ch.amg_report();
    if amg_reports.iter().any(|r| r.is_some()) {
        let setups = n.linear_iterations;
        println!("\nAMG       : {setups} linear solves completed. The last operators:");
        for (idx, opt) in amg_reports.iter().enumerate() {
            if let Some(report) = opt {
                print!("  operator {}:\n", idx + 1);
                for line in report.lines() {
                    println!("    {line}");
                }
            }
        }
    }

    // ---- memory footprint (always printed) ----
    let _ne = ch.data().num_elements();
    let _ndof = ch.data().num_dofs();
    let reports = vec![ch.data().memory_report(), ch.gpu_memory_report()];
    println!("\n================ memory footprint ================");
    for report in &reports {
        println!("{report}");
    }
    for (space, name) in [(MemSpace::Host, "host"), (MemSpace::Device, "GPU")] {
        let total: usize = reports.iter().map(|r| r.total(space)).sum();
        if total > 0 {
            println!("  {name}      {}", fmt_bytes(total));
        }
    }
    if let Some((rss, peak)) = process_rss() {
        println!(
            "  process   {} now, {} at most",
            fmt_bytes(rss),
            fmt_bytes(peak)
        );
    }
    // ---- final output (always printed) ----
    let c = ch.concentration();
    let (lo, hi) = (c.iter()).fold((f64::MAX, f64::MIN), |(l, h), &c| (l.min(c), h.max(c)));
    println!("c from {lo:.3} to {hi:.3}; results in {}", dir.display());
    Ok(())
}
