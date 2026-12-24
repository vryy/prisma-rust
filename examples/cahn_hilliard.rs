//! Spinodal decomposition in the unit square: a mixture with small random
//! fluctuations separates into two phases, whose domains then coarsen.
//!
//! Solves the Cahn-Hilliard equation with backward Euler and Newton's method
//! with line search. The time step follows how fast the solution changes and how
//! easily Newton converges. A step is repeated with half the size if Newton
//! fails, if `c` changes too much, or if the free energy, which can only fall,
//! rises.
//!
//! Run: `cargo run --release --example cahn_hilliard [nx ny] [--shape <name>]
//! [--mean <c>] [--end <t>] [--dt <first step>] [--f64] [--cpu] [--no-line-search]`
//!
//! `--shape` is `q4` (default), `q8` or `q9`. `--mean` is the mean concentration
//! between -1 and 1: 0 (default) gives a labyrinth, 0.4 droplets. Without a GPU
//! the CPU assembles; `--cpu` forces that.
//!
//! Writes `target/cahn_hilliard/ch_*.vtk`, which ParaView opens as a series, and
//! `history.csv`.

use prisma::cahn_hilliard::CahnHilliard;
use prisma::elements::{CahnHilliardPlugin, Shape};
use prisma::gpu::{GpuContext, Precision};
use prisma::*;
use std::io::Write;
use std::time::Instant;

/// Largest change of `c` at a node aimed at in a time step. Steps with more than
/// twice as much are repeated.
const CHANGE: f64 = 0.15;
/// Width of an interface, `sqrt(2 kappa / W)`, for `W = 1`.
const INTERFACE: f64 = 0.015;
const NOISE: f64 = 0.05;

struct Args {
    cells: [usize; 2],
    shape: Shape,
    mean: f64,
    end: f64,
    dt: Option<f64>,
    f64: bool,
    cpu: bool,
    line_search: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        cells: [0; 2],
        shape: Shape::Q4,
        mean: 0.0,
        end: 0.1,
        dt: None,
        f64: false,
        cpu: false,
        line_search: true,
    };
    let mut cells = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        let number = |v: String| v.parse::<f64>().map_err(|_| format!("{v}: not a number"));
        match arg.as_str() {
            "--shape" => {
                a.shape = match value()?.as_str() {
                    "q4" => Shape::Q4,
                    "q8" => Shape::Q8,
                    "q9" => Shape::Q9,
                    s => return Err(format!("unknown shape {s}")),
                }
            }
            "--mean" => a.mean = number(value()?)?,
            "--end" => a.end = number(value()?)?,
            "--dt" => a.dt = Some(number(value()?)?),
            "--f64" => a.f64 = true,
            "--cpu" => a.cpu = true,
            "--no-line-search" => a.line_search = false,
            _ => match arg.parse() {
                Ok(n) if n > 0 => cells.push(n),
                _ => return Err(format!("unknown argument {arg}")),
            },
        }
    }
    a.cells = match cells[..] {
        [] if a.shape == Shape::Q4 => [128; 2],
        [] => [64; 2], // the same number of nodes per length
        [nx, ny] => [nx, ny],
        _ => return Err("give both nx and ny".into()),
    };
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

fn main() -> Result<()> {
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let [nx, ny] = args.cells;

    let kernel = format!("{}_cahn_hilliard", args.shape.name());
    let (coords, conn) = mesh_gen::box_mesh(args.shape, [nx, ny, 0], [1.0; 3]);
    let mut data = GlobalData::new(2, 2, coords)?;
    data.add_block("alloy", args.shape.num_nodes(), &conn, &[&kernel])?;
    let mut plugins = PluginManager::new();
    plugins.add(CahnHilliardPlugin::new(args.shape)?)?;
    plugins.setup(&mut data)?;
    data.field_mut("gradient_energy")?
        .fill(0.5 * INTERFACE * INTERFACE);

    let ctx = match args.cpu {
        true => None,
        false => GpuContext::new()
            .inspect_err(|e| println!("warning   : {e}; using the CPU"))
            .ok(),
    };
    let precision = match args.f64 {
        true => Precision::F64,
        false => Precision::F32,
    };
    match &ctx {
        Some(ctx) => println!("device    : {}  [{precision:?}]", ctx.describe()),
        None => println!("device    : CPU  [F64]"),
    }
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

    let dir = std::path::Path::new("target/cahn_hilliard");
    let io_error = |e: std::io::Error| Error::Input(format!("{}: {e}", dir.display()));
    std::fs::create_dir_all(dir).map_err(io_error)?;
    let mut history = std::fs::File::create(dir.join("history.csv")).map_err(io_error)?;
    writeln!(history, "t,dt,energy,mass,newton,gmres,backtracks").map_err(io_error)?;

    let timer = Instant::now();
    let mass = ch.concentration_integral();
    let mut dt = args.dt.unwrap_or(0.25 * ch.unique_time_step());
    let (mut t, mut steps, mut rejected, mut frame) = (0.0, 0, 0, 0);
    let (mut newton, mut gmres, mut backtracks) = (0, 0, 0);
    let mut next_frame = ch.unique_time_step();
    ch.write_vtk(dir.join("ch_000.vtk"))?;
    println!("\n   step         t        dt  Newton  GMRES  shortened     energy  mass change");
    while t < args.end * (1.0 - 1e-9) {
        // do not leave a tiny last step
        let left = args.end - t;
        dt = match left / dt {
            r if r <= 1.0 => left,
            r if r < 2.0 => 0.5 * left,
            _ => dt,
        };
        let before = (ch.free_energy(), ch.data().clone());
        let why = match ch.step(dt) {
            Err(e) => e.to_string(),
            Ok(s) if s.max_change > 2.0 * CHANGE => format!("c changes by {:.2}", s.max_change),
            Ok(_) if ch.free_energy() > before.0 * (1.0 + 1e-6) => "the energy rises".into(),
            Ok(s) => {
                t += dt;
                steps += 1;
                let n = &s.newton;
                newton += n.iterations;
                gmres += n.linear_iterations;
                backtracks += n.backtracks;
                let (energy, m) = (ch.free_energy(), ch.concentration_integral());
                let line = format!(
                    "{steps:7}  {t:8.2e}  {dt:8.2e}  {:6}  {:5}  {:9}  {energy:9.6}  {:11.1e}",
                    n.iterations,
                    n.linear_iterations,
                    n.backtracks,
                    m - mass
                );
                writeln!(
                    history,
                    "{t},{dt},{energy},{m},{},{},{}",
                    n.iterations, n.linear_iterations, n.backtracks
                )
                .map_err(io_error)?;
                if t >= next_frame || t >= args.end * (1.0 - 1e-9) {
                    frame += 1;
                    ch.write_vtk(dir.join(format!("ch_{frame:03}.vtk")))?;
                    println!("{line}  -> ch_{frame:03}.vtk");
                    while next_frame <= t {
                        next_frame *= 1.5;
                    }
                }
                // smooth control of the change, slower if Newton has to work
                let limit = if n.iterations <= 5 { 1.5 } else { 0.8 };
                dt *= (0.9 * CHANGE / s.max_change).clamp(0.5, limit);
                continue;
            }
        };
        rejected += 1;
        println!(
            "         {:8.2e}  {dt:8.2e}  {why}: retry with half the step",
            t + dt
        );
        *ch.data_mut() = before.1;
        dt *= 0.5;
        if dt < 1e-6 * ch.unique_time_step() {
            return Err(Error::Solver("the time step became too small".into()));
        }
    }
    println!(
        "\n{steps} steps ({rejected} rejected), {newton} Newton and {gmres} GMRES iterations, \
         {backtracks} steps shortened, {:.1} s",
        timer.elapsed().as_secs_f64()
    );
    let c = ch.concentration();
    let (lo, hi) = (c.iter()).fold((f64::MAX, f64::MIN), |(l, h), &c| (l.min(c), h.max(c)));
    println!("c from {lo:.3} to {hi:.3}; results in {}", dir.display());
    Ok(())
}
