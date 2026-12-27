//! Ironing: a stiff cylindrical die is pressed deep into a soft elastic slab and then slides
//! along it, both with large strain. Contact is solved with the mortar method, free of
//! friction, or with Coulomb friction with `--friction <mu>`.
//!
//! ```text
//!       z     pressed down by 1.4, then moved along x by 4
//!       |
//!     +-+-------+
//!      \       /    die: radius 3, 5.2 long along y       E = 1000, nu = 0.3
//!   +---`-._.-'---------+
//!   |                   |  slab: 9 x 4 x 3 (x, y, z)     E = 1,    nu = 0.3
//!   +-------------------+
//!    ///////////////////
//! ```
//!
//! This is the ironing problem of Puso and Laursen (2004). **Its dimensions, materials and
//! distances are written from memory and have not been compared with the paper**, nor
//! whether the die is solid there, as it is here. They are the constants at the top of the
//! code. There are no
//! units; where the output says mm, it means the unit of length.
//!
//! Both bodies are neo-Hookean in the updated Lagrangian formulation. The bottom of the slab
//! is clamped, and the flat top of the die moves as given. The plane `y = 0` is a symmetry
//! plane, so one half of both bodies is meshed. The meshes do not match. Forces are those of
//! the whole die.
//!
//! Run: `cargo run --release --example ironing [refinement] [--friction <mu>]
//! [--press <distance>] [--slide <distance>] [--steps <pressing> <sliding>]
//! [--shape h8|t4] [--out <folder>] [--cpu]`
//!
//! * `refinement` (default 1) multiplies the number of elements in each direction.
//! * `--friction <mu>` turns friction on. Without it, or with 0, there is none.
//! * `--steps <pressing> <sliding>`: number of load steps of each part (default 7 20). A step
//!   that does not converge is cut into halves.
//! * `--shape`: hexahedra (default) or tetrahedra.
//!
//! The slab is the slave surface, as the softer body with the finer mesh. Assembly and
//! linear solver run on the GPU in f64. Without a GPU that has f64, or with `--cpu`, the CPU
//! does both.
//!
//! # What to expect
//!
//! * **Without friction** the way there and back is the same, and the slab is symmetric. So
//!   `P` is symmetric about the middle of the way and `Q` antisymmetric: the die is pushed
//!   out towards the nearer end of the slab. The example prints how well this holds.
//! * **With friction** `Q` rises until the whole contact slips. `Q / P` then is not exactly
//!   `mu`, because the surface is far from level.
//!
//! # Output
//!
//! Every step prints its Newton iterations. In `target/ironing`:
//!
//! * `ironing_*.vtk`: both bodies after every step with all fields, among them
//!   `contact_pressure`, `contact_friction`, `contact_status` (1 stick, 2 slip) and
//!   `von_mises`, a series for ParaView;
//! * `forces.csv`: the table at the end, with the forces over the way of the die.

use prisma::contact::{Contact, ContactOptions, ContactStats, Surface};
use prisma::elements::{Shape, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::NeoHookean;
use prisma::memory::{MemSpace, fmt_bytes, process_rss};
use prisma::plugins::VonMisesPlugin;
use prisma::statics::LineSearch;
use prisma::*;
use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

#[path = "common/hertz.rs"]
mod hertz;
use hertz::{explain_newton, print_newton};

// The problem, from memory; see above.
/// `[E, nu]`
const DIE: [f64; 2] = [1000.0, 0.3];
const SLAB: [f64; 2] = [1.0, 0.3];
const RADIUS: f64 = 3.0;
/// Along y.
const DIE_LENGTH: f64 = 5.2;
/// Along x, y and z.
const SLAB_SIZE: [f64; 3] = [9.0, 4.0, 3.0];
const PRESS: f64 = 1.4;
const SLIDE: f64 = 4.0;

struct Args {
    refinement: f64,
    shape: Shape,
    friction: f64,
    press: f64,
    slide: f64,
    /// For pressing and for sliding.
    steps: [usize; 2],
    out: std::path::PathBuf,
    cpu: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        refinement: 1.0,
        shape: Shape::H8,
        friction: 0.0,
        press: PRESS,
        slide: SLIDE,
        steps: [7, 20],
        out: "target/ironing".into(),
        cpu: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        let number = |v: String| match v.parse::<f64>() {
            Ok(x) if x > 0.0 && x.is_finite() => Ok(x),
            _ => Err(format!("{v}: not a positive number")),
        };
        match arg.as_str() {
            "--friction" => {
                let v = value()?;
                a.friction = match v.parse::<f64>() {
                    Ok(mu) if (0.0..=1.0).contains(&mu) => mu,
                    _ => return Err(format!("--friction {v}: must be from 0 to 1")),
                }
            }
            "--press" => a.press = number(value()?)?,
            "--slide" => a.slide = number(value()?)?,
            "--steps" => {
                for n in &mut a.steps {
                    let count = args.next().and_then(|v| v.parse().ok());
                    *n = count.filter(|n| *n > 0).ok_or(
                        "--steps needs two whole numbers above 0: steps for pressing and for \
                         sliding, such as --steps 7 20",
                    )?;
                }
            }
            "--shape" => {
                a.shape = match value()?.to_lowercase().as_str() {
                    "h8" => Shape::H8,
                    "t4" => Shape::T4,
                    v => return Err(format!("--shape {v}: must be h8 or t4")),
                }
            }
            "--out" => a.out = value()?.into(),
            "--cpu" => a.cpu = true,
            _ => a.refinement = number(arg)?,
        }
    }
    if a.press > 0.6 * SLAB_SIZE[2] {
        return Err(format!("--press: at most {}", 0.6 * SLAB_SIZE[2]));
    }
    if a.slide > SLAB_SIZE[0] - 2.0 {
        return Err(format!("--slide: at most {}", SLAB_SIZE[0] - 2.0));
    }
    Ok(a)
}

/// From 0 to 1, with small steps at 0 if `strength` is large.
fn grade(v: f64, strength: f64) -> f64 {
    (strength * v).sinh() / strength.sinh()
}

/// The die, touching the plane `z = 0` at `x = 0`, for `y >= 0`. In the
/// section there is a box around the axis, with blocks on the left, below and on the right
/// up to the surface. `n` are the cells on each side of the axis along x, up the sides,
/// along the radius and along the axis.
fn die(shape: Shape, n: [usize; 4]) -> (Vec<f64>, Vec<u32>) {
    let [half, side, radial, length] = n;
    let corner = std::f64::consts::FRAC_PI_4;
    // Outline of the lower half of the box, and the point of the surface that belongs to
    // it: `i` counts from the top on the left to the top on the right.
    let around = 2 * (half + side);
    let outline = |i: usize| -> [[f64; 2]; 2] {
        let (i, middle) = (i as f64, (half + side) as f64);
        let s = i - middle; // from the lowest point
        let (along, up) = (s.abs().min(half as f64), (s.abs() - half as f64).max(0.0));
        let (along, up) = (grade(along / half as f64, 0.5), up / side as f64);
        let angle = corner * (along + up) - 2.0 * corner;
        let on = [angle.cos().copysign(s), angle.sin()].map(|x| x * RADIUS);
        let on = if s == 0.0 { [0.0, -RADIUS] } else { on };
        let b = 0.45 * RADIUS;
        [[(b * along).copysign(s), -b * (1.0 - up)], on]
    };
    let mut ids = HashMap::new();
    let mut coords = Vec::new();
    let mut node = |x: [f64; 2]| {
        let key = x.map(|x| (x * 1e7).round() as i64);
        *ids.entry(key).or_insert_with(|| {
            coords.extend(x);
            coords.len() as u32 / 2 - 1
        })
    };
    let quad = [(0, 0), (1, 0), (1, 1), (0, 1)];
    let mut conn: Vec<u32> = Vec::new();
    // `j` counts from the surface to the box
    let ring = |i: usize, j: usize| {
        let ([a, b], w) = (outline(i), grade(j as f64 / radial as f64, 1.0));
        [0, 1].map(|c| b[c] + w * (a[c] - b[c]))
    };
    for i in 0..around {
        for j in 0..radial {
            conn.extend(quad.map(|(a, b)| node(ring(i + a, j + b))));
        }
    }
    let inside = |i: usize, j: usize| [outline(side + i)[0][0], outline(side - j)[0][1]];
    for i in 0..2 * half {
        for j in 0..side {
            conn.extend(quad.map(|(a, b)| node(inside(i + a, j + b))));
        }
    }
    let solid = mesh_gen::extrude_q4(&coords, &conn, length, 0.5 * DIE_LENGTH);
    let (mut coords, conn) = mesh_gen::convert(shape, solid, mesh_gen::midpoint);
    for p in coords.chunks_mut(3) {
        // turned, not mirrored, so that the elements keep their orientation
        (p[0], p[1], p[2]) = (-p[0], p[2], p[1] + RADIUS);
    }
    (coords, conn)
}

/// The slab below the plane `z = 0`, for `y >= 0`, with the way of the die from `x = 0` to
/// `slide` in its middle.
fn slab(shape: Shape, slide: f64, refinement: f64) -> (Vec<f64>, Vec<u32>) {
    let n = [27.0, 6.0, 9.0].map(|n: f64| (n * refinement).round().max(2.0) as usize);
    let [length, width, height] = SLAB_SIZE;
    let (mut coords, conn) = mesh_gen::box_mesh(shape, n, [length, 0.5 * width, height]);
    for p in coords.chunks_mut(3) {
        p[0] += 0.5 * (slide - length);
        p[2] -= height;
    }
    (coords, conn)
}

/// State after a step. Forces are those of the whole die.
struct Row {
    /// How far the top moved down and along x.
    top: [f64; 2],
    normal: f64,
    /// Force along x that moves the die.
    drag: f64,
    /// Friction along the surface relative to `mu` times the pressure.
    used: f64,
    /// Of the contact, in the deformed state.
    area: f64,
    peak: f64,
    stats: ContactStats,
}

fn evaluate(contact: &Contact, top: [f64; 2], mu: f64, stats: ContactStats) -> Row {
    let [x, _, z] = contact.force().map(|f| 2.0 * f);
    let (mut friction, mut bound, mut area, mut peak) = (0.0, 0.0, 0.0, 0.0f64);
    for (a, s) in contact.nodes().iter().enumerate() {
        let (t, p) = (contact.traction()[a], contact.pressure()[a]);
        friction += s.area * t.iter().map(|t| t * t).sum::<f64>().sqrt();
        bound += s.area * mu * p;
        peak = peak.max(p);
        if contact.status()[a].closed() {
            area += 2.0 * s.area;
        }
    }
    Row {
        top,
        normal: z.abs(),
        drag: -x, // the slab is the slave, and holds the die back
        used: if bound > 0.0 { friction / bound } else { 0.0 },
        area,
        peak,
        stats,
    }
}

/// Compute the stress and write all fields.
fn write_step(
    data: &mut GlobalData,
    plugins: &PluginManager,
    asm: Option<&GpuAssembler>,
    dir: &std::path::Path,
    step: usize,
) -> Result<()> {
    match asm {
        Some(asm) => {
            asm.run_stage(Stage::PostProcess);
            asm.download_field(data, "stress")?;
            asm.download_field(data, "von_mises")?;
        }
        None => {
            cpu::run_stage(data, plugins, Stage::PostProcess)?;
        }
    }
    io::write_vtk(data, dir.join(format!("ironing_{step:03}.vtk")))
        .map_err(|e| Error::Input(e.to_string()))
}

fn main() -> Result<()> {
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let io_error = |e: std::io::Error| Error::Input(e.to_string());
    let timer = Instant::now();
    let (shape, mu) = (args.shape, args.friction);

    // Two meshes that do not match
    let cells = |n: f64| (n * args.refinement).round().max(2.0) as usize;
    let (mut coords, lower) = slab(shape, args.slide, args.refinement);
    let (above, upper) = die(shape, [cells(8.0), cells(4.0), cells(4.0), cells(5.0)]);
    let first = (coords.len() / 3) as u32;
    coords.extend(above);
    let upper: Vec<u32> = upper.iter().map(|n| n + first).collect();

    let mut data = GlobalData::new(3, 3, coords)?;
    let solid = SolidPlugin::with_kinematics(shape, UpdatedLagrangian, NeoHookean::Spatial)?;
    let kernels = [solid.name().to_string(), "von_mises".to_string()];
    let kernels = kernels.each_ref().map(String::as_str);
    let slab = data.add_block("slab", shape.num_nodes(), &lower, &kernels)?;
    let die = data.add_block("die", shape.num_nodes(), &upper, &kernels)?;
    let mut plugins = PluginManager::new();
    plugins.add(solid)?.add(VonMisesPlugin)?;
    plugins.setup(&mut data)?;
    for (elements, material) in [(&slab, SLAB), (&die, DIE)] {
        for (name, value) in ["youngs_modulus", "poisson_ratio"]
            .into_iter()
            .zip(material)
        {
            let field = data.field_mut(name)?;
            elements.clone().for_each(|e| field.set(e, 0, value));
        }
    }

    // Only the lower part of the die can touch the slab.
    let flat = Surface::boundary(&data, slab, |x| x[2].abs() < 1e-9)?;
    let curved = Surface::boundary(&data, die.clone(), |x| {
        (x[0].hypot(x[2] - RADIUS) - RADIUS).abs() < 1e-6 && x[2] < 0.8 * RADIUS
    })?;
    let top = Surface::boundary(&data, die, |x| x[2] > RADIUS * (1.0 - 1e-9))?;
    let mut fixed = Vec::new();
    for node in 0..data.num_nodes() {
        let x = data.coords().entity(node);
        let bottom = x[2] < -SLAB_SIZE[2] * (1.0 - 1e-9);
        let held = (0..3).filter(|&c| bottom || (c == 1 && x[1].abs() < 1e-9));
        fixed.extend(held.map(|c| (data.dof(node, c), 0.0)));
    }
    // The flat top moves down and along x.
    let top: Vec<usize> = (top.nodal_areas(&data).iter())
        .map(|a| a.0 as usize)
        .collect();
    let supports = fixed.len();
    fixed.extend(top.iter().map(|&n| (data.dof(n, 2), 0.0)));
    let sideways = fixed.len();
    fixed.extend(top.iter().map(|&n| (data.dof(n, 0), 0.0)));

    // Contact, before the assembler is created, because it adds fields
    let reach = 1.0 + args.press;
    let mut contact = Contact::new(&mut data, &flat, &curved, &fixed, reach)?;
    if mu > 0.0 {
        contact = contact.friction(mu);
    }

    let ctx = match args.cpu {
        true => None,
        false => match GpuContext::new() {
            Ok(ctx) if ctx.supports_f64() => Some(ctx),
            Ok(ctx) => {
                println!("warning   : no f64 on {}; using the CPU", ctx.describe());
                None
            }
            Err(e) => {
                println!("warning   : {e}; using the CPU");
                None
            }
        },
    };
    let asm = match &ctx {
        Some(ctx) => Some(GpuAssembler::with_precision(
            ctx,
            &data,
            &plugins,
            Precision::F64,
        )?),
        None => None,
    };
    let mut contact = contact.gpu(ctx.as_ref().zip(asm.as_ref()));

    match &ctx {
        Some(ctx) => println!("device    : {}, f64", ctx.describe()),
        None => println!(
            "device    : CPU, {} threads",
            std::thread::available_parallelism().map_or(1, |n| n.get())
        ),
    }
    println!(
        "mesh      : {}, {} elements, {} nodes, {} dofs",
        shape.name(),
        data.num_elements(),
        data.num_nodes(),
        data.num_dofs()
    );
    println!(
        "contact   : {} facets of the slab on {} of the die, {}",
        flat.num_facets(),
        curved.num_facets(),
        match mu > 0.0 {
            true => format!("friction {mu}"),
            false => "no friction (--friction <mu> turns it on)".into(),
        }
    );

    let dir = &args.out;
    std::fs::create_dir_all(dir).map_err(io_error)?;
    let opts = ContactOptions {
        tol: 1e-6,
        // With friction convergence is linear, and slow on fine meshes when the last nodes
        // begin to slip.
        max_iter: 200,
        // A step that goes too far is cut into halves instead.
        line_search: LineSearch::Never,
        ..Default::default()
    };
    let [press_steps, slide_steps] = args.steps;
    let all = press_steps + slide_steps;
    let mut rows: Vec<Row> = Vec::new();
    let (mut at, mut cuts) = ([0.0; 2], 0);
    explain_newton();
    for step in 1..=all {
        let share = |i: usize, n: usize| i.min(n) as f64 / n as f64;
        let goal = [
            args.press * share(step, press_steps),
            args.slide * share(step.saturating_sub(press_steps), slide_steps),
        ];
        let start = at;
        // parts of the step that are done, and to be done next
        let (mut done, mut part) = (0.0, 1.0);
        let mut total = ContactStats::default();
        while done < 1.0 {
            let next = [0, 1].map(|i| start[i] + (done + part) * (goal[i] - start[i]));
            (fixed[supports..sideways].iter_mut()).for_each(|f| f.1 = -next[0]);
            (fixed[sideways..].iter_mut()).for_each(|f| f.1 = next[1]);
            let result = contact.solve(&mut data, &plugins, &fixed, &opts);
            let title = format!(
                "Step {step} of {all}: down {:.4}, along {:.4}",
                next[0], next[1]
            );
            print_newton(&title, contact.log(), &result);
            match result {
                Ok(stats) => {
                    done += part;
                    at = next;
                    total.iterations += stats.iterations;
                    total.linear_iterations += stats.linear_iterations;
                    total.assembly_seconds += stats.assembly_seconds;
                    total.setup_seconds += stats.setup_seconds;
                    total.solve_seconds += stats.solve_seconds;
                    total.dissipated += stats.dissipated;
                    (total.active, total.stick) = (stats.active, stats.stick);
                    total.residual = stats.residual;
                }
                Err(e) if part < 0.1 => return Err(e),
                Err(_) => {
                    part *= 0.5;
                    cuts += 1;
                    println!("   again with half of the step");
                }
            }
        }
        let row = evaluate(&contact, goal, mu, total);
        println!(
            "   P = {:.4}, Q = {:.4}",
            row.normal,
            clean(row.drag, row.normal)
        );
        rows.push(row);
        write_step(&mut data, &plugins, asm.as_ref(), dir, step)?;
    }

    println!(
        "\n   step    down   slide         P         Q    Q / P  slip limit    area  largest p   \
         stick  slip  solves   PCG"
    );
    let mut table = std::fs::File::create(dir.join("forces.csv")).map_err(io_error)?;
    writeln!(
        table,
        "step,down,slide,P,Q,slip_limit,area,largest_pressure,stick,slip,dissipated"
    )
    .map_err(io_error)?;
    for (i, r) in rows.iter().enumerate() {
        let (step, slipping) = (i + 1, r.stats.active - r.stats.stick);
        println!(
            "{step:7}  {:6.3}  {:6.3}  {:8.4}  {:8.4}  {:7.4}  {:10.3}  {:6.2}  {:9.4}   {:5}  \
             {slipping:4}  {:6}  {:4}",
            r.top[0],
            r.top[1],
            r.normal,
            clean(r.drag, r.normal),
            clean(r.drag / r.normal, 1.0),
            r.used,
            r.area,
            r.peak,
            r.stats.stick,
            r.stats.iterations,
            r.stats.linear_iterations
        );
        writeln!(
            table,
            "{step},{},{},{},{},{},{},{},{},{slipping},{}",
            r.top[0],
            r.top[1],
            r.normal,
            r.drag,
            r.used,
            r.area,
            r.peak,
            r.stats.stick,
            2.0 * r.stats.dissipated
        )
        .map_err(io_error)?;
    }
    println!(
        "   down, slide: how far the top of the die moved; P, Q: force down and along x\n   \
         slip limit: friction relative to mu p, 1 when all slips; area: of the contact\n   \
         stick, slip: nodes, without friction all slip; solves: linear systems; PCG: their \
         iterations"
    );

    println!("\nSliding");
    let line = |name: &str, value: String| println!("  {name:<34}{value}");
    // the way begins with the last step of pressing
    let way = &rows[press_steps - 1..];
    let range = |f: &dyn Fn(&Row) -> f64| {
        (way.iter().map(f)).fold([f64::MAX, f64::MIN], |[a, b], x| [a.min(x), b.max(x)])
    };
    let [low, high] = range(&|r| r.normal);
    line("force P", format!("{low:10.4} to {high:.4}"));
    let [low, high] = range(&|r| r.drag);
    line("force Q", format!("{low:10.4} to {high:.4}"));
    if mu == 0.0 {
        let largest = |f: &dyn Fn(&Row, &Row) -> f64| {
            (way.iter().zip(way.iter().rev())).fold(0.0f64, |m, (a, b)| m.max(f(a, b).abs()))
        };
        line(
            "P(s) - P(end - s), at most",
            format!("{:10.1e}", largest(&|a, b| a.normal - b.normal)),
        );
        line(
            "Q(s) + Q(end - s), at most",
            format!("{:10.1e}", largest(&|a, b| a.drag + b.drag)),
        );
    } else if let Some(r) = way.iter().find(|r| r.stats.stick == 0) {
        line("all nodes slip first at", format!("{:10.3}", r.top[1]));
    } else {
        println!("  some nodes stick in every step");
    }
    let last = &rows[rows.len() - 1].stats;
    line("forces out of balance", format!("{:10.1e}", last.residual));

    let sum = |f: &dyn Fn(&ContactStats) -> f64| rows.iter().map(|r| f(&r.stats)).sum::<f64>();
    let (solves, iterations) = (
        sum(&|s| s.iterations as f64),
        sum(&|s| s.linear_iterations as f64),
    );
    println!(
        "\nsolve     : {} PCG with SA-AMG, {solves} linear systems, {iterations} iterations \
         ({:.1} per system)",
        if asm.is_some() { "GPU" } else { "CPU" },
        iterations / solves.max(1.0)
    );
    println!(
        "            {:.2} s in all: assembly {:.2} s, contact and solver setup {:.2} s, \
         iterations {:.2} s",
        timer.elapsed().as_secs_f64(),
        sum(&|s| s.assembly_seconds),
        sum(&|s| s.setup_seconds),
        sum(&|s| s.solve_seconds)
    );
    println!("            {cuts} times a step was cut into halves");
    println!("            {solves} AMG setups, one for each system; the last one:");
    for l in contact.hierarchy().lines() {
        println!("            {l}");
    }

    println!("\n================ memory footprint ================\n");
    let mut reports = vec![data.memory_report()];
    reports.extend(asm.as_ref().map(|a| a.memory_report()));
    reports.extend(contact.memory_reports().iter().cloned());
    for report in &reports {
        println!("{report}");
    }
    for (space, name) in [(MemSpace::Host, "host"), (MemSpace::Device, "GPU ")] {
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
    println!("\nResults in {}:", dir.display());
    println!("  ironing_*.vtk   both bodies, a series for ParaView");
    println!("  forces.csv      forces over the way of the die, the table above");
    Ok(())
}

/// Zero in place of round-off, which could print as `-0.00`.
fn clean(value: f64, scale: f64) -> f64 {
    if value.abs() < 5e-5 * scale {
        0.0
    } else {
        value
    }
}
