//! Large sliding in 3-D by the mortar method: a steel cylinder lies on a block of
//! polyurethane, is pressed into it and then slides over it, across many elements. The
//! contact is free of friction, or has Coulomb friction with `--friction <mu>`.
//!
//! ```text
//!         z        pressed down, then moved along x
//!         |
//!     +---+---+  ->                 E [MPa]    nu
//!      \     /   radius 50 mm       210 000    0.3    lower half of the cylinder
//!   +---`-.-'-----------------+
//!   |                         |          50    0.4    block, 40 mm high
//!   +-------------------------+
//!    /////////////////////////      The axis of the cylinder is y. It is 60 mm long, the
//!                                   block 100 mm wide.
//! ```
//!
//! The plane `y = 0` is a symmetry plane, so one half of both bodies is meshed. The
//! meshes do not match. Forces are those of the whole cylinder.
//!
//! Run: `cargo run --release --example sliding_cylinder [refinement] [--friction <mu>]
//! [--press <mm>] [--slide <mm>] [--steps <pressing> <sliding>] [--shape h8|t4] [--swap]
//! [--out <folder>] [--cpu]`
//!
//! * `refinement` (default 1) multiplies the number of elements in each direction.
//! * `--friction <mu>` turns friction on. Without it, or with 0, there is none.
//! * `--press <mm>`: how far the flat top of the cylinder is moved down (default 0.5).
//! * `--slide <mm>`: how far it is then moved along x (default 20). The block is made long
//!   enough for it.
//! * `--steps <pressing> <sliding>`: number of load steps of each part (default 2 10).
//! * `--shape`: hexahedra (default) or tetrahedra.
//! * The block is the slave surface, because it is the softer body. `--swap` makes it the
//!   cylinder; the linear solver then needs three to five times as many iterations.
//!
//! Assembly and linear solver run on the GPU in f64. Without a GPU that has f64, or with
//! `--cpu`, the CPU does both. There is no f32: steel is so much stiffer than the block that
//! the round-off of its internal forces would be more than 10 % of the contact forces.
//!
//! # What to expect
//!
//! * **Without friction** nothing resists the motion: `Q` vanishes.
//! * **With friction** the whole contact slips once the cylinder has moved far enough, and
//!   the friction is `mu p` everywhere. The work done by moving the cylinder is then turned
//!   into heat. The slip is measured over whole steps, so the two differ a little, by half as
//!   much with twice the steps.
//! * **Pressure:** in the middle of the cylinder it is close to that of Hertz for the force
//!   per length that acts there. At the sharp ends of the cylinder there is a peak that
//!   depends on the mesh.
//! * **Smoothness:** `P` hardly changes while the nodes of one body pass those of the other.
//!
//! # Output
//!
//! Every step prints its Newton iterations. In `target/sliding_cylinder`:
//!
//! * `contact_*.vtk`: both bodies after every step with all fields, among them
//!   `contact_pressure`, `contact_friction`, `contact_status` (1 stick, 2 slip) and
//!   `von_mises`, a series for ParaView;
//! * `forces.csv`: the table at the end;
//! * `pressure.csv`: pressure and friction along x in the plane `y = 0` for every step.

use prisma::contact::{Contact, ContactOptions, ContactStats, Surface};
use prisma::elements::{Shape, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::LinearElastic;
use prisma::memory::{MemSpace, fmt_bytes, process_rss};
use prisma::plugins::VonMisesPlugin;
use prisma::statics::LineSearch;
use prisma::*;
use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

#[path = "common/hertz.rs"]
mod hertz;
use hertz::{Hertz, RADIUS, explain_newton, line, print_newton};

/// `[E, nu]` of the cylinder and of the block.
const STEEL: [f64; 2] = [210_000.0, 0.3];
const POLYURETHANE: [f64; 2] = [50.0, 0.4];
/// Half of the length of the cylinder and of the width of the block, in mm.
const HALF_LENGTH: f64 = 30.0;
const HALF_WIDTH: f64 = 50.0;
const HEIGHT: f64 = 40.0;
/// The block extends this far beyond the axis of the cylinder at both ends of its way.
const MARGIN: f64 = 50.0;
/// Half of the width around the axis in which the elements are small.
const FINE: f64 = 8.0;
/// Edge length of the small elements of the block along x, with refinement 1.
const CELL: f64 = 1.25;

struct Args {
    refinement: f64,
    shape: Shape,
    friction: f64,
    press: f64,
    slide: f64,
    /// For pressing and for sliding.
    steps: [usize; 2],
    swap: bool,
    out: std::path::PathBuf,
    cpu: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        refinement: 1.0,
        shape: Shape::H8,
        friction: 0.0,
        press: 0.5,
        slide: 20.0,
        steps: [2, 10],
        swap: false,
        out: "target/sliding_cylinder".into(),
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
                         sliding, such as --steps 2 10",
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
            "--swap" => a.swap = true,
            "--out" => a.out = value()?.into(),
            "--cpu" => a.cpu = true,
            _ => a.refinement = number(arg)?,
        }
    }
    if a.press > 2.0 {
        return Err("--press: at most 2 mm, or the strain is no longer small".into());
    }
    Ok(a)
}

/// From 0 to 1, with small steps at 0 if `strength` is large.
fn grade(v: f64, strength: f64) -> f64 {
    (strength * v).sinh() / strength.sinh()
}

/// Lower half of the cylinder, touching the plane `z = 0` at `x = 0`, for `y >= 0`. In the
/// section there is a box around the axis, with blocks on the left, below and on the right
/// up to the surface. `n` are the cells on each side of the axis along x, up the sides,
/// along the radius and along the axis.
fn cylinder(shape: Shape, n: [usize; 4]) -> (Vec<f64>, Vec<u32>) {
    let [half, side, radial, length] = n;
    let corner = std::f64::consts::FRAC_PI_4;
    // Outline of the lower half of the box, and the point of the surface that belongs to
    // it: `i` counts from the top on the left to the top on the right.
    let around = 2 * (half + side);
    let outline = |i: usize| -> [[f64; 2]; 2] {
        let (i, middle) = (i as f64, (half + side) as f64);
        let s = i - middle; // from the lowest point
        let (along, up) = (s.abs().min(half as f64), (s.abs() - half as f64).max(0.0));
        let (along, up) = (grade(along / half as f64, 2.5), up / side as f64);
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
        let ([a, b], w) = (outline(i), grade(j as f64 / radial as f64, 2.0));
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
    let solid = mesh_gen::extrude_q4(&coords, &conn, length, HALF_LENGTH);
    let (mut coords, conn) = mesh_gen::convert(shape, solid, mesh_gen::midpoint);
    for p in coords.chunks_mut(3) {
        // turned, not mirrored, so that the elements keep their orientation
        (p[0], p[1], p[2]) = (-p[0], p[2], p[1] + RADIUS);
    }
    (coords, conn)
}

/// Block below the plane `z = 0`, for `y >= 0`, with small elements along the way of the
/// cylinder from `x = 0` to `slide`. A row of facets ends where the cylinder does: nodes of
/// facets that it covers in a small part only would get a pressure that means nothing.
fn block(shape: Shape, slide: f64, refinement: f64) -> (Vec<f64>, Vec<u32>) {
    let cells = |n: f64| (n * refinement).round().max(2.0) as usize;
    let (fine, outer) = (cells((slide + 2.0 * FINE) / CELL), cells(8.0));
    let (below, beside) = (cells(8.0), cells(4.0));
    let n = [fine + 2 * outer, below + beside, cells(9.0)];
    let (mut coords, conn) = mesh_gen::box_mesh(shape, n, n.map(|n| n as f64));
    let beyond = |i: f64| (MARGIN - FINE) * grade(i / outer as f64, 2.0);
    for p in coords.chunks_mut(3) {
        let i = p[0] - outer as f64; // from the first small element
        let inner = i.clamp(0.0, fine as f64);
        p[0] = -FINE + (slide + 2.0 * FINE) * inner / fine as f64;
        p[0] += beyond((i - inner).abs()).copysign(i - inner);
        let j = p[1].min(below as f64);
        p[1] = HALF_LENGTH * j / below as f64
            + (HALF_WIDTH - HALF_LENGTH) * (p[1] - j) / beside as f64;
        p[2] = -HEIGHT * grade(1.0 - p[2] / n[2] as f64, 2.5);
    }
    (coords, conn)
}

/// State after a step. Forces are those of the whole cylinder.
struct Row {
    /// How far the top moved down and along x.
    top: [f64; 2],
    normal: f64,
    drag: f64,
    /// Friction along the surface relative to `mu` times the pressure.
    used: f64,
    /// Middle of the pressure in the plane `y = 0`, relative to the axis.
    centre: f64,
    /// Half of the contact width and the largest pressure in this plane, both also for the
    /// pressure of Hertz with the same force per length.
    width: [f64; 2],
    peak: [f64; 2],
    stats: ContactStats,
}

/// `sign` is 1 if the cylinder is the slave, which drags the block along, and -1 if not.
fn evaluate(data: &GlobalData, contact: &Contact, top: [f64; 2], sign: f64, mu: f64) -> Row {
    let [x, _, z] = contact.force().map(|f| 2.0 * f);
    let (mut friction, mut bound) = (0.0, 0.0);
    for (a, s) in contact.nodes().iter().enumerate() {
        let t = contact.traction()[a];
        friction += s.area * t.iter().map(|t| t * t).sum::<f64>().sqrt();
        bound += s.area * mu * contact.pressure()[a];
    }
    // Force per length in the plane y = 0. The contact ends where a line through the
    // outermost pressures, squared as in the theory, would be zero: here between nodes.
    let line = line(data, contact);
    let p = |i: usize| contact.pressure()[line[i].1];
    let (mut force, mut moment) = (0.0, 0.0);
    for i in 1..line.len() {
        let length = line[i].0 - line[i - 1].0;
        force += 0.5 * length * (p(i) + p(i - 1));
        moment += 0.5 * length * (p(i) * line[i].0 + p(i - 1) * line[i - 1].0);
    }
    let closed = |i: &usize| contact.status()[line[*i].1].closed();
    let ends = (0..line.len())
        .find(closed)
        .zip((0..line.len()).rev().find(closed));
    let width = ends.map_or(0.0, |(first, last)| {
        let left = 0.5 * (line[first].0 + line[first.saturating_sub(1)].0);
        let right = 0.5 * (line[last].0 + line[(last + 1).min(line.len() - 1)].0);
        0.5 * (right - left)
    });
    let theory = Hertz::new(2, [STEEL, POLYURETHANE]);
    Row {
        top,
        normal: z.abs(),
        drag: sign * x,
        used: if bound > 0.0 { friction / bound } else { 0.0 },
        centre: moment / force - top[1],
        width: [width, theory.radius(force)],
        peak: [
            (0..line.len()).map(p).fold(0.0, f64::max),
            theory.pressure(force, 0.0),
        ],
        stats: ContactStats::default(),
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
    io::write_vtk(data, dir.join(format!("contact_{step:03}.vtk")))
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
    let (mut coords, lower) = block(shape, args.slide, args.refinement);
    let (above, upper) = cylinder(shape, [cells(14.0), cells(4.0), cells(6.0), cells(11.0)]);
    let first = (coords.len() / 3) as u32;
    coords.extend(above);
    let upper: Vec<u32> = upper.iter().map(|n| n + first).collect();

    let mut data = GlobalData::new(3, 3, coords)?;
    let solid = SolidPlugin::new(shape, LinearElastic);
    let kernels = [solid.name().to_string(), "von_mises".to_string()];
    let kernels = kernels.each_ref().map(String::as_str);
    let block = data.add_block("block", shape.num_nodes(), &lower, &kernels)?;
    let cylinder = data.add_block("cylinder", shape.num_nodes(), &upper, &kernels)?;
    let mut plugins = PluginManager::new();
    plugins.add(solid)?.add(VonMisesPlugin)?;
    plugins.setup(&mut data)?;
    for (elements, material) in [(&block, POLYURETHANE), (&cylinder, STEEL)] {
        for (name, value) in ["youngs_modulus", "poisson_ratio"]
            .into_iter()
            .zip(material)
        {
            let field = data.field_mut(name)?;
            elements.clone().for_each(|e| field.set(e, 0, value));
        }
    }

    // Only the lowest part of the cylinder can touch the block.
    let flat = Surface::boundary(&data, block, |x| x[2].abs() < 1e-9)?;
    let curved = Surface::boundary(&data, cylinder.clone(), |x| {
        (x[0].hypot(x[2] - RADIUS) - RADIUS).abs() < 1e-6 && x[2] < 0.25 * RADIUS
    })?;
    let top = Surface::boundary(&data, cylinder, |x| x[2] > RADIUS * (1.0 - 1e-9))?;
    let mut fixed = Vec::new();
    for node in 0..data.num_nodes() {
        let x = data.coords().entity(node);
        let bottom = x[2] < -HEIGHT * (1.0 - 1e-9);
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
    let (slave, master) = match args.swap {
        false => (&flat, &curved),
        true => (&curved, &flat),
    };
    let reach = 2.0 + args.press;
    let mut contact = Contact::new(&mut data, slave, master, &fixed, reach)?;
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
    let names = match args.swap {
        false => ["block", "cylinder"],
        true => ["cylinder", "block"],
    };
    println!(
        "contact   : {} facets of the {} on {} of the {}, {}",
        slave.num_facets(),
        names[0],
        master.num_facets(),
        names[1],
        match mu > 0.0 {
            true => format!("friction {mu}"),
            false => "no friction (--friction <mu> turns it on)".into(),
        }
    );

    let dir = &args.out;
    std::fs::create_dir_all(dir).map_err(io_error)?;
    let opts = ContactOptions {
        // the material is linear, so no step would be shortened
        line_search: LineSearch::Never,
        ..Default::default()
    };
    let sign = if args.swap { 1.0 } else { -1.0 };
    let [press_steps, slide_steps] = args.steps;
    let all = press_steps + slide_steps;
    let mut rows: Vec<Row> = Vec::new();
    let mut csv = std::fs::File::create(dir.join("pressure.csv")).map_err(io_error)?;
    writeln!(
        csv,
        "step,x_mm,x_from_axis_mm,pressure_MPa,friction_x_MPa,status"
    )
    .map_err(io_error)?;
    explain_newton();
    for step in 1..=all {
        let share = |i: usize, n: usize| i.min(n) as f64 / n as f64;
        let down = args.press * share(step, press_steps);
        let along = args.slide * share(step.saturating_sub(press_steps), slide_steps);
        (fixed[supports..sideways].iter_mut()).for_each(|f| f.1 = -down);
        (fixed[sideways..].iter_mut()).for_each(|f| f.1 = along);
        let result = contact.solve(&mut data, &plugins, &fixed, &opts);
        let title = match step <= press_steps {
            true => format!("Step {step} of {all}: press down to {down:.4} mm"),
            false => format!("Step {step} of {all}: slide to {along:.4} mm"),
        };
        print_newton(&title, contact.log(), &result);
        let stats = result.inspect_err(|_| {
            eprintln!("Smaller steps may help: --steps <pressing> <sliding>");
        })?;
        let mut row = evaluate(&data, &contact, [down, along], sign, mu);
        row.stats = stats;
        println!(
            "   P = {:.2} N, Q = {:.2} N",
            row.normal,
            clean(row.drag, row.normal)
        );
        rows.push(row);
        for (x, a) in line(&data, &contact) {
            writeln!(
                csv,
                "{step},{x},{},{},{},{}",
                x - along,
                contact.pressure()[a],
                sign * contact.traction()[a][0],
                contact.status()[a] as u8
            )
            .map_err(io_error)?;
        }
        write_step(&mut data, &plugins, asm.as_ref(), dir, step)?;
    }

    // Forces
    println!("\n                                                          in the plane y = 0");
    println!(
        "   step  down [mm]  slide [mm]      P [N]      Q [N]    Q / P  slip limit   \
         a [mm]  Hertz   p0 [MPa]  Hertz  centre [mm]   stick  slip  solves   PCG"
    );
    let mut table = std::fs::File::create(dir.join("forces.csv")).map_err(io_error)?;
    writeln!(
        table,
        "step,down_mm,slide_mm,P_N,Q_N,slip_limit,a_mm,a_hertz_mm,p0_MPa,p0_hertz_MPa,\
         centre_mm,stick,slip,dissipated_Nmm"
    )
    .map_err(io_error)?;
    for (i, r) in rows.iter().enumerate() {
        let (step, slipping) = (i + 1, r.stats.active - r.stats.stick);
        let q = clean(r.drag, r.normal);
        println!(
            "{step:7}  {:9.4}  {:10.4}  {:9.2}  {q:9.2}  {:7.4}  {:10.3}   {:6.2}  {:5.2}   \
             {:8.3}  {:5.3}  {:11.3}   {:5}  {slipping:4}  {:6}  {:4}",
            r.top[0],
            r.top[1],
            r.normal,
            clean(q / r.normal, 1.0),
            r.used,
            r.width[0],
            r.width[1],
            r.peak[0],
            r.peak[1],
            clean(r.centre, 1.0),
            r.stats.stick,
            r.stats.iterations,
            r.stats.linear_iterations
        );
        writeln!(
            table,
            "{step},{},{},{},{},{},{},{},{},{},{},{},{slipping},{}",
            r.top[0],
            r.top[1],
            r.normal,
            r.drag,
            r.used,
            r.width[0],
            r.width[1],
            r.peak[0],
            r.peak[1],
            r.centre,
            r.stats.stick,
            2.0 * r.stats.dissipated
        )
        .map_err(io_error)?;
    }
    println!(
        "   down, slide: how far the top of the cylinder moved; P, Q: force down and along x\n   \
         slip limit: friction relative to mu p, 1 when all slips\n   \
         a: half of the contact width, to about half an element; p0: largest pressure; both \
         next to Hertz\n   for the same force per length; centre: middle of the pressure, \
         from the axis of the cylinder\n   stick, slip: nodes, without friction all slip; \
         solves: linear systems; PCG: their iterations"
    );

    println!("\nSliding");
    let line = |name: &str, value: String| println!("  {name:<34}{value}");
    let sliding = &rows[press_steps..];
    // from the first step in which the whole contact slips
    let steady = sliding.iter().position(|r| r.stats.stick == 0);
    if let Some(first) = steady {
        let steady = &sliding[first..];
        let range = |f: &dyn Fn(&Row) -> f64| {
            (steady.iter().map(f)).fold([f64::MAX, f64::MIN], |[a, b], x| [a.min(x), b.max(x)])
        };
        let [low, high] = range(&|r| r.normal);
        line(
            "all nodes slip from",
            format!("{:10.3} mm on", steady[0].top[1]),
        );
        line("force P", format!("{low:10.2} to {high:.2} N"));
        line(
            "  variation",
            format!("{:10.2} %", 100.0 * (high / low - 1.0)),
        );
        let [low, high] = range(&|r| r.drag / r.normal);
        line(
            "Q / P",
            format!(
                "{:10.4} to {:.4}, mu = {mu}",
                clean(low, 1.0),
                clean(high, 1.0)
            ),
        );
    } else {
        println!("  some nodes stick in every step; a longer --slide lets all slip");
    }
    if let Some(first) = steady.filter(|f| mu > 0.0 && f + 1 < sliding.len()) {
        // `Q` is the mean of two steps, the friction that of the end of the step
        let (mut work, mut heat) = (0.0, 0.0);
        for r in sliding[first..].windows(2) {
            work += 0.5 * (r[0].drag + r[1].drag) * (r[1].top[1] - r[0].top[1]);
            heat += 2.0 * r[1].stats.dissipated;
        }
        line("work of Q from there on", format!("{work:10.2} N mm"));
        line(
            "  heat from friction",
            format!("{heat:10.2} N mm ({:+.2} %)", 100.0 * (heat / work - 1.0)),
        );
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
    println!("  contact_*.vtk   both bodies, a series for ParaView");
    println!("  forces.csv      the table above");
    println!("  pressure.csv    pressure and friction along x in the plane y = 0 for every step");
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
