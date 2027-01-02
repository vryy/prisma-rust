//! Contact with friction by the mortar method: a cylinder (2-D) or a sphere (3-D) is
//! pressed onto a block of the same steel, and then pushed sideways, by default with less
//! force than it takes to slide. The meshes do not match.
//!
//! ```text
//!        | | | |  pressed down by a given displacement, then held at this height
//!      +---------+
//!   -> |         |  -> force Q < mu P     E = 210 GPa, nu = 0.3
//!       \_     _/   radius 50 mm
//!   +-----`-|-'-----+                     slip | stick | slip      in the contact:
//!   |               |                    -a   -c   0   c    a      the middle sticks,
//!   |               |                                              the edge slips
//!   +---------------+
//!    ///////////////                      Each body is 20 mm high and 40 mm wide.
//! ```
//!
//! Run: `cargo run --release --example frictional_contact -- [--refinement <n>] [--dim 3]
//! [--small-strain | --updated-lagrangian | --total-lagrangian]
//! [--shape t3|t6m|q4|q4i|h8|t4|t10m] [--shape-die <shape>] [--shape-slab <shape>] [--friction <mu>] [--press <mm>] [--ratio <Q / mu P> | --slide <mm>]
//! [--steps <pressing> <sliding>] [--cycle] [--swap] [--no-line-search] [--out <folder>] [--e <file>] [--f32 | --f64] [--cpu | --gpu-solve] [--matrix-free]`
//!
//! `--e <file>` only exports the problem as an Abaqus input file, which `prisma --i <file>` runs
//! with `*CONTACT PAIR`. With the force of `--ratio` the bodies are pressed together
//! first, as the force of pressing is a result.
//!
//! `--matrix-free` applies element tangents without assembling global stiffness.
//! With `--matrix-free`, contact transformations and Jacobi PCG run on the host
//! unless `--gpu-solve` moves both to the GPU. `--gpu-solve` requires a GPU adapter.
//!
//! Small strain is the default. Both finite strain options use neo-Hookean elasticity.
//! Total Lagrangian output gives second Piola-Kirchhoff stress and omits von Mises stress.
//!
//! `--shape` is `q4` (default), `q4i` (incompatible modes), `t3` or `t6m` in 2-D, `h8` (default), `t4` or `t10m` in 3-D, for both
//! bodies, and implies `--dim`. `--shape-die` sets it for the round body alone and
//! `--shape-slab` for the block, also as `--shape-round` and `--shape-block`. `--refinement` (default 1) multiplies the number of elements in each direction. The
//! defaults are `--friction 0.3 --ratio 0.8 --steps 2 4`.
//!
//! * `--press <mm>`: how far the top of the upper body is moved down (default 0.03, or
//!   0.05 in 3-D). The force `P` is a result.
//! * `--slide <mm>`: how far it is then moved sideways, in place of the force of
//!   `--ratio`. `Q` is a result, and at most `mu P`: when that is reached the whole
//!   contact slides. A part of the distance is the deformation of the bodies. The
//!   contact moves along with the round body.
//! * `--steps <pressing> <sliding>`: number of steps in which the body is pressed down, and
//!   in which it is then moved sideways, up to the full force or distance.
//! * `--cycle` goes back and forth once after that, as in fretting: to `-Q` and back to
//!   `Q`, or the same with the distance.
//!
//! Newton's method has a line search (`--no-line-search` turns it off). It shortens steps
//! only where the material is not linear, so all are full with small strain. The block is the slave
//! surface; `--swap` makes it the round body. By default, assembly and the linear solver run on the
//! GPU, in f64 if it can (`--f32`, `--f64` choose). Without a GPU, or with `--cpu`, the
//! CPU does both.
//!
//! # Theory
//!
//! Cattaneo (1938) and Mindlin (1949): for bodies of the same material the pressure is
//! that of Hertz, and the contact sticks for `r < c` with `c = a (1 - Q / mu P)^(1/2)`
//! for a cylinder and the exponent 1/3 for a sphere. The friction is the difference of
//! two distributions like that of the pressure, with the radii `a` and `c`. When the
//! force is reversed the slip begins again at the edge, now in the other direction. For
//! the sphere the theory neglects friction across the direction of `Q`, and is exact
//! only for `nu = 0`.
//!
//! # Output
//!
//! Every step prints its Newton iterations: the length of the step, which the line search
//! may shorten, the PCG iterations, the forces out of balance `|R|`, also relative to all
//! forces, the overlap of the bodies, which has to vanish as well, and the nodes in contact and those that stick.
//!
//! A table compares the stick radius on the axis x with the theory. In
//! `output/frictional_contact`:
//!
//! * `contact_*.vtk`: both bodies after every step, first those of pressing and then those
//!   of sliding, with all fields, among them `contact_pressure`,
//!   `contact_friction`, `contact_status` (1 stick, 2 slip) and `von_mises`, a series
//!   for ParaView;
//! * `traction.csv`: pressure and friction over the distance from the centre of the
//!   contact along the axis x for every step of sliding, next to the
//!   theory;
//! * `loop.csv`: force over the displacement of the upper body. With `--cycle` this is a
//!   closed loop. Its area is the work lost to friction, which is compared with the sum
//!   of friction times slip over the contact: a check of the energy balance.

use prisma::contact::{Contact, ContactOptions, ContactStats, Status, Surface};
use prisma::elements::Shape;
use prisma::gpu::{GpuAssembler, Precision};
use prisma::memory::{MemSpace, fmt_bytes, process_rss};
use prisma::statics::LineSearch;
use prisma::*;
use std::io::Write;
use std::time::Instant;

#[path = "../common/hertz.rs"]
mod hertz;
#[path = "../common/lagrangian.rs"]
mod lagrangian;
use lagrangian::Strain;
#[path = "../common/host.rs"]
mod host;
#[path = "../common/mesh_args.rs"]
mod mesh_args;
#[path = "../common/precision.rs"]
mod precision;
use hertz::{
    Element, Hertz, MAX_PRESS, PerBody, SIZE, Steps, body, choose_shapes, close_gap, deformed,
    distance, explain_newton, export, face, line, parse_shape, print_newton, reach, warn_if_large,
};

const STEEL: [f64; 2] = [210_000.0, 0.3];

struct Args {
    refinement: f64,
    /// Of the block and of the round body.
    strain: Strain,
    shapes: [Element; 2],
    friction: f64,
    ratio: Option<f64>,
    press: Option<f64>,
    slide: Option<f64>,
    /// For pressing and for sliding.
    steps: [usize; 2],
    cycle: bool,
    swap: bool,
    line_search: bool,
    out: std::path::PathBuf,
    cpu: bool,
    matrix_free: bool,
    gpu_solve: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        refinement: 1.0,
        strain: Strain::from_args(&[Strain::Small, Strain::Updated, Strain::Total])
            .map_err(|e| e.to_string())?,
        shapes: [Element::Standard(Shape::Q4); 2],
        friction: 0.3,
        ratio: None,
        press: None,
        slide: None,
        steps: [2, 4],
        cycle: false,
        swap: false,
        line_search: true,
        out: "output/frictional_contact".into(),
        cpu: false,
        matrix_free: false,
        gpu_solve: false,
    };
    let (mut dim, mut shapes) = (None, PerBody::new());
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        let number = |v: String| match v.parse::<f64>() {
            Ok(x) if x > 0.0 && x.is_finite() => Ok(x),
            _ => Err(format!("{v}: not a positive number")),
        };
        match arg.as_str() {
            "--dim" => {
                dim = match value()?.as_str() {
                    "2" => Some(2),
                    "3" => Some(3),
                    v => return Err(format!("--dim {v}: must be 2 or 3")),
                }
            }
            option if PerBody::<Element>::has(option) => {
                shapes.set(option, parse_shape(option, &value()?)?);
            }
            "--friction" => a.friction = number(value()?)?,
            "--ratio" => a.ratio = Some(number(value()?)?),
            "--press" => a.press = Some(number(value()?)?),
            "--slide" => a.slide = Some(number(value()?)?),
            "--steps" => {
                for n in &mut a.steps {
                    let count = args.next().and_then(|v| v.parse().ok());
                    *n = count.filter(|n| *n > 0).ok_or(
                        "--steps needs two whole numbers above 0: steps for pressing and for \
                         sliding, such as --steps 2 4",
                    )?;
                }
            }
            "--cycle" => a.cycle = true,
            flag if Strain::FLAGS.contains(&flag) => {}
            "--swap" => a.swap = true,
            "--no-line-search" => a.line_search = false,
            "--out" => a.out = value()?.into(),
            "--e" => _ = value()?, // read by `export::file`
            "--gpu-solve" => a.gpu_solve = true,
            "--matrix-free" => a.matrix_free = true,
            "--cpu" => a.cpu = true,
            flag if precision::FLAGS.contains(&flag) => _ = precision::wanted()?,
            "--refinement" => a.refinement = number(value()?)?,
            _ => return Err(mesh_args::unknown(&arg, "--refinement <n>")),
        }
    }
    a.shapes = choose_shapes(dim, &shapes)?;
    if a.ratio.is_some_and(|r| r >= 1.0) {
        return Err("--ratio must be below 1, or nothing holds the upper body; \
                    --slide has no such limit"
            .into());
    }
    if a.ratio.is_some() && a.slide.is_some() {
        return Err("--ratio and --slide cannot be combined".into());
    }
    if a.press.is_some_and(|p| p > MAX_PRESS) {
        return Err(format!("--press: at most {MAX_PRESS} mm"));
    }
    Ok(a)
}

/// Friction in the contact of two bodies of the same material.
struct Mindlin<'a> {
    hertz: &'a Hertz,
    mu: f64,
}

impl Mindlin<'_> {
    /// Stick radius if the force rose from zero to the part `ratio` of `mu P`.
    fn stick(&self, force: f64, ratio: f64) -> f64 {
        let exponent = 1.0 / self.hertz.dim as f64;
        self.hertz.radius(force) * (1.0 - ratio).max(0.0).powf(exponent)
    }
    /// Friction for the same, at the distance `r` from the axis.
    fn first(&self, force: f64, ratio: f64, r: f64) -> f64 {
        let (a, c) = (self.hertz.radius(force), self.stick(force, ratio));
        let inner = match c > 0.0 {
            true => c / a * (1.0 - (r / c).powi(2)).max(0.0).sqrt(),
            false => 0.0,
        };
        self.mu * (self.hertz.pressure(force, r) - self.hertz.pressure(force, 0.0) * inner)
    }
    /// Stick radius and friction for `ratio` on the way from `from` in a cycle between
    /// `from` and `-from`; for the first loading `from` is zero.
    fn at(&self, force: f64, from: f64, ratio: f64, r: f64) -> (f64, f64) {
        if from == 0.0 {
            return (self.stick(force, ratio), self.first(force, ratio, r));
        }
        // the change needs twice the slip limit, because the friction turns around
        let change = 0.5 * (from - ratio).abs();
        let q = self.first(force, from.abs(), r) - 2.0 * self.first(force, change, r);
        (self.stick(force, change), from.signum() * q)
    }
}

/// Centre of the pressure on the axis x. The contact moves with the round body.
fn centre(data: &GlobalData, contact: &Contact) -> f64 {
    let (mut sum, mut moment) = (0.0, 0.0);
    for (s, p) in contact.nodes().iter().zip(contact.pressure()) {
        sum += p * s.area;
        moment += p * s.area * deformed(data, s.node)[0];
    }
    moment / sum
}

/// Border of the stick zone on the right of the centre of the contact: between the last
/// node that sticks and the next one. Distances from the centre.
fn border(data: &GlobalData, contact: &Contact, centre: f64) -> [f64; 2] {
    let line = line(data, contact);
    let sticks = |a: usize| contact.status()[a] == Status::Stick;
    let last = line.iter().rposition(|&(_, a)| sticks(a));
    last.map_or([0.0; 2], |i| {
        [i, (i + 1).min(line.len() - 1)].map(|i| line[i].0 - centre)
    })
}

/// Print the state of the contact: how many nodes stick and slip, and a map of those on
/// the axis x from left to right.
fn print_state(data: &GlobalData, contact: &Contact, slip: f64, sign: f64) {
    let count = |s: Status| contact.status().iter().filter(|t| **t == s).count();
    println!(
        "   slip state: {} nodes stick, {} slip, {} open; largest slip in this step {slip:.1e} mm",
        count(Status::Stick),
        count(Status::Slip),
        count(Status::Open)
    );
    let line = line(data, contact);
    let closed = |&(_, a): &(f64, usize)| contact.status()[a].closed();
    let (Some(first), Some(last)) = (line.iter().position(closed), line.iter().rposition(closed))
    else {
        return println!("   no contact on the axis x");
    };
    let map = line[first..=last].iter().map(|&(_, a)| {
        // friction drags the block along with the round body
        match (contact.status()[a], -sign * contact.traction()[a][0]) {
            (Status::Open, _) => '.',
            (Status::Stick, _) => '=',
            (Status::Slip, drag) if drag < 0.0 => '<',
            (Status::Slip, _) => '>',
        }
    });
    println!(
        "   from x = {:.3} to {:.3} mm: {}",
        line[first].0,
        line[last].0,
        map.collect::<String>()
    );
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
            if data.fields.contains("von_mises") {
                asm.download_field(data, "von_mises")?;
            }
        }
        None => {
            cpu::run_stage_without_matrix(data, plugins, Stage::PostProcess)?;
        }
    }
    io::write_vtk(data, dir.join(format!("contact_{step:03}.vtk")))
        .map_err(|e| Error::Input(e.to_string()))
}

/// Pushing sideways: parts of the full force or distance, and the way there: 0 for the first time,
/// then 1 for back and 2 for forth again.
fn way(args: &Args) -> Vec<(f64, usize)> {
    let steps = args.steps[1] as i64;
    let at = |i: i64| i as f64 / steps as f64;
    let mut path: Vec<(f64, usize)> = (1..=steps).map(|i| (at(i), 0)).collect();
    if args.cycle {
        path.extend((-steps..steps).rev().map(|i| (at(i), 1)));
        path.extend((1 - steps..=steps).map(|i| (at(i), 2)));
    }
    path
}

fn main() -> Result<()> {
    let export = hertz::export::file()?;
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let io_error = |e: std::io::Error| Error::Input(e.to_string());
    let timer = Instant::now();
    let ([lower_shape, upper_shape], d) = (args.shapes, args.shapes[0].shape().dim());

    // Two meshes that do not match. In 3-D the plane y = 0 is a symmetry plane.
    let cells = |n: f64| (n * args.refinement).round().max(2.0) as usize;
    let (n, m) = match d {
        2 => ([cells(60.0), cells(40.0)], [cells(47.0), cells(31.0)]),
        _ => ([cells(20.0), cells(12.0)], [cells(17.0), cells(10.0)]),
    };
    let (mut coords, lower) = body(lower_shape, n, false, true);
    let (above, upper) = body(upper_shape, m, true, true);
    let first = (coords.len() / d) as u32;
    coords.extend(above);
    let upper: Vec<u32> = upper.iter().map(|n| n + first).collect();

    let mut data = GlobalData::new(d, d, coords)?;
    let mut plugins = PluginManager::new();
    let [block, punch] = hertz::add_bodies(
        &mut data,
        &mut plugins,
        args.shapes,
        [&lower, &upper],
        args.strain,
    )?;
    println!("strain    : {}", args.strain.describe());
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(STEEL[0]);
    data.field_mut("poisson_ratio")?.fill(STEEL[1]);

    // The block is clamped at the bottom, and the top of the upper body stays level.
    let flat = Surface::boundary(&data, block, |x| x[x.len() - 1].abs() < 1e-9)?;
    let first_round = punch.start;
    let curved = Surface::boundary(&data, punch.clone(), |x| {
        (x[x.len() - 1] - face(x)).abs() < 1e-9
    })?;
    let top = Surface::boundary(&data, punch, |x| x[x.len() - 1] > SIZE * (1.0 - 1e-9))?;
    let areas = top.nodal_areas(&data);
    let area: f64 = areas.iter().map(|a| a.1).sum();
    let mut fixed = Vec::new();
    for node in 0..data.num_nodes() {
        let x = data.coords().entity(node);
        let bottom = x[d - 1] < -SIZE * (1.0 - 1e-9);
        let held = (0..d).filter(|&c| bottom || (d == 3 && c == 1 && x[1].abs() < 1e-9));
        fixed.extend(held.map(|c| (data.dof(node, c), 0.0)));
    }
    let supports = fixed.len();
    fixed.extend(
        areas
            .iter()
            .map(|&(n, _)| (data.dof(n as usize, d - 1), 0.0)),
    );

    let sideways = fixed.len();
    if args.slide.is_some() {
        fixed.extend(areas.iter().map(|&(n, _)| (data.dof(n as usize, 0), 0.0)));
    }

    // Contact, before the assembler is created, because it adds fields
    let (slave, master) = match args.swap {
        false => (&flat, &curved),
        true => (&curved, &flat),
    };
    let contact =
        Contact::new(&mut data, slave, master, &fixed, reach(args.press))?.friction(args.friction);
    close_gap(&mut data, &contact, first as usize)?;

    let depth = args.press.unwrap_or(if d == 2 { 0.03 } else { 0.05 });
    let path = way(&args);
    let to_file = |data: &GlobalData, full: f64, file: &str| {
        let mut m = hertz::two_bodies(data, args.shapes, first_round, args.strain, [STEEL; 2]);
        m.title = "A round body is pressed onto a block and pushed sideways (mm, N, MPa)\n\
                   Written by the example frictional_contact with --e"
            .into();
        let [pressing, _] = args.steps;
        let count = pressing + path.len();
        let ends: Vec<f64> = (1..=count).map(|i| i as f64).collect();
        m.step = Some(export::step(&ends, !args.strain.is_small()));
        export::supports(&mut m, data, &fixed[..supports]);
        let top: Vec<u32> = areas.iter().map(|a| a.0).collect();
        let down = [(pressing as f64, -depth)];
        export::drive(&mut m, "DOWN", top.clone(), d - 1, &down);
        // only where the way turns round, as it is linear in between
        let mut table = vec![(pressing as f64, 0.0)];
        for (i, &(share, leg)) in path.iter().enumerate() {
            if path.get(i + 1).is_none_or(|next| next.1 != leg) {
                table.push(((pressing + i + 1) as f64, share));
            }
        }
        match args.slide {
            Some(slide) => {
                table.iter_mut().for_each(|t| t.1 *= slide);
                export::drive(&mut m, "SIDEWAYS", top, 0, &table);
            }
            None => {
                table.iter_mut().for_each(|t| t.1 *= full);
                let part = if d == 2 { 1.0 } else { 0.5 };
                let share = |&(n, a): &(u32, f64)| (n, 0, part * a / area);
                let shares: Vec<_> = areas.iter().map(share).collect();
                export::load(&mut m, "SIDEWAYS", &shares, &table);
            }
        }
        m.contact_pair = Some(export::contact(data, slave, master, args.friction));
        export::write(&m, file)
    };
    if let (Some(file), Some(_)) = (&export, args.slide) {
        return to_file(&data, 0.0, file);
    }

    let (ctx, precision) = hertz::device(args.cpu, args.gpu_solve, precision::Default::F64)?;
    let asm = hertz::assembler(ctx.as_ref(), &data, &plugins, precision, args.matrix_free)?;
    let (mut contact, solver) = hertz::solver(
        contact,
        ctx.as_ref().zip(asm.as_ref()),
        args.matrix_free,
        args.gpu_solve,
    );

    match &ctx {
        Some(ctx) => println!("device    : {}, {precision:?}", ctx.describe()),
        None => println!("device    : CPU, f64"),
    }
    host::print(10);
    println!(
        "mesh      : block {}, round body {}, {} elements, {} nodes, {} dofs",
        lower_shape.name(),
        upper_shape.name(),
        data.num_elements(),
        data.num_nodes(),
        data.num_dofs()
    );
    println!(
        "contact   : {} facets of the {} on {} of the {}, friction {}",
        slave.num_facets(),
        if args.swap { "round body" } else { "block" },
        master.num_facets(),
        if args.swap { "block" } else { "round body" },
        args.friction
    );

    let dir = &args.out;
    if export.is_none() {
        std::fs::create_dir_all(dir).map_err(io_error)?;
    }
    let opts = ContactOptions {
        tol: match precision {
            Precision::F64 => 1e-8,
            Precision::F32 => 1e-4,
        },
        line_search: match args.line_search {
            true => LineSearch::Always,
            false => LineSearch::Never,
        },
        ..Default::default()
    };
    let mut sum = ContactStats::default();
    let mut newton = Steps::default();
    let mut add = |stats: &ContactStats| {
        newton.add(stats);
        sum.iterations += stats.iterations;
        sum.linear_iterations += stats.linear_iterations;
        sum.assembly_seconds += stats.assembly_seconds;
        sum.setup_seconds += stats.setup_seconds;
        sum.solve_seconds += stats.solve_seconds;
        sum.residual = stats.residual;
    };

    // Press the bodies together
    let press_steps = args.steps[0];
    let all = press_steps + path.len();
    // The model is one half of the sphere.
    let part = if d == 2 { 1.0 } else { 0.5 };
    let unit = if d == 2 { "N/mm" } else { "N" };
    let sign = if args.swap { -1.0 } else { 1.0 }; // the block drags the round body back
    let hertz = Hertz::new(d, [STEEL; 2]);
    let mut presses = Vec::new();
    explain_newton();
    println!(
        "Then the slip state, with a map of the nodes along the axis x: = stick, > slip with \
         the\nround body moving to the right, < to the left, . open"
    );
    for step in 1..=press_steps {
        let down = -depth * step as f64 / press_steps as f64;
        let mut bc = fixed.clone();
        (bc[supports..sideways].iter_mut()).for_each(|f| f.1 = down);
        let result = contact.solve(&mut data, &plugins, &bc, &opts);
        let title = format!("Step {step} of {all}: press down to {:.5} mm", -down);
        print_newton(&title, contact.log(), &result);
        let stats = result?;
        add(&stats);
        print_state(&data, &contact, stats.slip, sign);
        if export.is_none() {
            write_step(&mut data, &plugins, asm.as_ref(), dir, step)?;
        }
        let force = contact.force()[d - 1].abs() / part;
        let largest = contact.pressure().iter().fold(0.0f64, |m, p| m.max(*p));
        presses.push(format!(
            "{step:7}   {:8.5}   {force:9.1}   {:9.3}   {largest:10.1}   {:8.3}   {:5}  {:4}  {:6}  {:4}",
            -down,
            hertz.radius(force),
            largest / hertz.pressure(force, 0.0),
            stats.stick,
            stats.active - stats.stick,
            stats.iterations,
            stats.linear_iterations
        ));
    }
    let theory = Mindlin {
        hertz: &hertz,
        mu: args.friction,
    };
    let pressed = contact.force()[d - 1].abs() / part;
    let largest = contact.pressure().iter().fold(0.0f64, |m, p| m.max(*p));
    println!(
        "\npressed   : {depth} mm, P = {pressed:.1} {unit}, contact radius a = {:.3} mm, \
         largest pressure {:.1} MPa, {:.3} of Hertz",
        hertz.radius(pressed),
        largest,
        largest / hertz.pressure(pressed, 0.0)
    );

    warn_if_large(hertz.radius(pressed));

    let full = args.ratio.unwrap_or(0.8) * args.friction * pressed;
    if let Some(file) = &export {
        return to_file(&data, full, file);
    }
    let mut csv = std::fs::File::create(dir.join("traction.csv")).map_err(io_error)?;
    writeln!(
        csv,
        "step,x_mm,pressure_MPa,hertz_MPa,friction_MPa,mindlin_MPa,status"
    )
    .map_err(io_error)?;
    let mut hysteresis = std::fs::File::create(dir.join("loop.csv")).map_err(io_error)?;
    writeln!(hysteresis, "force_{unit},displacement_mm,dissipated_Nmm").map_err(io_error)?;
    let motion = |data: &GlobalData| -> Result<f64> {
        let u = data.field(names::DISPLACEMENT)?;
        let mean = areas.iter().map(|&(n, a)| a * u.get(n as usize, 0));
        Ok(mean.sum::<f64>() / area)
    };
    let mut last = (0.0, motion(&data)?);
    let (mut work, mut heat) = (0.0, 0.0);
    let mut errors = Vec::new();
    // Q / mu P now and where it last turned round
    let (mut actual, mut from, mut way) = (0.0, 0.0, 0);
    // how far the bodies slid on each other at most
    let (mut offset, mut furthest) = (0.0f64, 0.0f64);
    let mut table = Vec::new();
    for (i, &(share, leg)) in path.iter().enumerate() {
        let step = press_steps + i + 1;
        if leg != way {
            (from, way) = (actual, leg);
        }
        let mut bc = fixed.clone();
        (bc[supports..sideways].iter_mut()).for_each(|f| f.1 = -depth);
        if let Some(slide) = args.slide {
            (bc[sideways..].iter_mut()).for_each(|f| f.1 = slide * share);
        } else {
            let load = data.field_mut(names::EXTERNAL_FORCE)?;
            for &(node, a) in &areas {
                load.set(node as usize, 0, share * full * part * a / area);
            }
        }
        let result = contact.solve(&mut data, &plugins, &bc, &opts);
        let title = match args.slide {
            Some(slide) => format!("Step {step} of {all}: slide to {:.5} mm", slide * share),
            None => format!(
                "Step {step} of {all}: push sideways with {:.1} {unit}",
                share * full
            ),
        };
        print_newton(&title, contact.log(), &result);
        let stats = result?;
        add(&stats);
        print_state(&data, &contact, stats.slip, sign);
        // P changes a little when the body is pushed
        let normal = contact.force()[d - 1].abs() / part;
        let force = -sign * contact.force()[0] / part;
        let middle = centre(&data, &contact);
        // Along the surface, which is not quite level. In 3-D friction can also act across
        // the direction of Q.
        let drag = |a: usize| {
            let t = contact.traction()[a];
            let along = if d == 2 { t[0].hypot(t[1]) } else { t[0].abs() };
            -sign * along.copysign(t[0])
        };
        let sums = (contact.nodes().iter().enumerate()).fold((0.0, 0.0), |(q, p), (a, s)| {
            (q + s.area * drag(a), p + s.area * contact.pressure()[a])
        });
        actual = sums.0 / (args.friction * sums.1);
        offset += if leg == 1 { -stats.slip } else { stats.slip };
        furthest = furthest.max(offset.abs());
        let now = (force, motion(&data)?);
        let (mut error, mut scale) = (0.0, 0.0);
        for (a, s) in contact.nodes().iter().enumerate() {
            let mut x = deformed(&data, s.node);
            x[0] -= middle;
            let r = distance(&x);
            error += s.area * (drag(a) - theory.at(normal, from, actual, r).1).powi(2);
            scale += s.area * (args.friction * hertz.pressure(normal, r)).powi(2);
        }
        let error = 100.0 * f64::sqrt(error / scale);
        errors.push(error);
        let [low, high] = border(&data, &contact, middle);
        table.push(format!(
            "{step:7}   {:8.5}   {actual:8.3}   {low:.3}-{high:.3}  {:.3}    {error:14.2} %   {:9}  {:4}  {:6}  {:4}",
            now.1,
            theory.at(normal, from, actual, 0.0).0,
            stats.stick,
            stats.active - stats.stick,
            stats.iterations,
            stats.linear_iterations
        ));
        for (x, a) in line(&data, &contact) {
            let (x, p, q) = (x - middle, contact.pressure()[a], drag(a));
            let (h, t) = (
                hertz.pressure(normal, x.abs()),
                theory.at(normal, from, actual, x.abs()).1,
            );
            let status = contact.status()[a] as u8;
            writeln!(csv, "{step},{x},{p},{h},{q},{t},{status}").map_err(io_error)?;
        }
        if leg > 0 {
            work += 0.5 * (now.0 + last.0) * (now.1 - last.1);
            heat += stats.dissipated / part;
        }
        last = now;
        writeln!(
            hysteresis,
            "{},{},{}",
            now.0,
            now.1,
            stats.dissipated / part
        )
        .map_err(io_error)?;
        write_step(&mut data, &plugins, asm.as_ref(), dir, step)?;
    }

    println!("\nPressing");
    println!(
        "   step   top [mm]   P [{unit}]   Hertz a [mm]   p0 [MPa]   of Hertz   stick  slip  solves   PCG"
    );
    presses.iter().for_each(|row| println!("{row}"));
    println!("   a: contact radius for the force P; p0: largest pressure, then relative to Hertz");
    println!("\nSliding                         stick radius [mm]");
    println!(
        "   step   top [mm]   Q / mu P   mesh         theory   friction, rms error   stick  slip  solves   PCG"
    );
    table.iter().for_each(|row| println!("{row}"));
    println!(
        "   top: how far the upper body moved; Q / mu P: friction along the surface relative to its limit\n   \
         stick radius: from the centre of the contact, between the last node that sticks and the \
         next one\n   friction: rms difference to the theory, relative to mu p; \
         stick, slip: nodes; solves: linear systems"
    );

    let total = contact.force();
    println!("\nAt the end");
    let line = |name: &str, value: String| println!("  {name:<30}{value}");
    line("force Q", format!("{:10.2} {unit}", last.0));
    line(
        "  in the contact",
        format!("{:10.2} {unit}", -sign * total[0] / part),
    );
    line(
        "force P",
        format!("{:10.2} {unit}", total[d - 1].abs() / part),
    );
    line(
        "friction, largest rms error",
        format!(
            "{:10.2} % of mu p",
            errors.iter().fold(0.0f64, |m, e| m.max(*e))
        ),
    );
    if args.cycle {
        line("work lost in the cycle", format!("{work:10.4e} N mm"));
        line(
            "  from friction and slip",
            format!("{heat:10.4e} N mm ({:+.1} %)", 100.0 * (heat / work - 1.0)),
        );
    }
    line("largest slip", format!("{furthest:10.2e} mm"));
    line("forces out of balance", format!("{:10.1e}", sum.residual));

    println!(
        "\nsolve     : {solver}, {} linear systems, {} iterations ({:.1} per system)",
        sum.iterations,
        sum.linear_iterations,
        sum.linear_iterations as f64 / sum.iterations.max(1) as f64
    );
    println!(
        "            {:.2} s in all: assembly {:.2} s, contact and solver setup {:.2} s, \
         iterations {:.2} s",
        timer.elapsed().as_secs_f64(),
        sum.assembly_seconds,
        sum.setup_seconds,
        sum.solve_seconds
    );
    newton.print(args.line_search);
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
    println!("  traction.csv    pressure and friction along the axis x for every step of sliding");
    println!("  loop.csv        force over displacement of the upper body");
    Ok(())
}
