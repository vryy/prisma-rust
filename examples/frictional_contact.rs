//! Contact with friction by the mortar method: a cylinder (2-D) or a sphere (3-D) is
//! pressed onto a block of the same steel, and then pushed sideways with less force than
//! it takes to slide. The meshes do not match.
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
//! Run: `cargo run --release --example frictional_contact [refinement] [--dim 3]
//! [--shape q4|h8|t4] [--friction <mu>] [--ratio <Q / mu P>] [--press <mm>] [--steps <n>]
//! [--cycle] [--swap] [--out <folder>] [--f32] [--cpu]`
//!
//! `refinement` (default 1) multiplies the number of elements in each direction. The
//! defaults are `--friction 0.3 --ratio 0.8 --steps 4`. `--cycle` reverses the force
//! twice after that, as in fretting: to `-Q` and back to `Q`. The block is the slave
//! surface; `--swap` makes it the round body. Assembly and linear solver run on the
//! GPU, in f64 if it can (`--f32` turns that off). Without a GPU, or with `--cpu`, the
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
//! A table compares the stick radius on the axis x with the theory. In
//! `target/frictional_contact`:
//!
//! * `contact_*.vtk`: both bodies with all fields, among them `contact_pressure`,
//!   `contact_friction`, `contact_status` (1 stick, 2 slip) and `von_mises`, a series
//!   for ParaView;
//! * `traction.csv`: pressure and friction along the axis x for every step, next to the
//!   theory;
//! * `loop.csv`: force over the displacement of the upper body. With `--cycle` this is a
//!   closed loop. Its area is the work lost to friction, which is compared with the sum
//!   of friction times slip over the contact: a check of the energy balance.

use prisma::contact::{Contact, ContactOptions, ContactStats, Status, Surface};
use prisma::elements::{Shape, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::LinearElastic;
use prisma::memory::{MemSpace, fmt_bytes, process_rss};
use prisma::plugins::VonMisesPlugin;
use prisma::*;
use std::io::Write;
use std::time::Instant;

#[path = "common/hertz.rs"]
mod hertz;
use hertz::{Hertz, SIZE, body, distance, face, line};

const STEEL: [f64; 2] = [210_000.0, 0.3];
/// Increments in which the bodies are pressed together.
const PRESS_STEPS: usize = 2;

struct Args {
    refinement: f64,
    shape: Shape,
    friction: f64,
    ratio: f64,
    press: Option<f64>,
    steps: usize,
    cycle: bool,
    swap: bool,
    out: std::path::PathBuf,
    cpu: bool,
    f32: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        refinement: 1.0,
        shape: Shape::Q4,
        friction: 0.3,
        ratio: 0.8,
        press: None,
        steps: 4,
        cycle: false,
        swap: false,
        out: "target/frictional_contact".into(),
        cpu: false,
        f32: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        let number = |v: String| match v.parse::<f64>() {
            Ok(x) if x > 0.0 && x.is_finite() => Ok(x),
            _ => Err(format!("{v}: not a positive number")),
        };
        match arg.as_str() {
            "--dim" => match value()?.as_str() {
                "2" => a.shape = Shape::Q4,
                "3" if a.shape.dim() == 2 => a.shape = Shape::H8,
                "3" => {}
                v => return Err(format!("--dim {v}: must be 2 or 3")),
            },
            "--shape" => {
                a.shape = match value()?.to_lowercase().as_str() {
                    "q4" => Shape::Q4,
                    "h8" => Shape::H8,
                    "t4" => Shape::T4,
                    v => return Err(format!("--shape {v}: must be q4, h8 or t4")),
                }
            }
            "--friction" => a.friction = number(value()?)?,
            "--ratio" => a.ratio = number(value()?)?,
            "--press" => a.press = Some(number(value()?)?),
            "--steps" => a.steps = number(value()?)?.ceil() as usize,
            "--cycle" => a.cycle = true,
            "--swap" => a.swap = true,
            "--out" => a.out = value()?.into(),
            "--cpu" => a.cpu = true,
            "--f32" => a.f32 = true,
            _ => a.refinement = number(arg)?,
        }
    }
    if a.ratio >= 1.0 {
        return Err("--ratio must be below 1, or nothing holds the upper body".into());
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

/// Border of the stick zone on the side `x > 0` of the axis x: between the last node
/// that sticks and the next one.
fn border(data: &GlobalData, contact: &Contact) -> [f64; 2] {
    let line = line(data, contact);
    let sticks = |a: usize| contact.status()[a] == Status::Stick;
    let last = line.iter().rposition(|&(_, a)| sticks(a));
    last.map_or([0.0; 2], |i| {
        [line[i].0, line[(i + 1).min(line.len() - 1)].0]
    })
}

fn main() -> Result<()> {
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let io_error = |e: std::io::Error| Error::Input(e.to_string());
    let timer = Instant::now();
    let (shape, d) = (args.shape, args.shape.dim());

    // Two meshes that do not match. In 3-D the plane y = 0 is a symmetry plane.
    let cells = |n: f64| (n * args.refinement).round().max(2.0) as usize;
    let (n, m) = match d {
        2 => ([cells(60.0), cells(40.0)], [cells(47.0), cells(31.0)]),
        _ => ([cells(20.0), cells(12.0)], [cells(17.0), cells(10.0)]),
    };
    let (mut coords, lower) = body(shape, n, false, true);
    let (above, upper) = body(shape, m, true, true);
    let first = (coords.len() / d) as u32;
    coords.extend(above);
    let upper: Vec<u32> = upper.iter().map(|n| n + first).collect();

    let mut data = GlobalData::new(d, d, coords)?;
    let solid = SolidPlugin::new(shape, LinearElastic);
    let kernels = [solid.name().to_string(), "von_mises".to_string()];
    let kernels = kernels.each_ref().map(String::as_str);
    let block = data.add_block("block", shape.num_nodes(), &lower, &kernels)?;
    let punch = data.add_block("round", shape.num_nodes(), &upper, &kernels)?;
    let mut plugins = PluginManager::new();
    plugins.add(solid)?.add(VonMisesPlugin)?;
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(STEEL[0]);
    data.field_mut("poisson_ratio")?.fill(STEEL[1]);

    // The block is clamped at the bottom, and the top of the upper body stays level.
    let flat = Surface::boundary(&data, block, |x| x[x.len() - 1].abs() < 1e-9)?;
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

    // Contact, before the assembler is created, because it adds fields
    let (slave, master) = match args.swap {
        false => (&flat, &curved),
        true => (&curved, &flat),
    };
    let contact = Contact::new(&mut data, slave, master, &fixed, 1.0)?.friction(args.friction);

    let ctx = match args.cpu {
        true => None,
        false => GpuContext::new()
            .inspect_err(|e| println!("warning   : {e}; using the CPU"))
            .ok(),
    };
    let precision = match &ctx {
        Some(ctx) if args.f32 || !ctx.supports_f64() => Precision::F32,
        _ => Precision::F64,
    };
    let asm = match &ctx {
        Some(ctx) => Some(GpuAssembler::with_precision(
            ctx, &data, &plugins, precision,
        )?),
        None => None,
    };
    let mut contact = contact.gpu(ctx.as_ref().zip(asm.as_ref()));

    match &ctx {
        Some(ctx) => println!("device    : {}, {precision:?}", ctx.describe()),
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
        "contact   : {} facets of the {} on {} of the {}, friction {}",
        slave.num_facets(),
        if args.swap { "round body" } else { "block" },
        master.num_facets(),
        if args.swap { "block" } else { "round body" },
        args.friction
    );

    let dir = &args.out;
    std::fs::create_dir_all(dir).map_err(io_error)?;
    let opts = ContactOptions {
        tol: match precision {
            Precision::F64 => 1e-8,
            Precision::F32 => 1e-4,
        },
        ..Default::default()
    };
    let mut sum = ContactStats::default();
    let mut add = |stats: &ContactStats| {
        sum.iterations += stats.iterations;
        sum.linear_iterations += stats.linear_iterations;
        sum.assembly_seconds += stats.assembly_seconds;
        sum.setup_seconds += stats.setup_seconds;
        sum.solve_seconds += stats.solve_seconds;
        sum.residual = stats.residual;
    };

    // Press the bodies together
    let depth = args.press.unwrap_or(if d == 2 { 0.03 } else { 0.05 });
    for step in 1..=PRESS_STEPS {
        let down = -depth * step as f64 / PRESS_STEPS as f64;
        fixed[supports..].iter_mut().for_each(|f| f.1 = down);
        add(&contact.solve(&mut data, &plugins, &fixed, &opts)?);
    }
    // The model is one half of the sphere.
    let part = if d == 2 { 1.0 } else { 0.5 };
    let unit = if d == 2 { "N/mm" } else { "N" };
    let hertz = Hertz::new(d, [STEEL; 2]);
    let theory = Mindlin {
        hertz: &hertz,
        mu: args.friction,
    };
    let pressed = contact.force()[d - 1].abs() / part;
    let largest = contact.pressure().iter().fold(0.0f64, |m, p| m.max(*p));
    println!(
        "pressed   : {depth} mm, P = {pressed:.1} {unit}, contact radius a = {:.3} mm, \
         largest pressure {:.1} MPa, {:.3} of Hertz",
        hertz.radius(pressed),
        largest,
        largest / hertz.pressure(pressed, 0.0)
    );

    // Push sideways: (ratio, where this part of the path came from)
    let steps = args.steps as i64;
    let at = |i: i64| args.ratio * i as f64 / steps as f64;
    let mut path: Vec<(f64, f64)> = (1..=steps).map(|i| (at(i), 0.0)).collect();
    if args.cycle {
        path.extend((-steps..steps).rev().map(|i| (at(i), args.ratio)));
        path.extend((1 - steps..=steps).map(|i| (at(i), -args.ratio)));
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
    let sign = if args.swap { -1.0 } else { 1.0 }; // the block drags the round body back
    let mut last = (0.0, motion(&data)?);
    let (mut work, mut heat) = (0.0, 0.0);
    let mut errors = Vec::new();
    println!("\n                     stick radius [mm]");
    println!(
        "   step   Q / mu P   mesh         theory   friction, rms error   stick  slip  solves   PCG"
    );
    for (i, &(ratio, from)) in path.iter().enumerate() {
        let step = i + 1;
        let force = ratio * args.friction * pressed;
        let load = data.field_mut(names::EXTERNAL_FORCE)?;
        for &(node, a) in &areas {
            load.set(node as usize, 0, force * part * a / area);
        }
        let stats = contact.solve(&mut data, &plugins, &fixed, &opts)?;
        add(&stats);
        match &asm {
            Some(asm) => {
                asm.run_stage(Stage::PostProcess);
                asm.download_field(&mut data, "stress")?;
                asm.download_field(&mut data, "von_mises")?;
            }
            None => {
                cpu::run_stage(&mut data, &plugins, Stage::PostProcess)?;
            }
        }
        // P changes a little when the body is pushed
        let normal = contact.force()[d - 1].abs() / part;
        let actual = force / (args.friction * normal);
        let drag = |a: usize| -sign * contact.traction()[a][0];
        let (mut error, mut scale) = (0.0, 0.0);
        for (a, s) in contact.nodes().iter().enumerate() {
            let r = distance(data.coords().entity(s.node as usize));
            error += s.area * (drag(a) - theory.at(normal, from, actual, r).1).powi(2);
            scale += s.area * (args.friction * hertz.pressure(normal, r)).powi(2);
        }
        let error = 100.0 * f64::sqrt(error / scale);
        errors.push(error);
        let [low, high] = border(&data, &contact);
        println!(
            "{step:7}   {ratio:8.3}   {low:.3}-{high:.3}  {:.3}    {error:14.2} %   {:9}  {:4}  {:6}  {:4}",
            theory.at(normal, from, actual, 0.0).0,
            stats.stick,
            stats.active - stats.stick,
            stats.iterations,
            stats.linear_iterations
        );
        for (x, a) in line(&data, &contact) {
            let (p, q) = (contact.pressure()[a], drag(a));
            let (h, t) = (
                hertz.pressure(normal, x.abs()),
                theory.at(normal, from, actual, x.abs()).1,
            );
            let status = contact.status()[a] as u8;
            writeln!(csv, "{step},{x},{p},{h},{q},{t},{status}").map_err(io_error)?;
        }
        let now = (force, motion(&data)?);
        if from != 0.0 {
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
        io::write_vtk(&data, dir.join(format!("contact_{step:03}.vtk"))).map_err(io_error)?;
    }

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
    line("forces out of balance", format!("{:10.1e}", sum.residual));

    let device = if asm.is_some() { "GPU" } else { "CPU" };
    println!(
        "\nsolve     : {device} PCG with SA-AMG, {} linear systems, {} iterations ({:.1} per system)",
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
    println!("  traction.csv    pressure and friction along the axis x for every step");
    println!("  loop.csv        force over displacement of the upper body");
    Ok(())
}
