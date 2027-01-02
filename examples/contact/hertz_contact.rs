//! Hertz contact with the mortar method: a cylinder (2-D) or a sphere (3-D) of steel is
//! pressed onto a block of aluminium. The meshes do not match, and there is no friction.
//!
//! ```text
//!          | | | | |  force P            only x >= 0 is modelled, and y >= 0 in 3-D:
//!        +-----------+                   the other planes through the axis are
//!        |   steel   |  E = 210 GPa      symmetry planes
//!        |           |  nu = 0.3
//!         \_       _/   radius 50 mm     The upper body is 20 mm high and wide (each
//!     +-----`-----'-----+                side of the axis), as is the block.
//!     |    aluminium    |  E = 70 GPa    Nothing but the contact holds it vertically.
//!     |                 |  nu = 0.33
//!     +-----------------+
//!      /////////////////
//! ```
//!
//! Run: `cargo run --release --example hertz_contact -- [--refinement <n>] [--dim 3]
//! [--small-strain | --updated-lagrangian | --total-lagrangian]
//! [--shape t3|t6m|q4|q4i|h8|t4|t10m] [--shape-die <shape>] [--shape-slab <shape>] [--radius <mm> | --press <mm>] [--steps <n>] [--swap] [--no-line-search] [--out <folder>] [--e <file>] [--f32 | --f64] [--cpu | --gpu-solve] [--matrix-free]`
//!
//! `--e <file>` only exports the problem as an Abaqus input file, which `prisma --i <file>` runs
//! with `*CONTACT PAIR`.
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
//! load is given as the contact radius (half the width in 2-D) `a` that it has
//! according to Hertz, in mm: `--radius 1`, or 2 in 3-D. It is applied in `--steps 4` equal
//! parts. With `--press <mm>` the top of the round body is moved down by this distance
//! instead, and stays level; the force is then a result. The block is the slave surface; `--swap` makes it the round body. By default, assembly
//! and the linear solver run on the GPU, in f64 if it can (`--f32`, `--f64` choose). Without a
//! GPU, or with `--cpu`, the CPU does both.
//!
//! # Method
//!
//! [`prisma::contact`]: dual Lagrange multipliers, which are eliminated, and an active
//! set. The linear systems stay symmetric positive definite and are solved with
//! SA-AMG-PCG by default. Newton's method has a line search (`--no-line-search` turns it off). It
//! shortens steps only where the material is not linear, so all are full with small strain.
//!
//! # Output
//!
//! Every step prints its Newton iterations: the length of the step, which the line search
//! may shorten, the PCG iterations, the forces out of balance `|R|`, also relative to all
//! forces, the overlap of the bodies, which has to vanish as well, and the nodes in contact.
//!
//! A table compares each load step with the solution of Hertz for two half-spaces under
//! the same force. The
//! bodies here are finite and the strain is not infinitely small, so a difference of
//! about `(a / 20 mm)^2` remains on any mesh. In `output/hertz_contact`:
//!
//! * `contact_*.vtk`: both bodies with all fields, among them `contact_pressure`,
//!   `contact_gap` and `von_mises`, a series for ParaView;
//! * `pressure.csv`: pressure and gap over the distance from the axis at the end, next
//!   to the pressure according to Hertz.

use prisma::contact::{Contact, ContactOptions, ContactStats, Surface};
use prisma::elements::Shape;
use prisma::gpu::Precision;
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

/// Young's modulus and Poisson's ratio of the block and of the round body.
const LOWER: [f64; 2] = [70_000.0, 0.33];
const UPPER: [f64; 2] = [210_000.0, 0.3];

struct Args {
    refinement: f64,
    /// Of the block and of the round body.
    strain: Strain,
    shapes: [Element; 2],
    radius: Option<f64>,
    press: Option<f64>,
    steps: usize,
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
        radius: None,
        press: None,
        steps: 4,
        swap: false,
        line_search: true,
        out: "output/hertz_contact".into(),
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
            "--radius" => a.radius = Some(number(value()?)?),
            "--press" => a.press = Some(number(value()?)?),
            "--steps" => a.steps = number(value()?)?.ceil() as usize,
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
    if a.radius.is_some_and(|a| a > SIZE / 4.0) {
        return Err(format!("--radius: at most {} mm", SIZE / 4.0));
    }
    if a.radius.is_some() && a.press.is_some() {
        return Err("--radius and --press cannot be combined".into());
    }
    if a.press.is_some_and(|p| p > MAX_PRESS) {
        return Err(format!("--press: at most {MAX_PRESS} mm"));
    }
    Ok(a)
}

/// Edge of the contact, between the outermost node with contact and the next one along
/// the x axis.
fn edge(data: &GlobalData, contact: &Contact) -> [f64; 2] {
    let line: Vec<(f64, bool)> = (line(data, contact).into_iter())
        .map(|(x, a)| (x, contact.status()[a].closed()))
        .collect();
    let last = line.iter().rposition(|l| l.1);
    let next = last.map_or(0, |i| (i + 1).min(line.len() - 1));
    [last.map_or(0.0, |i| line[i].0), line[next].0]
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

    // Two meshes that do not match
    let cells = |n: f64| (n * args.refinement).round().max(2.0) as usize;
    let (n, m) = match d {
        2 => ([cells(60.0), cells(47.0)], [cells(40.0), cells(31.0)]),
        _ => ([cells(20.0), cells(17.0)], [cells(12.0), cells(10.0)]),
    };
    let (mut coords, lower) = body(lower_shape, [n[0], m[0]], false, false);
    let (above, upper) = body(upper_shape, [n[1], m[1]], true, false);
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
    for (range, [young, poisson]) in [(&block, LOWER), (&punch, UPPER)] {
        for (name, v) in [("youngs_modulus", young), ("poisson_ratio", poisson)] {
            let field = data.field_mut(name)?;
            range.clone().for_each(|e| field.set(e, 0, v));
        }
    }

    // Supports: symmetry planes, and the lower face of the block
    let mut fixed = Vec::new();
    for node in 0..data.num_nodes() {
        let x = data.coords().entity(node);
        let bottom = x[d - 1] < -SIZE * (1.0 - 1e-9);
        let on_plane = (0..d - 1).filter(|&c| x[c].abs() < 1e-9);
        let supported = on_plane.chain(bottom.then_some(d - 1));
        fixed.extend(supported.map(|c| (data.dof(node, c), 0.0)));
    }

    // Contact, before the assembler is created, because it adds fields
    let flat = Surface::boundary(&data, block, |x| x[x.len() - 1].abs() < 1e-9)?;
    let first_round = punch.start;
    let curved = Surface::boundary(&data, punch.clone(), |x| {
        (x[x.len() - 1] - face(x)).abs() < 1e-9
    })?;
    let top = Surface::boundary(&data, punch, |x| x[x.len() - 1] > SIZE * (1.0 - 1e-9))?;
    let (slave, master) = match args.swap {
        false => (&flat, &curved),
        true => (&curved, &flat),
    };
    let contact = Contact::new(&mut data, slave, master, &fixed, reach(args.press))?;
    close_gap(&mut data, &contact, first as usize)?;

    // The model is one half of the cylinder or a quarter of the sphere.
    let part = if d == 2 { 0.5 } else { 0.25 };
    let hertz = Hertz::new(d, [LOWER, UPPER]);
    let radius = args.radius.unwrap_or(if d == 2 { 1.0 } else { 2.0 });
    let target = hertz.force(radius);
    let areas = top.nodal_areas(&data);
    let area: f64 = areas.iter().map(|a| a.1).sum();
    if let Some(file) = export {
        let mut m = hertz::two_bodies(&data, args.shapes, first_round, args.strain, [LOWER, UPPER]);
        m.title = "Hertz contact of a round body of steel on a block of aluminium (mm, N, MPa)\n\
                   Written by the example hertz_contact with --e"
            .into();
        export::supports(&mut m, &data, &fixed);
        m.contact_pair = Some(export::contact(&data, slave, master, 0.0));
        let ends: Vec<f64> = (1..=args.steps).map(|i| i as f64).collect();
        let mut step = export::step(&ends, !args.strain.is_small());
        match args.press {
            Some(press) => {
                let top = areas.iter().map(|a| a.0).collect();
                export::prescribe(&mut m, "TOP", top, d - 1, -press);
            }
            None => {
                let load = |&(n, a): &(u32, f64)| (n, d - 1, -target * part * a / area);
                step.point_loads = areas.iter().map(load).collect();
            }
        }
        m.step = Some(step);
        return export::write(&m, &file);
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
        "contact   : {} facets of the {} on {} of the {}",
        slave.num_facets(),
        if args.swap { "round body" } else { "block" },
        master.num_facets(),
        if args.swap { "block" } else { "round body" },
    );
    let unit = if d == 2 { "N/mm" } else { "N" };
    match args.press {
        Some(p) => println!("pressed   : by {p} mm at the top"),
        None => {
            println!("load      : {target:.1} {unit}, for the contact radius {radius} mm of Hertz")
        }
    }

    let dir = &args.out;
    std::fs::create_dir_all(dir).map_err(io_error)?;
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
    let mut full = 0.0; // force at the end
    let mut table = Vec::new();
    explain_newton();
    for step in 1..=args.steps {
        let share = step as f64 / args.steps as f64;
        let mut bc = fixed.clone();
        if let Some(press) = args.press {
            let top = areas.iter().map(|&(n, _)| data.dof(n as usize, d - 1));
            bc.extend(top.map(|dof| (dof, -press * share)));
        } else {
            let load = data.field_mut(names::EXTERNAL_FORCE)?;
            for &(node, a) in &areas {
                load.set(node as usize, d - 1, -target * share * part * a / area);
            }
        }
        let result = contact.solve(&mut data, &plugins, &bc, &opts);
        let title = format!("Step {step} of {}", args.steps);
        print_newton(&title, contact.log(), &result);
        let stats = result?;
        let force = match args.press {
            Some(_) => contact.force()[d - 1].abs() / part,
            None => target * share,
        };
        full = force;
        match &asm {
            Some(asm) => {
                asm.run_stage(Stage::PostProcess);
                asm.download_field(&mut data, "stress")?;
                if data.fields.contains("von_mises") {
                    asm.download_field(&mut data, "von_mises")?;
                }
            }
            None => {
                cpu::run_stage_without_matrix(&mut data, &plugins, Stage::PostProcess)?;
            }
        }
        let [low, high] = edge(&data, &contact);
        let largest = contact.pressure().iter().fold(0.0f64, |m, p| m.max(*p));
        let exact = hertz.pressure(force, 0.0);
        table.push(format!(
            "{step:7} {force:7.1}  {low:.3}-{high:.3}  {:.3}  {largest:7.1}  {exact:7.1}   {:.3}  \
             {:6}  {:6}  {:4}",
            hertz.radius(force),
            largest / exact,
            stats.active,
            stats.iterations,
            stats.linear_iterations
        ));
        io::write_vtk(&data, dir.join(format!("contact_{step:03}.vtk"))).map_err(io_error)?;
        newton.add(&stats);
        sum.iterations += stats.iterations;
        sum.linear_iterations += stats.linear_iterations;
        sum.assembly_seconds += stats.assembly_seconds;
        sum.setup_seconds += stats.setup_seconds;
        sum.solve_seconds += stats.solve_seconds;
        sum.residual = stats.residual;
    }

    println!("\n              contact radius [mm]       largest pressure [MPa]");
    println!(
        "   step   force    mesh        Hertz     mesh    Hertz   ratio   nodes  solves   PCG"
    );
    table.iter().for_each(|row| println!("{row}"));
    println!(
        "   contact radius: between the last node in contact and the next one; Hertz: for the \
         same force\n   nodes: in contact; solves: linear systems, with PCG iterations in all"
    );
    warn_if_large(hertz.radius(full));

    // Distribution of the pressure
    let gap = data.field(contact::GAP)?;
    let mut rows: Vec<[f64; 4]> = (contact.nodes().iter().zip(contact.pressure()))
        .map(|(s, &p)| {
            let r = distance(&deformed(&data, s.node));
            [r, p, hertz.pressure(full, r), gap.get(s.node as usize, 0)]
        })
        .collect();
    rows.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut csv = std::fs::File::create(dir.join("pressure.csv")).map_err(io_error)?;
    writeln!(csv, "r_mm,pressure_MPa,hertz_MPa,gap_mm").map_err(io_error)?;
    for [r, p, h, g] in &rows {
        writeln!(csv, "{r},{p},{h},{g}").map_err(io_error)?;
    }
    let (mut error, mut scale) = (0.0, 0.0);
    for (s, p) in contact.nodes().iter().zip(contact.pressure()) {
        let r = distance(&deformed(&data, s.node));
        let h = hertz.pressure(full, r);
        error += s.area * (p - h).powi(2);
        scale += s.area * h * h;
    }
    let force = contact.force()[d - 1].abs() / part;

    println!("\nAt the end");
    let line = |name: &str, value: String| println!("  {name:<30}{value}");
    line("force through the contact", format!("{force:10.2} {unit}"));
    if args.press.is_none() {
        line(
            "  relative to the load",
            format!("{:10.1e}", force / full - 1.0),
        );
    }
    line(
        "pressure, rms error to Hertz",
        format!("{:10.2} %", 100.0 * f64::sqrt(error / scale)),
    );
    if data.fields.contains("von_mises") {
        let mises = (data.field("von_mises")?.data.iter()).fold(0.0f64, |m, v| m.max(*v));
        line("largest von Mises stress", format!("{mises:10.1} MPa"));
    }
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
    println!("  pressure.csv    pressure and gap over the distance from the axis");
    Ok(())
}
