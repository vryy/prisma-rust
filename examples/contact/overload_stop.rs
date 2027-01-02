//! Self-contact: a slot in a block of steel leaves an arm that bends until it touches the
//! block it belongs to, an overload stop as in flexures and springs. One body, one mesh.
//!
//! ```text
//!                       F
//!   +-------------------v-------------------+
//!   |          arm, 2 thick                 |
//!   |     +---------------------------------+
//!   |     :  slot, 40 long, 0.5 high        :
//!   |     +-------------------------------------+
//!   | root, 10                                  |
//!   |          base, 12 high                    |
//!   +-------------------------------------------+
//!   ///////////////////////////////////////////// clamped     E = 210000 MPa, nu = 0.3
//! ```
//!
//! All lengths are in mm, forces in N per mm of depth (plane strain). `F` acts on the middle
//! of the arm.
//!
//! # Self-contact with `Contact`
//!
//! `Contact` takes two surfaces and does not mind if they belong to the same body, as long as
//! they **share no nodes**. So the two regions that will touch are named beforehand, here the
//! underside of the arm (slave) and the floor of the slot (master), both without the end of
//! the slot, where they would meet:
//!
//! ```text
//! let arm   = Surface::boundary(&data, block.clone(), |x| x[1] == SLOT && x[0] > END)?;
//! let floor = Surface::boundary(&data, block.clone(), |x| x[1] == 0.0 && x[0] > END)?;
//! let contact = Contact::new(&mut data, &arm, &floor, &fixed, 2.0 * SLOT)?;
//! ```
//!
//! There is no search for contact of a surface with itself: folds whose place is not known in
//! advance are not covered.
//!
//! # What to expect
//!
//! 1. The arm is a cantilever until its tip touches, at a force of about 10.
//! 2. The tip stays where it is and is pressed on ever harder. The arm turns there until it
//!    lies flat, at about 5 times the first force.
//! 3. The contact leaves the tip and rolls towards the load. The free end behind it is straight.
//!
//! The theory of beams has a closed solution for all three (see [`Beam`]). It assumes a rigid
//! root, but the block gives way there. The example corrects this with a slightly longer beam,
//! whose length follows from the deflection at a small load *before* the arm touches. The
//! contact is therefore not fitted to the theory. Both agree within about 1 % after that.
//!
//! Run: `cargo run --release --example overload_stop -- [--refinement <n>]
//! [--shape q4i|q4|t3|t6m] [--updated-lagrangian | --total-lagrangian | --small-strain] [--friction <mu>]
//! [--force <N/mm>] [--steps <n>] [--swap] [--out <folder>] [--e <file>] [--f32 | --f64] [--cpu | --gpu-solve] [--matrix-free]`
//!
//! `--e <file>` only exports the problem as an Abaqus input file, which `prisma --i <file>` runs
//! with `*CONTACT PAIR`.
//!
//! `--matrix-free` applies element tangents without assembling global stiffness.
//! With `--matrix-free`, contact transformations and Jacobi PCG run on the host
//! unless `--gpu-solve` moves both to the GPU. `--gpu-solve` requires a GPU adapter.
//!
//! * `--refinement` (default 1), a whole number, multiplies the number of elements in each direction.
//! * `--force` (default 120) is the largest force, reached in `--steps` (default 12) equal
//!   steps. If full Newton steps do not converge, the line search is tried, then half of the step:
//!   when the arm touches first, the nodes in contact can alternate for ever if the step is large.
//! * `--friction <mu>`: Coulomb friction, none by default. The theory has none.
//! * `--swap` makes the floor the slave.
//! * **Strain** is finite by default (`--updated-lagrangian`), with a neo-Hookean material,
//!   which is linear elasticity here, where the strain stays small.
//!
//! The default element is Q4 with incompatible modes. By default, assembly and the linear solver run on the GPU in f64,
//! or with `--f32` in f32. Without a GPU that has f64, or with `--cpu`, the CPU does both.
//!
//! In `target/overload_stop`:
//!
//! * `overload_stop_*.vtk`: the body after every step with all fields, a series for ParaView.
//!   Warp by `displacement`;
//! * `forces.csv`: the table at the end.

use hertz::Element;
use prisma::contact::{Contact, ContactOptions, ContactStats, Surface};
use prisma::elements::SolidPlugin;
use prisma::gpu::GpuAssembler;
use prisma::memory::{MemSpace, fmt_bytes, process_rss};
use prisma::model::{ContactPair, Step};
use prisma::plugins::VonMisesPlugin;
use prisma::statics::LineSearch;
use prisma::*;
use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

#[path = "../common/hertz.rs"]
mod hertz;
#[path = "../common/host.rs"]
mod host;
#[path = "../common/mesh_args.rs"]
mod mesh_args;
#[path = "../common/precision.rs"]
mod precision;
use hertz::{explain_newton, export, print_newton};
#[path = "../common/lagrangian.rs"]
mod lagrangian;
use lagrangian::Strain;
#[path = "../common/material.rs"]
#[allow(dead_code)] // only the elastic one is used
mod material;
use material::Material;

const YOUNG: f64 = 210_000.0;
const POISSON: f64 = 0.3; // the default of `Material`
/// Length and height of the slot. It begins at `x = 0`, and its floor is `y = 0`.
const LENGTH: f64 = 40.0;
const SLOT: f64 = 0.5;
/// Thickness of the arm.
const ARM: f64 = 2.0;
/// The block to the left of the slot, below it, and to the right of the arm.
const ROOT: f64 = 10.0;
const BASE: f64 = 12.0;
const BEYOND: f64 = 4.0;
/// Where the force acts, and half the width it is spread over.
const LOAD: f64 = 0.5 * LENGTH;
const SPREAD: f64 = 1.0;
/// The contact surfaces begin here, so that they do not share the end of the slot.
const END: f64 = 1.0;

struct Args {
    refinement: usize,
    element: Element,
    strain: Strain,
    friction: f64,
    force: f64,
    steps: usize,
    swap: bool,
    out: std::path::PathBuf,
    cpu: bool,
    matrix_free: bool,
    gpu_solve: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        refinement: 1,
        element: Element::Q4Incompatible,
        strain: Strain::from_args(&[Strain::Updated, Strain::Total, Strain::Small])
            .map_err(|e| e.to_string())?,
        friction: 0.0,
        force: 120.0,
        steps: 12,
        swap: false,
        out: "target/overload_stop".into(),
        cpu: false,
        matrix_free: false,
        gpu_solve: false,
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
            "--force" => a.force = number(value()?)?,
            "--steps" => a.steps = mesh_args::count(&arg, &mut args)?,
            "--shape" => a.element = Element::plane(&value()?)?,
            "--swap" => a.swap = true,
            flag if Strain::FLAGS.contains(&flag) => {} // read above
            "--out" => a.out = value()?.into(),
            "--e" => _ = value()?, // read by `export::file`
            "--gpu-solve" => a.gpu_solve = true,
            "--matrix-free" => a.matrix_free = true,
            "--cpu" => a.cpu = true,
            flag if precision::FLAGS.contains(&flag) => _ = precision::wanted()?,
            "--refinement" => a.refinement = mesh_args::count(&arg, &mut args)?,
            _ => return Err(mesh_args::unknown(&arg, "--refinement <n>")),
        }
    }
    Ok(a)
}

/// The arm as a beam without shear, clamped at one end, above a rigid floor.
///
/// With the deflections `F a^2 (3 L - a) / 6 EI` of the tip under the load `F` at `a`, and
/// `R L^3 / 3 EI` under the reaction `R` of the floor:
///
/// * the tip touches at `F = 6 EI g / (a^2 (3 L - a))`;
/// * then `R` keeps its deflection at `g`;
/// * from `F = 6 EI g / (a^2 (L - a))` on it is level there, and the contact moves to `c < L`.
///   Beyond `c` the arm is straight and without load, so at `c` the deflection is `g`, and slope
///   and moment vanish. This gives `c = a + 6 EI g / (F a^2)` and `R = F (a / c)^2`.
struct Beam {
    /// Of a unit of depth, in plane strain.
    stiffness: f64,
    /// Added to the length at the root.
    extra: f64,
}

impl Beam {
    fn new() -> Self {
        Self {
            stiffness: YOUNG / (1.0 - POISSON * POISSON) * ARM.powi(3) / 12.0,
            extra: 0.0,
        }
    }
    fn deflection(&self, force: f64) -> f64 {
        let (a, l) = (LOAD + self.extra, LENGTH + self.extra);
        force * a * a * (3.0 * l - a) / (6.0 * self.stiffness)
    }
    /// Choose `extra` such that the tip sinks by `deflection` under `force`.
    fn fit(&mut self, force: f64, deflection: f64) {
        let (mut low, mut high) = (0.0, LENGTH);
        for _ in 0..60 {
            self.extra = 0.5 * (low + high);
            match self.deflection(force) < deflection {
                true => low = self.extra,
                false => high = self.extra,
            }
        }
    }
    /// Force at which the tip touches, and at which the contact leaves it.
    fn limits(&self) -> [f64; 2] {
        let (a, l) = (LOAD + self.extra, LENGTH + self.extra);
        [3.0 * l - a, l - a].map(|d| 6.0 * self.stiffness * SLOT / (a * a * d))
    }
    /// Force on the floor and where it acts, if there is contact.
    fn contact(&self, force: f64) -> Option<[f64; 2]> {
        let (a, l) = (LOAD + self.extra, LENGTH + self.extra);
        let [touches, rolls] = self.limits();
        if force <= touches {
            None
        } else if force <= rolls {
            let excess = self.deflection(force) - SLOT;
            Some([3.0 * self.stiffness * excess / l.powi(3), LENGTH])
        } else {
            let c = a + 6.0 * self.stiffness * SLOT / (force * a * a);
            Some([force * (a / c).powi(2), c - self.extra])
        }
    }
}

/// The whole block with its slot, in one mesh.
fn mesh(refinement: usize) -> (Vec<f64>, Vec<u32>) {
    // positions of the grid lines, for parts with a length and a size of the elements
    let lines = |start: f64, parts: [(f64, f64); 3]| {
        let mut x = vec![start];
        for (length, size) in parts {
            let n = (length / size).round() as usize * refinement;
            let first = x[x.len() - 1];
            x.extend((1..=n).map(|i| first + length * i as f64 / n as f64));
        }
        x
    };
    let x = lines(-ROOT, [(ROOT, 1.0), (LENGTH, 1.0), (BEYOND, 1.0)]);
    let y = lines(-BASE, [(BASE, 1.5), (SLOT, 0.5), (ARM, 0.5)]);
    let mut ids = HashMap::new();
    let (mut coords, mut conn) = (Vec::new(), Vec::new());
    for j in 0..y.len() - 1 {
        for i in 0..x.len() - 1 {
            let (cx, cy) = (0.5 * (x[i] + x[i + 1]), 0.5 * (y[j] + y[j + 1]));
            let slot = cx > 0.0 && cy > 0.0 && cy < SLOT;
            if slot || (cx > LENGTH && cy > 0.0) {
                continue;
            }
            for (i, j) in [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)] {
                conn.push(*ids.entry((i, j)).or_insert_with(|| {
                    coords.extend([x[i], y[j]]);
                    (coords.len() / 2 - 1) as u32
                }));
            }
        }
    }
    (coords, conn)
}

/// State after a step.
struct Row {
    force: f64,
    /// How far the tip sank.
    tip: f64,
    contact: f64,
    /// Mean position of the contact, weighted with the pressure, in the deformed state.
    centre: f64,
    /// First and last node in contact.
    range: [f64; 2],
    peak: f64,
    stats: ContactStats,
}

fn evaluate(
    data: &GlobalData,
    contact: &Contact,
    tip: usize,
    force: f64,
    stats: ContactStats,
) -> Result<Row> {
    let u = data.field(names::DISPLACEMENT)?;
    let (mut sum, mut moment, mut peak) = (0.0, 0.0, 0.0f64);
    let mut range = [f64::MAX, f64::MIN];
    for (a, s) in contact.nodes().iter().enumerate() {
        if contact.status()[a].closed() {
            let (n, p) = (s.node as usize, contact.pressure()[a]);
            let x = data.coords().get(n, 0) + u.get(n, 0);
            sum += p * s.area;
            moment += p * s.area * x;
            peak = peak.max(p);
            range = [range[0].min(x), range[1].max(x)];
        }
    }
    Ok(Row {
        force,
        tip: -u.get(tip, 1),
        contact: contact.force()[1].abs(),
        centre: moment / sum,
        range,
        peak,
        stats,
    })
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
            for field in ["stress", "von_mises"] {
                if data.fields.contains(field) {
                    asm.download_field(data, field)?;
                }
            }
        }
        None => {
            cpu::run_stage_without_matrix(data, plugins, Stage::PostProcess)?;
        }
    }
    io::write_vtk(data, dir.join(format!("overload_stop_{step:03}.vtk")))
        .map_err(|e| Error::Input(e.to_string()))
}

fn main() -> Result<()> {
    let export = hertz::export::file()?;
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let io_error = |e: std::io::Error| Error::Input(e.to_string());
    let timer = Instant::now();

    let (coords, conn) = mesh_gen::convert(
        args.element.shape(),
        mesh(args.refinement),
        mesh_gen::midpoint,
    );
    let mut data = GlobalData::new(2, 2, coords)?;
    let steel = Material::linear(YOUNG);
    let solid = args.element.solid(args.strain)?;
    let name = ElementKernel::name(&solid).to_string();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(solid))?;
    let mut kernels = vec![name.as_str()];
    // of the Cauchy stress, which the total Lagrangian formulation does not have
    if args.strain != Strain::Total {
        plugins.add(VonMisesPlugin)?;
        kernels.push("von_mises");
    }
    let block = data.add_block("block", args.element.shape().num_nodes(), &conn, &kernels)?;
    plugins.setup(&mut data)?;
    steel.apply(&mut data, block.clone())?;

    // The two parts of the surface that will touch: of the same body, without common nodes.
    let at = |a: f64, b: f64| (a - b).abs() < 1e-9;
    let arm = Surface::boundary(&data, block.clone(), |x| {
        at(x[1], SLOT) && x[0] > END - 1e-9
    })?;
    let floor = Surface::boundary(&data, block.clone(), |x| at(x[1], 0.0) && x[0] > END - 1e-9)?;
    let fixed: Vec<(usize, f64)> = (0..data.num_nodes())
        .filter(|&n| at(data.coords().get(n, 1), -BASE))
        .flat_map(|n| [(data.dof(n, 0), 0.0), (data.dof(n, 1), 0.0)])
        .collect();
    let load = Surface::boundary(&data, block, |x| {
        at(x[1], SLOT + ARM) && (x[0] - LOAD).abs() < SPREAD + 1e-9
    })?
    .nodal_areas(&data);
    let width: f64 = load.iter().map(|l| l.1).sum();
    let tip = (0..data.num_nodes())
        .find(|&n| at(data.coords().get(n, 0), LENGTH) && at(data.coords().get(n, 1), SLOT))
        .expect("the mesh has a node at the corner of the arm");

    // Contact, before the assembler is created, because it adds fields. The slot is only 0.5
    // high, so nothing further apart than twice that can touch.
    let (slave, master) = match args.swap {
        true => (&floor, &arm),
        false => (&arm, &floor),
    };
    let mut contact = Contact::new(&mut data, slave, master, &fixed, 2.0 * SLOT)?;
    if args.friction > 0.0 {
        contact = contact.friction(args.friction);
    }

    let beam = Beam::new();
    // a load far below contact, to find the flexibility of the root
    let small = (0.25 * beam.limits()[0]).min(args.force);
    if let Some(file) = export {
        let body = export::Body {
            name: "BLOCK",
            elems: 0..data.num_elements(),
            element: args.element.element_type(),
            material: hertz::elastic(args.strain, [YOUNG, POISSON]),
        };
        let mut m = export::bodies(&data, vec![body]);
        m.title = "A bending arm touches the block that it belongs to (mm, N, MPa)\n\
                   Written by the example overload_stop with --e"
            .into();
        export::supports(&mut m, &data, &fixed);
        let most = args.steps as f64;
        // the force of the small load comes first
        let first = most * small / args.force;
        let mut ends: Vec<f64> = (1..=args.steps).map(|i| i as f64).collect();
        if first < 1.0 {
            ends.insert(0, first);
        }
        let share = |&(n, a): &(u32, f64)| (n, 1, -args.force * a / width);
        m.step = Some(Step {
            point_loads: load.iter().map(share).collect(),
            ..export::step(&ends, !args.strain.is_small())
        });
        m.contact_pair = Some(ContactPair {
            reach: Some(2.0 * SLOT),
            ..export::contact(&data, slave, master, args.friction)
        });
        return export::write(&m, &file);
    }

    let (ctx, precision) = hertz::device(args.cpu, args.gpu_solve, precision::Default::F64OrCpu)?;
    let asm = hertz::assembler(ctx.as_ref(), &data, &plugins, precision, args.matrix_free)?;
    let (mut contact, solver) = hertz::solver(
        contact,
        ctx.as_ref().zip(asm.as_ref()),
        args.matrix_free,
        args.gpu_solve,
    );

    match &ctx {
        Some(ctx) => println!("device    : {}, {precision:?}", ctx.describe()),
        None => println!("device    : CPU, F64"),
    }
    host::print(10);
    println!(
        "mesh      : one body, {} {name} elements, {} dofs",
        data.num_elements(),
        data.num_dofs()
    );
    println!("material  : {steel}");
    println!("strain    : {}", args.strain.describe());
    println!(
        "contact   : {} facets of the {} (slave) on {} of the {}, {}",
        slave.num_facets(),
        if args.swap { "floor" } else { "arm" },
        master.num_facets(),
        if args.swap { "arm" } else { "floor" },
        match args.friction > 0.0 {
            true => format!("friction {}", args.friction),
            false => "no friction (--friction <mu> turns it on)".into(),
        }
    );

    let dir = &args.out;
    std::fs::create_dir_all(dir).map_err(io_error)?;
    let opts = ContactOptions {
        tol: precision::tolerance(precision, 1e-7, 1e-4),
        // with friction convergence is linear
        max_iter: 80,
        line_search: LineSearch::WhenNeeded,
        ..Default::default()
    };
    let mut beam = beam;
    let rigid = beam.limits()[0];
    let mut rows: Vec<Row> = Vec::new();
    let (mut at, mut cuts) = (0.0, 0);
    explain_newton();
    for step in 0..=args.steps {
        let goal = match step {
            0 => small,
            _ => args.force * step as f64 / args.steps as f64,
        };
        let start = at;
        // parts of the step that are done, and to be done next
        let (mut done, mut part) = (0.0, 1.0);
        let mut total = ContactStats::default();
        while done < 1.0 {
            let next = start + (done + part) * (goal - start);
            let f = data.field_mut(names::EXTERNAL_FORCE)?;
            (load.iter()).for_each(|&(n, a)| f.set(n as usize, 1, -next * a / width));
            let result = contact.solve(&mut data, &plugins, &fixed, &opts);
            let title = match step {
                0 => format!("Small load before contact: F = {next:.3}"),
                _ => format!("Step {step} of {}: F = {next:.3}", args.steps),
            };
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
                    (total.active, total.stick) = (stats.active, stats.stick);
                    total.residual = stats.residual;
                }
                Err(e) if part < 0.01 => return Err(e),
                Err(_) => {
                    part *= 0.5;
                    cuts += 1;
                    println!("   again with half of the step");
                }
            }
        }
        write_step(&mut data, &plugins, asm.as_ref(), dir, step)?;
        let row = evaluate(&data, &contact, tip, goal, total)?;
        if step == 0 {
            beam.fit(row.force, row.tip);
        }
        rows.push(row);
    }

    let [touches, rolls] = beam.limits();
    println!("\nBeam");
    let line = |name: &str, value: String| println!("  {name:<38}{value}");
    line("longer at the root by", format!("{:8.3} mm", beam.extra));
    line(
        "the tip touches at F =",
        format!("{touches:8.3} N/mm ({rigid:.3} with a rigid root)"),
    );
    line("the contact leaves it at F =", format!("{rolls:8.3} N/mm"));

    println!(
        "\n   step         F      tip   contact R    R beam    error   centre  c beam       range     \
         largest p  nodes  solves   PCG"
    );
    let mut table = std::fs::File::create(dir.join("forces.csv")).map_err(io_error)?;
    writeln!(
        table,
        "step,F,tip,R,R_beam,centre,centre_beam,first,last,largest_pressure,nodes"
    )
    .map_err(io_error)?;
    let mut largest = 0.0f64;
    for (step, r) in rows.iter().enumerate() {
        let theory = beam.contact(r.force);
        let closed = r.stats.active > 0;
        print!("{step:7}  {:8.3}  {:7.4}", r.force, r.tip);
        match (closed, theory) {
            (true, Some([force, c])) => {
                let error = r.contact / force - 1.0;
                // just after the arm touches R is almost zero, and so is what it is compared with
                if force > 0.05 * r.force {
                    largest = largest.max(error.abs());
                }
                print!(
                    "  {:10.3}  {force:8.3}  {:5.1} %  {:7.2}  {c:6.2}",
                    r.contact,
                    100.0 * error,
                    r.centre
                );
            }
            (true, None) => print!(
                "  {:10.3}         -        -  {:7.2}       -",
                r.contact, r.centre
            ),
            (false, Some([force, c])) => {
                print!("           -  {force:8.3}        -        -  {c:6.2}")
            }
            (false, None) => print!("           -         -        -        -       -"),
        }
        match closed {
            true => print!("  {:5.2} - {:5.2}  {:9.1}", r.range[0], r.range[1], r.peak),
            false => print!("              -          -"),
        }
        println!(
            "  {:5}  {:6}  {:4}",
            r.stats.active, r.stats.iterations, r.stats.linear_iterations
        );
        let or_empty = |on: bool, v: f64| if on { v.to_string() } else { String::new() };
        let [force, c] = theory.unwrap_or([0.0, f64::NAN]);
        writeln!(
            table,
            "{step},{},{},{},{force},{},{},{},{},{},{}",
            r.force,
            r.tip,
            r.contact,
            or_empty(closed, r.centre),
            or_empty(theory.is_some(), c),
            or_empty(closed, r.range[0]),
            or_empty(closed, r.range[1]),
            r.peak,
            r.stats.active
        )
        .map_err(io_error)?;
    }
    println!(
        "   F: force on the arm in N/mm; tip: how far its end sank, at most the slot of {SLOT} mm\n   \
         contact R: force between arm and floor in N/mm; R beam: that of the theory\n   \
         centre: where R acts, in mm from the end of the slot; c beam: that of the theory\n   \
         range: first and last node in contact; largest p: pressure in MPa\n   \
         solves: linear systems; PCG: their iterations. Step 0 is the small load."
    );
    println!(
        "\n  largest error of R where it is above 5 % of F  {:6.1} %",
        100.0 * largest
    );
    let last = &rows[rows.len() - 1].stats;
    println!(
        "  forces out of balance                          {:6.1e}",
        last.residual
    );

    let sum = |f: &dyn Fn(&ContactStats) -> f64| rows.iter().map(|r| f(&r.stats)).sum::<f64>();
    let (solves, iterations) = (
        sum(&|s| s.iterations as f64),
        sum(&|s| s.linear_iterations as f64),
    );
    println!(
        "\nsolve     : {solver}, {solves} linear systems, {iterations} iterations \
         ({:.1} per system)",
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
    if !args.matrix_free {
        println!("            {solves} AMG setups, one for each system; the last one:");
    }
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
    println!("  overload_stop_*.vtk   the body, a series for ParaView");
    println!("  forces.csv           the table above");
    Ok(())
}
