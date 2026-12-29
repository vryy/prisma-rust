//! Self-contact: a long, tapered beam bends inwards and rolls up into a spiral, until its
//! turns lie on each other. One body, one mesh, straight at the start.
//!
//! ```text
//!  /|
//!  /|=================-------------------   ) turned and led along the curl
//!  /|
//!  clamped, 1.05 thick        100 long        tip, 0.75 thick     E = 10 MPa, nu = 0.3
//! ```
//!
//! Lengths are in mm, forces in N per mm of depth (plane strain).
//!
//! # Why a spiral
//!
//! A bending moment `M` gives a beam the curvature `M / EI`, with `EI` proportional to the
//! cube of the thickness. A beam of constant thickness becomes a circle and its tip runs
//! into the clamped end. This one gets thinner towards the tip, so the tip curls more and
//! passes inside.
//!
//! The tip is gripped: its face stays plane, and turns and moves as that of a beam under a
//! pure moment does ([`Beam`]). As long as nothing touches, the grip therefore has to exert just
//! this moment and almost no force, which the example checks. Later the turns touch, first at the
//! tip, and press on each other. The theory does not know about that, and a force arises.
//!
//! # Contact of a body with itself
//!
//! The two long sides are the two contact surfaces. They share no nodes, so `Contact` takes
//! them although they belong to the same beam:
//!
//! ```text
//! let contact = Contact::new_apart(&mut data, &outside, &inside, &fixed, REACH)?;
//! ```
//!
//! * **`new_apart`**, because the sides of a straight beam do not face each other yet.
//! * **`REACH` is less than the thickness.** The two sides of the *same* piece of the beam face
//!   away from each other, which is taken for an overlap as deep as the beam is thick. A smaller
//!   reach leaves it out, and also the turn after the next one.
//! * **Small steps.** For the same reason turns must not come closer by more than `REACH` in one
//!   step, or they pass each other unseen.
//!
//! # Large rotation
//!
//! In every step the tip turns by about 10 degrees and moves by several mm. Newton's method
//! would move all nodes along straight lines, which stretches the beam badly. So every step
//! starts from a guess ([`Sections`]): each cross-section goes on turning, and its shape goes on
//! changing, as in the last step, and the beam is put together again from these. Without contact
//! one or two linear systems per step are then enough.
//!
//! # Friction
//!
//! With `--friction <mu>` the turns rub on each other. The slip `w` counts from the last solution
//! and not from the guess, which is why the example calls `Contact::solve_from`, and in a frame
//! that turns with the beam.
//!
//! The turns are so soft along the beam that nodes which change between stick and slip
//! overshoot and change back for ever. So the friction is smooth, `Contact::creep`:
//! `t = mu p w / sqrt(w^2 + c^2)` with `c` from `--creep`. In a step the turns slip by about 0.15 mm,
//! where `c = 0.01` mm changes the friction by 0.2 %. Where they hardly slip it is too small: at 4.5
//! turns with `mu = 0.3`, a third of this `c` raises the moment by 0.7 %.
//!
//! `--unwind` turns the tip back to where it was. Without friction the moment on the way back
//! is that on the way there. With friction it is smaller, and the work that the grip does
//! in the whole loop is that of the friction: two numbers that the example finds independently
//! of each other, from the forces of the grip and from friction and slip in the contact.
//!
//! Run: `cargo run --release --example self_contact [refinement]
//! [--updated-lagrangian | --total-lagrangian] [--friction <mu>] [--creep <mm>] [--unwind]
//! [--turns <n>] [--steps <n>] [--swap] [--log] [--out <folder>] [--cpu]`
//!
//! * `refinement` (default 1), a whole number, multiplies the number of elements in each
//!   direction.
//! * `--turns` (default 4.5): how far the tip turns. At most 4.5; soon after that the
//!   roll runs into the clamped end.
//! * `--friction` (default 0), from 0 to 1, and `--creep` (default 0.01), above 0.
//! * `--steps` (default 36 for each turn), as many again with `--unwind`. A step that does not converge is cut into halves.
//! * `--swap` makes the inside the slave, which is worse: where the beam ends, it covers
//!   facets of the inside of the next turn only in part, which gives false pressures there and a
//!   force on the grip that is about ten times too large.
//! * `--log` prints the Newton iterations of each step.
//!
//! Elements are Q4 with incompatible modes and neo-Hookean material. Assembly and linear
//! solver run on the GPU in f64. Without a GPU that has f64, or with `--cpu`, the CPU does both.
//!
//! In `target/self_contact`:
//!
//! * `self_contact_*.vtk`: the beam after every step with all fields, a series for ParaView.
//!   Warp by `displacement`;
//! * `forces.csv`: the table.

use prisma::contact::{Contact, ContactOptions, ContactStats, Surface};
use prisma::elements::{Shape, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::memory::{MemSpace, fmt_bytes, process_rss};
use prisma::plugins::VonMisesPlugin;
use prisma::statics::LineSearch;
use prisma::*;
use std::f64::consts::TAU;
use std::io::Write;
use std::time::Instant;

#[path = "../common/hertz.rs"]
mod hertz;
use hertz::{explain_newton, print_newton};
#[path = "../common/lagrangian.rs"]
mod lagrangian;
use lagrangian::Strain;
#[path = "../common/material.rs"]
#[allow(dead_code)] // only the elastic one is used
mod material;
use material::Material;

const YOUNG: f64 = 10.0;
const POISSON: f64 = 0.3; // the default of `Material`
const LENGTH: f64 = 100.0;
/// Thickness at the clamped end and at the tip.
const THICKNESS: [f64; 2] = [1.05, 0.75];
/// Less than the least thickness.
const REACH: f64 = 0.6;
/// Elements along the beam and through its thickness.
const CELLS: [usize; 2] = [200, 2];
const MAX_TURNS: f64 = 4.5;

struct Args {
    refinement: usize,
    strain: Strain,
    friction: f64,
    creep: f64,
    unwind: bool,
    turns: f64,
    steps: Option<usize>,
    swap: bool,
    log: bool,
    out: std::path::PathBuf,
    cpu: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        refinement: 1,
        strain: Strain::from_args(&[Strain::Updated, Strain::Total]).map_err(|e| e.to_string())?,
        friction: 0.0,
        creep: 0.01,
        unwind: false,
        turns: MAX_TURNS,
        steps: None,
        swap: false,
        log: false,
        out: "target/self_contact".into(),
        cpu: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        let count = |name: &str, v: String| match v.parse::<usize>() {
            Ok(n) if n > 0 => Ok(n),
            _ => Err(format!("{name} {v}: must be a whole number above 0")),
        };
        match arg.as_str() {
            "--turns" => {
                let v = value()?;
                a.turns = match v.parse::<f64>() {
                    Ok(n) if n > 0.0 && n <= MAX_TURNS => n,
                    _ => return Err(format!("--turns {v}: must be above 0, at most {MAX_TURNS}")),
                }
            }
            "--steps" => a.steps = Some(count("--steps", value()?)?),
            "--friction" => {
                let v = value()?;
                a.friction = match v.parse::<f64>() {
                    Ok(mu) if (0.0..=1.0).contains(&mu) => mu,
                    _ => return Err(format!("--friction {v}: must be from 0 to 1")),
                }
            }
            "--creep" => {
                let v = value()?;
                a.creep = match v.parse::<f64>() {
                    Ok(c) if c > 0.0 && c.is_finite() => c,
                    _ => return Err(format!("--creep {v}: must be a positive length")),
                }
            }
            "--unwind" => a.unwind = true,
            "--swap" => a.swap = true,
            "--log" => a.log = true,
            flag if Strain::FLAGS.contains(&flag) => {} // read above
            "--out" => a.out = value()?.into(),
            "--cpu" => a.cpu = true,
            _ if arg.starts_with("--") => return Err(format!("{arg}: no such option")),
            _ => a.refinement = count("refinement", arg)?,
        }
    }
    Ok(a)
}

type P2 = [f64; 2];

fn rotate(v: P2, angle: f64) -> P2 {
    let (s, c) = angle.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

fn norm(v: P2) -> f64 {
    v[0].hypot(v[1])
}

fn thickness(x: f64) -> f64 {
    THICKNESS[0] + (THICKNESS[1] - THICKNESS[0]) * x / LENGTH
}

/// The beam under a pure moment, without contact: curvature `M / EI`, no change of length.
struct Beam;

impl Beam {
    /// Rotation at `x` for a unit moment: the integral of `1 / EI` from the clamped end.
    fn flexibility(x: f64) -> f64 {
        let slope = (THICKNESS[0] - THICKNESS[1]) / LENGTH;
        let part = |t: f64| 1.0 / (2.0 * slope * t * t);
        12.0 * (1.0 - POISSON * POISSON) / YOUNG * (part(thickness(x)) - part(THICKNESS[0]))
    }
    /// Where the middle of the tip is.
    fn tip(moment: f64) -> P2 {
        let n = 4000;
        let d = LENGTH / n as f64;
        (0..n).fold([0.0; 2], |p, i| {
            let (s, c) = (moment * Self::flexibility((i as f64 + 0.5) * d)).sin_cos();
            [p[0] + d * c, p[1] + d * s]
        })
    }
}

/// The deformed beam, taken apart into its cross-sections: for each one its rotation, the way
/// from the one before in the frame turned by the mean of the two, and its nodes relative to
/// its middle in its own frame. These numbers change little and smoothly from step to step
/// while the beam turns, so they can be extrapolated, unlike the positions.
struct Sections {
    /// From the clamped end to the tip, each from the outside to the inside of the curl.
    nodes: Vec<Vec<usize>>,
}

impl Sections {
    fn new(data: &GlobalData) -> Self {
        let mut order: Vec<usize> = (0..data.num_nodes()).collect();
        let x = |n: usize| data.coords().entity(n);
        order.sort_by(|&a, &b| x(a).partial_cmp(x(b)).expect("coordinates are finite"));
        let across = order.iter().filter(|&&n| x(n)[0] == 0.0).count();
        Self {
            nodes: order.chunks(across).map(<[usize]>::to_vec).collect(),
        }
    }
    fn take_apart(&self, position: &[f64]) -> Vec<Vec<f64>> {
        let at = |n: usize| [position[2 * n], position[2 * n + 1]];
        let (mut angle, mut middle) = (0.0, [0.0; 2]);
        (self.nodes.iter())
            .map(|nodes| {
                let (p, q) = (at(nodes[0]), at(nodes[nodes.len() - 1]));
                // the one of all equivalent angles that is next to that of the last section
                let new = (p[0] - q[0]).atan2(q[1] - p[1]);
                let new = new + TAU * ((angle - new) / TAU).round();
                let centre = [0, 1].map(|i| 0.5 * (p[i] + q[i]));
                let way = [0, 1].map(|i| centre[i] - middle[i]);
                let mut values = vec![new];
                values.extend(rotate(way, -0.5 * (angle + new)));
                for &n in nodes {
                    let p = at(n);
                    values.extend(rotate([p[0] - centre[0], p[1] - centre[1]], -new));
                }
                (angle, middle) = (new, centre);
                values
            })
            .collect()
    }
    /// The inverse of [`take_apart`](Self::take_apart).
    fn put_together(&self, sections: &[Vec<f64>]) -> Vec<f64> {
        let mut position = vec![0.0; 2 * self.nodes.iter().map(Vec::len).sum::<usize>()];
        let (mut angle, mut middle) = (0.0, [0.0; 2]);
        for (nodes, values) in self.nodes.iter().zip(sections) {
            let way = rotate([values[1], values[2]], 0.5 * (angle + values[0]));
            (0..2).for_each(|i| middle[i] += way[i]);
            angle = values[0];
            for (&n, v) in nodes.iter().zip(values[3..].chunks(2)) {
                let v = rotate([v[0], v[1]], angle);
                (0..2).for_each(|i| position[2 * n + i] = middle[i] + v[i]);
            }
        }
        position
    }
}

/// State after a step.
struct Row {
    turns: f64,
    /// Moment and force that the grip exerts on the tip, and the moment of the theory.
    moment: f64,
    theory: f64,
    force: P2,
    /// Middle of the tip.
    middle: P2,
    peak: f64,
    /// Largest overlap, as a mean around a node.
    overlap: f64,
    /// Sums over the parts of the step for `slip` and `dissipated`.
    stats: ContactStats,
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
            cpu::run_stage(data, plugins, Stage::PostProcess)?;
        }
    }
    io::write_vtk(data, dir.join(format!("self_contact_{step:03}.vtk")))
        .map_err(|e| Error::Input(e.to_string()))
}

fn main() -> Result<()> {
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let io_error = |e: std::io::Error| Error::Input(e.to_string());
    let timer = Instant::now();

    // A box, tapered
    let [along, across] = CELLS.map(|n| n * args.refinement);
    let (mut coords, conn) = mesh_gen::box_mesh(Shape::Q4, [along, across, 0], [LENGTH, 1.0, 0.0]);
    (coords.chunks_mut(2)).for_each(|p| p[1] = (p[1] - 0.5) * thickness(p[0]));
    let mut data = GlobalData::new(2, 2, coords)?;
    let rubber = Material::linear(YOUNG);
    let solid = rubber.element(Shape::Q4, args.strain)?.incompatible()?;
    let name = ElementKernel::name(&solid).to_string();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(solid))?;
    let mut kernels = vec![name.as_str()];
    // of the Cauchy stress, which the total Lagrangian formulation does not have
    if args.strain != Strain::Total {
        plugins.add(VonMisesPlugin)?;
        kernels.push("von_mises");
    }
    let body = data.add_block("beam", 4, &conn, &kernels)?;
    plugins.setup(&mut data)?;
    rubber.apply(&mut data, body.clone())?;

    // The two long sides: of the same body, without common nodes. The beam curls upwards.
    let side = |sign: f64| {
        Surface::boundary(&data, body.clone(), |x| {
            (x[1] - sign * 0.5 * thickness(x[0])).abs() < 1e-9
        })
    };
    let (inside, outside) = (side(1.0)?, side(-1.0)?);
    let sections = Sections::new(&data);
    let (clamped, tip) = (&sections.nodes[0], &sections.nodes[along]);
    let mut fixed: Vec<(usize, f64)> = (clamped.iter().chain(tip))
        .flat_map(|&n| [(data.dof(n, 0), 0.0), (data.dof(n, 1), 0.0)])
        .collect();
    let grip = 2 * clamped.len(); // first dof of the tip in `fixed`

    // Contact, before the assembler is created, because it adds fields.
    let (slave, master) = match args.swap {
        true => (&inside, &outside),
        false => (&outside, &inside),
    };
    let mut contact = Contact::new_apart(&mut data, slave, master, &fixed, REACH)?;
    if args.friction > 0.0 {
        contact = contact.friction(args.friction).creep(args.creep);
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
        "mesh      : one body, {along} x {across} {name} elements, {} dofs",
        data.num_dofs()
    );
    println!("material  : {rubber}, neo-Hookean");
    println!("strain    : {}", args.strain.describe());
    println!(
        "contact   : between the two long sides, the {} is the slave; {}",
        if args.swap { "inside" } else { "outside" },
        match args.friction > 0.0 {
            true => format!("friction {}, smooth over {} mm", args.friction, args.creep),
            false => "no friction (--friction <mu> turns it on)".into(),
        }
    );

    let dir = &args.out;
    std::fs::create_dir_all(dir).map_err(io_error)?;
    let opts = ContactOptions {
        tol: 1e-6,
        // a step that takes longer is better cut into halves
        // With friction convergence is linear, and the line search does not know its work.
        // If it takes longer it hardly ever ends, and half of the step is faster.
        max_iter: if args.friction > 0.0 { 20 } else { 30 },
        max_iter_line_search: 60,
        line_search: match args.friction > 0.0 {
            true => LineSearch::Never,
            false => LineSearch::WhenNeeded,
        },
        ..Default::default()
    };
    let steps = (args.steps).unwrap_or((36.0 * args.turns).ceil() as usize);
    let flexibility = Beam::flexibility(LENGTH);
    let largest = args.turns * TAU / flexibility;
    let straight = data.coords().data.clone();
    let mut state = sections.take_apart(&straight);
    // Change of each number of `state` for a unit of moment, at first that of the theory
    let mut rates: Vec<Vec<f64>> = (state.iter().zip(&sections.nodes))
        .map(|(s, nodes)| {
            let mut rate = vec![0.0; s.len()];
            rate[0] = Beam::flexibility(straight[2 * nodes[0]]);
            rate
        })
        .collect();

    if args.log {
        explain_newton();
    }
    println!(
        "\n   turns: of the tip; M: moment of the grip in N, and that of a beam without contact\n   \
         force: of the grip in N/mm, almost zero without contact; nodes: in contact\n   \
         slip: the largest in this step in mm, 0 without friction\n   \
         largest p: pressure in MPa; solves: linear systems; PCG: their iterations\n"
    );
    let header =
        "   step   turns         M    M beam     force  nodes     slip  largest p  solves    PCG";
    println!("{header}");
    let mut table = std::fs::File::create(dir.join("forces.csv")).map_err(io_error)?;
    writeln!(
        table,
        "step,turns,M,M_beam,force,nodes,slip,friction_work,largest_pressure"
    )
    .map_err(io_error)?;
    write_step(&mut data, &plugins, asm.as_ref(), dir, 0)?;
    let mut rows: Vec<Row> = Vec::new();
    let (mut at, mut cuts) = (0.0, 0);
    let all = if args.unwind { 2 * steps } else { steps };
    for step in 1..=all {
        let start = at;
        // there and back
        let goal = largest * step.min(2 * steps - step) as f64 / steps as f64;
        // parts of the step that are done, and to be done next
        let (mut done, mut part) = (0.0, 1.0);
        let mut total = ContactStats::default();
        while done < 1.0 {
            let next = start + (done + part) * (goal - start);
            // the grip
            let (middle, angle) = (Beam::tip(next), next * flexibility);
            for (j, &n) in tip.iter().enumerate() {
                let v = rotate([0.0, straight[2 * n + 1]], angle);
                (0..2).for_each(|i| {
                    fixed[grip + 2 * j + i].1 = middle[i] + v[i] - straight[2 * n + i];
                });
            }
            // the guess
            let guess: Vec<Vec<f64>> = (state.iter().zip(&rates))
                .map(|(s, r)| s.iter().zip(r).map(|(s, r)| s + r * (next - at)).collect())
                .collect();
            let guess = sections.put_together(&guess);
            let guess: Vec<f64> = guess.iter().zip(&straight).map(|(x, o)| x - o).collect();

            let result = contact.solve_from(&guess, &mut data, &plugins, &fixed, &opts);
            if args.log {
                let title = format!("Step {step} of {all}: {:.4} turns", angle / TAU);
                print_newton(&title, contact.log(), &result);
            }
            match result {
                Ok(stats) => {
                    let u = &data.field(names::DISPLACEMENT)?.data;
                    let position: Vec<f64> = u.iter().zip(&straight).map(|(u, x)| u + x).collect();
                    let new = sections.take_apart(&position);
                    for ((rate, new), old) in rates.iter_mut().zip(&new).zip(&state) {
                        for ((rate, new), old) in rate.iter_mut().zip(new).zip(old) {
                            *rate = (new - old) / (next - at);
                        }
                    }
                    state = new;
                    done += part;
                    at = next;
                    total.iterations += stats.iterations;
                    total.linear_iterations += stats.linear_iterations;
                    total.assembly_seconds += stats.assembly_seconds;
                    total.setup_seconds += stats.setup_seconds;
                    total.solve_seconds += stats.solve_seconds;
                    total.dissipated += stats.dissipated;
                    total.slip += stats.slip;
                    total.active = stats.active;
                    total.residual = stats.residual;
                }
                Err(e) if part < 0.02 => return Err(e),
                Err(_) => {
                    part *= 0.5;
                    cuts += 1;
                }
            }
        }
        write_step(&mut data, &plugins, asm.as_ref(), dir, step)?;

        // what the grip exerts: the forces out of balance at the tip
        let r = match &asm {
            Some(asm) => asm.download_residual()?,
            None => cpu::assemble(&mut data, &plugins)?.1,
        };
        let (u, middle) = (data.field(names::DISPLACEMENT)?, Beam::tip(at));
        let (mut force, mut moment) = ([0.0; 2], 0.0);
        for &n in tip {
            let f = [r[2 * n], r[2 * n + 1]];
            let arm = [0, 1].map(|i| straight[2 * n + i] + u.get(n, i) - middle[i]);
            (0..2).for_each(|i| force[i] += f[i]);
            moment += arm[0] * f[1] - arm[1] * f[0];
        }
        let row = Row {
            turns: at * flexibility / TAU,
            moment,
            theory: at,
            force,
            middle,
            peak: contact.pressure().iter().fold(0.0, |m, p| m.max(*p)),
            overlap: contact.log().last().map_or(0.0, |i| i.penetration),
            stats: total,
        };
        println!(
            "{step:7}  {:6.3}  {:8.5}  {:8.5}  {:8.5}  {:5}  {:7.4}  {:9.4}  {:6}  {:5}",
            row.turns,
            row.moment,
            row.theory,
            norm(row.force),
            row.stats.active,
            row.stats.slip,
            row.peak,
            row.stats.iterations,
            row.stats.linear_iterations
        );
        writeln!(
            table,
            "{step},{},{},{},{},{},{},{},{}",
            row.turns,
            row.moment,
            row.theory,
            norm(row.force),
            row.stats.active,
            row.stats.slip,
            row.stats.dissipated,
            row.peak
        )
        .map_err(io_error)?;
        rows.push(row);
    }
    println!("{header}");

    let line = |name: &str, value: String| println!("  {name:<46}{value}");
    let free = (rows.iter().position(|r| r.stats.active > 0)).unwrap_or(rows.len());
    println!("\nBefore contact");
    let worst = |f: &dyn Fn(&Row) -> f64| rows[..free].iter().fold(0.0f64, |m, r| m.max(f(r)));
    line(
        "moment, largest difference to the theory",
        format!(
            "{:8.2} %",
            100.0 * worst(&|r| (r.moment / r.theory - 1.0).abs())
        ),
    );
    line(
        "force, at most",
        format!("{:8.1e} N/mm", worst(&|r| norm(r.force))),
    );
    println!("With contact");
    match rows.get(free) {
        Some(r) => line(
            "the beam first touches itself at",
            format!("{:8.2} turns", r.turns),
        ),
        None => println!("  the beam does not touch itself"),
    }
    let last = &rows[steps - 1];
    println!("At {} turns", args.turns);
    line("moment", format!("{:9.5} N", last.moment));
    line("force", format!("{:8.1e} N/mm", norm(last.force)));
    line("nodes in contact", format!("{:8}", last.stats.active));
    line(
        "largest overlap, mean around a node",
        format!("{:8.1e} mm", last.overlap),
    );
    line(
        "forces out of balance",
        format!("{:8.1e}", last.stats.residual),
    );
    if args.friction > 0.0 || args.unwind {
        // Work of the grip, with the mean of the forces before and after each step
        let work = |rows: &[Row]| -> f64 {
            let first = rows[0].moment * rows[0].turns * TAU / 2.0; // linear until then
            let steps = rows.windows(2).map(|w| {
                let turned = (w[1].turns - w[0].turns) * TAU;
                let moved = |i: usize| {
                    0.5 * (w[0].force[i] + w[1].force[i]) * (w[1].middle[i] - w[0].middle[i])
                };
                0.5 * (w[0].moment + w[1].moment) * turned + moved(0) + moved(1)
            });
            first + steps.sum::<f64>()
        };
        let friction =
            |rows: &[Row]| -> f64 { rows.iter().map(|r| r.stats.dissipated).sum::<f64>() };
        println!("Work, in N mm per mm of depth");
        let there = &rows[..steps];
        line(
            "of the grip, on the way there",
            format!("{:10.6}", work(there)),
        );
        line(
            "of the friction, on the way there",
            format!("{:10.6}", friction(there)),
        );
        if args.unwind {
            line(
                "of the grip, there and back",
                format!("{:10.6}", work(&rows)),
            );
            line(
                "of the friction, there and back",
                format!("{:10.6}", friction(&rows)),
            );
        }
    }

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
    println!("  self_contact_*.vtk   the beam, a series for ParaView");
    println!("  forces.csv           the table above");
    Ok(())
}
