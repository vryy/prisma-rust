//! Self-contact: a long, tapered beam bends inwards and rolls up into a spiral, until its
//! turns lie on each other. One body, one mesh, straight at the start.
//!
//! ```text
//!  /|
//!  /|=================-------------------   ) turned and led along the curl
//!  /|
//!  clamped, 1.05 thick     100 long or more   tip, 0.75 thick     E = 10 MPa, nu = 0.3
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
//! # How many turns
//!
//! The more the tip turns the smaller is the roll and the lower does it lie, until it rests on
//! the clamped end. Then the beam cannot be wound any further. This was found at 4.86, 5.96 and
//! 7.95 turns for beams of 100, 178 and 316 mm: the length has to grow like `turns^2`. So above 4.5
//! turns the beam is `110 (turns / 4.5)^2` mm long, unless `--length` gives another length.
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
//! Run: `cargo run --release --example self_contact -- [--refinement <n>]
//! [--shape q4i|q4|t3|t6m] [--updated-lagrangian | --total-lagrangian] [--friction <mu>] [--creep <mm>] [--unwind]
//! [--turns <n>] [--length <mm>] [--steps <n>] [--swap]
//! [--line-search <when>] [--log] [--out <folder>] [--e <file>] [--f32 | --f64] [--cpu | --gpu-solve] [--matrix-free]`
//!
//! `--e <file>` only exports the problem as an Abaqus input file, which `prisma --i <file>` runs
//! with `*CONTACT PAIR`.
//!
//! `--matrix-free` applies element tangents without assembling global stiffness.
//! With `--matrix-free`, contact transformations and Jacobi PCG run on the host
//! unless `--gpu-solve` moves both to the GPU. `--gpu-solve` requires a GPU adapter.
//!
//! * `--refinement` (default 1), a whole number, multiplies the number of elements in each
//!   direction.
//! * `--turns` (default 4.5): how far the tip turns.
//! * `--length` in mm (default 100, more above 4.5 turns, see above). The elements keep their size,
//!   so a longer beam has more of them.
//! * `--friction` (default 0), from 0 to 1, and `--creep` (default 0.01), above 0.
//! * `--steps` (default 36 for each turn), as many again with `--unwind`. A step
//!   that does not converge is cut into halves.
//! * `--swap` makes the inside the slave, which is worse: where the beam ends, it covers
//!   facets of the inside of the next turn only in part, which gives false pressures there and a
//!   force on the grip that is about ten times too large.
//! * `--line-search` is `always`, `when-needed` (after full Newton steps failed) or `never`. The
//!   default is `always` with friction, because full steps then fail often, and otherwise
//!   `when-needed`.
//! * `--log` prints the Newton iterations of each step, with the length of each Newton step, and
//!   which nodes stick and slip.
//!
//! # Output
//!
//! The program explains its table. In short: until the turns touch, `M` is `M beam` and the force
//! almost zero. After that the turns press on each other, `M` rises above `M beam`, and the number of
//! nodes in contact grows from the tip outwards. With friction it says how many of these nodes
//! *stick*: they moved by less than `--creep` over the turn below in this step.
//!
//! The default element is Q4 with incompatible modes and neo-Hookean material. By default, assembly and the linear
//! solver run on the GPU in f64, or with `--f32` in f32. Without a GPU that has f64, or with
//! `--cpu`, the CPU does both.
//!
//! In `target/self_contact`:
//!
//! * `self_contact_*.vtk`: the beam after every step with all fields, a series for ParaView.
//!   Warp by `displacement`;
//! * `forces.csv`: the table.

use hertz::Element;
use prisma::contact::{Contact, ContactOptions, ContactStats, Status, Surface};
use prisma::elements::SolidPlugin;
use prisma::gpu::GpuAssembler;
use prisma::memory::{MemSpace, fmt_bytes, process_rss};
use prisma::model::ContactPair;
use prisma::plugins::VonMisesPlugin;
use prisma::statics::LineSearch;
use prisma::*;
use std::f64::consts::TAU;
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

const YOUNG: f64 = 10.0;
const POISSON: f64 = 0.3; // the default of `Material`
/// This beam can be wound up by so many turns, and a bit more, before it lies on its clamped end.
const LENGTH: f64 = 100.0;
const TURNS: f64 = 4.5;
/// Thickness at the clamped end and at the tip.
const THICKNESS: [f64; 2] = [1.05, 0.75];
/// Less than the least thickness.
const REACH: f64 = 0.6;
/// Elements for each mm along the beam, and through its thickness.
const CELLS: [usize; 2] = [2, 2];

struct Args {
    refinement: usize,
    element: Element,
    strain: Strain,
    friction: f64,
    creep: f64,
    unwind: bool,
    turns: f64,
    length: Option<f64>,
    steps: Option<usize>,
    swap: bool,
    log: bool,
    line_search: Option<LineSearch>,
    out: std::path::PathBuf,
    cpu: bool,
    matrix_free: bool,
    gpu_solve: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        refinement: 1,
        element: Element::Q4Incompatible,
        strain: Strain::from_args(&[Strain::Updated, Strain::Total]).map_err(|e| e.to_string())?,
        friction: 0.0,
        creep: 0.01,
        unwind: false,
        turns: TURNS,
        length: None,
        steps: None,
        swap: false,
        log: false,
        line_search: None,
        out: "target/self_contact".into(),
        cpu: false,
        matrix_free: false,
        gpu_solve: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--turns" => {
                let v = value()?;
                a.turns = match v.parse::<f64>() {
                    Ok(n) if n > 0.0 && n.is_finite() => n,
                    _ => return Err(format!("--turns {v}: must be above 0")),
                }
            }
            "--length" => {
                let v = value()?;
                a.length = match v.parse::<f64>() {
                    Ok(l) if l >= 10.0 && l.is_finite() => Some(l),
                    _ => return Err(format!("--length {v}: must be at least 10 mm")),
                }
            }
            "--steps" => a.steps = Some(mesh_args::count(&arg, &mut args)?),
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
            "--shape" => a.element = Element::plane(&value()?)?,
            "--swap" => a.swap = true,
            "--log" => a.log = true,
            "--line-search" => {
                a.line_search = match value()?.as_str() {
                    "never" => Some(LineSearch::Never),
                    "when-needed" => Some(LineSearch::WhenNeeded),
                    "always" => Some(LineSearch::Always),
                    v => return Err(format!("--line-search {v}: never, when-needed or always")),
                }
            }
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

type P2 = [f64; 2];

fn rotate(v: P2, angle: f64) -> P2 {
    let (s, c) = angle.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1]]
}

fn norm(v: P2) -> f64 {
    v[0].hypot(v[1])
}

/// The beam under a pure moment, without contact: curvature `M / EI`, no change of length.
struct Beam {
    length: f64,
}

impl Beam {
    /// Long enough for `turns` turns, in mm.
    fn long_enough(turns: f64) -> f64 {
        match turns <= TURNS {
            true => LENGTH,
            false => 1.1 * LENGTH * (turns / TURNS).powi(2),
        }
    }
    /// After about how many turns it lies on its clamped end.
    fn most_turns(&self) -> f64 {
        4.47 * (self.length / LENGTH).sqrt()
    }
    fn thickness(&self, x: f64) -> f64 {
        THICKNESS[0] + (THICKNESS[1] - THICKNESS[0]) * x / self.length
    }
    /// Rotation at `x` for a unit moment: the integral of `1 / EI` from the clamped end.
    fn flexibility(&self, x: f64) -> f64 {
        let slope = (THICKNESS[0] - THICKNESS[1]) / self.length;
        let part = |t: f64| 1.0 / (2.0 * slope * t * t);
        12.0 * (1.0 - POISSON * POISSON) / YOUNG * (part(self.thickness(x)) - part(THICKNESS[0]))
    }
    /// Where the middle of the tip is.
    fn tip(&self, moment: f64) -> P2 {
        let n = (40.0 * self.length).ceil() as usize;
        let d = self.length / n as f64;
        (0..n).fold([0.0; 2], |p, i| {
            let (s, c) = (moment * self.flexibility((i as f64 + 0.5) * d)).sin_cos();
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
    /// How often the step was cut into halves.
    halved: usize,
    /// Sums over the parts of the step for `slip` and `dissipated`.
    stats: ContactStats,
}

impl Row {
    /// How many Newton steps the line search shortened, and the length of the shortest.
    fn shortened(&self) -> (usize, f64) {
        let steps = &self.stats.steps;
        (
            steps.iter().filter(|s| **s < 1.0).count(),
            steps.iter().fold(1.0, |m, s| m.min(*s)),
        )
    }
    fn line(&self, friction: bool) -> String {
        let s = &self.stats;
        let dash = || "-".to_string();
        let (stick, slip, far) = match friction && s.active > 0 {
            true => (
                s.stick.to_string(),
                (s.active - s.stick).to_string(),
                format!("{:.4}", s.slip),
            ),
            false => (dash(), dash(), dash()),
        };
        let (short, least) = match self.shortened() {
            _ if !s.line_search => (dash(), dash()),
            (n, least) => (n.to_string(), format!("{least:.2}")),
        };
        format!(
            "{:6.3}  {:8.5}  {:8.5}  {:8.5}  {:5}  {stick:>5}  {slip:>4}  {far:>9}  {:9.4}  {:6}  \
             {:5}  {short:>5}  {least:>5}  {:6}",
            self.turns,
            self.moment,
            self.theory,
            norm(self.force),
            s.active,
            self.peak,
            s.iterations,
            s.linear_iterations,
            self.halved
        )
    }
}

/// What the columns of the table mean.
fn explain(friction: bool, creep: f64) {
    println!(
        "\nEach line is the equilibrium after a further turn of the tip:\n  \
         turns      of the tip, from the start\n  \
         M          moment that the grip exerts on the tip, in N (N mm per mm of depth)\n  \
         M beam     moment that would bend the beam so far if its turns did not touch\n  \
         force      that the grip exerts besides, in N/mm; almost zero without contact\n  \
         nodes      of the slave side that lie on the next turn"
    );
    match friction {
        true => println!(
            "  stick      those that slipped by at most {creep} mm in this step (--creep)\n  \
             slip       the other ones; the friction there is at least 71 % of mu p\n  \
             slip [mm]  largest slip in this step\n  \
             If the step was halved, stick and slip are those of its last part."
        ),
        false => println!("  stick, slip, slip [mm]   only with friction"),
    }
    println!(
        "  largest p  pressure between the turns in MPa\n  \
         solves     Newton steps, each with one linear system\n  \
         PCG        iterations of the linear solver, all systems together\n  \
         short      Newton steps that the line search shortened; - if it was not used\n  \
         least      length of the shortest one, 1 for a full step\n  \
         halved     how often the turn was cut into halves because Newton's method failed\n"
    );
}

/// State of the slave nodes along the beam, with their distance from the clamped end.
fn map_of_slip(
    data: &GlobalData,
    contact: &Contact,
    sections: &Sections,
    state: &[Vec<f64>],
) -> Vec<(f64, char)> {
    let mut angle = vec![0.0; data.num_nodes()];
    for (nodes, values) in sections.nodes.iter().zip(state) {
        nodes.iter().for_each(|&n| angle[n] = values[0]);
    }
    let states = contact.nodes().iter().zip(contact.status());
    let mut map: Vec<(f64, char)> = (states.zip(contact.traction()))
        .map(|((s, status), t)| {
            let n = s.node as usize;
            let (sin, cos) = angle[n].sin_cos();
            let mark = match status {
                Status::Open => '.',
                Status::Stick => '=',
                Status::Slip if cos * t[0] + sin * t[1] > 0.0 => '>',
                Status::Slip => '<',
            };
            (data.coords().get(n, 0), mark)
        })
        .collect();
    map.sort_by(|a, b| a.0.total_cmp(&b.0));
    map
}

fn print_map(map: &[(f64, char)]) {
    println!(
        "  Nodes from the clamped end to the tip, by their distance along the beam in mm:\n  \
         . open   = stick   > slips towards the tip   < towards the clamped end, over the other turn"
    );
    for row in map.chunks(100) {
        let marks: String = row.iter().map(|m| m.1).collect();
        println!("  {:6.1} - {:6.1}  {marks}", row[0].0, row[row.len() - 1].0);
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
    io::write_vtk(data, dir.join(format!("self_contact_{step:03}.vtk")))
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

    // A box, tapered
    let beam = Beam {
        length: args.length.unwrap_or(Beam::long_enough(args.turns)),
    };
    let across = CELLS[1] * args.refinement;
    let along = (beam.length * CELLS[0] as f64).round() as usize * args.refinement;
    let (mut coords, conn) = mesh_gen::box_mesh(
        args.element.shape(),
        [along, across, 0],
        [beam.length, 1.0, 0.0],
    );
    (coords.chunks_mut(2)).for_each(|p| p[1] = (p[1] - 0.5) * beam.thickness(p[0]));
    let mut data = GlobalData::new(2, 2, coords)?;
    let rubber = Material::linear(YOUNG);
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
    let body = data.add_block("beam", args.element.shape().num_nodes(), &conn, &kernels)?;
    plugins.setup(&mut data)?;
    rubber.apply(&mut data, body.clone())?;

    // The two long sides: of the same body, without common nodes. The beam curls upwards.
    let side = |sign: f64| {
        Surface::boundary(&data, body.clone(), |x| {
            (x[1] - sign * 0.5 * beam.thickness(x[0])).abs() < 1e-9
        })
    };
    let (inside, outside) = (side(1.0)?, side(-1.0)?);
    let sections = Sections::new(&data);
    let (clamped, tip) = (&sections.nodes[0], sections.nodes.last().unwrap());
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

    let steps = (args.steps).unwrap_or((36.0 * args.turns).ceil() as usize);
    let flexibility = beam.flexibility(beam.length);
    let largest = args.turns * TAU / flexibility;
    let all = if args.unwind { 2 * steps } else { steps };
    // how far the tip is wound after a step, there and back
    let wound = |step: usize| largest * step.min(2 * steps - step) as f64 / steps as f64;
    if let Some(file) = export {
        let body = export::Body {
            name: "BEAM",
            elems: 0..data.num_elements(),
            element: args.element.element_type(),
            material: hertz::elastic(args.strain, [YOUNG, 0.3]),
        };
        let mut m = export::bodies(&data, vec![body]);
        m.title = "A tapered beam rolls up into a spiral (mm, N, MPa)\n\
                   Written by the example self_contact with --e"
            .into();
        export::supports(&mut m, &data, &fixed[..grip]);
        let ends: Vec<f64> = (1..=all).map(|i| i as f64).collect();
        m.step = Some(export::step(&ends, true));
        for (j, &n) in tip.iter().enumerate() {
            let y = data.coords().get(n, 1);
            for i in 0..2 {
                let at = |step: usize| {
                    let (middle, angle) = (beam.tip(wound(step)), wound(step) * flexibility);
                    middle[i] + rotate([0.0, y], angle)[i] - data.coords().get(n, i)
                };
                let table: Vec<(f64, f64)> = (1..=all).map(|k| (k as f64, at(k))).collect();
                let name = format!("TIP{}_{}", j + 1, i + 1);
                export::drive(&mut m, &name, vec![n as u32], i, &table);
            }
        }
        let creep = if args.friction > 0.0 { args.creep } else { 0.0 };
        m.contact_pair = Some(ContactPair {
            reach: Some(REACH),
            creep,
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
        "mesh      : one body, {:.1} mm long, {} {name} elements, {} dofs",
        beam.length,
        data.num_elements(),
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
    if args.turns > beam.most_turns() && args.length.is_some() {
        println!(
            "warning   : a beam of this length lies on its clamped end after about {:.1} turns, and \
             the solution will probably fail there",
            beam.most_turns()
        );
    }

    let dir = &args.out;
    std::fs::create_dir_all(dir).map_err(io_error)?;
    let line_search = args.line_search.unwrap_or(match args.friction > 0.0 {
        true => LineSearch::Always,
        false => LineSearch::WhenNeeded,
    });
    let opts = ContactOptions {
        tol: precision::tolerance(precision, 1e-6, 1e-4),
        // Full steps that take longer hardly ever converge, least with friction. Then the
        // line search is faster, and after that half of the step.
        max_iter: 20,
        max_iter_line_search: 20,
        line_search,
        ..Default::default()
    };
    let straight = data.coords().data.clone();
    let mut state = sections.take_apart(&straight);
    // Change of each number of `state` for a unit of moment, at first that of the theory
    let mut rates: Vec<Vec<f64>> = (state.iter().zip(&sections.nodes))
        .map(|(s, nodes)| {
            let mut rate = vec![0.0; s.len()];
            rate[0] = beam.flexibility(straight[2 * nodes[0]]);
            rate
        })
        .collect();

    if args.log {
        explain_newton();
    }
    println!(
        "line search: {}",
        match line_search {
            LineSearch::Always => "in every Newton step",
            LineSearch::WhenNeeded => "if 20 full Newton steps do not converge",
            LineSearch::Never => "none",
        }
    );
    explain(args.friction > 0.0, args.creep);
    let header = "   step   turns         M    M beam     force  nodes  stick  slip  slip [mm]  largest p  \
                  solves    PCG  short  least  halved";
    println!("{header}");
    let mut table = std::fs::File::create(dir.join("forces.csv")).map_err(io_error)?;
    writeln!(
        table,
        "step,turns,M,M_beam,force,nodes,stick,largest_slip,friction_work,largest_pressure,solves,\
         shortened,least_step,halved"
    )
    .map_err(io_error)?;
    write_step(&mut data, &plugins, asm.as_ref(), dir, 0)?;
    let mut rows: Vec<Row> = Vec::new();
    // `failed`: Newton iterations of steps that were cut into halves
    let (mut at, mut failed) = (0.0, 0);
    let mut fullest = None;
    for step in 1..=all {
        let start = at;
        let goal = wound(step);
        // parts of the step that are done, and to be done next
        let (mut done, mut part) = (0.0, 1.0);
        let (mut total, mut halved) = (ContactStats::default(), 0);
        while done < 1.0 {
            let next = start + (done + part) * (goal - start);
            // the grip
            let (middle, angle) = (beam.tip(next), next * flexibility);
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
                    total.stick = stats.stick;
                    total.backtracks += stats.backtracks;
                    total.line_search |= stats.line_search;
                    total.discarded += stats.discarded;
                    total.steps.extend(&stats.steps);
                    total.residual = total.residual.max(stats.residual);
                }
                Err(e) if part < 0.02 => return Err(e),
                Err(_) => {
                    part *= 0.5;
                    halved += 1;
                    failed += contact.log().len() - 1;
                }
            }
        }
        write_step(&mut data, &plugins, asm.as_ref(), dir, step)?;

        // what the grip exerts: the forces out of balance at the tip
        let r = match &asm {
            Some(asm) => asm.download_residual()?,
            None => cpu::run_stage_without_matrix(&mut data, &plugins, Stage::Assemble)?,
        };
        let (u, middle) = (data.field(names::DISPLACEMENT)?, beam.tip(at));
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
            halved,
            stats: total,
        };
        println!("{step:7}  {}", row.line(args.friction > 0.0));
        let (short, least) = row.shortened();
        writeln!(
            table,
            "{step},{},{},{},{},{},{},{},{},{},{},{short},{least},{halved}",
            row.turns,
            row.moment,
            row.theory,
            norm(row.force),
            row.stats.active,
            row.stats.stick,
            row.stats.slip,
            row.stats.dissipated,
            row.peak,
            row.stats.iterations
        )
        .map_err(io_error)?;
        if args.friction > 0.0 && (args.log || step == steps) {
            let map = map_of_slip(&data, &contact, &sections, &state);
            if args.log {
                print_map(&map);
            }
            if step == steps {
                fullest = Some(map);
            }
        }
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
    if args.friction > 0.0 {
        line("those that stick", format!("{:8}", last.stats.stick));
        line(
            "those that slip",
            format!("{:8}", last.stats.active - last.stats.stick),
        );
    }
    line(
        "largest overlap, mean around a node",
        format!("{:8.1e} mm", last.overlap),
    );
    line(
        "forces out of balance, largest of all steps",
        format!(
            "{:8.1e}",
            rows.iter().map(|r| r.stats.residual).fold(0.0, f64::max)
        ),
    );
    if let Some(map) = &fullest {
        println!("Stick and slip at {} turns", args.turns);
        print_map(map);
    }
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
    let cuts: usize = rows.iter().map(|r| r.halved).sum();
    println!(
        "            {cuts} times a step was cut into halves, {failed} linear systems in vain"
    );
    let short: usize = rows.iter().map(|r| r.shortened().0).sum();
    let used = rows.iter().filter(|r| r.stats.line_search).count();
    println!(
        "line search: used in {used} of {all} steps; {short} of {solves} Newton steps shortened, the \
         shortest to {:.4}; {} full Newton steps discarded before",
        rows.iter().map(|r| r.shortened().1).fold(1.0, f64::min),
        rows.iter().map(|r| r.stats.discarded).sum::<usize>()
    );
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
    println!("  self_contact_*.vtk   the beam, a series for ParaView");
    println!("  forces.csv           the table above");
    Ok(())
}
