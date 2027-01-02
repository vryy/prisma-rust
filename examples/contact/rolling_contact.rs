//! Hot rolling of a steel strip: a turning steel roll draws the strip through the gap by friction
//! and makes it thinner. Friction and plastic flow heat the strip, the cold roll cools its
//! surface, and stiffness and strength of the steel depend on the temperature.
//!
//! ```text
//!               .-"""-.
//!             /    __    \      roll: steel ring, radius 50 mm, turns around a rigid hub
//!            |    (__)    |     that is first pressed down and then stays at its height
//!             \          /
//!   ___________`-.____.-'
//!  |  strip                `-----------------    -> x
//!  +- - - - - - - - - - - - - - - - - - - - -    middle plane of the strip: symmetry
//! ```
//!
//! The model is a section along the strip in plane strain, for a strip that is much wider than
//! thick. The lower half and its roll are the mirror image, so forces and torque are those of
//! **one roll, for a width of 1 mm**. Units: mm, N, s, MPa, degrees Celsius.
//!
//! 1. **Pressing:** the roll does not turn and is pressed into the strip.
//! 2. **Rolling:** the roll turns. Only friction moves the strip, nothing pushes or pulls it.
//!
//! Run: `cargo run --release --example rolling_contact -- [--initial-temperature <C>]
//! [--roll-temperature <C>] [--friction <mu>] [--reduction <percent>] [--speed <mm/s>]
//! [--distance <mm>] [--steps <pressing> <rolling>] [--refinement <n>]
//! [--stiffness <T:E,T:E,...>] [--flow <A=..,B=..,...>] [--conductance <h>] [--creep <c>]
//! [--updated-lagrangian | --total-lagrangian] [--out <folder>]
//! [--f32 | --f64] [--cpu]`
//!
//! * `--initial-temperature` (default 900): of the strip, the sample. 20 is cold rolling.
//! * `--roll-temperature` (default 80): of the roll at the start.
//! * `--friction` (default 0.3): Coulomb's coefficient, above 0. The strip slips through if it is
//!   too small for the reduction.
//! * `--reduction` (default 20): how far the hub closes the gap, in percent of the thickness of
//!   10 mm. The strip gets a little less, as the roll is elastic.
//! * `--speed` (default 1000): of the surface of the roll. It gives the time for conduction and
//!   the strain rate. There is no inertia.
//! * `--distance` (default 30): how far the surface of the roll turns.
//! * `--steps <pressing> <rolling>` (default 12 60). A step that does not converge is halved.
//! * `--refinement` (default 1) multiplies the number of elements in each direction.
//! * `--stiffness`: Young's modulus in MPa over the temperature, linear in between and constant
//!   outside, for both bodies. One point, `20:210000`, makes it constant.
//! * `--flow`: constants of the Johnson-Cook law of the strip that are not the default.
//! * `--conductance` (default 20): heat through the contact, mW / (mm² K) = kW / (m² K).
//! * `--creep` (default 0.01): slip, relative to the way of the roll in a step, below which the
//!   friction is smaller than `mu p`, see below.
//! * `--f32`, `--f64`: precision of assembly and linear solver on the GPU, by default f64. A GPU
//!   without f64 is replaced by the CPU, which always computes in f64, as with `--cpu`. In f32
//!   Newton's method stops at 1e-4 in place of 1e-6. The heat is always computed in f64.
//!
//! # Material
//!
//! `ThermalPlasticity` with finite strain, in both bodies with the same `E(T)`:
//!
//! | body | yield stress |
//! |---|---|
//! | strip | Johnson-Cook, `(A + B p^n) (1 + C ln(p' / rate0)) (1 - T*^m)`, `T* = (T - Tref) / (Tmelt - Tref)` |
//! | roll | 2000 MPa, so that it stays elastic |
//!
//! **The constants are typical values for a medium carbon steel, written from memory and not
//! compared with a source.** Replace them by those of your steel. Johnson-Cook has no recovery or
//! recrystallisation, so it is only a rough model of hot rolling. Density, heat
//! capacity and conductivity do not depend on the temperature.
//!
//! # Heat
//!
//! Every step finds first the displacement at a fixed temperature, then the temperature
//! ([`prisma::heat`]): 90 % of the plastic work and all work of the friction turn into heat,
//! which is conducted within the bodies and through the contact. Free surfaces are insulated:
//! strip and roll touch for some 10 ms, too short for much radiation. Both bodies are free
//! of stress at their initial temperature.
//!
//! # Friction
//!
//! Before the neutral point the roll is faster than the strip and draws it in, behind it the
//! strip is faster and the friction changes its sign. The jump there is smoothed over the slip
//! `c`: `t = mu p w / sqrt(w² + c²)` ([`Contact::creep`]).
//!
//! # Checks
//!
//! The example compares the work that hub and torque put in with plastic work and friction.
//! The rest is elastic energy, and the error of the time steps. It also compares the
//! heat produced with that stored.
//!
//! # Output
//!
//! In `output/rolling_contact`:
//!
//! * `steps.vtk.series`: both bodies after every step with all fields, among them
//!   `nodal_temperature`, `contact_pressure`, `contact_friction`, `equivalent_plastic_strain`,
//!   `youngs_modulus_now` and `von_mises`, for ParaView; warp by `displacement`;
//! * `history.csv`: the table at the end;
//! * `contact.csv`: pressure, friction and temperatures along the contact after the last step.
//!
//! `scripts/plot/rolling_contact.py` plots them.

use prisma::contact::{Contact, ContactOptions, Surface};
use prisma::elements::{Shape, SolidPlugin};
use prisma::gpu::GpuAssembler;
use prisma::heat::{Heat, HeatStats, NODAL_TEMPERATURE, TEMPERATURE};
use prisma::materials::{
    IsotropicHardening, JohnsonCook, JohnsonCookParameters, MetalPlasticity, ThermalPlasticity,
};
use prisma::memory::{MemSpace, fmt_bytes, process_rss};
use prisma::plugins::VonMisesPlugin;
use prisma::statics::LineSearch;
use prisma::*;
use std::io::Write;
use std::time::Instant;

#[path = "../common/hertz.rs"]
mod hertz;
#[path = "../common/host.rs"]
mod host;
#[path = "../common/lagrangian.rs"]
mod lagrangian;
#[path = "../common/mesh_args.rs"]
mod mesh_args;
#[path = "../common/precision.rs"]
mod precision;
#[path = "../common/series.rs"]
mod series;
#[path = "../common/steel.rs"]
mod steel;
use hertz::{explain_newton, print_newton};
use lagrangian::Strain;
use series::Series;
use steel::{FLOW, HEATING, STIFFNESS, extremes, parse_flow, parse_stiffness};

const RADIUS: f64 = 50.0;
const HUB: f64 = 30.0;
/// Of the whole strip, at the start.
const THICKNESS: f64 = 10.0;
/// Strip on each side of the roll that never touches it.
const MARGIN: f64 = 8.0;

const ROLL_YIELD: f64 = 2000.0;

const NEEDS_STEPS: &str = "--steps needs two whole numbers above 0: steps for pressing and for \
                           rolling, such as --steps 12 60";

struct Args {
    initial_temperature: f64,
    roll_temperature: f64,
    friction: f64,
    /// Part of the thickness.
    reduction: f64,
    speed: f64,
    distance: f64,
    steps: [usize; 2],
    refinement: f64,
    stiffness: Vec<(f64, f64)>,
    flow: JohnsonCookParameters,
    conductance: f64,
    creep: f64,
    strain: Strain,
    cpu: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        initial_temperature: 900.0,
        roll_temperature: 80.0,
        friction: 0.3,
        reduction: 0.2,
        speed: 1000.0,
        distance: 30.0,
        steps: [12, 60],
        refinement: 1.0,
        stiffness: STIFFNESS.to_vec(),
        flow: FLOW,
        conductance: 20.0,
        creep: 0.01,
        strain: Strain::from_args(&[Strain::Updated, Strain::Total]).map_err(|e| e.to_string())?,
        cpu: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        let between = |v: String, low: f64, high: f64| match v.parse::<f64>() {
            Ok(x) if x >= low && x <= high => Ok(x),
            _ => Err(format!("{arg} {v}: must be a number from {low} to {high}")),
        };
        match arg.as_str() {
            "--initial-temperature" => {
                a.initial_temperature = between(value()?, -273.15, f64::MAX)?;
            }
            "--roll-temperature" => a.roll_temperature = between(value()?, -273.15, f64::MAX)?,
            "--friction" => a.friction = between(value()?, 0.01, 1.0)?,
            "--reduction" => a.reduction = between(value()?, 1.0, 40.0)? / 100.0,
            "--speed" => a.speed = between(value()?, 1e-3, 1e6)?,
            "--distance" => a.distance = between(value()?, 1.0, 200.0)?,
            "--refinement" => a.refinement = between(value()?, 0.5, 10.0)?,
            "--conductance" => a.conductance = between(value()?, 0.0, 1e6)?,
            "--creep" => a.creep = between(value()?, 1e-4, 1.0)?,
            "--steps" => {
                for n in &mut a.steps {
                    let count = args.next().and_then(|v| v.parse().ok());
                    *n = count.filter(|n| *n > 0).ok_or(NEEDS_STEPS)?;
                }
            }
            "--stiffness" => a.stiffness = parse_stiffness(&value()?)?,
            "--flow" => a.flow = parse_flow(&value()?)?,
            flag if Strain::FLAGS.contains(&flag) => {} // read above
            "--out" => {
                value()?; // read by `Series`
            }
            flag if precision::FLAGS.contains(&flag) => _ = precision::wanted()?,
            "--cpu" => a.cpu = true,
            _ => return Err(mesh_args::unknown(&arg, "--refinement <n>")),
        }
    }
    let melting = a.flow.melting_temperature;
    if a.initial_temperature >= 0.95 * melting {
        return Err(format!(
            "--initial-temperature {}: too close to the melting temperature of {melting} C, \
             where the steel has no strength",
            a.initial_temperature
        ));
    }
    Ok(a)
}

/// Upper half of the strip, from `x = -back` to `front`, with small elements at the surface.
fn strip(back: f64, front: f64, refinement: f64) -> (Vec<f64>, Vec<u32>) {
    let length = back + front;
    let n = [length, 8.0].map(|n| (n * refinement).round().max(2.0) as usize);
    let (mut coords, conn) = mesh_gen::box_mesh(Shape::Q4, [n[0], n[1], 0], [1.0; 3]);
    // every element is 1.35 times as high as the one above it, with 8 of them
    let growth = 1.35f64.powi(8);
    for p in coords.chunks_mut(2) {
        p[0] = length * p[0] - back;
        p[1] = 0.5 * THICKNESS * (1.0 - (growth.powf(1.0 - p[1]) - 1.0) / (growth - 1.0));
    }
    (coords, conn)
}

/// The ring, touching the strip at `x = 0`, with small elements at the surface.
fn roll(refinement: f64) -> (Vec<f64>, Vec<u32>) {
    let around = (std::f64::consts::TAU * RADIUS / 4.0 * refinement).round() as usize;
    let radial = (10.0 * refinement).round() as usize;
    // a multiple of 4, so that there is a node at the bottom
    let (mut coords, conn) = mesh_gen::ring_q4(
        4 * around,
        radial,
        [HUB, RADIUS],
        0.65f64.powf(1.0 / refinement),
    );
    (coords.chunks_mut(2)).for_each(|p| p[1] += 0.5 * THICKNESS + RADIUS);
    (coords, conn)
}

/// Position of the roll: how far the hub is down, and how far the surface has turned.
#[derive(Clone, Copy)]
struct Position {
    down: f64,
    way: f64,
}

impl Position {
    fn centre(self) -> [f64; 2] {
        [0.0, 0.5 * THICKNESS + RADIUS - self.down]
    }
    /// Displacement of a point at `x` that turns with the hub. The lower side moves along x.
    fn displacement(self, x: &[f64]) -> [f64; 2] {
        let (start, now) = (
            Self {
                down: 0.0,
                way: 0.0,
            }
            .centre(),
            self.centre(),
        );
        let (s, c) = (self.way / RADIUS).sin_cos();
        let r = [x[0] - start[0], x[1] - start[1]];
        [
            now[0] + c * r[0] - s * r[1] - x[0],
            now[1] + s * r[0] + c * r[1] - x[1],
        ]
    }
}

/// How the strip moved in the last step, as a flow through the gap.
struct Flow {
    /// For each row of nodes along the strip, a streamline: `x` before the step, and the
    /// displacement in it for each mm that the roll turned.
    rows: Vec<Vec<(f64, [f64; 2])>>,
}

impl Flow {
    /// From the displacements of the strip before and after a step with this way of the roll.
    fn new(data: &GlobalData, columns: usize, nodes: usize, before: &[f64], way: f64) -> Self {
        let after = &data.field(names::DISPLACEMENT).expect("always there").data;
        let node = |n: usize| {
            let x = data.coords().get(n, 0) + before[2 * n];
            let u = [0, 1].map(|c| (after[2 * n + c] - before[2 * n + c]) / way);
            (x, u)
        };
        let rows = (0..nodes / columns)
            .map(|j| (0..columns).map(|i| node(i + j * columns)).collect())
            .collect();
        Self { rows }
    }
    /// Displacement for each mm of the way at the position `x` in a row.
    fn at(&self, row: usize, x: f64) -> [f64; 2] {
        let row = &self.rows[row];
        let i = row.partition_point(|p| p.0 < x).clamp(1, row.len() - 1);
        let ((x0, u0), (x1, u1)) = (row[i - 1], row[i]);
        let t = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0);
        [0, 1].map(|c| u0[c] + t * (u1[c] - u0[c]))
    }
}

/// Force of the strip on the roll along y, and its torque around the centre.
fn load(data: &GlobalData, contact: &Contact, centre: [f64; 2]) -> [f64; 2] {
    let mut sum = [0.0; 2];
    for (a, s) in contact.nodes().iter().enumerate() {
        let x = hertz::deformed(data, s.node);
        let (p, t) = (contact.pressure()[a], contact.traction()[a]);
        let f = [0, 1].map(|i| s.area * (p * s.normal[i] + t[i]));
        sum[0] += f[1];
        sum[1] += (x[0] - centre[0]) * f[1] - (x[1] - centre[1]) * f[0];
    }
    sum
}

/// State after a step.
#[derive(Clone, Default)]
struct Row {
    time: f64,
    down: f64,
    way: f64,
    force: f64,
    /// That turns the roll.
    torque: f64,
    /// Length of the contact along the strip.
    length: f64,
    peak: f64,
    plastic_strain: f64,
    /// Largest and mean temperature of the strip, and the lowest of its surface.
    strip: [f64; 3],
    roll: f64,
    /// Young's modulus in the strip.
    stiffness: [f64; 2],
    /// Of the front end of the strip.
    front: f64,
    // sums since the start
    work: f64,
    plastic_work: f64,
    friction_work: f64,
    heat: HeatStats,
    solves: usize,
    iterations: usize,
}

const COLUMNS: &str = "step,time_s,down_mm,way_mm,force_N_per_mm,torque_N,contact_length_mm,\
                       largest_pressure_MPa,plastic_strain,strip_max_C,strip_mean_C,\
                       strip_surface_min_C,roll_max_C,E_min_MPa,E_max_MPa,front_mm,work_mJ,\
                       plastic_work_mJ,friction_work_mJ,heat_plastic_mJ,heat_friction_mJ,\
                       heat_stored_mJ,heat_to_roll_mJ";

impl Row {
    fn csv(&self, step: usize) -> String {
        let h = &self.heat;
        let values = [
            self.time,
            self.down,
            self.way,
            self.force,
            self.torque,
            self.length,
            self.peak,
            self.plastic_strain,
            self.strip[0],
            self.strip[1],
            self.strip[2],
            self.roll,
            self.stiffness[0],
            self.stiffness[1],
            self.front,
            self.work,
            self.plastic_work,
            self.friction_work,
            h.plastic,
            h.friction,
            h.stored,
            h.to_master + 0.5 * h.friction,
        ];
        values
            .iter()
            .fold(step.to_string(), |s, v| s + &format!(",{v}"))
    }
}

#[path = "../common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "Hot rolling of a steel strip: a turning steel roll draws the strip through the gap by friction and makes it thinner.",
        "[--initial-temperature <C>] [--roll-temperature <C>] [--friction <mu>]
         [--reduction <percent>] [--speed <mm/s>] [--distance <mm>]
         [--steps <pressing> <rolling>] [--refinement <n>] [--stiffness <T:E,T:E,...>]
         [--flow <A=..,B=..,...>] [--conductance <h>] [--creep <c>]
         [--updated-lagrangian | --total-lagrangian] [--out <folder>] [--f32 | --f64]
         [--cpu]",
    ) {
        return Ok(());
    }
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let io_error = |e: std::io::Error| Error::Input(e.to_string());
    let timer = Instant::now();
    let press = 0.5 * args.reduction * THICKNESS;
    // of the contact on each side of the roll, from the shape of the undeformed roll
    let bite = (press * (2.0 * RADIUS - press)).sqrt();
    let [press_steps, roll_steps] = args.steps;
    let way = args.distance / roll_steps as f64; // in a step

    // Two meshes that do not match
    let (back, front) = (bite + MARGIN + args.distance, bite + MARGIN);
    let (mut coords, lower) = strip(back, front, args.refinement);
    let first = coords.len() / 2;
    let (above, upper) = roll(args.refinement);
    coords.extend(above);
    let upper: Vec<u32> = upper.iter().map(|n| n + first as u32).collect();
    let mut data = GlobalData::new(2, 2, coords)?;

    // Both materials depend on the temperature
    let points = args.stiffness.len();
    let soft = ThermalPlasticity::new(MetalPlasticity::finite_strain(JohnsonCook), points);
    let hard = IsotropicHardening::linear();
    let hard = ThermalPlasticity::new(MetalPlasticity::finite_strain(hard), points);
    // the strip flows plastically, which locks without mean dilatation
    let strip_element = (args.strain.solid(Shape::Q4, soft.clone())?).mean_dilatation()?;
    let roll_element = args.strain.solid(Shape::Q4, hard.clone())?;
    // of the Cauchy stress, which the total Lagrangian formulation does not have
    let von_mises = args.strain != Strain::Total;
    let names = [&strip_element, &roll_element].map(|e| ElementKernel::name(e).to_string());
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(strip_element))?;
    plugins.add(SolidPlugin::from(roll_element))?;
    plugins.add(VonMisesPlugin)?;
    let mut block = |name: &str, conn: &[u32], kernel: &str| {
        let commit = format!("{kernel}_commit"); // accepts the plastic strain after a step
        let mut kernels = vec![kernel, &commit];
        if von_mises {
            kernels.push("von_mises");
        }
        data.add_block(name, 4, conn, &kernels)
    };
    let strip = block("strip", &lower, &names[0])?;
    let roll = block("roll", &upper, &names[1])?;
    plugins.setup(&mut data)?;
    let mut heat = Heat::new(&mut data)?;
    data.register_field(FieldSpec::element("youngs_modulus_now", 1))?;

    steel::set_constants(&mut data, &args.stiffness)?;
    data.field_mut("yield_stress")?.fill(ROLL_YIELD);
    let factors = steel::factors(&args.stiffness);
    soft.set_stiffness(&mut data, strip.clone(), &factors)?;
    hard.set_stiffness(&mut data, roll.clone(), &factors)?;
    args.flow.apply(&mut data, strip.clone())?;
    for (body, temperature) in [
        (&strip, args.initial_temperature),
        (&roll, args.roll_temperature),
    ] {
        heat.set_temperature(&mut data, body.clone(), temperature)?;
        for e in body.clone() {
            data.field_mut("stress_free_temperature")?
                .set(e, 0, temperature);
        }
    }

    // Surfaces and supports
    let half = 0.5 * THICKNESS;
    let top = Surface::boundary(&data, strip.clone(), |x| (x[1] - half).abs() < 1e-9)?;
    let radius = |x: &[f64]| x[0].hypot(x[1] - half - RADIUS);
    let face = Surface::boundary(&data, roll.clone(), |x| (radius(x) - RADIUS).abs() < 1e-6)?;
    let hub: Vec<usize> = (first..data.num_nodes())
        .filter(|&n| (radius(data.coords().entity(n)) - HUB).abs() < 1e-6)
        .collect();
    let middle: Vec<usize> = (0..first)
        .filter(|&n| data.coords().get(n, 1).abs() < 1e-9)
        .collect();
    let ends: Vec<usize> = (0..first)
        .filter(|&n| (data.coords().get(n, 0) - front).abs() < 1e-9)
        .collect();
    let nearest = *(middle.iter())
        .min_by(|a, b| {
            let x = |n: usize| data.coords().get(n, 0).abs();
            x(**a).total_cmp(&x(**b))
        })
        .expect("the strip has a middle plane");
    // While it is pressed the strip is held along x at one node, later by friction only
    let supports = |data: &GlobalData, p: Position| -> Vec<(usize, f64)> {
        let mut bc: Vec<_> = middle.iter().map(|&n| (data.dof(n, 1), 0.0)).collect();
        for &n in &hub {
            let u = p.displacement(data.coords().entity(n));
            bc.extend([0, 1].map(|c| (data.dof(n, c), u[c])));
        }
        if p.way == 0.0 {
            bc.push((data.dof(nearest, 0), 0.0));
        }
        bc
    };

    // Contact, before the assembler is created, because it adds fields
    let mut at = Position {
        down: 0.0,
        way: 0.0,
    };
    let reach = 2.0 + press;
    let creep = args.creep * way;
    let bc = supports(&data, at);
    let contact = Contact::new(&mut data, &top, &face, &bc, reach)?
        .friction(args.friction)
        .creep(creep);

    let (ctx, precision) = precision::device(args.cpu, precision::Default::F64OrCpu)?;
    let asm = match &ctx {
        Some(ctx) => Some(GpuAssembler::with_precision(
            ctx, &data, &plugins, precision,
        )?),
        None => None,
    };
    let mut contact = contact.gpu(ctx.as_ref().zip(asm.as_ref()));

    match &ctx {
        Some(ctx) => println!("device    : {}, {precision:?}", ctx.describe()),
        None => println!("device    : CPU, F64"),
    }
    host::print(10);
    println!(
        "mesh      : {} nodes, {} dofs",
        data.num_nodes(),
        data.num_dofs()
    );
    println!(
        "strip     : {} {} elements, {:.1} x {THICKNESS} mm, at {} C",
        strip.len(),
        names[0],
        back + front,
        args.initial_temperature
    );
    let f = &args.flow;
    println!(
        "            Johnson-Cook A={} B={} n={} C={} rate0={} m={} Tref={} Tmelt={}",
        f.a, f.b, f.n, f.c, f.rate0, f.m, f.reference_temperature, f.melting_temperature
    );
    println!(
        "roll      : {} {} elements, radius {RADIUS} mm, at {} C",
        roll.len(),
        names[1],
        args.roll_temperature
    );
    let curve: Vec<String> = (args.stiffness.iter())
        .map(|(t, e)| format!("{:.0} at {t} C", e / 1e3))
        .collect();
    println!("stiffness : E = {} GPa", curve.join(", "));
    println!("strain    : {}", args.strain.describe());
    println!(
        "rolling   : reduction {} %, {} mm at {} mm/s, friction {}, conductance {} kW/(m2 K)",
        100.0 * args.reduction,
        args.distance,
        args.speed,
        args.friction,
        args.conductance
    );

    let mut series = Series::from_args("rolling_contact")?;
    // `youngs_modulus_now` and the stress of the present state, then the file
    let mut write = |data: &mut GlobalData, time: f64| -> Result<()> {
        for e in 0..data.num_elements() {
            let young = match strip.contains(&e) {
                true => soft.youngs_modulus(data, e),
                false => hard.youngs_modulus(data, e),
            };
            data.field_mut("youngs_modulus_now")?.set(e, 0, young);
        }
        match &asm {
            Some(asm) => {
                asm.run_stage(Stage::PostProcess);
                asm.download_field(data, "stress")?;
                if von_mises {
                    asm.download_field(data, "von_mises")?;
                }
            }
            None => {
                cpu::run_stage(data, &plugins, Stage::PostProcess)?;
            }
        }
        series.write(data, time)
    };
    write(&mut data, 0.0)?;

    let opts = ContactOptions {
        tol: precision::tolerance(precision, 1e-6, 1e-4),
        max_iter_line_search: 60,
        // Plastic flow in the gap makes full steps go too far, as a rule
        line_search: LineSearch::Always,
        ..Default::default()
    };
    let all = press_steps + roll_steps;
    let mut rows: Vec<Row> = Vec::new();
    let mut last = Row::default();
    let mut cuts = 0;
    let mut seconds = [0.0; 4]; // assembly, setup, solve, heat
    let mut heat_iterations = 0;
    // Speed of the front end of the strip relative to the surface of the roll
    let mut drift = 1.0;
    let columns = middle.len();
    let mut flow: Option<Flow> = None;
    explain_newton();
    for step in 1..=all {
        let share = |i: usize, n: usize| i.min(n) as f64 / n as f64;
        let goal = Position {
            down: press * share(step, press_steps),
            way: args.distance * share(step.saturating_sub(press_steps), roll_steps),
        };
        let start = at;
        // parts of the step that are done, and to be done next
        let (mut done, mut part) = (0.0, 1.0);
        let mut row = last.clone();
        (row.solves, row.iterations) = (0, 0);
        while done < 1.0 {
            let mix = |a: f64, b: f64| a + f64::min(done + part, 1.0) * (b - a);
            let next = Position {
                down: mix(start.down, goal.down),
                way: mix(start.way, goal.way),
            };
            // Pressing takes as long as the strip takes from the entry to the exit
            let dt = ((next.down - at.down) / press * bite + next.way - at.way) / args.speed;
            data.field_mut("time_increment")?.fill(dt);
            if let Some(asm) = &asm {
                asm.upload_field(&data, "time_increment")?;
            }
            // First guess: the roll moves as if it were rigid. Rolling is nearly steady, so the
            // strip moves as it did in the last step at the same place.
            let before = data.field(names::DISPLACEMENT)?.data.clone();
            let mut guess = before.clone();
            for (n, u) in guess.chunks_mut(2).enumerate() {
                let x = data.coords().entity(n);
                if n < first {
                    let v = match &flow {
                        Some(flow) => flow.at(n / columns, x[0] + u[0]),
                        None => [1.0, 0.0],
                    };
                    (0..2).for_each(|c| u[c] += v[c] * (next.way - at.way));
                } else {
                    let (old, new) = (at.displacement(x), next.displacement(x));
                    // the elastic part turns, too
                    let (s, c) = ((next.way - at.way) / RADIUS).sin_cos();
                    let e = [u[0] - old[0], u[1] - old[1]];
                    u[0] = new[0] + c * e[0] - s * e[1];
                    u[1] = new[1] + s * e[0] + c * e[1];
                }
            }
            let bc = supports(&data, next);
            let result = contact.solve_from(&guess, &mut data, &plugins, &bc, &opts);
            let title = format!(
                "Step {step} of {all}: down {:.4} mm, turned {:.3} mm",
                next.down, next.way
            );
            print_newton(&title, contact.log(), &result);
            let stats = match result {
                Ok(stats) => stats,
                Err(e) if part < 0.1 => return Err(e),
                Err(_) => {
                    part *= 0.5;
                    cuts += 1;
                    println!("   again with half of the step");
                    continue;
                }
            };
            done += part;

            // Accept the history, then turn its work into heat
            match &asm {
                Some(asm) => {
                    asm.run_stage(COMMIT_STATE);
                    for name in ["plastic_work", "equivalent_plastic_strain"] {
                        asm.download_field(&mut data, name)?;
                    }
                }
                None => cpu::run_stage(&mut data, &plugins, COMMIT_STATE).map(|_| ())?,
            }
            let clock = Instant::now();
            let h = heat.step(&mut data, dt, Some((&contact, args.conductance)))?;
            seconds[3] += clock.elapsed().as_secs_f64();
            heat_iterations += h.iterations;
            if let Some(asm) = &asm {
                asm.upload_field(&data, TEMPERATURE)?;
            }

            // The work of force and torque, by the trapezoidal rule
            let [force, torque] = load(&data, &contact, next.centre());
            let torque = -torque; // the strip holds the roll back
            row.work += 0.5 * (row.force + force) * (next.down - at.down)
                + 0.5 * (row.torque + torque) * (next.way - at.way) / RADIUS;
            (row.force, row.torque) = (force, torque);
            row.time += dt;
            row.plastic_work += h.plastic / HEATING;
            row.friction_work += stats.dissipated;
            row.heat.plastic += h.plastic;
            row.heat.friction += h.friction;
            row.heat.stored += h.stored;
            row.heat.to_master += h.to_master;
            row.solves += stats.iterations + stats.discarded;
            row.iterations += stats.linear_iterations;
            let parts = [
                stats.assembly_seconds,
                stats.setup_seconds,
                stats.solve_seconds,
            ];
            (seconds.iter_mut().zip(parts)).for_each(|(s, p)| *s += p);
            let u = data.field(names::DISPLACEMENT)?;
            let end = ends.iter().map(|&n| u.get(n, 0)).sum::<f64>() / ends.len() as f64;
            if next.way > at.way {
                drift = (end - row.front) / (next.way - at.way);
                flow = Some(Flow::new(&data, columns, first, &before, next.way - at.way));
            }
            row.front = end;
            at = next;
        }
        (row.down, row.way) = (goal.down, goal.way);
        let closed = || (0..contact.nodes().len()).filter(|&a| contact.status()[a].closed());
        let x = |a: usize| hertz::deformed(&data, contact.nodes()[a].node)[0];
        let [left, right] = extremes(closed().map(x));
        row.length = right - left;
        row.peak = contact.pressure().iter().fold(0.0, |m, p| p.max(m));
        let nodal = data.field(NODAL_TEMPERATURE)?;
        let p = data.field("equivalent_plastic_strain")?;
        row.plastic_strain = extremes(strip.clone().map(|e| p.get(e, 0)))[1];
        row.strip = [
            extremes((0..first).map(|n| nodal.get(n, 0)))[1],
            heat.mean_temperature(&data, strip.clone())?,
            extremes(top.facets.iter().map(|&n| nodal.get(n as usize, 0)))[0],
        ];
        row.roll = extremes((first..data.num_nodes()).map(|n| nodal.get(n, 0)))[1];
        row.stiffness = extremes(strip.clone().map(|e| soft.youngs_modulus(&data, e)));
        println!(
            "   force {:.1} N/mm, torque {:.1} N, strip {:.1} to {:.1} C, roll up to {:.1} C",
            row.force, row.torque, row.strip[2], row.strip[0], row.roll
        );
        write(&mut data, row.time)?;
        rows.push(row.clone());
        last = row;
    }

    // Along the contact after the last step
    let mut line: Vec<(f64, usize)> = (0..contact.nodes().len())
        .map(|a| (hertz::deformed(&data, contact.nodes()[a].node)[0], a))
        .collect();
    line.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut table = std::fs::File::create(series.path("contact.csv")).map_err(io_error)?;
    writeln!(table, "x_mm,pressure_MPa,friction_MPa,strip_C,roll_C").map_err(io_error)?;
    let nodal = data.field(NODAL_TEMPERATURE)?;
    for &(x, a) in &line {
        let s = &contact.nodes()[a];
        let master = |&(b, m): &(u32, f64)| m * nodal.get(b as usize, 0) / s.area;
        // along the surface in the direction of rolling, on the strip
        let friction =
            s.normal[0] * contact.traction()[a][1] - s.normal[1] * contact.traction()[a][0];
        writeln!(
            table,
            "{x},{},{friction},{},{}",
            contact.pressure()[a],
            nodal.get(s.node as usize, 0),
            s.master.iter().map(master).sum::<f64>()
        )
        .map_err(io_error)?;
    }
    let mut table = std::fs::File::create(series.path("history.csv")).map_err(io_error)?;
    writeln!(table, "{COLUMNS}").map_err(io_error)?;
    println!(
        "\n   step   time    down     way     force  torque  length  largest p  strain    \
         T max   T mean  T surf  T roll    E min   E max  solves   PCG"
    );
    for (i, r) in rows.iter().enumerate() {
        writeln!(table, "{}", r.csv(i + 1)).map_err(io_error)?;
        println!(
            "{:7}  {:5.1}  {:6.3}  {:6.2}  {:8.1}  {:6.1}  {:6.2}  {:9.1}  {:6.3}  {:7.1}  {:7.1}  \
             {:6.1}  {:6.1}  {:7.1} {:7.1}  {:6}  {:4}",
            i + 1,
            1e3 * r.time,
            r.down,
            r.way,
            r.force,
            r.torque,
            r.length,
            r.peak,
            r.plastic_strain,
            r.strip[0],
            r.strip[1],
            r.strip[2],
            r.roll,
            r.stiffness[0] / 1e3,
            r.stiffness[1] / 1e3,
            r.solves,
            r.iterations
        );
    }
    println!(
        "   time: ms; down: of the hub, mm; way: of the surface of the roll, mm\n   \
         force, torque: of one roll for 1 mm of width, N/mm and N mm/mm\n   \
         length: of the contact, mm; largest p: pressure, MPa; strain: largest plastic strain\n   \
         T max, mean, surf: largest and mean temperature of the strip, lowest of its surface, C\n   \
         T roll: largest temperature of the roll, C; E: Young's modulus in the strip, GPa\n   \
         solves: linear systems; PCG: their iterations"
    );

    let r = &rows[all - 1];
    let line = |name: &str, value: String| println!("  {name:<38}{value}");
    println!("\nRolling");
    let u = data.field(names::DISPLACEMENT)?;
    // the part of the strip that has left the gap and was not under the roll at the start
    let done: Vec<f64> = (top.facets.iter().map(|&n| n as usize))
        .filter(|&n| {
            let x = data.coords().get(n, 0);
            x < -bite && x + u.get(n, 0) > 1.0
        })
        .map(|n| 2.0 * (data.coords().get(n, 1) + u.get(n, 1)))
        .collect();
    match done.len() {
        0 => println!("  the strip has not passed the gap yet; use a longer --distance"),
        n => {
            let mean = done.iter().sum::<f64>() / n as f64;
            let reduction = 100.0 * (1.0 - mean / THICKNESS);
            line(
                "thickness behind the roll",
                format!("{mean:9.3} mm, reduction {reduction:.1} %"),
            );
        }
    }
    line(
        "strip faster than the roll at the exit",
        format!("{:9.2} %", 100.0 * (drift - 1.0)),
    );
    println!("\nWork of one roll for 1 mm of width");
    let percent = |x: f64| format!("{x:9.1} mJ  {:6.2} %", 100.0 * x / r.work);
    line("put in by hub and torque", percent(r.work));
    line("plastic work", percent(r.plastic_work));
    line("friction", percent(r.friction_work));
    line(
        "rest: elastic energy, time steps",
        percent(r.work - r.plastic_work - r.friction_work),
    );
    println!("\nHeat");
    let h = &r.heat;
    line("from plastic work", format!("{:9.1} mJ", h.plastic));
    line("from friction", format!("{:9.1} mJ", h.friction));
    line("stored in both bodies", format!("{:9.1} mJ", h.stored));
    line(
        "into the roll, half of friction incl.",
        format!("{:9.1} mJ", h.to_master + 0.5 * h.friction),
    );
    let made = h.plastic + h.friction;
    line(
        "stored / produced - 1",
        format!("{:9.1e}", h.stored / made - 1.0),
    );

    let sum = |f: &dyn Fn(&Row) -> usize| rows.iter().map(f).sum::<usize>();
    let (solves, iterations) = (sum(&|r| r.solves), sum(&|r| r.iterations));
    println!(
        "\nsolve     : {} PCG with SA-AMG, {solves} linear systems, {iterations} iterations \
         ({:.1} per system)",
        if asm.is_some() { "GPU" } else { "CPU" },
        iterations as f64 / solves.max(1) as f64
    );
    println!(
        "            {:.2} s in all: assembly {:.2} s, contact and solver setup {:.2} s, \
         iterations {:.2} s, heat {:.2} s",
        timer.elapsed().as_secs_f64(),
        seconds[0],
        seconds[1],
        seconds[2],
        seconds[3]
    );
    println!("            heat: CPU PCG with Jacobi, {heat_iterations} iterations");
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
    println!();
    series.print("that of the process, s");
    println!(
        "tables  : {} and {}",
        series.path("history.csv").display(),
        series.path("contact.csv").display()
    );
    Ok(())
}
