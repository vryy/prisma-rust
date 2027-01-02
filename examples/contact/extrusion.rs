//! Extrusion of a round steel bar: a ram pushes the bar through a channel that becomes narrower,
//! a steel die with a conical part. Friction and plastic flow heat the bar, the die cools its
//! surface, and stiffness and strength of the steel depend on the temperature.
//!
//! ```text
//!   radius
//!     ^   ______________________________________________
//!     |  |  die (steel ring, outer radius 30 mm)        |
//!     |  |____________________                          |
//!     |   ____________________`-.__  cone    bearing    |
//!     | || bar, radius 10 mm    |   `-.______________..-'  relief
//!     | || ram ->               |
//!     +-++- - - - - - - - - - - - - - - - - - - - - - - -> y, axis of revolution
//! ```
//!
//! Bar and die are bodies of revolution, so forces and heat are those of the whole bar. The
//! corners of the channel are rounded. Units: mm, N, s, MPa, degrees Celsius.
//!
//! Run: `cargo run --release --example extrusion -- [--initial-temperature <C>]
//! [--die-temperature <C>] [--friction <mu>] [--reduction <percent>] [--angle <degrees>]
//! [--speed <mm/s>] [--distance <mm>] [--steps <n>] [--refinement <n>]
//! [--stiffness <T:E,T:E,...>] [--flow <A=..,B=..,...>] [--conductance <h>] [--creep <c>]
//! [--updated-lagrangian | --total-lagrangian] [--out <folder>]
//! [--f32 | --f64] [--cpu]`
//!
//! * `--initial-temperature` (default 1000): of the bar, the sample. 20 is cold extrusion.
//! * `--die-temperature` (default 300): of the die at the start.
//! * `--friction` (default 0.1): Coulomb's coefficient, 0 for none.
//! * `--reduction` (default 50): of the area of the cross-section, in percent.
//! * `--angle` (default 20): between the cone and the axis.
//! * `--speed` (default 100): of the ram. It gives the time for conduction and the strain rate.
//!   There is no inertia.
//! * `--distance` (default 25): way of the ram. The bar is 40 mm long.
//! * `--steps` (default 80). A step that does not converge is halved.
//! * `--refinement` (default 1) multiplies the number of elements in each direction.
//! * `--stiffness`: Young's modulus in MPa over the temperature, linear in between and constant
//!   outside, for both bodies. One point, `20:210000`, makes it constant.
//! * `--flow`: constants of the Johnson-Cook law of the bar that are not the default.
//! * `--conductance` (default 20): heat through the contact, mW / (mm² K) = kW / (m² K).
//! * `--creep` (default 0.02): slip, relative to the way of the ram in a step, below which the
//!   friction is smaller than `mu p` ([`Contact::creep`]).
//! * `--f32`, `--f64`: precision of assembly and linear solver on the GPU, by default f64. A GPU
//!   without f64 is replaced by the CPU, which always computes in f64, as with `--cpu`. In f32
//!   Newton's method stops at 1e-4 in place of 1e-6. The heat is always computed in f64.
//!
//! # Model
//!
//! * **Material** and **heat** as in `rolling_contact`: `ThermalPlasticity` with Johnson-Cook for
//!   the bar and a yield stress of 2000 MPa for the die, 90 % of the plastic work and all work of
//!   the friction turn into heat, conduction in the bodies and through the contact. **The
//!   constants of the steel are typical values from memory**, see `examples/common/steel.rs`.
//! * **Contact** and **heat** use the axisymmetric form ([`Contact::axisymmetric`],
//!   [`Heat::axisymmetric`]).
//! * The bar starts with a clearance of 0.05 mm to the channel, which it soon fills.
//! * **Ram:** it moves the rear face of the bar along the axis, without friction and heat.
//! * **Die:** held along the axis at its exit face, free along the radius.
//!
//! # Checks
//!
//! * Work of the ram against plastic work and friction. The rest is elastic energy, and the
//!   error of the time steps.
//! * Heat produced against heat stored.
//! * Speed of the front end against that of a flow with constant volume.
//!
//! # Output
//!
//! In `output/extrusion`:
//!
//! * `steps.vtk.series`: both bodies after every step with all fields, for ParaView; warp by
//!   `displacement`;
//! * `history.csv`: the table at the end;
//! * `contact.csv`: pressure, friction and temperatures along the bar after the last step.
//!
//! `scripts/plot/extrusion.py` plots them.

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

/// Of the bar.
const RADIUS: f64 = 10.0;
const LENGTH: f64 = 40.0;
/// Between bar and channel at the start.
const CLEARANCE: f64 = 0.05;
const OUTER_RADIUS: f64 = 30.0;
/// Length of the narrowest part of the channel, and of the part behind it, where it widens.
const BEARING: f64 = 4.0;
const RELIEF: f64 = 8.0;
/// Slope of the relief.
const WIDENING: f64 = 0.1;
/// Half of the length over which a corner of the channel is rounded.
const ROUNDING: f64 = 1.5;
const DIE_YIELD: f64 = 2000.0;

struct Args {
    initial_temperature: f64,
    die_temperature: f64,
    friction: f64,
    /// Part of the area.
    reduction: f64,
    /// Tangent of the angle.
    slope: f64,
    speed: f64,
    distance: f64,
    steps: usize,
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
        initial_temperature: 1000.0,
        die_temperature: 300.0,
        friction: 0.1,
        reduction: 0.5,
        slope: 20f64.to_radians().tan(),
        speed: 100.0,
        distance: 25.0,
        steps: 80,
        refinement: 1.0,
        stiffness: STIFFNESS.to_vec(),
        flow: FLOW,
        conductance: 20.0,
        creep: 0.02,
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
            "--die-temperature" => a.die_temperature = between(value()?, -273.15, f64::MAX)?,
            "--friction" => a.friction = between(value()?, 0.0, 1.0)?,
            "--reduction" => a.reduction = between(value()?, 5.0, 80.0)? / 100.0,
            "--angle" => a.slope = between(value()?, 5.0, 45.0)?.to_radians().tan(),
            "--speed" => a.speed = between(value()?, 1e-3, 1e6)?,
            "--distance" => a.distance = between(value()?, 1.0, LENGTH - 5.0)?,
            "--refinement" => a.refinement = between(value()?, 0.5, 10.0)?,
            "--conductance" => a.conductance = between(value()?, 0.0, 1e6)?,
            "--creep" => a.creep = between(value()?, 1e-4, 1.0)?,
            "--steps" => {
                let v = value()?;
                let count = v.parse().ok().filter(|n| *n > 0);
                a.steps = count.ok_or(format!("--steps {v}: must be a whole number above 0"))?;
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
    if a.initial_temperature >= 0.9 * melting {
        return Err(format!(
            "--initial-temperature {}: too close to the melting temperature of {melting} C, \
             as plastic flow heats the bar further",
            a.initial_temperature
        ));
    }
    Ok(a)
}

/// The channel. The cone begins at `y = 0`.
struct Channel {
    /// Of the narrowest part.
    exit: f64,
    /// `y` of the corners, and the change of the slope there.
    corners: [(f64, f64); 3],
    /// `y` of the ends.
    ends: [f64; 2],
}

impl Channel {
    fn new(reduction: f64, slope: f64) -> Self {
        let exit = RADIUS * (1.0 - reduction).sqrt();
        let cone = (RADIUS + CLEARANCE - exit) / slope;
        Self {
            exit,
            corners: [(0.0, -slope), (cone, slope), (cone + BEARING, WIDENING)],
            ends: [-LENGTH - 2.0 * ROUNDING, cone + BEARING + RELIEF],
        }
    }
    fn radius(&self, y: f64) -> f64 {
        let turn = |&(corner, change): &(f64, f64)| {
            let t = y - corner;
            change
                * match t.abs() < ROUNDING {
                    true => (t + ROUNDING).powi(2) / (4.0 * ROUNDING), // a parabola
                    false => t.max(0.0),
                }
        };
        RADIUS + CLEARANCE + self.corners.iter().map(turn).sum::<f64>()
    }
}

/// `t` from 0 to 1 becomes a position from 0 to 1 with small elements near 1; the first is
/// `ratio` times as large as the last.
fn graded(t: f64, ratio: f64) -> f64 {
    (1.0 - ratio.powf(-t)) / (1.0 - 1.0 / ratio)
}

/// The bar with its front end just before the cone, the nodes row by row along the radius.
/// Returns also the number of nodes in a row.
fn bar(refinement: f64) -> (Vec<f64>, Vec<u32>, usize) {
    let n = [10.0, 60.0].map(|n: f64| (n * refinement).round() as usize);
    let (mut coords, conn) = mesh_gen::box_mesh(Shape::Q4, [n[0], n[1], 0], [1.0; 3]);
    for p in coords.chunks_mut(2) {
        p[0] = RADIUS * graded(p[0], 5.0);
        p[1] = LENGTH * (p[1] - 1.0) - ROUNDING;
    }
    (coords, conn, n[0] + 1)
}

fn die(channel: &Channel, refinement: f64) -> (Vec<f64>, Vec<u32>) {
    let [low, high] = channel.ends;
    let n = [10.0, (high - low) / 0.8].map(|n: f64| (n * refinement).round() as usize);
    let (mut coords, conn) = mesh_gen::box_mesh(Shape::Q4, [n[0], n[1], 0], [1.0; 3]);
    for p in coords.chunks_mut(2) {
        p[1] = low + (high - low) * p[1];
        let inner = channel.radius(p[1]);
        p[0] = inner + (OUTER_RADIUS - inner) * (1.0 - graded(1.0 - p[0], 25.0));
    }
    (coords, conn)
}

/// How the bar moved in the last step, as a flow through the channel.
struct Flow {
    /// For each column of nodes along the bar, a streamline: `y` before the step, and the
    /// displacement in it for each mm of the ram.
    lines: Vec<Vec<(f64, [f64; 2])>>,
}

impl Flow {
    /// From the displacements of the bar before and after a step with this way of the ram.
    fn new(data: &GlobalData, columns: usize, nodes: usize, before: &[f64], way: f64) -> Self {
        let after = &data.field(names::DISPLACEMENT).expect("always there").data;
        let node = |n: usize| {
            let y = data.coords().get(n, 1) + before[2 * n + 1];
            let u = [0, 1].map(|c| (after[2 * n + c] - before[2 * n + c]) / way);
            (y, u)
        };
        let lines = (0..columns)
            .map(|i| (i..nodes).step_by(columns).map(node).collect())
            .collect();
        Self { lines }
    }
    /// Displacement for each mm of the ram at the position `y` on a streamline.
    fn at(&self, line: usize, y: f64) -> [f64; 2] {
        let line = &self.lines[line];
        let i = line.partition_point(|p| p.0 < y).clamp(1, line.len() - 1);
        let ((y0, u0), (y1, u1)) = (line[i - 1], line[i]);
        let t = ((y - y0) / (y1 - y0)).clamp(0.0, 1.0);
        [0, 1].map(|c| u0[c] + t * (u1[c] - u0[c]))
    }
}

/// State after a step.
#[derive(Clone, Default)]
struct Row {
    time: f64,
    way: f64,
    /// Of the ram.
    force: f64,
    peak: f64,
    plastic_strain: f64,
    /// Largest and mean temperature of the bar, and the lowest of its surface.
    bar: [f64; 3],
    die: f64,
    /// Young's modulus in the bar.
    stiffness: [f64; 2],
    /// `y` of the front end of the bar, a mean over its nodes.
    front: f64,
    // sums since the start
    work: f64,
    plastic_work: f64,
    friction_work: f64,
    heat: HeatStats,
    solves: usize,
    iterations: usize,
}

const COLUMNS: &str = "step,time_s,ram_mm,force_N,largest_pressure_MPa,plastic_strain,bar_max_C,\
                       bar_mean_C,bar_surface_min_C,die_max_C,E_min_MPa,E_max_MPa,front_mm,\
                       work_mJ,plastic_work_mJ,friction_work_mJ,heat_plastic_mJ,heat_friction_mJ,\
                       heat_stored_mJ,heat_to_die_mJ";

impl Row {
    fn csv(&self, step: usize) -> String {
        let h = &self.heat;
        let values = [
            self.time,
            self.way,
            self.force,
            self.peak,
            self.plastic_strain,
            self.bar[0],
            self.bar[1],
            self.bar[2],
            self.die,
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
        "Extrusion of a round steel bar: a ram pushes the bar through a channel that becomes narrower, a steel die with a conical part.",
        "[--initial-temperature <C>] [--die-temperature <C>] [--friction <mu>]
         [--reduction <percent>] [--angle <degrees>] [--speed <mm/s>] [--distance <mm>]
         [--steps <n>] [--refinement <n>] [--stiffness <T:E,T:E,...>]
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
    let way = args.distance / args.steps as f64; // in a step
    let channel = Channel::new(args.reduction, args.slope);

    // Two meshes that do not match
    let (mut coords, inner, columns) = bar(args.refinement);
    let first = coords.len() / 2;
    let (more, outer) = die(&channel, args.refinement);
    coords.extend(more);
    let outer: Vec<u32> = outer.iter().map(|n| n + first as u32).collect();
    let mut data = GlobalData::new(2, 2, coords)?;

    // Both materials depend on the temperature
    let points = args.stiffness.len();
    let soft = ThermalPlasticity::new(MetalPlasticity::finite_strain(JohnsonCook), points);
    let hard = IsotropicHardening::linear();
    let hard = ThermalPlasticity::new(MetalPlasticity::finite_strain(hard), points);
    // the bar flows plastically, which locks without mean dilatation
    let bar_element = args.strain.solid(Shape::Q4, soft.clone())?;
    let bar_element = bar_element.mean_dilatation()?.axisymmetric()?;
    let die_element = (args.strain.solid(Shape::Q4, hard.clone())?).axisymmetric()?;
    // of the Cauchy stress, which the total Lagrangian formulation does not have
    let von_mises = args.strain != Strain::Total;
    let names = [&bar_element, &die_element].map(|e| ElementKernel::name(e).to_string());
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(bar_element))?;
    plugins.add(SolidPlugin::from(die_element))?;
    plugins.add(VonMisesPlugin)?;
    let mut block = |name: &str, conn: &[u32], kernel: &str| {
        let commit = format!("{kernel}_commit"); // accepts the plastic strain after a step
        let mut kernels = vec![kernel, &commit];
        if von_mises {
            kernels.push("von_mises");
        }
        data.add_block(name, 4, conn, &kernels)
    };
    let bar = block("bar", &inner, &names[0])?;
    let die = block("die", &outer, &names[1])?;
    plugins.setup(&mut data)?;
    let mut heat = Heat::new(&mut data)?.axisymmetric(&data);
    data.register_field(FieldSpec::element("youngs_modulus_now", 1))?;

    steel::set_constants(&mut data, &args.stiffness)?;
    data.field_mut("yield_stress")?.fill(DIE_YIELD);
    let factors = steel::factors(&args.stiffness);
    soft.set_stiffness(&mut data, bar.clone(), &factors)?;
    hard.set_stiffness(&mut data, die.clone(), &factors)?;
    args.flow.apply(&mut data, bar.clone())?;
    for (body, temperature) in [
        (&bar, args.initial_temperature),
        (&die, args.die_temperature),
    ] {
        heat.set_temperature(&mut data, body.clone(), temperature)?;
        for e in body.clone() {
            data.field_mut("stress_free_temperature")?
                .set(e, 0, temperature);
        }
    }

    // Surfaces and supports
    let side = Surface::boundary(&data, bar.clone(), |x| (x[0] - RADIUS).abs() < 1e-9)?;
    let wall = Surface::boundary(&data, die.clone(), |x| {
        (x[0] - channel.radius(x[1])).abs() < 1e-9
    })?;
    let [axis, rear, front] = [
        |x: &[f64]| x[0].abs() < 1e-9,
        |x: &[f64]| (x[1] + LENGTH + ROUNDING).abs() < 1e-9,
        |x: &[f64]| (x[1] + ROUNDING).abs() < 1e-9,
    ]
    .map(|on| {
        (0..first)
            .filter(|&n| on(data.coords().entity(n)))
            .collect::<Vec<usize>>()
    });
    let held: Vec<usize> = (first..data.num_nodes())
        .filter(|&n| (data.coords().get(n, 1) - channel.ends[1]).abs() < 1e-9)
        .collect();
    let supports = |data: &GlobalData, way: f64| -> Vec<(usize, f64)> {
        let mut bc: Vec<_> = axis.iter().map(|&n| (data.dof(n, 0), 0.0)).collect();
        bc.extend(held.iter().map(|&n| (data.dof(n, 1), 0.0)));
        bc.extend(rear.iter().map(|&n| (data.dof(n, 1), way)));
        bc
    };

    // Contact, before the assembler is created, because it adds fields
    let bc = supports(&data, 0.0);
    let contact = Contact::new(&mut data, &side, &wall, &bc, 1.0)?
        .axisymmetric(&data)?
        .friction(args.friction)
        .creep(args.creep * way);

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
        "bar       : {} {} elements, radius {RADIUS} mm, length {LENGTH} mm, at {} C",
        bar.len(),
        names[0],
        args.initial_temperature
    );
    let f = &args.flow;
    println!(
        "            Johnson-Cook A={} B={} n={} C={} rate0={} m={} Tref={} Tmelt={}",
        f.a, f.b, f.n, f.c, f.rate0, f.m, f.reference_temperature, f.melting_temperature
    );
    println!(
        "die       : {} {} elements, outer radius {OUTER_RADIUS} mm, at {} C",
        die.len(),
        names[1],
        args.die_temperature
    );
    println!(
        "            radius from {} to {:.3} mm, {:.1} % of the area, cone of {:.1} degrees",
        RADIUS + CLEARANCE,
        channel.exit,
        100.0 * (1.0 - args.reduction),
        args.slope.atan().to_degrees()
    );
    let curve: Vec<String> = (args.stiffness.iter())
        .map(|(t, e)| format!("{:.0} at {t} C", e / 1e3))
        .collect();
    println!("stiffness : E = {} GPa", curve.join(", "));
    println!("strain    : {}", args.strain.describe());
    println!(
        "ram       : {} mm at {} mm/s, friction {}, conductance {} kW/(m2 K)",
        args.distance, args.speed, args.friction, args.conductance
    );

    let mut series = Series::from_args("extrusion")?;
    // `youngs_modulus_now` and the stress of the present state, then the file
    let mut write = |data: &mut GlobalData, time: f64| -> Result<()> {
        for e in 0..data.num_elements() {
            let young = match bar.contains(&e) {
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
        // Plastic flow in the cone makes full steps go too far, as a rule
        line_search: LineSearch::Always,
        ..Default::default()
    };
    let mut rows: Vec<Row> = Vec::new();
    let mut last = Row {
        front: -ROUNDING,
        ..Default::default()
    };
    let mut cuts = 0;
    let mut seconds = [0.0; 4]; // assembly, setup, solve, heat
    let mut heat_iterations = 0;
    // Speed of the front end of the bar relative to the ram
    let mut faster = 1.0;
    let mut flow: Option<Flow> = None;
    explain_newton();
    for step in 1..=args.steps {
        let goal = args.distance * step as f64 / args.steps as f64;
        let start = last.way;
        // parts of the step that are done, and to be done next
        let (mut done, mut part) = (0.0, 1.0);
        let mut row = last.clone();
        (row.solves, row.iterations) = (0, 0);
        while done < 1.0 {
            let next = start + f64::min(done + part, 1.0) * (goal - start);
            let moved = next - row.way;
            let dt = moved / args.speed;
            data.field_mut("time_increment")?.fill(dt);
            if let Some(asm) = &asm {
                asm.upload_field(&data, "time_increment")?;
            }
            // First guess: the flow is nearly steady, so the bar moves as it did in the last
            // step at the same place
            let before = data.field(names::DISPLACEMENT)?.data.clone();
            let mut guess = before.clone();
            for (n, u) in guess.chunks_mut(2).enumerate().take(first) {
                let v = match &flow {
                    Some(flow) => flow.at(n % columns, data.coords().get(n, 1) + u[1]),
                    None => [0.0, 1.0],
                };
                (0..2).for_each(|c| u[c] += v[c] * moved);
            }
            let bc = supports(&data, next);
            let result = contact.solve_from(&guess, &mut data, &plugins, &bc, &opts);
            let title = format!("Step {step} of {}: ram {next:.4} mm", args.steps);
            print_newton(&title, contact.log(), &result);
            let stats = match result {
                Ok(stats) => stats,
                Err(e) if part < 0.05 => return Err(e),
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

            // The front end is free, so the ram carries all that the bar puts on the die. Its
            // work by the trapezoidal rule.
            let force = contact.force()[1];
            row.work += 0.5 * (row.force + force) * moved;
            row.force = force;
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
            let end = front.iter().map(|&n| u.get(n, 1)).sum::<f64>() / front.len() as f64;
            let end = end - ROUNDING;
            faster = (end - row.front) / moved;
            flow = Some(Flow::new(&data, columns, first, &before, moved));
            row.front = end;
            row.way = next;
        }
        row.peak = contact.pressure().iter().fold(0.0, |m, p| p.max(m));
        let nodal = data.field(NODAL_TEMPERATURE)?;
        let p = data.field("equivalent_plastic_strain")?;
        row.plastic_strain = extremes(bar.clone().map(|e| p.get(e, 0)))[1];
        row.bar = [
            extremes((0..first).map(|n| nodal.get(n, 0)))[1],
            heat.mean_temperature(&data, bar.clone())?,
            extremes(side.facets.iter().map(|&n| nodal.get(n as usize, 0)))[0],
        ];
        row.die = extremes((first..data.num_nodes()).map(|n| nodal.get(n, 0)))[1];
        row.stiffness = extremes(bar.clone().map(|e| soft.youngs_modulus(&data, e)));
        println!(
            "   force {:.1} kN, front end at {:.2} mm, bar {:.1} to {:.1} C, die up to {:.1} C",
            row.force / 1e3,
            row.front,
            row.bar[2],
            row.bar[0],
            row.die
        );
        write(&mut data, row.time)?;
        rows.push(row.clone());
        last = row;
    }

    // Along the bar after the last step
    let mut line: Vec<(f64, usize)> = (0..contact.nodes().len())
        .map(|a| (hertz::deformed(&data, contact.nodes()[a].node)[1], a))
        .collect();
    line.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut table = std::fs::File::create(series.path("contact.csv")).map_err(io_error)?;
    writeln!(table, "y_mm,pressure_MPa,friction_MPa,bar_C,die_C").map_err(io_error)?;
    let nodal = data.field(NODAL_TEMPERATURE)?;
    for &(y, a) in &line {
        let s = &contact.nodes()[a];
        let master = |&(b, m): &(u32, f64)| m * nodal.get(b as usize, 0) / s.area;
        // along the surface, on the die in the direction of the flow
        let friction =
            s.normal[0] * contact.traction()[a][1] - s.normal[1] * contact.traction()[a][0];
        writeln!(
            table,
            "{y},{},{friction},{},{}",
            contact.pressure()[a],
            nodal.get(s.node as usize, 0),
            s.master.iter().map(master).sum::<f64>()
        )
        .map_err(io_error)?;
    }
    let mut table = std::fs::File::create(series.path("history.csv")).map_err(io_error)?;
    writeln!(table, "{COLUMNS}").map_err(io_error)?;
    println!(
        "\n   step   time     ram   front   force  largest p  strain    T max   T mean  T surf   \
         T die    E min   E max  solves   PCG"
    );
    for (i, r) in rows.iter().enumerate() {
        writeln!(table, "{}", r.csv(i + 1)).map_err(io_error)?;
        println!(
            "{:7}  {:5.1}  {:6.2}  {:6.2}  {:6.1}  {:9.1}  {:6.3}  {:7.1}  {:7.1}  {:6.1}  {:6.1}  \
             {:7.1} {:7.1}  {:6}  {:4}",
            i + 1,
            1e3 * r.time,
            r.way,
            r.front,
            r.force / 1e3,
            r.peak,
            r.plastic_strain,
            r.bar[0],
            r.bar[1],
            r.bar[2],
            r.die,
            r.stiffness[0] / 1e3,
            r.stiffness[1] / 1e3,
            r.solves,
            r.iterations
        );
    }
    println!(
        "   time: ms; ram: its way, mm; front: position of the front end, mm; the cone starts at 0\n   \
         force: of the ram, kN; largest p: pressure on the die, MPa\n   \
         strain: largest plastic strain of the bar\n   \
         T max, mean, surf: largest and mean temperature of the bar, lowest of its surface, C\n   \
         T die: largest temperature of the die, C; E: Young's modulus in the bar, GPa\n   \
         solves: linear systems; PCG: their iterations"
    );

    let r = &last;
    let line = |name: &str, value: String| println!("  {name:<38}{value}");
    println!("\nExtrusion");
    // the part of the bar that has left the die, without the front end, which bulges
    let u = data.field(names::DISPLACEMENT)?;
    let out: Vec<f64> = (side.facets.iter().map(|&n| n as usize))
        .filter(|&n| {
            let y = data.coords().get(n, 1) + u.get(n, 1);
            y > channel.corners[2].0 && y < r.front - 1.5 * channel.exit
        })
        .map(|n| data.coords().get(n, 0) + u.get(n, 0))
        .collect();
    match out.len() {
        0 => println!("  the bar has not left the die yet; use a longer --distance"),
        n => {
            let radius = out.iter().sum::<f64>() / n as f64;
            line(
                "radius behind the die",
                format!("{radius:9.3} mm, {:.3} mm in the die", channel.exit),
            );
            // the same before the cone, where the pressure widens the die
            let before: Vec<f64> = (side.facets.iter().map(|&n| n as usize))
                .filter(|&n| {
                    let y = data.coords().get(n, 1) + u.get(n, 1);
                    y < -ROUNDING && y > r.way - LENGTH - ROUNDING + 1.0
                })
                .map(|n| data.coords().get(n, 0) + u.get(n, 0))
                .collect();
            let filled = before.iter().sum::<f64>() / before.len() as f64;
            let filled = (filled / radius).powi(2);
            line(
                "front end / ram, speeds",
                format!("{faster:9.3}, {filled:.3} for constant volume"),
            );
        }
    }
    let highest = rows.iter().map(|r| r.force).fold(0.0, f64::max);
    line(
        "largest force of the ram",
        format!(
            "{:9.1} kN, {:.0} MPa on the bar",
            highest / 1e3,
            highest / (std::f64::consts::PI * RADIUS * RADIUS)
        ),
    );
    let p = data.field("equivalent_plastic_strain")?;
    let strain = extremes(die.clone().map(|e| p.get(e, 0)))[1];
    line(
        "largest plastic strain of the die",
        format!("{strain:9.1e}"),
    );
    println!("\nWork");
    let percent = |x: f64| format!("{:9.2} J  {:6.2} %", x / 1e3, 100.0 * x / r.work);
    line("of the ram", percent(r.work));
    line("plastic work", percent(r.plastic_work));
    line("friction", percent(r.friction_work));
    line(
        "rest: elastic energy, time steps",
        percent(r.work - r.plastic_work - r.friction_work),
    );
    println!("\nHeat");
    let h = &r.heat;
    line("from plastic work", format!("{:9.2} J", h.plastic / 1e3));
    line("from friction", format!("{:9.2} J", h.friction / 1e3));
    line("stored in both bodies", format!("{:9.2} J", h.stored / 1e3));
    line(
        "into the die, half of friction incl.",
        format!("{:9.2} J", (h.to_master + 0.5 * h.friction) / 1e3),
    );
    line(
        "stored / produced - 1",
        format!("{:9.1e}", h.stored / (h.plastic + h.friction) - 1.0),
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
