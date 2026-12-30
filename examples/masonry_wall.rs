//! Shear wall of brick masonry as a detailed micro-model: bricks, mortar, and the bond between
//! them as interface elements with tension cut-off, Coulomb friction and softening.
//!
//! The wall is that of the tests J4D to J7D of Raijmakers and Vermeltfoort (Eindhoven, 1992),
//! which Lourenço calculated in his thesis (Delft, 1996), and many others after him. Bricks of 210 x 52 x 100 mm in running bond, joints of
//! 10 mm, 18 courses. The first and the last one are clamped in steel beams. The wall is
//! compressed first; then the upper beam is held at this height without turning and is pushed
//! sideways.
//!
//! ```text
//!       pressure p, then held       F, u ->
//!   ///////////////////////////////////     18 courses, 980 x 1002 mm between the beams,
//!   |     |     |     |     |  |            100 mm thick, plane stress
//!   |  |     |     |     |     |
//!   |     |     |     |     |  |
//!   ///////////////////////////////////
//! ```
//!
//! # Model
//!
//! * **Bricks** are linear elastic, and so is the mortar until it is crushed. Its modulus is the
//!   one that gives the stiffness of the joints in the simplified models of these walls, 82 N/mm^3.
//! * **Bond:** an interface element on every face between brick and mortar, with
//!   [`MasonryJoint`](prisma::materials::MasonryJoint). Bed and head joints are one body of mortar.
//! * **Cracks in bricks:** a vertical interface with the strength of the brick through the middle
//!   of each. `--no-brick-cracks` leaves them out.
//! * **Crushing:** the mortar yields in compression, as Mohr-Coulomb without dilation and with the
//!   strength of the masonry, 10.5 N/mm^2. It keeps that strength. `--no-crushing` leaves the
//!   mortar elastic.
//!
//! # Limits
//!
//! **The force goes on rising after the diagonal crack, and that is not real.** The wall then stands
//! on two compressed corners. In the tests these lose their strength, and with it the wall; for that
//! the units and the mortar would need a material that softens in compression. So the
//! result means something up to and a little beyond the diagonal crack, about 1 mm with the default
//! pressure, but the largest force is not the strength of the wall.
//!
//! The material data are from memory and have to be compared with the publications before anyone
//! relies on them. The wall in the tests was 990 mm wide; here there is no mortar on its sides.
//!
//! # Running
//!
//! `cargo run --release --example masonry_wall -- [--pressure <N/mm2>] [--cells <n>] [--shape <name>] [--displacement <mm>] [--steps <n>] [--mortar-strength <N/mm2> | --no-crushing] [--no-brick-cracks] [--no-softening] [--amg] [--f32] [--cpu] [--out <folder>]`
//!
//! * `--pressure`: 0.30 (default, J4D and J5D), 1.21 (J6D) or 2.12 (J7D).
//! * `--cells`: along half a brick, default 2, and half as many over its height. Joints always
//!   have two.
//! * `--shape`: `q4i` (default, incompatible modes; the mortar is `q4` if it can be crushed), `t3`,
//!   `q4`, `q8` or `q9`, plane stress.
//! * `--displacement`: of the upper beam, default 2 mm in 40 increments (`--steps`).
//! * `--no-softening`: bond that keeps its strength, for comparison (energies 1000 times larger).
//!
//! `K` is unsymmetric and, once joints soften, indefinite. GMRES solves the linear systems on the
//! CPU, preconditioned by LU factors that are kept as long as they are good, or with `--amg` by
//! SA-AMG. The assembly runs on the GPU, or with `--cpu` on the CPU.
//!
//! Each increment is tried first with the exact tangent. If that fails, it is repeated with the
//! tangent without softening and a line search on the work, which copes with joints that
//! open on one side of the mortar and close on the other; see
//! [the law](prisma::materials::masonry_joint). If that fails too, the increment is halved.
//!
//! Prints one line for each increment, and at the end the results, a summary of the solver and
//! the memory footprint. Writes `masonry_wall.csv` and the deformation as a series for
//! ParaView, `steps.vtk.series`, to `output/masonry_wall` or the folder of `--out`. *Warp By
//! Vector* with a factor of about 30 opens the cracks; `interface_damage` shows the broken bond.
//! `scripts/plot/masonry_wall.py` plots the force.

#[path = "common/amg_pcg.rs"]
mod amg_pcg;
#[path = "common/host.rs"]
mod host;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/series.rs"]
mod series;

use amg_pcg::Solver;
use prisma::elements::interface::split;
use prisma::elements::{InterfacePlugin, Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::masonry_joint::set_tangent;
use prisma::materials::{
    LinearElastic, MasonryJoint, MasonryJointParameters, MohrCoulomb, MohrCoulombParameters,
};
use prisma::mesh_gen::{convert, midpoint};
use prisma::newton::Criterion;
use prisma::statics::{LineSearch, Statics, StaticsOptions};
use prisma::*;
use series::Series;
use std::fmt::Write;
use std::ops::Range;
use std::time::Instant;

/// mm
const HALF_BRICK: f64 = 100.0; // without the half joint: a brick is 100 + 10 + 100
const JOINT: f64 = 10.0;
const COURSE: f64 = 52.0;
const THICKNESS: f64 = 100.0;
/// Half bricks along the wall, and courses with the clamped ones.
const HALVES: usize = 9;
const COURSES: usize = 18;
const CELLS_IN_JOINT: usize = 2;

/// MPa
const BRICK: [f64; 2] = [16_700.0, 0.15];
const MORTAR: [f64; 2] = [780.0, 0.14];
/// Degrees, assumed.
const MORTAR_FRICTION: f64 = 30.0;
/// N, mm. The stiffnesses are penalties, 100 times that of the mortar and more.
const BOND: MasonryJointParameters = MasonryJointParameters {
    normal_stiffness: 1e4,
    shear_stiffness: 5e3,
    tensile_strength: 0.25,
    mode_1_energy: 0.018,
    cohesion: 0.35,
    mode_2_energy: 0.125,
    friction: 0.75,
    residual_friction: 0.75,
    dilatancy: 0.0,
};
/// The shear data are assumptions; the cracks open in tension.
const BRICK_CRACK: MasonryJointParameters = MasonryJointParameters {
    normal_stiffness: 1e5,
    shear_stiffness: 5e4,
    tensile_strength: 2.0,
    mode_1_energy: 0.08,
    cohesion: 2.8,
    mode_2_energy: 0.5,
    friction: 1.0,
    residual_friction: 0.75,
    dilatancy: 0.0,
};
/// Body number of the mortar; the bricks, or their halves, have the following ones.
const MORTAR_BODY: u32 = 0;

/// A way to solve an increment.
struct Attempt {
    /// Part of the softening in the tangent of the interfaces.
    softening: f64,
    max_iter: usize,
    line_search: LineSearch,
    criterion: Criterion,
}
const ATTEMPTS: [Attempt; 2] = [
    Attempt {
        softening: 1.0,
        max_iter: 6,
        line_search: LineSearch::Never,
        criterion: Criterion::Residual,
    },
    Attempt {
        softening: 0.0,
        max_iter: 80,
        line_search: LineSearch::Always,
        criterion: Criterion::Work,
    },
];
/// An increment is halved at most this often in a row.
const MAX_CUTS: usize = 10;
/// GMRES iterations with old factors before new ones are made.
const REUSE: usize = 60;
/// Files of the series, about.
const FILES: usize = 40;
/// Bond counts as broken with this damage.
const BROKEN: f64 = 0.9;

const SHAPES: [(&str, Shape); 5] = [
    ("q4i", Shape::Q4),
    ("t3", Shape::T3),
    ("q4", Shape::Q4),
    ("q8", Shape::Q8),
    ("q9", Shape::Q9),
];

struct Args {
    pressure: f64,
    cells: usize,
    shape: (&'static str, Shape),
    displacement: f64,
    steps: usize,
    /// Of the mortar in compression; `None` is elastic.
    strength: Option<f64>,
    brick_cracks: bool,
    softening: bool,
    amg: bool,
    f32: bool,
    cpu: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        pressure: 0.30,
        cells: 2,
        shape: SHAPES[0],
        displacement: 2.0,
        steps: 40,
        strength: Some(10.5),
        brick_cracks: true,
        softening: true,
        amg: false,
        f32: false,
        cpu: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut number = || match args.next().and_then(|v| v.parse::<f64>().ok()) {
            Some(x) if x > 0.0 && x.is_finite() => Ok(x),
            _ => Err(format!("{arg} needs a positive number")),
        };
        match arg.as_str() {
            "--pressure" => a.pressure = number()?,
            "--displacement" => a.displacement = number()?,
            "--cells" => a.cells = mesh_args::count(&arg, &mut args)?,
            "--steps" => a.steps = mesh_args::count(&arg, &mut args)?,
            "--shape" => {
                let name = args.next().unwrap_or_default().to_lowercase();
                let found = SHAPES.into_iter().find(|s| s.0 == name);
                a.shape = found.ok_or_else(|| {
                    let names = SHAPES.map(|s| s.0).join(", ");
                    format!("--shape needs one of {names}; got '{name}'")
                })?;
            }
            "--mortar-strength" => a.strength = Some(number()?),
            "--no-crushing" => a.strength = None,
            "--no-brick-cracks" => a.brick_cracks = false,
            "--no-softening" => a.softening = false,
            "--amg" => a.amg = true,
            "--f32" => a.f32 = true,
            "--cpu" => a.cpu = true,
            "--out" => drop(args.next()), // read by `Series`
            _ => return Err(mesh_args::unknown(&arg, "--cells <n>")),
        }
    }
    Ok(a)
}

/// Ends of cells and the number of the strip each cell is in, for strips of alternating length:
/// even ones are brick, odd ones joint.
fn grid(brick: f64, count: usize, cells: impl Fn(usize) -> usize) -> (Vec<f64>, Vec<usize>) {
    let (mut x, mut strip) = (vec![0.0], Vec::new());
    for s in 0..2 * count - 1 {
        let (length, n) = match s % 2 {
            0 => (brick, cells(s / 2)),
            _ => (JOINT, CELLS_IN_JOINT),
        };
        let start = x[x.len() - 1];
        x.extend((1..=n).map(|i| start + length * i as f64 / n as f64));
        strip.extend(vec![s; n]);
    }
    (x, strip)
}

/// The uncut wall as Q4, with the body and the course of each element. Mortar in a bed joint
/// has no course.
struct Wall {
    coords: Vec<f64>,
    conn: Vec<u32>,
    body: Vec<u32>,
    course: Vec<Option<usize>>,
}

fn wall(cells: usize, brick_cracks: bool) -> Wall {
    let (x, along) = grid(HALF_BRICK, HALVES, |_| cells);
    // the clamped courses do not deform
    let (y, up) = grid(COURSE, COURSES, |c| match c == 0 || c == COURSES - 1 {
        true => 1,
        false => cells.div_ceil(2),
    });
    let coords = y.iter().flat_map(|&y| x.iter().flat_map(move |&x| [x, y]));
    let coords: Vec<f64> = coords.collect();
    let (mut conn, mut body, mut course) = (Vec::new(), Vec::new(), Vec::new());
    for (j, &row) in up.iter().enumerate() {
        for (i, &strip) in along.iter().enumerate() {
            let a = (j * x.len() + i) as u32;
            let b = a + x.len() as u32;
            conn.extend([a, a + 1, b + 1, b]);
            let c = row / 2;
            // Strips 0 1 2 | 3 | 4 5 6 | 7 ... of even courses are brick, head joint, brick, and
            // odd courses are moved by two strips.
            let place = strip + if c.is_multiple_of(2) { 0 } else { 2 };
            let mortar = row % 2 == 1 || place % 4 == 3;
            let mut number = (c * (HALVES + 1) + place / 4) * 2 + 1;
            // the right half, from the middle of the strip between the halves
            let middle = 0.5 * (x[i] + x[i + 1]);
            let start = x[along.iter().position(|&s| s == strip).expect("this one")];
            let right = place % 4 == 2 || place % 4 == 1 && middle > start + 0.5 * JOINT;
            number += usize::from(brick_cracks && right);
            body.push(if mortar { MORTAR_BODY } else { number as u32 });
            course.push((row % 2 == 0).then_some(c));
        }
    }
    Wall {
        coords,
        conn,
        body,
        course,
    }
}

/// Part of the area of some interfaces with broken bond.
fn broken(data: &GlobalData, elems: Range<usize>, length: &[f64]) -> Result<f64> {
    let damage = data.field("interface_damage")?;
    let (mut sum, mut all) = (0.0, 0.0);
    for (e, l) in elems.zip(length) {
        all += l;
        sum += if damage.get(e, 0) > BROKEN { *l } else { 0.0 };
    }
    Ok(if all > 0.0 { sum / all } else { 0.0 })
}

/// Largest opening, mean over an element.
fn opening(data: &GlobalData, elems: Range<usize>) -> Result<f64> {
    let jump = data.field("interface_jump")?;
    Ok(elems.map(|e| jump.get(e, 0)).fold(0.0, f64::max))
}

fn main() -> Result<()> {
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let (name, shape) = args.shape;

    // mesh, cut between bricks and mortar and through the bricks
    let uncut = wall(args.cells, args.brick_cracks);
    let quads = uncut.body.len();
    let (coords, conn) = convert(shape, (uncut.coords, uncut.conn), midpoint);
    // T3 has two elements for each quadrilateral, one after the other
    let parts = conn.len() / shape.num_nodes() / quads;
    let body: Vec<u32> = (uncut.body.iter())
        .flat_map(|&b| std::iter::repeat_n(b, parts))
        .collect();
    let course = |e: usize| uncut.course[e / parts];
    let mesh = split(shape, &coords, &conn, &body)?;
    let faces = |bond: bool| -> Vec<u32> {
        let nodes = mesh.faces.chunks(mesh.shape.num_nodes());
        let chosen = nodes
            .zip(&mesh.bodies)
            .filter(|(_, b)| (b[0] == MORTAR_BODY) == bond);
        chosen.flat_map(|(n, _)| n.to_vec()).collect()
    };

    let element = Solid::new(shape, LinearElastic);
    let element = match name {
        "q4i" => element.incompatible()?,
        _ => element,
    };
    let element = element.plane_stress()?;
    let solid = ElementKernel::name(&element).to_string();
    // The local iteration of incompatible modes can fail in plastic elements. Those of the
    // mortar do not need them, as they are not bent.
    let crushed = Solid::new(shape, MohrCoulomb).plane_stress()?;
    let mortar_kernel = match args.strength {
        Some(_) => ElementKernel::name(&crushed).to_string(),
        None => solid.clone(),
    };
    let joint = format!("{}_masonry_joint", mesh.shape.name());
    let commit = format!("{joint}_commit");
    let mut data = GlobalData::new(2, 2, mesh.coords.clone())?;
    let is_mortar = |e: &usize| body[*e] == MORTAR_BODY;
    let part = |mortar: bool| -> (Vec<usize>, Vec<u32>) {
        let elems: Vec<usize> = (0..body.len()).filter(|e| is_mortar(e) == mortar).collect();
        let n = shape.num_nodes();
        let conn = elems.iter().flat_map(|e| &mesh.conn[n * e..n * (e + 1)]);
        (elems.clone(), conn.copied().collect())
    };
    let ((mut place, bricks), (mortar_place, mortar)) = (part(false), part(true));
    place.extend(mortar_place); // number in the uncut mesh of each solid
    let bricks = data.add_block("bricks", shape.num_nodes(), &bricks, &[&solid])?;
    let mortar_commit = format!("{mortar_kernel}_commit");
    let mut kernels = vec![mortar_kernel.as_str()];
    if args.strength.is_some() {
        kernels.push(&mortar_commit);
    }
    let mortar = data.add_block("mortar", shape.num_nodes(), &mortar, &kernels)?;
    let solids = bricks.start..mortar.end;
    let nen = mesh.shape.num_nodes();
    let bond = data.add_block("bond", nen, &faces(true), &[&joint, &commit])?;
    let cracks = match args.brick_cracks {
        true => data.add_block("brick cracks", nen, &faces(false), &[&joint, &commit])?,
        false => bond.end..bond.end,
    };
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element))?;
    if args.strength.is_some() {
        plugins.add(SolidPlugin::from(crushed))?;
    }
    plugins.add(InterfacePlugin::new(mesh.shape, MasonryJoint))?;
    plugins.setup(&mut data)?;
    data.field_mut("thickness")?.fill(THICKNESS);
    for e in solids.clone() {
        let [young, nu] = if mortar.contains(&e) { MORTAR } else { BRICK };
        data.field_mut("youngs_modulus")?.entity_mut(e)[0] = young;
        data.field_mut("poisson_ratio")?.entity_mut(e)[0] = nu;
    }
    if let Some(fc) = args.strength {
        // uniaxial strength 2 c cos(phi) / (1 - sin(phi))
        let (sin, cos) = MORTAR_FRICTION.to_radians().sin_cos();
        MohrCoulombParameters {
            cohesion: 0.5 * fc * (1.0 - sin) / cos,
            friction_angle: MORTAR_FRICTION,
            dilation_angle: 0.0,
        }
        .apply(&mut data, mortar.clone())?;
    }
    let tough = |p: MasonryJointParameters| match args.softening {
        true => p,
        false => MasonryJointParameters {
            mode_1_energy: 1000.0 * p.mode_1_energy,
            mode_2_energy: 1000.0 * p.mode_2_energy,
            ..p
        },
    };
    tough(BOND).apply(&mut data, bond.clone())?;
    tough(BRICK_CRACK).apply(&mut data, cracks.clone())?;
    let lengths = |elems: Range<usize>| -> Vec<f64> {
        let x = data.coords();
        let ends = elems.map(|e| [0, 1].map(|a| x.entity(data.element_nodes(e)[a] as usize)));
        ends.map(|[a, b]| (b[0] - a[0]).hypot(b[1] - a[1]))
            .collect()
    };
    let (bond_length, crack_length) = (lengths(bond.clone()), lengths(cracks.clone()));

    // the clamped courses move as rigid bodies
    let clamped = |which: usize| -> Vec<usize> {
        let mut nodes: Vec<usize> = (solids.clone())
            .filter(|&e| course(place[e]) == Some(which))
            .flat_map(|e| data.element_nodes(e).iter().map(|&n| n as usize))
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        nodes
    };
    let (lower, upper) = (clamped(0), clamped(COURSES - 1));
    let fixed: Vec<(usize, f64)> = (lower.iter())
        .flat_map(|n| [(2 * n, 0.0), (2 * n + 1, 0.0)])
        .collect();

    // device and solver
    let ctx = match args.cpu {
        true => None,
        false => GpuContext::new()
            .inspect_err(|e| println!("{e}; using the CPU"))
            .ok(),
    };
    let precision = match &ctx {
        Some(c) if !c.supports_f64() || args.f32 => Precision::F32,
        _ => Precision::F64,
    };
    let asm = (ctx.as_ref())
        .map(|c| GpuAssembler::with_precision(c, &data, &plugins, precision))
        .transpose()?;
    let width = HALVES as f64 * (HALF_BRICK + JOINT) - JOINT;
    let weight = args.pressure * width * THICKNESS;
    let options = StaticsOptions {
        tol: match precision {
            Precision::F64 => 1e-7,
            Precision::F32 => 1e-4,
        },
        residual_tol: 1e-4 * weight,
        criterion: Criterion::Residual,
        ..Default::default()
    };
    let mut solver = Solver::gmres(!args.amg, fixed.len() + 2 * upper.len())
        .complete()
        .reuse(REUSE);
    let mut series = Series::from_args("masonry_wall")?;

    let device = (ctx.as_ref()).map_or("CPU".to_string(), |c| c.describe());
    println!("device    : {device} [{precision:?}]");
    host::print(10);
    println!(
        "mesh      : {} {solid}, {} {joint} on bricks and mortar, {} in bricks, {} dofs",
        solids.len(),
        bond.len(),
        cracks.len(),
        data.num_dofs()
    );
    println!(
        "bond      : f_t = {}, c = {} N/mm2, friction {} to {}, G_I = {}, G_II = {} N/mm{}",
        BOND.tensile_strength,
        BOND.cohesion,
        BOND.friction,
        BOND.residual_friction,
        BOND.mode_1_energy,
        BOND.mode_2_energy,
        if args.softening { "" } else { " times 1000" }
    );
    match args.strength {
        Some(fc) => println!("mortar    : compressive strength {fc} N/mm2, Mohr-Coulomb"),
        None => println!("mortar    : elastic"),
    }
    println!(
        "load      : pressure {} N/mm2 ({:.1} kN), then the upper beam moves by {} mm",
        args.pressure,
        weight / 1000.0,
        args.displacement
    );
    println!(
        "solver    : Newton, {}",
        match args.amg {
            true => "SA-AMG-GMRES on the CPU",
            false => "GMRES with old LU factors on the CPU (SA-AMG if that fails)",
        }
    );

    // forces [x, y] on the upper beam in kN; `end` accepts the state as that of the increment
    let evaluate = |data: &mut GlobalData, end: bool| -> Result<[f64; 2]> {
        let r = match &asm {
            Some(asm) => {
                asm.assemble();
                for f in [
                    "stress",
                    "interface_jump",
                    "interface_traction",
                    "interface_damage",
                ] {
                    asm.download_field(data, f)?;
                }
                let r = asm.download_residual()?;
                if end {
                    asm.run_stage(COMMIT_STATE);
                }
                r
            }
            None => {
                let r = cpu::assemble(data, &plugins)?.1;
                if end {
                    cpu::run_stage(data, &plugins, COMMIT_STATE)?;
                }
                r
            }
        };
        Ok([0, 1].map(|c| upper.iter().map(|n| r[2 * n + c]).sum::<f64>() / 1000.0))
    };
    // The pressure: the upper beam comes down until it gives the force. The wall is almost
    // elastic, so the ratio of the forces is a good correction.
    let (mut height, mut solves, mut newton) = (-weight / 1e6, 0, 0);
    for correction in 0.. {
        let mut bc = fixed.clone();
        bc.extend(
            upper
                .iter()
                .flat_map(|n| [(2 * n, 0.0), (2 * n + 1, height)]),
        );
        let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
            solves += 1;
            solver.solve(k, d, rhs, du)
        };
        let stats = Statics::new(&mut data, &plugins, &bc)
            .gpu(asm.as_ref())
            .linear_solver(&mut linear)
            .solve(&options)?;
        newton += stats.newton.iterations;
        let ratio = -weight / 1000.0 / evaluate(&mut data, false)?[1];
        if (ratio - 1.0).abs() < 1e-4 {
            break;
        }
        if correction == 10 {
            return Err(Error::Solver("the wall does not carry the pressure".into()));
        }
        height *= ratio;
    }
    evaluate(&mut data, true)?;
    println!(
        "\npressure  : {newton} Newton iterations, the beam comes down by {:.4} mm",
        -height
    );
    println!(
        "
  u          displacement of the upper beam, prescribed
  F          horizontal force on it
  N          vertical force on it, compression positive; it is not prescribed any more
  bond       part of the bond between bricks and mortar with a damage above {BROKEN}
  bricks     the same for the possible cracks in bricks
  opening    largest one between brick and mortar, and in bricks
  Newton     iterations of Newton's method in this increment
  GMRES      iterations of the linear solver, all Newton iterations together
  cuts       how often the increment was halved because there was no convergence

      u mm      F kN      N kN  bond %  bricks %  opening mm  in bricks  Newton  GMRES  cuts"
    );

    let mut csv = String::from(
        "displacement_mm,force_kN,compression_kN,broken_bond,broken_bricks,opening_mm,brick_opening_mm\n",
    );
    let row = |csv: &mut String, v: [f64; 7]| {
        let v = v.map(|v| v.to_string()).join(",");
        writeln!(csv, "{v}").expect("writing to a string");
    };
    row(&mut csv, [0.0, 0.0, weight / 1000.0, 0.0, 0.0, 0.0, 0.0]);
    series.write(&data, 0.0)?;
    let (mut peak, mut force) = ((0.0f64, 0.0), 0.0);
    let time = Instant::now();
    let full = args.displacement / args.steps as f64;
    let (mut done, mut increment) = (0.0, full);
    let mut last: Option<(f64, Vec<f64>)> = None; // increment and its displacement
    let (mut increments, mut cuts) = (0, 0);
    let (mut stopped, mut written) = (None, 0.0);
    'load: while done < args.displacement * (1.0 - 1e-9) {
        // meet the displacements of the full increments again after a cut
        let step = (done / full + 1e-6).floor() as usize + 1;
        let target = args.displacement * step as f64 / args.steps as f64;
        let start = data.field(names::DISPLACEMENT)?.data.clone();
        let mut tries = 0;
        let stats = loop {
            increment = increment.min(target - done);
            // start from the motion of the last increment
            if let Some((size, du)) = &last {
                let u = &mut data.field_mut(names::DISPLACEMENT)?.data;
                (u.iter_mut().zip(du)).for_each(|(u, d)| *u += d * increment / size);
            }
            let mut bc = fixed.clone();
            let beam = [done + increment, height];
            bc.extend(
                upper
                    .iter()
                    .flat_map(|n| [0, 1].map(|c| (2 * n + c, beam[c]))),
            );
            let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
                solves += 1;
                solver.solve(k, d, rhs, du)
            };
            // the exact tangent first, then the one without softening
            let mut result = Err(Error::Solver(String::new()));
            for a in ATTEMPTS {
                set_tangent(&mut data, a.softening)?;
                if let Some(asm) = &asm {
                    asm.upload_field(&data, "masonry_joint_tangent")?;
                }
                let options = StaticsOptions {
                    max_iter: a.max_iter,
                    max_iter_line_search: a.max_iter,
                    line_search: a.line_search,
                    criterion: a.criterion,
                    ..options
                };
                result = Statics::new(&mut data, &plugins, &bc)
                    .gpu(asm.as_ref())
                    .linear_solver(&mut linear)
                    .solve(&options);
                if result.is_ok() {
                    break;
                }
            }
            let e = match result {
                Ok(stats) => break stats.newton,
                Err(e) => e,
            };
            data.field_mut(names::DISPLACEMENT)?.data = start.clone();
            if tries == MAX_CUTS || increment < 1e-4 * full {
                stopped = Some(e);
                break 'load;
            }
            tries += 1;
            cuts += 1;
            increment *= 0.5;
        };
        done = match target - done < 1.001 * increment {
            true => target,
            false => done + increment,
        };
        increments += 1;
        newton += stats.iterations;
        let u = &data.field(names::DISPLACEMENT)?.data;
        let du = u.iter().zip(&start).map(|(u, s)| u - s).collect();
        last = Some((increment, du));

        let [fx, fy] = evaluate(&mut data, true)?;
        force = fx;
        if force > peak.0 {
            peak = (force, done);
        }
        let parts = [
            broken(&data, bond.clone(), &bond_length)?,
            broken(&data, cracks.clone(), &crack_length)?,
        ];
        let open = [
            opening(&data, bond.clone())?,
            opening(&data, cracks.clone())?,
        ];
        println!(
            "{done:10.4}  {force:8.2}  {:8.2}  {:6.1}  {:8.1}  {:10.3}  {:9.3}  {:6}  {:5}  {tries:4}",
            -fy,
            100.0 * parts[0],
            100.0 * parts[1],
            open[0],
            open[1],
            stats.iterations,
            stats.linear_iterations,
        );
        row(
            &mut csv,
            [done, force, -fy, parts[0], parts[1], open[0], open[1]],
        );
        if done - written >= (args.displacement / FILES as f64) * (1.0 - 1e-9) {
            series.write(&data, done)?;
            written = done;
        }
        if tries == 0 {
            increment = (2.0 * increment).min(full);
        }
    }
    let time = time.elapsed().as_secs_f64();
    if written < done {
        series.write(&data, done)?;
    }

    if let Some(e) = &stopped {
        println!("\nSTOPPED at {done:.4} mm, where also tiny increments fail: {e}");
    }
    println!(
        "\nlargest force       : {:.1} kN at {:.2} mm, not the strength of the wall: see the docs",
        peak.0, peak.1
    );
    println!("force at the end    : {force:.1} kN at {done:.2} mm");
    println!(
        "\nsolve   : {increments} increments, {cuts} cuts, {newton} Newton iterations and {} more \
         in tries that failed, {time:.1} s",
        solves - newton
    );
    solver.print_summary();
    let table = series.path("masonry_wall.csv");
    std::fs::write(&table, csv)
        .map_err(|e| Error::Input(format!("cannot write the result: {e}")))?;
    println!("output  : {}", table.display());
    series.print("the displacement in mm");
    solver.print_memory(&data, asm.as_ref());
    Ok(())
}
