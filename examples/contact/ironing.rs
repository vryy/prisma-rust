//! Ironing: a thin cylindrical die is pressed into a much softer elastic slab and then slides
//! along it, both with large strain. Contact is solved with the mortar method, free of
//! friction, or with Coulomb friction with `--friction <mu>`.
//!
//! ```text
//!     ||         ||  both edges pressed down by 1.4, then moved along x by 4
//!     \\         //
//!      \\_     _//   die: half of a tube, outer radius 3, wall 0.2,
//!   +----`-...-'-----+     5.2 wide along y              E = 1000, nu = 0.3
//!   |                |  slab: 9 x 4 x 3 (x, y, z)        E = 1,    nu = 0.3
//!   +----------------+
//!    ////////////////
//! ```
//!
//! This is the ironing problem of Puso and Laursen (2004). The elastic
//! constants, the distances and how the die is held **are written from memory and have not
//! been compared with the paper**. They are constants at the top of the code. There are no units; where the output says mm,
//! it means the unit of length.
//!
//! The die is centred on the width of the slab all the way, and its way is centred on the
//! length. It is wider than the slab and thin enough to bend: its lowest line sinks less
//! than its edges.
//!
//! Both bodies are meshed in full, with meshes that do not match. The bottom of the slab is
//! clamped, and the two upper edges of the die move as given.
//!
//! The nodes in the middle plane `y = 0` do not move along y, which keeps the die and the slab
//! centred. In the centred solution this takes no force, but that solution is not stable: pressed
//! by more than about 1.2 without friction, the slab would escape to one side and tilt the
//! die, and `K` would not be positive definite.
//!
//! Run: `cargo run --release --example ironing -- [--refinement <n>] [--die <material>]
//! [--block <material>] [--updated-lagrangian | --total-lagrangian | --small-strain]
//! [--fbar | --bbar]
//! [--friction <mu>]
//! [--press <distance>] [--slide <distance>] [--steps <pressing> <sliding>]
//! [--speed <speed>] [--shape <element>] [--shape-die <element>] [--shape-slab <element>]
//! [--out <folder>] [--e <file>] [--f32 | --f64] [--cpu | --gpu-solve] [--matrix-free]`
//!
//! `--e <file>` only exports the problem as an Abaqus input file, which `prisma --i <file>` runs
//! with `*CONTACT PAIR`. Input files have no temperature, so no `Tmelt`.
//!
//! `--matrix-free` applies element tangents without assembling global stiffness.
//! With `--matrix-free`, contact transformations and Jacobi PCG run on the host
//! unless `--gpu-solve` moves both to the GPU. `--gpu-solve` requires a GPU adapter.
//!
//! * `--refinement` (default 1) multiplies the number of elements in each direction.
//! * `--friction <mu>` turns friction on. Without it, or with 0, there is none.
//! * `--steps <pressing> <sliding>`: number of load steps of each part (default 7 10). A step
//!   that does not converge is cut into halves.
//! * `--speed <speed>`: how fast the die moves, as distance per unit of time. Only for a
//!   `johnson-cook` material with `C` above 0; see [Speed](#speed).
//! * `--shape`: element of both bodies; `--shape-die` and `--shape-slab` (or `--shape-block`)
//!   set it for one, and take precedence over `--shape`. In 3-D `h8`, `h8r` (one integration point and
//!   hourglass control), `h8i` (incompatible modes) and `t4` (tetrahedra). In
//!   [2-D](#two-dimensions) `t3` (triangles), `t6m` (modified quadratic ones), `q4` and `q4i` (incompatible modes).
//!
//! | default | linear | plastic |
//! |---|---|---|
//! | slab | `h8` | `h8r`, because the others are too stiff in plastic flow |
//! | die | `h8i`, two layers | `h8r`, four layers, because `h8i` can fail; PCG then needs about three times as many iterations |
//!
//! The die is thin and bends, for which `h8i` and `q4i` are made. `t3` and `q4` get a finer mesh
//! there, four times as many cells along the arc in six layers, and are then about right: with `t3`
//! the force `P` is about 4 % too large. In 3-D `t4` and `h8` get four layers only, as more
//! would be expensive, and make the die too stiff; use `--shape-slab` to change the slab only.
//!
//! The slab is the slave surface, as the softer body. By default, assembly and the linear solver run on the
//! GPU in f64, or with `--f32` in f32. Without a GPU that has f64, or with `--cpu`, the CPU
//! does both.
//!
//! # Two dimensions
//!
//! With `t3`, `q4` or `q4i` the problem is a section along x through a die and a slab that are
//! infinitely wide, in plane strain. Both bodies then have to be 2-D. If only one is given, the
//! slab gets `q4`, and the die `q4i`, or `q4` if it is plastic. The mesh is twice as fine in
//! each direction, as it has far fewer elements. Forces
//! are for a width of 1. The coordinates are x and then z. The die now cannot bend across the
//! slab.
//!
//! # Materials
//!
//! `--die` and `--block` (or `--slab`) take the name of a law, and after a colon those
//! constants that are not the default:
//!
//! ```text
//! --die linear:E=2000 --block mises:E=1,nu=0.3,yield=0.2,H=0.05
//! --block johnson-cook:A=0.1,B=0.2,n=0.4,C=0.05,rate0=0.1 --speed 1
//! ```
//!
//! | law | constants and defaults |
//! |---|---|
//! | all | `E` = 1000 (die) or 1 (slab), `nu` = 0.3 |
//! | `linear` | the default for both bodies |
//! | `mises` | `yield` stress and linear hardening `H`, each `E / 10` |
//! | `johnson-cook` | `(A + B p^n) (1 + C ln(p' / rate0)) (1 - T*^m)`, `T* = (T - Tref) / (Tmelt - Tref)`: `A`, `B` each `E / 10`, `n` = 0.3, `C` = 0, `rate0` = 1, `m` = 1, `T` (at the start), `Tref`, `Tmelt` = 0; heating by plastic work with the density `rho` = 1, specific heat `cp` = 1 and the share `beta` = 0 |
//!
//! * The defaults of the plastic constants only show plastic flow; they are not those of any
//!   metal.
//! * **Rate:** `C` needs [`--speed`](#speed). Without it the rate has no effect.
//! * **Temperature** has none without `Tmelt` above `Tref`.
//!
//! # Speed
//!
//! `--speed` is the constant speed of the upper edges of the die, down while it is pressed
//! and along x while it slides. The analysis is static, without inertia, and has no time of
//! its own. The speed gives every load step its duration, which a material that depends on
//! the strain rate needs:
//!
//! ```text
//! dt = distance the edges move in the step / speed
//! p' = increase of the plastic strain in the step / dt
//! ```
//!
//! With the defaults, a step of sliding is 4 / 10 = 0.4 long, so `--speed 2` makes `dt` = 0.2.
//! If the plastic strain at a point grows by 0.05 in this step, `p'` is 0.25.
//!
//! * **Effect:** Johnson-Cook multiplies the yield stress by `1 + C ln(p' / rate0)`, so a
//!   faster die meets a harder slab. With `C` = 0.05, ten times the speed adds about
//!   0.05 ln 10 = 0.12 to this factor. At rates below `rate0` the factor is 1, and the speed
//!   has no effect.
//! * **Unit:** the unit of length over that of time in which `rate0` is given. Only the ratio
//!   of `--speed` to `rate0` matters.
//! * **Not affected:** `linear`, `mises`, `johnson-cook` with `C` = 0, and friction. Heat from
//!   plastic work stays where it arises at any speed; there is no conduction.
//! * **Steps:** their number does not change the speed. With more steps each is shorter.
//! * **Without `--speed`** both bodies are taken to deform so slowly that the factor is 1. If `C`
//!   is above 0 a warning says so.
//!
//! # Strain
//!
//! The default is finite strain, as `--updated-lagrangian`. `linear` is then neo-Hookean,
//! which is linear elasticity as long as the strain is small, and the plastic laws use the
//! logarithmic strain. `--total-lagrangian` gives the same results, but the output `stress`
//! is then the second Piola-Kirchhoff stress instead of the Cauchy stress, so `von_mises` is
//! left out. `--small-strain` uses small strain and linear elasticity.
//! That is only right for a small `--press`: with the default one the die turns and the slab
//! is squeezed much too far for it.
//!
//! `--fbar`, or `--bbar` with `--small-strain`, gives all points of an `h8` or `q4` of the slab
//! the average volume change of the element, so that it is not too stiff in plastic flow. The
//! slab then has no other choice, and `h8` as the default. The die is not affected.
//!
//! # What to expect
//!
//! * **Without friction and plastic flow** the way there and back is the same, and the slab
//!   is symmetric. So `P` is symmetric about the middle of the way and `Q` antisymmetric: the
//!   die is pushed out towards the nearer end of the slab. The example prints how well this
//!   holds.
//! * **With friction** `Q` rises until the whole contact slips. `Q / P` then is not exactly
//!   `mu`, because the surface is far from level.
//! * **With plastic flow in the slab** the die leaves a groove, and `Q` does not vanish
//!   without friction.
//!
//! # Output
//!
//! Every step prints its Newton iterations. In `output/ironing`:
//!
//! * `ironing_*.vtk`: both bodies after every step with all fields, among them
//!   `contact_pressure`, `contact_friction`, `contact_status` (1 stick, 2 slip),
//!   `von_mises` and `equivalent_plastic_strain`, a series for ParaView;
//! * `forces.csv`: the table at the end, with the forces over the way of the die.

use prisma::contact::{Contact, ContactOptions, ContactStats, Surface};
use prisma::elements::{Integration, Shape, Solid, SolidPlugin};
use prisma::gpu::GpuAssembler;
use prisma::memory::{MemSpace, fmt_bytes, process_rss};
use prisma::model::ElementType;
use prisma::plugins::VonMisesPlugin;
use prisma::statics::LineSearch;
use prisma::*;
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
use hertz::{PerBody, explain_newton, export, print_newton};
#[path = "../common/lagrangian.rs"]
mod lagrangian;
use lagrangian::Strain;
#[path = "../common/material.rs"]
mod material;
use material::Material;

// The problem. E, PRESS and SLIDE are from memory; see above.
/// Young's modulus, if not given.
const DIE_E: f64 = 1000.0;
const SLAB_E: f64 = 1.0;
/// Of the outer face, which touches the slab.
const RADIUS: f64 = 3.0;
const THICKNESS: f64 = 0.2;
/// Along y.
const DIE_LENGTH: f64 = 5.2;
/// Along x, y and z.
const SLAB_SIZE: [f64; 3] = [9.0, 4.0, 3.0];
const PRESS: f64 = 1.4;
const SLIDE: f64 = 4.0;

/// Element of a body.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Element {
    H8,
    H8Reduced,
    H8Incompatible,
    /// `h8` with `--bbar` or `--fbar`
    H8MeanDilatation,
    T4,
    /// `t10m`
    T10Modified,
    T3,
    /// `t6m`
    T6Modified,
    Q4,
    Q4Incompatible,
    /// `q4` with `--bbar` or `--fbar`
    Q4MeanDilatation,
}

impl Element {
    /// Of the slab and of the die, which must have the same dimension.
    fn choose(args: &Args) -> std::result::Result<[Self; 2], String> {
        let given = args.shapes.get();
        let dims = given.map(|e| e.map(|e| e.shape().dim()));
        if let [Some(a), Some(b)] = dims
            && a != b
        {
            return Err(
                "die and slab need shapes of the same dimension: h8, h8r, h8i, t4, t10m in \
                        3-D, t3, t6m, q4, q4i in 2-D"
                    .into(),
            );
        }
        let flat = dims.contains(&Some(2));
        let slab = match args.slab.plastic() {
            _ if flat => Self::Q4,
            true if !args.mean_dilatation => Self::H8Reduced,
            _ => Self::H8,
        };
        let slab = given[0].unwrap_or(slab);
        let slab = match (args.mean_dilatation, slab) {
            (false, _) => slab,
            (true, Self::H8) => Self::H8MeanDilatation,
            (true, Self::Q4) => Self::Q4MeanDilatation,
            _ => return Err("--bbar and --fbar need a slab of h8 or q4".into()),
        };
        let die = match (flat, args.die.plastic()) {
            (true, true) => Self::Q4, // there is no reduced one
            (true, false) => Self::Q4Incompatible,
            (false, true) => Self::H8Reduced,
            (false, false) => Self::H8Incompatible,
        };
        Ok([slab, given[1].unwrap_or(die)])
    }
    fn parse(option: &str, name: &str) -> std::result::Result<Self, String> {
        Ok(match name.to_lowercase().as_str() {
            "h8" => Self::H8,
            "h8r" => Self::H8Reduced,
            "h8i" => Self::H8Incompatible,
            "t4" => Self::T4,
            "t10m" => Self::T10Modified,
            "t3" => Self::T3,
            "t6m" => Self::T6Modified,
            "q4" => Self::Q4,
            "q4i" => Self::Q4Incompatible,
            v => {
                return Err(format!(
                    "{option} {v}: must be h8, h8r, h8i, t4, t10m or in 2-D t3, t6m, q4, q4i"
                ));
            }
        })
    }
    fn shape(self) -> Shape {
        match self {
            Self::T4 => Shape::T4,
            Self::T10Modified => Shape::T10,
            Self::T3 => Shape::T3,
            Self::T6Modified => Shape::T6,
            Self::Q4 | Self::Q4Incompatible | Self::Q4MeanDilatation => Shape::Q4,
            Self::H8 | Self::H8Reduced | Self::H8Incompatible | Self::H8MeanDilatation => Shape::H8,
        }
    }
    fn is_incompatible(self) -> bool {
        matches!(self, Self::H8Incompatible | Self::Q4Incompatible)
    }
    fn element_type(self) -> ElementType {
        let integration = match self {
            Self::H8Reduced => Integration::Reduced,
            Self::T6Modified | Self::T10Modified => Integration::Modified,
            Self::H8MeanDilatation | Self::Q4MeanDilatation => Integration::MeanDilatation,
            _ if self.is_incompatible() => Integration::Incompatible,
            _ => Integration::Full,
        };
        export::solid_type(self.shape(), integration)
    }
    fn build(self, material: &Material, strain: Strain) -> Result<Solid> {
        let solid = material.element(self.shape(), strain)?;
        match self {
            Self::H8Reduced => solid.reduced(),
            Self::T6Modified | Self::T10Modified => solid.modified(),
            Self::H8MeanDilatation | Self::Q4MeanDilatation => solid.mean_dilatation(),
            _ if self.is_incompatible() => solid.incompatible(),
            _ => Ok(solid),
        }
    }
}

struct Args {
    refinement: f64,
    /// Those not given depend on the material.
    shapes: PerBody<Element>,
    /// `--bbar` or `--fbar`, for the slab.
    mean_dilatation: bool,
    die: Material,
    slab: Material,
    strain: Strain,
    /// Of the edges of the die, distance per time. It turns the way of a step into its
    /// duration, for the strain rate. 0 if not given: the rate has no effect.
    speed: f64,
    friction: f64,
    press: f64,
    slide: f64,
    /// For pressing and for sliding.
    steps: [usize; 2],
    out: std::path::PathBuf,
    cpu: bool,
    matrix_free: bool,
    gpu_solve: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        refinement: 1.0,
        shapes: PerBody::new(),
        mean_dilatation: false,
        die: Material::linear(DIE_E),
        slab: Material::linear(SLAB_E),
        strain: Strain::from_args(&[Strain::Updated, Strain::Total, Strain::Small])
            .map_err(|e| e.to_string())?,
        speed: 0.0,
        friction: 0.0,
        press: PRESS,
        slide: SLIDE,
        steps: [7, 10],
        out: "output/ironing".into(),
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
            "--press" => a.press = number(value()?)?,
            "--slide" => a.slide = number(value()?)?,
            "--steps" => {
                for n in &mut a.steps {
                    let count = args.next().and_then(|v| v.parse().ok());
                    *n = count.filter(|n| *n > 0).ok_or(
                        "--steps needs two whole numbers above 0: steps for pressing and for \
                         sliding, such as --steps 7 10",
                    )?;
                }
            }
            option if PerBody::<Element>::has(option) => {
                a.shapes.set(option, Element::parse(option, &value()?)?);
            }
            "--die" => a.die = Material::parse(&value()?, DIE_E)?,
            "--block" | "--slab" => a.slab = Material::parse(&value()?, SLAB_E)?,
            flag if Strain::FLAGS.contains(&flag) => {} // read above
            flag if Strain::MEAN_DILATATION_FLAGS.contains(&flag) => {}
            "--speed" => a.speed = number(value()?)?,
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
    a.mean_dilatation = a.strain.mean_dilatation().map_err(|e| e.to_string())?;
    if a.press > 0.6 * SLAB_SIZE[2] {
        return Err(format!("--press: at most {}", 0.6 * SLAB_SIZE[2]));
    }
    if a.slide > SLAB_SIZE[0] - 2.0 {
        return Err(format!("--slide: at most {}", SLAB_SIZE[0] - 2.0));
    }
    Ok(a)
}

/// The die, touching the plane `z = 0` at `x = 0`. `n` are the cells along the arc, through
/// the wall and along y, first and last even so that there are nodes in the middle.
/// In 2-D it has no width.
fn die(shape: Shape, n: [usize; 3]) -> (Vec<f64>, Vec<u32>) {
    let (mut coords, conn) = mesh_gen::box_mesh(shape, n, [1.0; 3]);
    for p in coords.chunks_mut(shape.dim()) {
        // along the arc from -x to x, from the outer to the inner face, along y; turned so
        // that the elements keep their orientation
        let (angle, r) = (
            std::f64::consts::PI * (p[0] - 0.5),
            RADIUS - THICKNESS * p[1],
        );
        let (x, z) = (r * angle.sin(), RADIUS - r * angle.cos());
        match p {
            [a, b] => (*a, *b) = (x, z),
            [a, b, c] => (*a, *b, *c) = (-x, DIE_LENGTH * (*c - 0.5), z),
            _ => unreachable!("two or three coordinates"),
        }
    }
    (coords, conn)
}

/// The slab below the plane `z = 0`, with the way of the die from `x = 0` to
/// `slide` in its middle.
fn slab(shape: Shape, slide: f64, refinement: f64) -> (Vec<f64>, Vec<u32>) {
    let cells = |n: f64| (n * refinement).round().max(2.0) as usize;
    let n = [cells(27.0), 2 * cells(6.0), cells(9.0)]; // with nodes at y = 0
    let [length, width, height] = SLAB_SIZE;
    let (n, size) = match shape.dim() {
        2 => ([n[0], n[2], 0], [length, height, 0.0]),
        _ => (n, [length, width, height]),
    };
    let n = n.map(|n| {
        if shape.is_quadratic() {
            n.div_ceil(2)
        } else {
            n
        }
    });
    let (mut coords, conn) = mesh_gen::box_mesh(shape, n, size);
    for p in coords.chunks_mut(shape.dim()) {
        p[0] += 0.5 * (slide - length);
        if p.len() == 3 {
            p[1] -= 0.5 * width;
        }
        p[p.len() - 1] -= height;
    }
    (coords, conn)
}

/// State after a step.
struct Row {
    /// How far the edges of the die moved down and along x.
    top: [f64; 2],
    /// How far its lowest line sank, in its middle.
    bottom: f64,
    normal: f64,
    /// Force along x that moves the die.
    drag: f64,
    /// Friction along the surface relative to `mu` times the pressure.
    used: f64,
    /// Of the contact, in the deformed state.
    area: f64,
    peak: f64,
    /// Largest equivalent plastic strain of the slab and of the die.
    plastic: [f64; 2],
    stats: ContactStats,
}

/// `up` is the number of the vertical coordinate.
fn evaluate(
    contact: &Contact,
    up: usize,
    top: [f64; 2],
    bottom: f64,
    mu: f64,
    stats: ContactStats,
) -> Row {
    let (x, z) = (contact.force()[0], contact.force()[up]);
    let (mut friction, mut bound, mut area, mut peak) = (0.0, 0.0, 0.0, 0.0f64);
    for (a, s) in contact.nodes().iter().enumerate() {
        let (t, p) = (contact.traction()[a], contact.pressure()[a]);
        friction += s.area * t.iter().map(|t| t * t).sum::<f64>().sqrt();
        bound += s.area * mu * p;
        peak = peak.max(p);
        if contact.status()[a].closed() {
            area += s.area;
        }
    }
    Row {
        top,
        bottom,
        normal: z.abs(),
        drag: -x, // the slab is the slave, and holds the die back
        used: if bound > 0.0 { friction / bound } else { 0.0 },
        area,
        peak,
        plastic: [0.0; 2],
        stats,
    }
}

/// Fields to write if there are any: von Mises stress, and those of the plastic laws,
/// averages over the element.
const OPTIONAL_FIELDS: [&str; 3] = ["von_mises", "equivalent_plastic_strain", "temperature_rise"];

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
            for field in OPTIONAL_FIELDS {
                if data.fields.contains(field) {
                    asm.download_field(data, field)?;
                }
            }
        }
        None => {
            cpu::run_stage_without_matrix(data, plugins, Stage::PostProcess)?;
        }
    }
    io::write_vtk(data, dir.join(format!("ironing_{step:03}.vtk")))
        .map_err(|e| Error::Input(e.to_string()))
}

fn main() -> Result<()> {
    let export = hertz::export::file()?;
    let parsed = parse_args().and_then(|a| Element::choose(&a).map(|e| (a, e)));
    let (args, [slab_element, die_element]) = parsed.unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let io_error = |e: std::io::Error| Error::Input(e.to_string());
    let timer = Instant::now();
    let mu = args.friction;
    let (shape, die_shape) = (slab_element.shape(), die_element.shape());
    let dim = shape.dim();
    let up = dim - 1; // the vertical coordinate
    // far fewer elements in 2-D
    let refinement = args.refinement * if dim == 2 { 2.0 } else { 1.0 };

    // Two meshes that do not match
    let cells = |n: f64| (n * refinement).round().max(2.0) as usize;
    let (mut coords, lower) = slab(shape, args.slide, refinement);
    // bending needs a finer mesh with elements that are not made for it; in 3-D that would
    // cost too much
    let (finer, layers) = match (die_element.is_incompatible(), dim) {
        (true, _) => (1, 2),
        (false, 2) => (4, 6),
        (false, _) => (1, 4),
    };
    let n = [2 * finer * cells(16.0), layers, 2 * cells(7.0)];
    let n = n.map(|n| if die_shape.is_quadratic() { n / 2 } else { n });
    let (above, upper) = die(die_shape, n);
    let first = (coords.len() / dim) as u32;
    coords.extend(above);
    let upper: Vec<u32> = upper.iter().map(|n| n + first).collect();

    let mut data = GlobalData::new(dim, dim, coords)?;
    let solid = slab_element.build(&args.slab, args.strain)?;
    let shell = die_element.build(&args.die, args.strain)?;
    // of the Cauchy stress, which the total Lagrangian formulation does not have
    let von_mises = args.strain != Strain::Total;
    let mut plugins = PluginManager::new();
    let mut kernels = Vec::new(); // of the slab and of the die
    let mut names = Vec::new();
    for (solid, material) in [(solid, &args.slab), (shell, &args.die)] {
        let name = ElementKernel::name(&solid).to_string();
        // both bodies may have the same one
        if !names.contains(&name) {
            plugins.add(SolidPlugin::from(solid))?;
        }
        let mut list = vec![name.clone()];
        if von_mises {
            list.push("von_mises".to_string());
        }
        if material.plastic() {
            list.push(format!("{name}_commit")); // accepts the plastic strain after a step
        }
        kernels.push(list);
        names.push(name);
    }
    if von_mises {
        plugins.add(VonMisesPlugin)?;
    }
    let kernels: Vec<Vec<&str>> = (kernels.iter())
        .map(|list| list.iter().map(String::as_str).collect())
        .collect();
    let slab = data.add_block("slab", shape.num_nodes(), &lower, &kernels[0])?;
    let die = data.add_block("die", die_shape.num_nodes(), &upper, &kernels[1])?;
    plugins.setup(&mut data)?;
    args.slab.apply(&mut data, slab.clone())?;
    args.die.apply(&mut data, die.clone())?;
    let bodies = [slab.clone(), die.clone()];
    let plastic = args.slab.plastic() || args.die.plastic();

    // Only the lower part of the die can touch the slab.
    let flat = Surface::boundary(&data, slab, |x| x[up].abs() < 1e-9)?;
    let curved = Surface::boundary(&data, die.clone(), |x| {
        (x[0].hypot(x[up] - RADIUS) - RADIUS).abs() < 1e-6 && x[up] < 0.8 * RADIUS
    })?;
    let top = Surface::boundary(&data, die, |x| x[up] > RADIUS * (1.0 - 1e-9))?;
    // The slab is clamped at the bottom. The middle plane keeps both bodies centred.
    let mut fixed = Vec::new();
    for node in 0..data.num_nodes() {
        let x = data.coords().entity(node);
        let bottom = x[up] < -SLAB_SIZE[2] * (1.0 - 1e-9);
        let held = (0..dim).filter(|&c| bottom || (dim == 3 && c == 1 && x[1].abs() < 1e-9));
        fixed.extend(held.map(|c| (data.dof(node, c), 0.0)));
    }
    // The two upper edges move down and along x.
    let top: Vec<usize> = (top.nodal_areas(&data).iter())
        .map(|a| a.0 as usize)
        .collect();
    let supports = fixed.len();
    fixed.extend(top.iter().map(|&n| (data.dof(n, up), 0.0)));
    let sideways = fixed.len();
    fixed.extend(top.iter().map(|&n| (data.dof(n, 0), 0.0)));

    let lowest = (0..data.num_nodes())
        .skip(first as usize)
        .find(|&n| data.coords().entity(n).iter().all(|x| x.abs() < 1e-9))
        .expect("the arc has an even number of cells");

    // Contact, before the assembler is created, because it adds fields
    let reach = 1.0 + args.press;
    let mut contact = Contact::new(&mut data, &flat, &curved, &fixed, reach)?;
    if mu > 0.0 {
        contact = contact.friction(mu);
    }

    if let Some(file) = export {
        let body = |name, elems, element: Element, material: &Material| {
            let material = material.for_export(args.strain, args.speed > 0.0);
            Ok(export::Body {
                name,
                elems,
                element: element.element_type(),
                material: material.map_err(|e| Error::Input(format!("--e: {e}")))?,
            })
        };
        let [slab, die] = bodies.clone();
        let list = vec![
            body("SLAB", slab, slab_element, &args.slab)?,
            body("DIE", die, die_element, &args.die)?,
        ];
        let mut m = export::bodies(&data, list);
        m.title = "Ironing: a die is pressed into a slab and slides along it\n\
                   Written by the example ironing with --e"
            .into();
        export::supports(&mut m, &data, &fixed[..supports]);
        // how long each step takes matters only for the strain rate
        let [pressing, sliding] = args.steps;
        let duration = |way: f64, n: usize| match args.speed > 0.0 {
            true => way / args.speed / n as f64,
            false => 1.0,
        };
        let (short, long) = (
            duration(args.press, pressing),
            duration(args.slide, sliding),
        );
        let pressed = pressing as f64 * short;
        let first = (1..=pressing).map(|i| i as f64 * short);
        let ends = first.chain((1..=sliding).map(|i| pressed + i as f64 * long));
        let ends: Vec<f64> = ends.collect();
        m.step = Some(export::step(&ends, !args.strain.is_small()));
        let top: Vec<u32> = top.iter().map(|&n| n as u32).collect();
        let (down, along) = (
            [(pressed, -args.press)],
            [(pressed, 0.0), (ends[ends.len() - 1], args.slide)],
        );
        export::drive(&mut m, "DOWN", top.clone(), up, &down);
        export::drive(&mut m, "ALONG", top, 0, &along);
        m.contact_pair = Some(export::contact(&data, &flat, &curved, mu));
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
        "mesh      : {} nodes, {} dofs",
        data.num_nodes(),
        data.num_dofs()
    );
    for (i, (body, material)) in [("slab", &args.slab), ("die ", &args.die)]
        .iter()
        .enumerate()
    {
        println!("{body}      : {} {} elements", bodies[i].len(), names[i]);
        println!("            {material}");
    }
    println!(
        "strain    : {}; {}",
        args.strain.describe(),
        match args.strain.is_small() {
            true => "only right for a small --press",
            false => "linear is neo-Hookean",
        }
    );
    if args.speed == 0.0 && (args.slab.rate_dependent() || args.die.rate_dependent()) {
        println!("warning   : C has no effect without --speed");
    }
    println!(
        "contact   : {} facets of the slab on {} of the die, {}",
        flat.num_facets(),
        curved.num_facets(),
        match mu > 0.0 {
            true => format!("friction {mu}"),
            false => "no friction (--friction <mu> turns it on)".into(),
        }
    );

    let dir = &args.out;
    std::fs::create_dir_all(dir).map_err(io_error)?;
    let opts = ContactOptions {
        tol: precision::tolerance(precision, 1e-6, 1e-4),
        // With friction convergence is linear, and slow on fine meshes when the last nodes
        // begin to slip.
        max_iter: 200,
        // A step that goes too far is cut into halves instead.
        line_search: LineSearch::Never,
        ..Default::default()
    };
    let [press_steps, slide_steps] = args.steps;
    let all = press_steps + slide_steps;
    let mut rows: Vec<Row> = Vec::new();
    let (mut at, mut cuts) = ([0.0; 2], 0);
    explain_newton();
    for step in 1..=all {
        let share = |i: usize, n: usize| i.min(n) as f64 / n as f64;
        let goal = [
            args.press * share(step, press_steps),
            args.slide * share(step.saturating_sub(press_steps), slide_steps),
        ];
        let start = at;
        // parts of the step that are done, and to be done next
        let (mut done, mut part) = (0.0, 1.0);
        let mut total = ContactStats::default();
        while done < 1.0 {
            let next = [0, 1].map(|i| start[i] + (done + part) * (goal[i] - start[i]));
            (fixed[supports..sideways].iter_mut()).for_each(|f| f.1 = -next[0]);
            (fixed[sideways..].iter_mut()).for_each(|f| f.1 = next[1]);
            // The analysis is static, so only the strain rate needs the duration of a step. It
            // is that of the part that is solved now, if the step was cut.
            if args.speed > 0.0 && data.fields.contains("time_increment") {
                let distance = (next[0] - at[0]).hypot(next[1] - at[1]);
                (data.field_mut("time_increment")?).fill(distance / args.speed);
                if let Some(asm) = &asm {
                    asm.upload_field(&data, "time_increment")?;
                }
            }
            let result = contact.solve(&mut data, &plugins, &fixed, &opts);
            let title = format!(
                "Step {step} of {all}: down {:.4}, along {:.4}",
                next[0], next[1]
            );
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
                    total.dissipated += stats.dissipated;
                    (total.active, total.stick) = (stats.active, stats.stick);
                    total.residual = stats.residual;
                    // the fields of the step, before the history moves on
                    if done >= 1.0 {
                        write_step(&mut data, &plugins, asm.as_ref(), dir, step)?;
                    }
                    if plastic {
                        match &asm {
                            Some(asm) => asm.run_stage(COMMIT_STATE),
                            None => {
                                cpu::run_stage_without_matrix(&mut data, &plugins, COMMIT_STATE)
                                    .map(|_| ())?
                            }
                        }
                    }
                }
                Err(e) if part < 0.1 => return Err(e),
                Err(_) => {
                    part *= 0.5;
                    cuts += 1;
                    println!("   again with half of the step");
                }
            }
        }
        let bottom = -data.field(names::DISPLACEMENT)?.get(lowest, up);
        let mut row = evaluate(&contact, up, goal, bottom, mu, total);
        println!(
            "   P = {:.4}, Q = {:.4}",
            row.normal,
            clean(row.drag, row.normal)
        );
        if plastic {
            let p = data.field("equivalent_plastic_strain")?;
            row.plastic = [0, 1].map(|i| (bodies[i].clone()).fold(0.0, |m, e| p.get(e, 0).max(m)));
            println!(
                "   largest plastic strain: slab {:.4}, die {:.4}",
                row.plastic[0], row.plastic[1]
            );
        }
        rows.push(row);
    }

    println!(
        "\n   step    down  bottom   slide         P         Q    Q / P  slip limit    area  largest p   \
         stick  slip  solves   PCG"
    );
    let mut table = std::fs::File::create(dir.join("forces.csv")).map_err(io_error)?;
    writeln!(
        table,
        "step,down,bottom,slide,P,Q,slip_limit,area,largest_pressure,stick,slip,dissipated,\
         plastic_strain_slab,plastic_strain_die"
    )
    .map_err(io_error)?;
    for (i, r) in rows.iter().enumerate() {
        let (step, slipping) = (i + 1, r.stats.active - r.stats.stick);
        println!(
            "{step:7}  {:6.3}  {:6.3}  {:6.3}  {:8.4}  {:8.4}  {:7.4}  {:10.3}  {:6.2}  {:9.4}   {:5}  \
             {slipping:4}  {:6}  {:4}",
            r.top[0],
            r.bottom,
            r.top[1],
            r.normal,
            clean(r.drag, r.normal),
            clean(r.drag / r.normal, 1.0),
            r.used,
            r.area,
            r.peak,
            r.stats.stick,
            r.stats.iterations,
            r.stats.linear_iterations
        );
        writeln!(
            table,
            "{step},{},{},{},{},{},{},{},{},{},{slipping},{},{},{}",
            r.top[0],
            r.bottom,
            r.top[1],
            r.normal,
            r.drag,
            r.used,
            r.area,
            r.peak,
            r.stats.stick,
            r.stats.dissipated,
            r.plastic[0],
            r.plastic[1]
        )
        .map_err(io_error)?;
    }
    println!(
        "   down, slide: how far the edges of the die moved; bottom: how far its lowest line sank\n   \
 P, Q: force down and along x\n   \
         slip limit: friction relative to mu p, 1 when all slips; area: of the contact\n   \
         stick, slip: nodes, without friction all slip; solves: linear systems; PCG: their \
         iterations"
    );

    println!("\nSliding");
    let line = |name: &str, value: String| println!("  {name:<34}{value}");
    // the way begins with the last step of pressing
    let way = &rows[press_steps - 1..];
    let range = |f: &dyn Fn(&Row) -> f64| {
        (way.iter().map(f)).fold([f64::MAX, f64::MIN], |[a, b], x| [a.min(x), b.max(x)])
    };
    let [low, high] = range(&|r| r.normal);
    line("force P", format!("{low:10.4} to {high:.4}"));
    let [low, high] = range(&|r| r.drag);
    line("force Q", format!("{low:10.4} to {high:.4}"));
    if mu == 0.0 && !plastic {
        let largest = |f: &dyn Fn(&Row, &Row) -> f64| {
            (way.iter().zip(way.iter().rev())).fold(0.0f64, |m, (a, b)| m.max(f(a, b).abs()))
        };
        line(
            "P(s) - P(end - s), at most",
            format!("{:10.1e}", largest(&|a, b| a.normal - b.normal)),
        );
        line(
            "Q(s) + Q(end - s), at most",
            format!("{:10.1e}", largest(&|a, b| a.drag + b.drag)),
        );
    } else if mu == 0.0 {
        // nothing to compare with
    } else if let Some(r) = way.iter().find(|r| r.stats.stick == 0) {
        line("all nodes slip first at", format!("{:10.3}", r.top[1]));
    } else {
        println!("  some nodes stick in every step");
    }
    if plastic {
        let [slab, die] = rows[rows.len() - 1].plastic;
        line(
            "largest plastic strain",
            format!("{slab:10.4} slab, {die:.4} die"),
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
    println!("  ironing_*.vtk   both bodies, a series for ParaView");
    println!("  forces.csv      forces over the way of the die, the table above");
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
