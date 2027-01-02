//! Reader and writer for Abaqus input files (`.inp`).
//!
//! ```no_run
//! let model = prisma::io::abaqus::read("job.inp")?;
//! let analysis = model.build()?;
//! analysis.warnings.iter().for_each(|w| eprintln!("warning: {w}"));
//! # Ok::<(), prisma::Error>(())
//! ```
//!
//! [`write()`] and [`to_text`] make such a file from a [`Model`], for example one of a
//! generated mesh, for this program, Abaqus or CalculiX.
//!
//! A documented subset of Abaqus/Standard and solid dynamics is supported. Whatever could change
//! the solution and is not in this list, be it a keyword, a parameter or a
//! value, is an error that names the file and line; nothing is skipped
//! silently.
//!
//! | Keyword | Supported |
//! |---|---|
//! | `*HEADING`, `*INCLUDE` | include paths are relative to the main file |
//! | `*NODE` | `NSET`; coordinates, and for shells the direction of the normal |
//! | `*ELEMENT` | `TYPE`, `ELSET`; see [below](#element-types). `BBAR` and `FBAR` are an extension, see [below](#b-bar-and-f-bar) |
//! | `*NSET`, `*ELSET` | labels, names of earlier sets, `GENERATE`; `*NSET, ELSET=` |
//! | `*SOLID SECTION` | `ELSET`, `MATERIAL`, thickness (used in plane strain and plane stress) |
//! | `*SHELL SECTION` | `ELSET`, `MATERIAL`, `SECTION INTEGRATION`; thickness, number of points, see [`shell`] |
//! | `*EQUATION` | two terms with opposite factors: two equal degrees of freedom, see [`shell`] |
//! | `*NURBS SURFACE`, `*NURBS WEIGHT` | an extension: elements on a surface of NURBS, in place of `*ELEMENT`; `TYPE=KIRCHHOFF-LOVE`, see [`shell`] |
//! | `*MATERIAL` | `NAME` |
//! | `*ELASTIC` | isotropic, one temperature |
//! | `*HYPERELASTIC` | `NEO HOOKE`, one temperature, `D1 > 0` |
//! | `*PLASTIC` | `HARDENING=ISOTROPIC` (default): yield stress and plastic strain, one temperature and rate; `HARDENING=JOHNSON COOK` |
//! | `*RATE DEPENDENT` | `TYPE=JOHNSON COOK`, after such a `*PLASTIC` |
//! | `*MOHR COULOMB` | friction and dilation angle in degrees, one temperature |
//! | `*MOHR COULOMB HARDENING` | one line, the cohesion: no hardening |
//! | `*POROUS METAL PLASTICITY` | `RELATIVE DENSITY`; `q1`, `q2`, `q3`, one temperature; with an isotropic `*PLASTIC` for the matrix |
//! | `*VOID NUCLEATION` | mean strain, standard deviation and volume fraction, after `*POROUS METAL PLASTICITY` |
//! | `*POROUS FAILURE CRITERIA` | porosity at failure, critical porosity, after `*POROUS METAL PLASTICITY` |
//! | `*HARDENING SOIL` | an extension, see [below](#hardening-soil) |
//! | `*USER MATERIAL` | `CONSTANTS`, `UNSYMM`, `TYPE=MECHANICAL`; a UMAT, see [below](#user-material) |
//! | `*DEPVAR` | number of state variables; further lines, with names, are ignored |
//! | `*MODIFIED CAM CLAY`, `*CASM` | an extension, see [below](#clay-and-sand) |
//! | `*PERMEABILITY` | `SPECIFIC`; one value, isotropic, for elements with pore pressure, see [below](#water-in-the-pores) |
//! | `*POROUS BULK MODULI` | of the water, after `*PERMEABILITY`; the grains are rigid (blank) |
//! | `*SURFACE` | `NAME`, `TYPE=ELEMENT`: elements or sets and a face `S1`, `S2`, ... |
//! | `*SURFACE INTERACTION`, `*FRICTION`, `*SURFACE BEHAVIOR` | `NAME`; the coefficient of friction and `ELASTIC SLIP`; hard contact |
//! | `*CONTACT PAIR` | one, `INTERACTION`, `TYPE=SURFACE TO SURFACE`, `SMALL SLIDING`, `REACH`: slave, master, see [below](#contact-of-two-surfaces) |
//! | `*SHELL SELF CONTACT` | an extension, see [below](#arc-length-method-and-contact-of-shells) |
//! | `*TIME POINTS` | `NAME`, times in the step, see `*OUTPUT` |
//! | `*DENSITY` | one temperature |
//! | `*AMPLITUDE` | `NAME`, `DEFINITION=TABULAR` (default) or `PERIODIC`, `TIME=STEP TIME`, `VALUE=RELATIVE`; for `*BOUNDARY` and `*CLOAD` in `*STATIC` and `*SOILS` |
//! | `*BOUNDARY` | displacements, rotations of shells and the named types (`ENCASTRE`, `XSYMM`, ...), `OP`, `AMPLITUDE`; degree of freedom 8, the pore pressure, only as zero |
//! | `*INITIAL CONDITIONS` | `TYPE=STRESS`, also with `GEOSTATIC`; for soils and user materials only; `TYPE=RATIO`, the same void ratio for all nodes |
//! | `*GEOSTATIC` | the procedure of a first step, before that with `*STATIC`: its loads act in full from the start and hold the initial stress |
//! | `*STEP`, `*STATIC`, `*DYNAMIC`, `*END STEP` | one step, `NAME`, `NLGEOM[=YES\|NO]`, `INC`, `UNSYMM`; `*STATIC, DIRECT` keeps the increment size fixed; `*DYNAMIC` is implicit by default or explicit with `EXPLICIT`; implicit accepts initial, period, min and max increments, explicit accepts `, period, , max increment` |
//! | `*STATIC, RIKS` | the arc-length method, see [below](#arc-length-method-and-contact-of-shells) |
//! | `*SOILS, CONSOLIDATION` | with the data line of `*STATIC`, see [below](#water-in-the-pores) |
//! | `*CLOAD` | forces, and moments on shells, `OP`; `AMPLITUDE` in static steps |
//! | `*OUTPUT` | with `TIME POINTS` increments end at these times; otherwise ignored |
//! | `*DLOAD` | `GRAV`, `OP` |
//!
//! Output requests do not affect the solution and are ignored, except
//! `*NODE PRINT, NSET=..., TOTALS=YES` with `RF`, which writes summed reactions
//! to the CLI's CSV output. The deck must be flat: `*PART`, `*INSTANCE` and
//! `*ASSEMBLY` are not supported.
//!
//! The executable's `--vtk` option writes all supported fields at every converged increment,
//! with the same frequency as `*OUTPUT, FIELD, FREQUENCY=1`.
//!
//! # Element types
//!
//! | | |
//! |---|---|
//! | 3-D | `C3D4`, `C3D5`, `C3D6`, `C3D8`, `C3D8I`, `C3D8R`, `C3D10`, `C3D10M`, `C3D15`, `C3D20`, `C3D20R`, `C3D27`, `C3D27R` |
//! | plane strain | `CPE3`, `CPE4`, `CPE4I`, `CPE6`, `CPE6M`, `CPE8`, `CPE8R`, `CPE9`, `CPE9R`, `CPE15` |
//! | plane stress | `CPS3`, `CPS4`, `CPS4I`, `CPS6`, `CPS6M`, `CPS8`, `CPS8R`, `CPS9`, `CPS9R`, `CPS15` |
//! | Reissner-Mindlin shells | `S4`, `S4R`, see [`shell`] |
//! | Kirchhoff-Love shells | `*NURBS SURFACE, TYPE=KIRCHHOFF-LOVE` in place of `*ELEMENT`, see [`shell`] |
//! | with pore pressure | `C3D10P`, `C3D15P`, `C3D20P`, `C3D20RP`, `C3D27P`, `C3D27RP`, `CPE6P`, `CPE8P`, `CPE8RP`, `CPE9P`, `CPE9RP` and the same with `CAX` |
//! | axisymmetric | `CAX3`, `CAX4`, `CAX4I`, `CAX6`, `CAX6M`, `CAX8`, `CAX8R`, `CAX9`, `CAX9R`, `CAX15` |
//!
//! Abaqus has no 2-D solid elements with 9 nodes. `CPE9`, `CPS9`, `CAX9` and
//! their `R` versions are an extension: the nodes of `CPE8`, then the centre;
//! 3x3 points, or 2x2 with hourglass control
//! ([`Solid::reduced`](crate::elements::Solid::reduced)).
//!
//! `CPE15`, `CPS15` and `CAX15` are an extension, too: the quartic triangle
//! [`Shape::T15`] with 12 points. The label of the element and its nodes just fit on one line.
//! Nodes 1-3 are the corners, counter-clockwise, 4-6, 7-9 and 10-12 follow the edges 1-2, 2-3
//! and 3-1, and 13-15 are inside, next to the corners 1, 2 and 3. They are evenly spaced:
//!
//! ```text
//! 3
//! 10 9
//! 11 15 8
//! 12 13 14 7
//! 1  4  5  6  2
//! ```
//!
//! A uniform pressure on an edge is 7/90, 32/90, 12/90, 32/90 and 7/90 of the total in `*CLOAD`
//! on its five nodes, in axisymmetry only if the edge is parallel to the axis. Two complete files: `examples/decks/bending_t15_plane_stress.inp` and
//! `examples/decks/pressure_t15_axisymmetric.inp`.
//!
//! As in Abaqus, axisymmetric elements have the radius as first and the axis
//! of revolution as second coordinate, `*CLOAD` is the total force on the
//! ring, and `stress_zz` is the hoop stress.
//!
//! # Dynamics
//!
//! `*STEP, AMPLITUDE=STEP` applies the loads at once and `AMPLITUDE=RAMP` lets them grow
//! linearly from zero over the step. Without it they grow, too, where Abaqus applies them at
//! once; a warning says so. Prescribed displacements always grow; other than zero they are an
//! error with `AMPLITUDE=STEP`. Dynamic solves use CPU assembly.
//!
//! # B-bar and F-bar
//!
//! `BBAR` and `FBAR` give all points of the elements `C3D8`, `CPE4` and `CAX4` the average
//! volume change of the element, against locking near incompressibility and in plastic flow
//! ([`Solid::mean_dilatation`](crate::elements::Solid::mean_dilatation)):
//!
//! ```text
//! *ELEMENT, TYPE=C3D8, BBAR
//! ```
//!
//! `BBAR` is for small strain and `FBAR` for a step with `NLGEOM`; the other one is an error.
//! The parameters are an extension and have no value. Without them these elements are fully
//! integrated. Abaqus does not know them and averages the volumetric strain of these
//! elements in any case, so leave them out there.
//!
//! # Shells
//!
//! Reissner-Mindlin shells are elements of the type `S4`. Kirchhoff-Love shells are
//! the type `KIRCHHOFF-LOVE` of the extension `*NURBS SURFACE`, which makes elements on a grid of
//! control points. See [`shell`] for both, with a small deck for each.
//!
//! # Hardening soil
//!
//! Abaqus has no such material, so this keyword is an extension:
//!
//! ```text
//! *HARDENING SOIL, OCR=1.
//! c, phi, psi, E50, Eoed, Eur, nu_ur, m
//! pref, K0, Rf
//! ```
//!
//! These are the [`HardeningSoilParameters`], in this order, angles in degrees. It takes the
//! place of `*ELASTIC`. `pref` is required, as it depends on the units. The defaults of
//! blank fields are `Eoed = E50`, `Eur = 3 E50`, `nu_ur = 0.2`, `m = 0.5`,
//! `K0 = 1 - sin(phi)` and `Rf = 0.9`; `OCR` is 1.
//!
//! The initial stress is given as in Abaqus, with tension positive, and needs a first step
//! with the loads that hold it:
//!
//! ```text
//! *INITIAL CONDITIONS, TYPE=STRESS, GEOSTATIC
//! SOIL, -164., -8., -20., 0., 0.66
//! *STEP
//! *GEOSTATIC
//! *DLOAD
//! SOIL, GRAV, 9.81, 0., -1.
//! *END STEP
//! *STEP
//! *STATIC
//! ```
//!
//! The data line has the elements, vertical stress and height at two points, and the ratios
//! of the horizontal stresses, the second by default like the first. The height is the
//! second coordinate in 2-D and the third in 3-D. Without `GEOSTATIC` it has the elements and
//! the stresses 11, 22, 33, 12, 13, 23.
//!
//! Loads and constraints of the first step stay in the second. There, a `*CLOAD` on the same
//! degree of freedom and `GRAV` on the same element replace them, `OP=NEW` removes all, and
//! the change is linear in time.
//!
//! # User material
//!
//! ```text
//! *MATERIAL, NAME=STEEL
//! *USER MATERIAL, CONSTANTS=4
//! 210000., 0.3, 250., 1000.
//! *DEPVAR
//! 7
//! ```
//!
//! The constants are on lines of eight. The subroutine is not in the file: the program takes
//! it from `--umat`, and [`Model::user_library`] holds it. See [`crate::materials::umat`] for
//! what it gets. As in Abaqus, `UNSYMM` says that its tangent is unsymmetric; without it the
//! symmetric part is used.
//!
//! # Clay and sand
//!
//! [`ModifiedCamClay`](crate::materials::ModifiedCamClay) and [`Casm`](crate::materials::Casm)
//! are extensions, too, for small strain. They take the place of `*ELASTIC` and always need an
//! initial stress:
//!
//! ```text
//! *MODIFIED CAM CLAY, OCR=1.
//! M, lambda, kappa, e0, nu
//! *CASM, OCR=1., FLOW=K0
//! M, lambda, kappa, e0, nu, n, r, K0
//! ```
//!
//! `OCR` is the size of the yield surface over that through the initial stress. `nu` is 0.3 by
//! default. `FLOW` is the flow rule of CASM: `K0` (the default, by default for `1 - sin(phi)`),
//! `GENERAL` with its coefficient `m` as the last value, or `ROWE` without one.
//!
//! # Water in the pores
//!
//! Elements with a `P` at the end have water in their pores
//! ([`PoreWater`](crate::elements::pore_water)): either all elements of a model or none, in small
//! strain. Degree of freedom 8 is its pressure in excess of that at the start. Nodes that are no
//! corners of an element have none; constraints of it there are ignored.
//!
//! * `*SOILS, CONSOLIDATION`: water flows during the time of the step.
//! * `*STATIC`: no time passes for the water, so it cannot move. The soil is undrained but where
//!   the pressure is prescribed.
//! * `*PERMEABILITY, SPECIFIC=` is the unit weight of the water. It is required, also for
//!   `*STATIC`, where it has no effect.
//!
//! # Contact of two surfaces
//!
//! ```text
//! *SURFACE, NAME=LOWER, TYPE=ELEMENT
//! TOP_ROW, S3
//! *SURFACE, NAME=UPPER, TYPE=ELEMENT
//! 101, S1
//! 102, S1
//! *SURFACE INTERACTION, NAME=DRY
//! *FRICTION
//! 0.3
//! *CONTACT PAIR, INTERACTION=DRY, TYPE=SURFACE TO SURFACE
//! LOWER, UPPER
//! ```
//!
//! One pair, slave and master, in a `*STATIC` step, by the mortar method
//! ([`contact`](crate::contact)) instead of Abaqus' formulation. Both surfaces may belong to the
//! same body if they share no nodes. The elements are `CPE3`, `CPE4`, `CPE6M`, the same with
//! `CPS` and `CAX`, `C3D4`, `C3D8` and `C3D10M`, also with `I`, `R`, `BBAR` and `FBAR`.
//!
//! * `ELASTIC SLIP` on `*FRICTION` is a length over which the friction builds up
//!   ([`Contact::creep`](crate::contact::Contact::creep)); without it nodes stick completely.
//! * `REACH` on `*CONTACT PAIR` is an extension: parts of the surfaces further apart never touch.
//!   The default is the largest prescribed displacement and a twentieth of the size of the model.
//!   Two sides of a thin body need less than its thickness.
//!
//! # Arc-length method and contact of shells
//!
//! ```text
//! *SHELL SELF CONTACT, STIFFNESS=7000., MIRROR=XY
//! 1, 3, POSITIVE
//! 46, 3, NEGATIVE
//! *STEP, NLGEOM=YES, INC=400
//! *STATIC, RIKS
//! 0.007, 1., 7e-7, 0.014, 1.
//! ```
//!
//! `*STATIC, RIKS` lets loads and prescribed displacements grow by a common factor, which may also
//! fall ([`LoadPath`](crate::statics::LoadPath)). The data line has the first step and the period,
//! whose ratio is the change of the factor in the first step, the shortest and the longest step, and the
//! factor at the end, which must be 1. The last step goes a little beyond it. `INC` steps, 100 by default,
//! end the path earlier.
//!
//! `*SHELL SELF CONTACT` is an extension for a shell on one NURBS surface, only with `RIKS`
//! ([`ShellSelfContact`](crate::contact::shell::ShellSelfContact)). `STIFFNESS` is a pressure per
//! overlap. `MIRROR` has the normals of the planes of symmetry through the origin. Each data line is a
//! rigid plate: the node that holds it, the direction of its normal, and the side of the shell.
//!
//! # Conventions
//!
//! * Keywords, parameters and names are case-insensitive; names are stored in
//!   upper case. A name in double quotes keeps its case.
//! * `**` starts a comment. Blank lines are ignored.
//! * A line ending in a comma continues on the next one for keyword lines and
//!   `*ELEMENT` data.
//! * Blank data fields take their default, normally zero.
//! * Units are the user's responsibility, as in Abaqus.

mod reader;
pub mod shell;
mod writer;

pub use writer::{to_text, write};

use crate::dynamics::LoadHistory;
use crate::elements::{Integration, Shape, StressState};
use crate::error::{Error, Result};
use crate::materials::{
    CasmFlow, CasmParameters, GtnParameters, HardeningSoilParameters, JohnsonCookParameters,
    ModifiedCamClayParameters, MohrCoulombParameters, UserMaterial,
};
use crate::model::{
    Amplitude, ContactPair, ElementType, Geostatic, Gravity, Increments, InitialStress, Law,
    LoadCurve, Material, Model, Plasticity, Section, ShellContact, Step, StepProcedure,
    StressField, Water,
};
use reader::{Block, Line, Loc, Reader, name};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

/// Read a deck from a file.
pub fn read(path: impl AsRef<Path>) -> Result<Model> {
    Parser::default().run(Reader::from_file(path.as_ref())?)
}

/// Read a deck from a string. `*INCLUDE` is not available.
pub fn parse(text: &str) -> Result<Model> {
    Parser::default().run(Reader::from_text(text))
}

/// Output requests: accepted and ignored.
const OUTPUT: &[&str] = &[
    "PREPRINT",
    "RESTART",
    "OUTPUT",
    "NODE OUTPUT",
    "ELEMENT OUTPUT",
    "ENERGY OUTPUT",
    "EL PRINT",
    "ENERGY PRINT",
    "NODE FILE",
    "EL FILE",
    "ENERGY FILE",
    "FILE FORMAT",
    "MONITOR",
    "PRINT",
];

/// The names that [`element_type`] knows.
const TYPES: [&str; 45] = [
    "C3D4", "C3D8", "C3D8I", "C3D8R", "C3D10", "C3D20", "C3D20R", "C3D27", "C3D27R", "CPE4",
    "CPE4I", "CPE8", "CPE8R", "CPE9", "CPE9R", "CPS4", "CPS4I", "CPS8", "CPS8R", "CPS9", "CPS9R",
    "CAX4", "CAX4I", "CAX8", "CAX8R", "CAX9", "CAX9R", "CPE3", "CPS3", "CAX3", "CPE6", "CPS6",
    "CAX6", "C3D10M", "CPE6M", "CPS6M", "CAX6M", "CPE15", "CPS15", "CAX15", "C3D5", "C3D6",
    "C3D15", "S4", "S4R",
];

/// The element for an Abaqus type, and how it differs from Abaqus' if it does.
fn element_type(ty: &str) -> Option<(ElementType, Option<&'static str>)> {
    const SELECTIVE: &str = "Abaqus integrates the volumetric strain at reduced order, Prisma uses \
         all points for everything. Expect a stiffer response near incompressibility (Poisson's \
         ratio close to 0.5) and in plastic flow, or add the parameter BBAR (small strain) or FBAR \
         (NLGEOM) to *ELEMENT, which average it";
    const MODES: &str = "the internal degrees of freedom are not identical to Abaqus', which adds \
         modes for the volumetric strain. Results on coarse or distorted meshes will differ \
         slightly";
    const MODIFIED: &str = "Abaqus' formulation is not published in full. Prisma uses a composite of \
         linear elements with averaged gradients, with the same aim. Results on \
         coarse meshes will differ";
    match ty {
        "S4" => return Some((ElementType::Shell, None)),
        "S4R" => {
            let difference = "Prisma has no shell with reduced integration and uses S4, the fully \
                 integrated element (MITC4). Results on coarse meshes will differ";
            return Some((ElementType::Shell, Some(difference)));
        }
        _ => {}
    }
    use Integration::{Full, Incompatible, Modified, Reduced};
    let state = match ty.get(..3)? {
        "C3D" | "CPE" => StressState::PlaneStrain, // the default, which 3-D shapes need
        "CPS" => StressState::PlaneStress,
        "CAX" => StressState::Axisymmetric,
        _ => return None,
    };
    let (shape, integration, difference) = match (&ty[..3], &ty[3..]) {
        ("C3D", "8") => return Some((ElementType::Hex8, Some(SELECTIVE))),
        ("C3D", "8R") => {
            let difference = "hourglass control is similar to Abaqus' stiffness control, but not \
                 identical. Results on coarse meshes in bending will differ";
            return Some((ElementType::Hex8Reduced, Some(difference)));
        }
        ("C3D", "8I") => (Shape::H8, Incompatible, Some(MODES)),
        ("C3D", "4") => (Shape::T4, Full, None),
        ("C3D", "10") => (Shape::T10, Full, None),
        ("C3D", "10M") => (Shape::T10, Modified, Some(MODIFIED)),
        ("C3D", "5") => (Shape::P5, Full, None),
        ("C3D", "6") => (Shape::W6, Full, None),
        ("C3D", "15") => (Shape::W15, Full, None),
        ("C3D", "20") => (Shape::H20, Full, None),
        ("C3D", "20R") => (Shape::H20, Reduced, None),
        ("C3D", "27") => (Shape::H27, Full, None),
        ("C3D", "27R") => {
            let difference = "Prisma uses 2x2x2 points and hourglass control. Abaqus' reduced \
                 integration differs, and so will results on coarse meshes";
            (Shape::H27, Reduced, Some(difference))
        }
        ("C3D", _) => return None,
        (_, "3") => (Shape::T3, Full, None),
        (_, "6") => (Shape::T6, Full, None),
        (_, "6M") => (Shape::T6, Modified, Some(MODIFIED)),
        ("CPS", "4") => (Shape::Q4, Full, None),
        ("CPS", "4I") => (Shape::Q4, Incompatible, None),
        (_, "4") => (Shape::Q4, Full, Some(SELECTIVE)),
        (_, "4I") => (Shape::Q4, Incompatible, Some(MODES)),
        (_, "8") => (Shape::Q8, Full, None),
        (_, "8R") => (Shape::Q8, Reduced, None),
        (_, "9") => (Shape::Q9, Full, None),
        (_, "9R") => (Shape::Q9, Reduced, None),
        (_, "15") => (Shape::T15, Full, None),
        _ => return None,
    };
    let element = ElementType::solid(shape)
        .with_integration(integration)
        .with_stress_state(state);
    Some((element, difference))
}

/// The type without the `P` of elements with pore pressure, which have to be quadratic solids.
fn without_pressure(ty: &str) -> Option<&str> {
    let dry = ty.strip_suffix('P')?;
    let known = matches!(
        dry,
        "C3D10"
            | "C3D15"
            | "C3D20"
            | "C3D20R"
            | "C3D27"
            | "C3D27R"
            | "CPE6"
            | "CPE8"
            | "CPE8R"
            | "CPE9"
            | "CPE9R"
            | "CAX6"
            | "CAX8"
            | "CAX8R"
            | "CAX9"
            | "CAX9R"
    );
    known.then_some(dry)
}

/// A set as written: labels, and where it was first defined.
struct LabelSet {
    labels: Vec<u32>,
    loc: Loc,
}
type LabelSets = BTreeMap<String, LabelSet>;

/// A node or element, a set of them, or everything.
#[derive(Clone)]
enum Target {
    Label(u32),
    Set(String),
    All,
}

struct Constraint {
    target: Target,
    comps: Vec<usize>,
    /// Name of a type such as `XSYMM`.
    named: Option<String>,
    value: f64,
    amplitude: Option<String>,
    /// 0 for the initial conditions, then the number of the step.
    step: usize,
    loc: Loc,
}

/// Loads as written in one step.
#[derive(Default)]
struct Loads {
    points: Vec<(Target, usize, f64, Loc)>,
    gravity: Vec<(Target, [f64; 3], Loc)>,
    /// `OP=NEW` on `*CLOAD` and `*DLOAD`.
    new_points: bool,
    new_gravity: bool,
    /// Those with an amplitude, and its name.
    curves: Vec<(String, Target, usize, f64, Loc)>,
}

/// `(node, component)` to force, and acceleration of elements, of one step.
type PointLoads = BTreeMap<(u32, usize), f64>;

/// Sets, constraints and loads may refer to entities defined later in the
/// deck, so labels are resolved once everything has been read.
#[derive(Default)]
struct Parser {
    model: Model,
    /// Node labels of each element.
    elem_nodes: Vec<Vec<u32>>,
    elem_locs: Vec<Loc>,
    node_index: HashMap<u32, u32>,
    elem_index: HashMap<u32, u32>,
    node_sets: LabelSets,
    elem_sets: LabelSets,
    section_locs: Vec<Loc>,
    /// Whether each of them is a `*SHELL SECTION`.
    shell_sections: Vec<bool>,
    /// Labels of the control points of each NURBS surface, with their location.
    nurbs: Vec<(Vec<u32>, Loc)>,
    nurbs_weights: Vec<(Target, f64, Loc)>,
    /// Degrees of freedom that are equal.
    equations: Vec<([(Target, usize); 2], Loc)>,
    /// `BBAR` and `FBAR` as written, which must fit `NLGEOM`.
    averaged: Vec<(&'static str, Loc)>,
    /// Material that `*ELASTIC` etc. belong to.
    material: Option<String>,
    has_void_nucleation: bool,
    /// State variables of user materials.
    depvar: BTreeMap<String, (usize, Loc)>,
    constraints: Vec<Constraint>,
    /// Of the steps, the first of which may be geostatic.
    loads: [Loads; 2],
    initial_stress: Vec<(Target, StressField, Loc)>,
    reaction_force_sets: Vec<(String, Loc)>,
    void_ratio: Vec<(Target, f64, Loc)>,
    time_points: BTreeMap<String, Vec<f64>>,
    /// Plates with their node, for [`Model::contact`].
    plates: Vec<(Target, usize, bool, Loc)>,
    surfaces: BTreeMap<String, Vec<(Target, usize, Loc)>>,
    /// `*SURFACE INTERACTION`, with the coefficient of friction and the elastic slip.
    interactions: BTreeMap<String, (f64, f64)>,
    /// That which `*FRICTION` belongs to.
    interaction: Option<String>,
    /// Names of the slave and the master, for [`Model::contact_pair`].
    pair: Option<([String; 2], Loc)>,
    /// `INC` of the step.
    max_increments: Option<usize>,
    /// `*STEP` that has not ended yet.
    open_step: Option<Loc>,
    has_procedure: bool,
    /// The open step has `*GEOSTATIC`.
    in_geostatic: bool,
    /// A step with `*GEOSTATIC` has ended; whether it had `NLGEOM`.
    geostatic: Option<bool>,
}

/// The data line of `*DYNAMIC, EXPLICIT`: a blank, the time period, a blank and the largest
/// increment, as in Abaqus. The stability limit gives the size of the increments.
fn explicit_increments(b: &Block) -> Result<Increments> {
    let (period, max) = match b.data.is_empty() {
        true => (1.0, 1.0),
        false => {
            let l = b.one_line()?;
            let f = l.fields(4)?;
            if [0, 2]
                .iter()
                .any(|&i| f.get(i).is_some_and(|f| !f.is_empty()))
            {
                return l.loc.err(
                    "the first and the third value must be blank; the time period is the second \
                     and the largest increment the fourth value, as in ', 0.1, , 1e-5'",
                );
            }
            let period = l.real(&f, 1, 1.0)?;
            (period, l.real(&f, 3, period)?)
        }
    };
    if !(period > 0.0 && max > 0.0) {
        return b.data[0].loc.err("times must be positive");
    }
    let max = max.min(period);
    Ok(Increments {
        initial: max,
        period,
        min: 1e-12 * max,
        max,
    })
}

impl Parser {
    fn run(mut self, mut reader: Reader) -> Result<Model> {
        while let Some(b) = reader.next_block()? {
            self.block(&b)?;
        }
        self.finish()
    }

    fn warn(&mut self, msg: &str) {
        if !self.model.warnings.iter().any(|w| w == msg) {
            self.model.warnings.push(msg.to_string());
        }
    }

    fn block(&mut self, b: &Block) -> Result<()> {
        let kw = b.keyword.as_str();
        if kw == "OUTPUT" && b.has("TIME POINTS") && self.open_step.is_some() {
            return self.use_time_points(b);
        }
        if OUTPUT.contains(&kw) {
            return Ok(());
        }
        if !matches!(
            kw,
            "ELASTIC"
                | "HYPERELASTIC"
                | "PLASTIC"
                | "RATE DEPENDENT"
                | "MOHR COULOMB"
                | "MOHR COULOMB HARDENING"
                | "POROUS METAL PLASTICITY"
                | "VOID NUCLEATION"
                | "POROUS FAILURE CRITERIA"
                | "HARDENING SOIL"
                | "USER MATERIAL"
                | "DEPVAR"
                | "MODIFIED CAM CLAY"
                | "CASM"
                | "PERMEABILITY"
                | "POROUS BULK MODULI"
                | "DENSITY"
        ) {
            self.material = None;
        }
        // where the option may appear: Some(true) = inside a step only
        let step_option = match kw {
            "HEADING"
            | "NODE"
            | "ELEMENT"
            | "SOLID SECTION"
            | "SHELL SECTION"
            | "NURBS SURFACE"
            | "NURBS WEIGHT"
            | "EQUATION"
            | "AMPLITUDE"
            | "MATERIAL"
            | "ELASTIC"
            | "HYPERELASTIC"
            | "PLASTIC"
            | "RATE DEPENDENT"
            | "MOHR COULOMB"
            | "MOHR COULOMB HARDENING"
            | "POROUS METAL PLASTICITY"
            | "VOID NUCLEATION"
            | "POROUS FAILURE CRITERIA"
            | "HARDENING SOIL"
            | "USER MATERIAL"
            | "DEPVAR"
            | "MODIFIED CAM CLAY"
            | "CASM"
            | "PERMEABILITY"
            | "POROUS BULK MODULI"
            | "SURFACE"
            | "SURFACE INTERACTION"
            | "SURFACE BEHAVIOR"
            | "FRICTION"
            | "CONTACT PAIR"
            | "SHELL SELF CONTACT"
            | "TIME POINTS"
            | "INITIAL CONDITIONS"
            | "DENSITY" => Some(false),
            "STATIC" | "SOILS" | "DYNAMIC" | "GEOSTATIC" | "CLOAD" | "DLOAD" | "NODE PRINT"
            | "END STEP" => Some(true),
            _ => None,
        };
        match (step_option, self.open_step.is_some()) {
            (Some(true), false) => return b.err("only allowed inside a *STEP"),
            (Some(false), true) => return b.err("not allowed inside a *STEP"),
            _ => {}
        }
        let ended = self.model.step.is_some() || self.geostatic.is_some();
        if ended && self.open_step.is_none() && kw != "STEP" {
            return b.err("not allowed after *END STEP");
        }
        match kw {
            "HEADING" => {
                b.allow(&[])?;
                let lines: Vec<&str> = b.data.iter().map(|l| l.text.as_str()).collect();
                self.model.title = lines.join("\n");
                Ok(())
            }
            "NODE" => self.node(b),
            "ELEMENT" => self.element(b),
            "NSET" => self.nset(b),
            "ELSET" => {
                b.allow(&["ELSET", "GENERATE"])?;
                read_set(b, "ELSET", &mut self.elem_sets)
            }
            "SOLID SECTION" => self.solid_section(b),
            "SHELL SECTION" => self.shell_section(b),
            "NURBS SURFACE" => self.nurbs_surface(b),
            "NURBS WEIGHT" => self.nurbs_weight(b),
            "EQUATION" => self.equation(b),
            "AMPLITUDE" => self.amplitude(b),
            "MATERIAL" => self.new_material(b),
            "ELASTIC" => self.elastic(b),
            "HYPERELASTIC" => self.hyperelastic(b),
            "PLASTIC" => self.plastic(b),
            "RATE DEPENDENT" => self.rate_dependent(b),
            "MOHR COULOMB" => self.mohr_coulomb(b),
            "MOHR COULOMB HARDENING" => self.cohesion(b),
            "POROUS METAL PLASTICITY" => self.porous_metal(b),
            "VOID NUCLEATION" => self.void_nucleation(b),
            "POROUS FAILURE CRITERIA" => self.porous_failure(b),
            "HARDENING SOIL" => self.hardening_soil(b),
            "USER MATERIAL" => self.user_material(b),
            "DEPVAR" => self.depvar(b),
            "MODIFIED CAM CLAY" => self.cam_clay(b),
            "CASM" => self.casm(b),
            "PERMEABILITY" => self.permeability(b),
            "POROUS BULK MODULI" => self.bulk_moduli(b),
            "SURFACE" => self.surface(b),
            "SURFACE INTERACTION" => self.surface_interaction(b),
            "SURFACE BEHAVIOR" => match b.get("PRESSURE-OVERCLOSURE")?.as_deref() {
                None | Some("HARD") => b.no_data(),
                Some(v) => b.err(format!(
                    "PRESSURE-OVERCLOSURE={v} is not supported, only HARD"
                )),
            },
            "FRICTION" => self.friction(b),
            "CONTACT PAIR" => self.contact_pair(b),
            "SHELL SELF CONTACT" => self.shell_contact(b),
            "TIME POINTS" => self.new_time_points(b),
            "DENSITY" => self.density(b),
            "INITIAL CONDITIONS" => self.initial_conditions(b),
            "BOUNDARY" => self.boundary(b),
            "STEP" => self.step(b),
            "STATIC" => self.static_(b),
            "SOILS" => self.soils(b),
            "GEOSTATIC" => self.geostatic(b),
            "DYNAMIC" => self.dynamic(b),
            "CLOAD" => self.cload(b),
            "DLOAD" => self.dload(b),
            "NODE PRINT" => self.node_print(b),
            "END STEP" => {
                b.allow(&[])?;
                b.no_data()?;
                self.open_step = None;
                if std::mem::take(&mut self.in_geostatic) {
                    self.geostatic = self.model.step.take().map(|s| s.nlgeom);
                    return Ok(());
                }
                match self.has_procedure {
                    true => Ok(()),
                    false => b.err("the step has no analysis procedure"),
                }
            }
            "PART" | "INSTANCE" | "ASSEMBLY" => b.err(
                "parts and assemblies are not supported; write a flat input file \
                 (Abaqus/CAE: 'Do not use parts and assemblies in input files' in \
                 the model attributes)",
            ),
            _ => b.err("keyword is not supported"),
        }
    }

    // ------------------------------------------------------------- mesh ---

    fn node(&mut self, b: &Block) -> Result<()> {
        b.allow(&["NSET"])?;
        let mut labels = Vec::with_capacity(b.data.len());
        for l in &b.data {
            // three more values are the normal of shells, less are a mistake
            let f = l.fields(if l.text.split(',').count() == 7 { 7 } else { 4 })?;
            let label = l.label(f[0])?;
            let index = self.model.coords.len() as u32;
            if self.node_index.insert(label, index).is_some() {
                return l.loc.err(format!("node {label} is defined twice"));
            }
            let x = [
                l.real(&f, 1, 0.0)?,
                l.real(&f, 2, 0.0)?,
                l.real(&f, 3, 0.0)?,
            ];
            if f.len() > 4 {
                let normal = [
                    l.real(&f, 4, 0.0)?,
                    l.real(&f, 5, 0.0)?,
                    l.real(&f, 6, 0.0)?,
                ];
                if normal != [0.0; 3] {
                    self.model.normals.insert(index, normal);
                }
            }
            self.model.coords.push(x);
            self.model.node_labels.push(label);
            labels.push(label);
        }
        if let Some(n) = b.get("NSET")? {
            extend_set(&mut self.node_sets, n, labels, &b.loc);
        }
        Ok(())
    }

    fn element(&mut self, b: &Block) -> Result<()> {
        b.allow(&["TYPE", "ELSET", "BBAR", "FBAR"])?;
        let ty = b.require("TYPE")?;
        let dry = without_pressure(&ty);
        if !self.model.elem_types.is_empty() && self.model.pore_pressure != dry.is_some() {
            return b.err("either all elements have pore pressure or none");
        }
        self.model.pore_pressure = dry.is_some();
        let Some((mut elem_type, mut difference)) = element_type(dry.unwrap_or(&ty)) else {
            return b.err(format!(
                "element type {ty} is not supported, only C3D4, C3D5, C3D6, C3D8, C3D8I, C3D8R, C3D10, \
                 C3D10M, C3D15, C3D20, C3D20R, C3D27, C3D27R and, in plane strain (CPE), plane stress (CPS) and \
                 axisymmetry (CAX), 3, 4, 4I, 6, 6M, 8, 8R, 9, 9R and 15, e.g. CPS8R, and the shells S4 \
                 and S4R. Quadratic elements but those in plane stress also with pore pressure, \
                 e.g. CAX8RP. Kirchhoff-Love shells are given by *NURBS SURFACE, TYPE=KIRCHHOFF-LOVE"
            ));
        };
        let given: Vec<_> = ["BBAR", "FBAR"].into_iter().filter(|p| b.has(p)).collect();
        if given.len() > 1 {
            return b.err("BBAR is for small strain and FBAR for NLGEOM, not both");
        }
        if let [p] = given[..] {
            if b.raw(p).is_ok() {
                return b.err(format!("parameter {p} takes no value"));
            }
            if !matches!(ty.as_str(), "C3D8" | "CPE4" | "CAX4") {
                return b.err(format!("{p} is only for C3D8, CPE4 and CAX4, not {ty}"));
            }
            elem_type = elem_type.mean_dilatation();
            difference = None; // Abaqus averages, too
            self.averaged.push((p, b.loc.clone()));
        }
        if let Some(d) = difference {
            self.warn(&format!("{ty}: {d}"));
        }
        let nen = elem_type.num_nodes();
        let mut labels = Vec::with_capacity(b.data.len());
        let mut lines = b.data.iter();
        while let Some(first) = lines.next() {
            let mut v: Vec<u32> = Vec::with_capacity(nen + 1);
            let mut l = first;
            loop {
                for f in l.fields(nen + 1 - v.len())? {
                    v.push(l.label(f)?);
                }
                if v.len() == nen + 1 || !l.text.ends_with(',') {
                    break;
                }
                match lines.next() {
                    Some(next) => l = next,
                    None => break,
                }
            }
            if v.len() != nen + 1 {
                return first.loc.err(format!(
                    "{ty} needs an element label and {nen} nodes, found {} values",
                    v.len()
                ));
            }
            let mut nodes = v[1..].to_vec();
            if nen == 27 {
                // v[k] is Abaqus' node k: 21 is the centre, 22-27 are the faces
                // -z, +z, -y, +x, +y, -x; Shape has -x, +x, -y, +y, -z, +z, centre
                nodes[20..].copy_from_slice(&[27, 25, 24, 26, 22, 23, 21].map(|k| v[k]));
            }
            let index = self.elem_nodes.len() as u32;
            if self.elem_index.insert(v[0], index).is_some() {
                return first.loc.err(format!("element {} is defined twice", v[0]));
            }
            self.elem_nodes.push(nodes);
            self.model.elem_types.push(elem_type);
            self.elem_locs.push(first.loc.clone());
            self.model.elem_labels.push(v[0]);
            labels.push(v[0]);
        }
        if let Some(n) = b.get("ELSET")? {
            extend_set(&mut self.elem_sets, n, labels, &b.loc);
        }
        Ok(())
    }

    fn nset(&mut self, b: &Block) -> Result<()> {
        b.allow(&["NSET", "ELSET", "GENERATE"])?;
        let Some(elset) = b.get("ELSET")? else {
            return read_set(b, "NSET", &mut self.node_sets);
        };
        // the nodes of all elements in an existing element set
        b.no_data()?;
        let Some(set) = self.elem_sets.get(&elset) else {
            return b.err(format!("element set '{elset}' is not defined yet"));
        };
        let mut labels = Vec::new();
        for e in &set.labels {
            match self.elem_index.get(e) {
                Some(&i) => labels.extend(&self.elem_nodes[i as usize]),
                None => return b.err(format!("element {e} is not defined yet")),
            }
        }
        extend_set(&mut self.node_sets, b.require("NSET")?, labels, &b.loc);
        Ok(())
    }

    // -------------------------------------------- sections and materials ---

    fn solid_section(&mut self, b: &Block) -> Result<()> {
        b.allow(&["ELSET", "MATERIAL"])?;
        // the optional data line holds a thickness, which only plane elements use
        let mut thickness = 1.0;
        if !b.data.is_empty() {
            let l = b.one_line()?;
            match l.real(&l.fields(1)?, 0, 0.0)? {
                0.0 => {}
                t if t < 0.0 => return l.loc.err("the thickness must be positive"),
                t => thickness = t,
            }
        }
        self.model.sections.push(Section {
            elem_set: b.require("ELSET")?,
            material: b.require("MATERIAL")?,
            thickness,
        });
        self.section_locs.push(b.loc.clone());
        self.shell_sections.push(false);
        Ok(())
    }

    fn new_material(&mut self, b: &Block) -> Result<()> {
        b.allow(&["NAME"])?;
        b.no_data()?;
        let n = b.require("NAME")?;
        let old = self.model.materials.insert(n.clone(), Material::default());
        if old.is_some() {
            return b.err(format!("material '{n}' is defined twice"));
        }
        self.material = Some(n);
        self.has_void_nucleation = false;
        Ok(())
    }

    fn current_material(&mut self, b: &Block) -> Result<&mut Material> {
        match &self.material {
            Some(n) => Ok(self.model.materials.get_mut(n).expect("inserted before")),
            None => b.err("must follow a *MATERIAL"),
        }
    }

    fn set_law(&mut self, b: &Block, law: Law) -> Result<()> {
        let m = self.current_material(b)?;
        if m.law.is_some() {
            return b.err("the material already has an elastic behaviour");
        }
        m.law = Some(law);
        Ok(())
    }

    fn elastic(&mut self, b: &Block) -> Result<()> {
        b.allow(&["TYPE"])?;
        if let Some(t) = b.get("TYPE")?
            && !matches!(t.as_str(), "ISOTROPIC" | "ISO")
        {
            return b.err(format!("TYPE={t} is not supported, only ISOTROPIC"));
        }
        let l = b.one_line()?;
        let f = l.fields(2)?; // a third value would be a temperature
        let (young, poisson) = (l.real(&f, 0, 0.0)?, l.real(&f, 1, 0.0)?);
        if young <= 0.0 {
            return l.loc.err("Young's modulus must be positive");
        }
        if poisson <= -1.0 || poisson >= 0.5 {
            return l.loc.err("Poisson's ratio must be between -1 and 0.5");
        }
        self.set_law(b, Law::Elastic { young, poisson })
    }

    fn hyperelastic(&mut self, b: &Block) -> Result<()> {
        b.allow(&["NEO HOOKE"])?;
        if !b.has("NEO HOOKE") {
            return b.err("only the NEO HOOKE form is supported");
        }
        let l = b.one_line()?;
        let f = l.fields(2)?;
        let (c10, d1) = (l.real(&f, 0, 0.0)?, l.real(&f, 1, 0.0)?);
        if c10 <= 0.0 {
            return l.loc.err("C10 must be positive");
        }
        if d1 <= 0.0 {
            return l
                .loc
                .err("D1 must be positive; incompressible materials are not supported");
        }
        // initial shear and bulk modulus
        let (mu, k) = (2.0 * c10, 2.0 / d1);
        let law = Law::NeoHooke {
            young: 9.0 * k * mu / (3.0 * k + mu),
            poisson: (3.0 * k - 2.0 * mu) / (2.0 * (3.0 * k + mu)),
        };
        self.warn(
            "*HYPERELASTIC, NEO HOOKE: Abaqus splits the energy into deviatoric and volumetric \
             parts, Prisma's neo-Hookean material does not. Both have the same small-strain \
             moduli, but differ at large volume change",
        );
        self.set_law(b, law)
    }

    fn plastic(&mut self, b: &Block) -> Result<()> {
        b.allow(&["HARDENING"])?;
        let plasticity = match b.get("HARDENING")?.as_deref() {
            None | Some("ISOTROPIC") => {
                let mut curve: Vec<(f64, f64)> = Vec::new();
                for l in &b.data {
                    let f = l.fields(2)?; // a third value would be a temperature
                    let (stress, strain) = (l.real(&f, 0, 0.0)?, l.real(&f, 1, 0.0)?);
                    if stress <= 0.0 {
                        return l.loc.err("the yield stress must be positive");
                    }
                    match curve.last() {
                        None if strain != 0.0 => {
                            return l.loc.err("the first plastic strain must be zero");
                        }
                        Some(last) if strain <= last.1 => {
                            return l.loc.err("the plastic strain must increase");
                        }
                        _ => curve.push((stress, strain)),
                    }
                }
                if curve.is_empty() {
                    return b.err("the data line is missing");
                }
                Plasticity::Mises(curve)
            }
            Some("JOHNSON COOK") => {
                let l = b.one_line()?;
                let f = l.fields(6)?;
                let get = |i| l.real(&f, i, 0.0);
                let (a, hardening, n) = (get(0)?, get(1)?, get(2)?);
                let (m, melt, transition) = (get(3)?, get(4)?, get(5)?);
                if a <= 0.0 || hardening < 0.0 {
                    return l.loc.err("A must be positive and B not negative");
                }
                if n < 0.0 || (n == 0.0 && hardening > 0.0) {
                    return l.loc.err("the exponent n must be positive");
                }
                let thermal = [m, melt, transition].iter().any(|&v| v != 0.0);
                if thermal && !(m > 0.0 && melt > transition) {
                    return l.loc.err(
                        "m must be positive and the melting temperature above the transition \
                         temperature",
                    );
                }
                if thermal {
                    self.warn(
                        "*PLASTIC, HARDENING=JOHNSON COOK: temperatures are not read, so the \
                         temperature is zero everywhere and plastic work does not change it",
                    );
                }
                Plasticity::JohnsonCook(JohnsonCookParameters {
                    a,
                    b: hardening,
                    n: if n > 0.0 { n } else { 1.0 },
                    m: if thermal { m } else { 1.0 },
                    reference_temperature: transition,
                    melting_temperature: melt,
                    ..Default::default()
                })
            }
            Some(h) => {
                return b.err(format!(
                    "HARDENING={h} is not supported, only ISOTROPIC and JOHNSON COOK"
                ));
            }
        };
        let m = self.current_material(b)?;
        if m.plasticity.replace(plasticity).is_some() {
            return b.err("the material already has a plastic behaviour");
        }
        Ok(())
    }

    fn rate_dependent(&mut self, b: &Block) -> Result<()> {
        b.allow(&["TYPE"])?;
        if b.get("TYPE")?.as_deref() != Some("JOHNSON COOK") {
            return b.err("only TYPE=JOHNSON COOK is supported");
        }
        let l = b.one_line()?;
        let f = l.fields(2)?;
        let (c, rate0) = (l.real(&f, 0, 0.0)?, l.real(&f, 1, 0.0)?);
        if c < 0.0 || rate0 <= 0.0 {
            return l
                .loc
                .err("C must not be negative and the reference strain rate positive");
        }
        let Some(Plasticity::JohnsonCook(p)) = &mut self.current_material(b)?.plasticity else {
            return b.err("must follow *PLASTIC, HARDENING=JOHNSON COOK");
        };
        (p.c, p.rate0) = (c, rate0);
        Ok(())
    }

    fn mohr_coulomb(&mut self, b: &Block) -> Result<()> {
        b.allow(&[])?;
        let l = b.one_line()?;
        let f = l.fields(2)?; // a third value would be a temperature
        let (friction_angle, dilation_angle) = (l.real(&f, 0, 0.0)?, l.real(&f, 1, 0.0)?);
        if !(0.0..90.0).contains(&friction_angle) {
            return l
                .loc
                .err("the friction angle must be between 0 and 90 degrees");
        }
        if !(0.0..=friction_angle).contains(&dilation_angle) {
            return l
                .loc
                .err("the dilation angle must be between 0 and the friction angle");
        }
        let soil = MohrCoulombParameters {
            cohesion: f64::NAN, // until *MOHR COULOMB HARDENING
            friction_angle,
            dilation_angle,
        };
        let m = self.current_material(b)?;
        if (m.plasticity.replace(Plasticity::MohrCoulomb(soil))).is_some() {
            return b.err("the material already has a plastic behaviour");
        }
        self.warn(
            "*MOHR COULOMB: the yield surface is that of Abaqus, but not the flow. Prisma's \
             plastic potential has the edges and the apex of the yield surface, that of Abaqus \
             is smooth. Expect small differences, also for equal friction and dilation angles",
        );
        Ok(())
    }

    fn cohesion(&mut self, b: &Block) -> Result<()> {
        b.allow(&[])?;
        if b.data.len() > 1 {
            return b.err("hardening is not supported, give one line with the cohesion");
        }
        let l = b.one_line()?;
        let f = l.fields(2)?;
        let (c, strain) = (l.real(&f, 0, 0.0)?, l.real(&f, 1, 0.0)?);
        if c < 0.0 {
            return l.loc.err("the cohesion must not be negative");
        }
        if strain != 0.0 {
            return l.loc.err("the first plastic strain must be zero");
        }
        let Some(Plasticity::MohrCoulomb(p)) = &mut self.current_material(b)?.plasticity else {
            return b.err("must follow *MOHR COULOMB");
        };
        if !p.cohesion.is_nan() {
            return b.err("the material already has a cohesion");
        }
        if c + p.friction_angle == 0.0 {
            return l.loc.err("without friction the cohesion must be positive");
        }
        p.cohesion = c;
        Ok(())
    }

    fn porous_metal(&mut self, b: &Block) -> Result<()> {
        b.allow(&["RELATIVE DENSITY"])?;
        let density = match b.get("RELATIVE DENSITY")? {
            None => 1.0,
            Some(v) => match v.parse::<f64>() {
                Ok(r) if r > 0.0 && r <= 1.0 => r,
                _ => return b.err("RELATIVE DENSITY must be above 0 and at most 1"),
            },
        };
        let l = b.one_line()?;
        let f = l.fields(3)?; // a fourth value would be a temperature
        let (q1, q2, q3) = (
            l.real(&f, 0, 0.0)?,
            l.real(&f, 1, 0.0)?,
            l.real(&f, 2, 0.0)?,
        );
        if q1 <= 0.0 || q2 <= 0.0 {
            return l.loc.err("q1 and q2 must be positive");
        }
        if q3 < 0.0 || q3 > q1 * q1 * (1.0 + 1e-12) {
            return l.loc.err("q3 must be between 0 and q1^2");
        }
        let voids = GtnParameters {
            q1,
            q2,
            q3,
            initial_porosity: 1.0 - density,
            nucleated_porosity: 0.0,
            coalescence: None,
            ..Default::default()
        };
        if self.current_material(b)?.voids.replace(voids).is_some() {
            return b.err("the material already has a porous metal plasticity");
        }
        Ok(())
    }

    fn voids(&mut self, b: &Block) -> Result<&mut GtnParameters> {
        match &mut self.current_material(b)?.voids {
            Some(v) => Ok(v),
            None => b.err("must follow *POROUS METAL PLASTICITY"),
        }
    }

    fn void_nucleation(&mut self, b: &Block) -> Result<()> {
        b.allow(&[])?;
        let l = b.one_line()?;
        let f = l.fields(3)?; // a fourth value would be a temperature
        let (mean, deviation, volume) = (
            l.real(&f, 0, 0.0)?,
            l.real(&f, 1, 0.0)?,
            l.real(&f, 2, 0.0)?,
        );
        if mean < 0.0 || deviation <= 0.0 {
            return l
                .loc
                .err("the mean strain must not be negative and the standard deviation positive");
        }
        if f.get(2).is_none_or(|value| value.is_empty()) {
            return l.loc.err("the nucleating volume fraction is required");
        }
        if self.has_void_nucleation {
            return b.err("the material already has a void nucleation");
        }
        let v = self.voids(b)?;
        if !(volume >= 0.0 && volume + v.initial_porosity < 1.0) {
            return l
                .loc
                .err("the volume fraction must be nonnegative and leave some material");
        }
        v.nucleation_strain = mean;
        v.nucleation_deviation = deviation;
        v.nucleated_porosity = volume;
        self.has_void_nucleation = true;
        Ok(())
    }

    fn porous_failure(&mut self, b: &Block) -> Result<()> {
        b.allow(&[])?;
        let l = b.one_line()?;
        let f = l.fields(2)?;
        let (failure, critical) = (l.real(&f, 0, 0.0)?, l.real(&f, 1, 0.0)?);
        if !(critical >= 0.0 && critical < failure && failure < 1.0) {
            return l.loc.err(
                "needs the porosity at failure, below 1, and then the critical porosity, which \
                 must be smaller and not negative",
            );
        }
        let v = self.voids(b)?;
        // porosity at which the matrix has no strength
        let ultimate = 1.0 / (v.q1 + (v.q1 * v.q1 - v.q3).max(0.0).sqrt());
        if critical >= ultimate {
            return l.loc.err(format!(
                "the critical porosity must be below {ultimate:.4}, where no strength is left"
            ));
        }
        if v.coalescence.replace((failure, critical)).is_some() {
            return b.err("the material already has porous failure criteria");
        }
        v.coalescence = Some((critical, failure));
        self.warn(
            "*POROUS FAILURE CRITERIA is an option of Abaqus/Explicit, which removes elements that \
             have failed. Prisma does not: they keep 2 % of their strength",
        );
        Ok(())
    }

    fn hardening_soil(&mut self, b: &Block) -> Result<()> {
        b.allow(&["OCR"])?;
        let [l, l2] = b.data.as_slice() else {
            return b.err(
                "needs two data lines: c, phi, psi, E50, Eoed, Eur, nu_ur, m, and pref, K0, Rf",
            );
        };
        let (f, f2) = (l.fields(8)?, l2.fields(3)?);
        let [c, phi, psi, e50] = [0, 1, 2, 3].map(|i| l.real(&f, i, 0.0));
        let usual = HardeningSoilParameters::new(c?, phi?, psi?, e50?);
        let soil = HardeningSoilParameters {
            eoed: l.real(&f, 4, usual.eoed)?,
            eur: l.real(&f, 5, usual.eur)?,
            poisson_ur: l.real(&f, 6, usual.poisson_ur)?,
            power: l.real(&f, 7, usual.power)?,
            reference_pressure: l2.real(&f2, 0, 0.0)?,
            k0_nc: l2.real(&f2, 1, usual.k0_nc)?,
            failure_ratio: l2.real(&f2, 2, usual.failure_ratio)?,
            ..usual
        };
        if soil.reference_pressure <= 0.0 {
            return l2.loc.err("the reference pressure must be positive");
        }
        if let Err(e) = soil.cap() {
            return l.loc.err(e);
        }
        let ocr = match b.raw("OCR")? {
            None => 1.0,
            Some(s) => match s.parse::<f64>() {
                Ok(v) if v >= 1.0 && v.is_finite() => v,
                _ => return b.err(format!("OCR={s} must be a number, at least 1")),
            },
        };
        self.warn(
            "*HARDENING SOIL is an extension of Prisma. Abaqus and CalculiX do not read this file",
        );
        self.set_law(b, Law::HardeningSoil { soil, ocr })
    }

    fn user_material(&mut self, b: &Block) -> Result<()> {
        b.allow(&["CONSTANTS", "UNSYMM", "TYPE"])?;
        if let Some(t) = b.get("TYPE")?
            && t != "MECHANICAL"
        {
            return b.err(format!("TYPE={t} is not supported, only MECHANICAL"));
        }
        let count = match b.raw("CONSTANTS")? {
            None => return b.err("parameter CONSTANTS is required"),
            Some(s) => match s.parse::<usize>() {
                Ok(n) => n,
                Err(_) => return b.err(format!("CONSTANTS={s} must be a whole number")),
            },
        };
        let mut constants = Vec::new();
        for l in &b.data {
            let f = l.fields(8)?;
            for i in 0..8.min(count.saturating_sub(constants.len())) {
                constants.push(l.real(&f, i, 0.0)?);
            }
        }
        if constants.len() < count || b.data.len() > count.div_ceil(8) {
            return b.err(format!(
                "CONSTANTS={count} needs {} data line(s), with eight values on each but the last",
                count.div_ceil(8)
            ));
        }
        if let Some(l) = b.data.last()
            && let f = l.fields(8)?
            && f.iter()
                .skip(count - 8 * (b.data.len() - 1))
                .any(|s| !s.is_empty())
        {
            return l
                .loc
                .err(format!("there are more values than CONSTANTS={count}"));
        }
        let unsymmetric = b.has("UNSYMM");
        let m = self.current_material(b)?;
        if m.user.is_some() {
            return b.err("the material already has a user subroutine");
        }
        m.user = Some(UserMaterial {
            constants,
            num_state: 0, // *DEPVAR may come before or after
            unsymmetric,
        });
        Ok(())
    }

    fn depvar(&mut self, b: &Block) -> Result<()> {
        b.allow(&[])?;
        let Some(l) = b.data.first() else {
            return b.err("data line is missing");
        };
        // the other lines name the variables for output
        let n = match l.fields(1)?[0].parse::<usize>() {
            Ok(n) if n > 0 => n,
            _ => return l.loc.err("needs the number of state variables, at least 1"),
        };
        self.current_material(b)?;
        let name = self.material.clone().expect("checked above");
        if self.depvar.insert(name, (n, b.loc.clone())).is_some() {
            return b.err("the material already has state variables");
        }
        Ok(())
    }

    fn initial_conditions(&mut self, b: &Block) -> Result<()> {
        b.allow(&["TYPE", "GEOSTATIC"])?;
        let ty = b.require("TYPE")?;
        if ty == "RATIO" {
            b.allow(&["TYPE"])?;
            for l in &b.data {
                let f = l.fields(2)?;
                let e = l.real(&f, 1, 0.0)?;
                if e <= 0.0 {
                    return l.loc.err("the void ratio must be positive");
                }
                (self.void_ratio).push((target(l, f[0])?, e, l.loc.clone()));
            }
            return Ok(());
        }
        if ty != "STRESS" {
            return b.err(format!("TYPE={ty} is not supported, only STRESS and RATIO"));
        }
        if b.data.is_empty() {
            return b.err("the data line is missing");
        }
        for l in &b.data {
            let f = l.fields(7)?;
            let v = (1..7)
                .map(|i| l.real(&f, i, 0.0))
                .collect::<Result<Vec<_>>>()?;
            let stress = match b.has("GEOSTATIC") {
                false => StressField::Uniform([v[0], v[1], v[2], v[3], v[5], v[4]]),
                true => {
                    if f.get(5).is_none_or(|s| s.is_empty()) {
                        return l
                            .loc
                            .err("needs a set, stress, height, stress, height and lateral ratio");
                    }
                    if v[1] == v[3] && v[0] != v[2] {
                        return l.loc.err("two different stresses at the same height");
                    }
                    StressField::Layered {
                        vertical: [(v[0], v[1]), (v[2], v[3])],
                        lateral: [v[4], l.real(&f, 6, v[4])?],
                    }
                }
            };
            (self.initial_stress).push((target(l, f[0])?, stress, l.loc.clone()));
        }
        Ok(())
    }

    fn ocr(&self, b: &Block) -> Result<f64> {
        match b.raw("OCR")? {
            None => Ok(1.0),
            Some(s) => match s.parse::<f64>() {
                Ok(v) if v >= 1.0 && v.is_finite() => Ok(v),
                _ => b.err(format!("OCR={s} must be a number, at least 1")),
            },
        }
    }

    fn cam_clay(&mut self, b: &Block) -> Result<()> {
        b.allow(&["OCR"])?;
        let l = b.one_line()?;
        let f = l.fields(5)?;
        let [m, lambda, kappa, e0] = [0, 1, 2, 3].map(|i| l.real(&f, i, 0.0));
        let usual = ModifiedCamClayParameters::new(m?, lambda?, kappa?, e0?);
        let clay = ModifiedCamClayParameters {
            poisson: l.real(&f, 4, usual.poisson)?,
            ..usual
        };
        let ocr = self.ocr(b)?;
        self.warn(
            "*MODIFIED CAM CLAY is an extension of Prisma. Abaqus has *CLAY PLASTICITY with \
             *POROUS ELASTIC instead, with other parameters",
        );
        self.set_law(b, Law::CamClay { clay, ocr })
    }

    fn casm(&mut self, b: &Block) -> Result<()> {
        b.allow(&["OCR", "FLOW"])?;
        let l = b.one_line()?;
        let f = l.fields(8)?;
        let [m, lambda, kappa, e0] = [0, 1, 2, 3].map(|i| l.real(&f, i, 0.0));
        let [n, r] = [5, 6].map(|i| l.real(&f, i, 0.0));
        let usual = CasmParameters::new(m?, lambda?, kappa?, e0?, n?, r?);
        let given = f.get(7).is_some_and(|s| !s.is_empty());
        let value = l.real(&f, 7, 0.0)?;
        let flow = match (b.get("FLOW")?.as_deref(), given) {
            (None | Some("K0"), false) => usual.flow,
            (None | Some("K0"), true) => CasmFlow::K0(value),
            (Some("GENERAL"), true) => CasmFlow::General(value),
            (Some("ROWE"), false) => CasmFlow::Rowe,
            (Some("GENERAL"), false) => {
                return l
                    .loc
                    .err("FLOW=GENERAL needs the coefficient m as the last value");
            }
            (Some("ROWE"), true) => return l.loc.err("FLOW=ROWE has no coefficient"),
            (Some(v), _) => {
                return b.err(format!(
                    "FLOW={v} is not supported, only K0, GENERAL and ROWE"
                ));
            }
        };
        let soil = CasmParameters {
            poisson: l.real(&f, 4, usual.poisson)?,
            flow,
            ..usual
        };
        if let Err(e) = soil.flow_coefficient() {
            return l.loc.err(e);
        }
        let ocr = self.ocr(b)?;
        self.warn("*CASM is an extension of Prisma. Abaqus and CalculiX do not read this file");
        self.set_law(b, Law::Casm { soil, ocr })
    }

    fn permeability(&mut self, b: &Block) -> Result<()> {
        b.allow(&["SPECIFIC"])?;
        let unit_weight = match b.raw("SPECIFIC")?.map(str::parse::<f64>) {
            None => 1.0,
            Some(Ok(v)) if v > 0.0 && v.is_finite() => v,
            Some(_) => return b.err("SPECIFIC, the unit weight of the water, must be positive"),
        };
        let l = b.one_line()?;
        // a second value would be a void ratio, for a permeability that depends on it
        let permeability = l.real(&l.fields(1)?, 0, 0.0)?;
        if permeability <= 0.0 {
            return l.loc.err("the permeability must be positive");
        }
        let water = Water {
            permeability,
            unit_weight,
            bulk_modulus: f64::INFINITY,
        };
        if self.current_material(b)?.water.replace(water).is_some() {
            return b.err("the material already has a permeability");
        }
        Ok(())
    }

    fn bulk_moduli(&mut self, b: &Block) -> Result<()> {
        b.allow(&[])?;
        let l = b.one_line()?;
        let f = l.fields(2)?;
        if !f[0].is_empty() {
            return l
                .loc
                .err("compressible grains are not supported, leave the first value blank");
        }
        let modulus = l.real(&f, 1, 0.0)?;
        if modulus <= 0.0 {
            return l.loc.err("the bulk modulus of the water must be positive");
        }
        let Some(water) = &mut self.current_material(b)?.water else {
            return b.err("must follow *PERMEABILITY");
        };
        water.bulk_modulus = modulus;
        Ok(())
    }

    fn surface(&mut self, b: &Block) -> Result<()> {
        b.allow(&["NAME", "TYPE"])?;
        if let Some(ty) = b.get("TYPE")?
            && ty != "ELEMENT"
        {
            return b.err(format!("TYPE={ty} is not supported, only ELEMENT"));
        }
        let mut faces = Vec::new();
        for l in &b.data {
            let f = l.fields(2)?;
            let face = name(f.get(1).unwrap_or(&""));
            let number = face.strip_prefix('S').and_then(|n| n.parse().ok());
            let Some(number) = number.filter(|n| (1..=6).contains(n)) else {
                return l
                    .loc
                    .err("needs an element or a set, and a face such as S1");
            };
            faces.push((target(l, f[0])?, number, l.loc.clone()));
        }
        let n = b.require("NAME")?;
        match self.surfaces.insert(n.clone(), faces) {
            None => Ok(()),
            Some(_) => b.err(format!("surface '{n}' is defined twice")),
        }
    }

    fn surface_interaction(&mut self, b: &Block) -> Result<()> {
        b.allow(&["NAME"])?;
        // a second value is the thickness out of plane, which is that of the elements here
        if let [l, ..] = &b.data[..] {
            b.one_line()?;
            l.fields(1)?;
        }
        let n = b.require("NAME")?;
        self.interaction = Some(n.clone());
        match self.interactions.insert(n.clone(), (0.0, 0.0)) {
            None => Ok(()),
            Some(_) => b.err(format!("interaction '{n}' is defined twice")),
        }
    }

    fn friction(&mut self, b: &Block) -> Result<()> {
        b.allow(&["ELASTIC SLIP"])?;
        let l = b.one_line()?;
        let mu = l.real(&l.fields(1)?, 0, 0.0)?;
        let slip = match b.raw("ELASTIC SLIP")?.map(str::parse::<f64>) {
            None => 0.0,
            Some(Ok(v)) if v > 0.0 && v.is_finite() => v,
            Some(_) => return b.err("ELASTIC SLIP must be a positive length"),
        };
        if mu < 0.0 {
            return l
                .loc
                .err("the coefficient of friction must not be negative");
        }
        let Some(n) = &self.interaction else {
            return b.err("must follow *SURFACE INTERACTION");
        };
        self.interactions.insert(n.clone(), (mu, slip));
        Ok(())
    }

    fn contact_pair(&mut self, b: &Block) -> Result<()> {
        b.allow(&["INTERACTION", "TYPE", "SMALL SLIDING", "REACH"])?;
        if let Some(ty) = b.get("TYPE")?
            && ty != "SURFACE TO SURFACE"
        {
            return b.err(format!(
                "TYPE={ty} is not supported, only SURFACE TO SURFACE"
            ));
        }
        let reach = match b.raw("REACH")?.map(str::parse::<f64>) {
            None => None,
            Some(Ok(v)) if v > 0.0 && v.is_finite() => Some(v),
            Some(_) => return b.err("REACH must be a positive length"),
        };
        let l = b.one_line()?;
        let f = l.fields(2)?;
        let surfaces = [name(f[0]), name(f.get(1).unwrap_or(&""))];
        if let Some(n) = surfaces.iter().find(|n| !self.surfaces.contains_key(*n)) {
            return l.loc.err(format!("surface '{n}' is not defined"));
        }
        let n = b.require("INTERACTION")?;
        let Some(&(friction, creep)) = self.interactions.get(&n) else {
            return b.err(format!("interaction '{n}' is not defined"));
        };
        let pair = ContactPair {
            friction,
            creep,
            reach,
            small_sliding: b.has("SMALL SLIDING"),
            ..Default::default()
        };
        if self.model.contact_pair.replace(pair).is_some() {
            return b.err("only one pair of surfaces is supported");
        }
        self.pair = Some((surfaces, l.loc.clone()));
        self.warn(
            "*CONTACT PAIR: Prisma uses the mortar method. Pressure and friction at single nodes \
             differ from those of Abaqus",
        );
        Ok(())
    }

    fn shell_contact(&mut self, b: &Block) -> Result<()> {
        b.allow(&["STIFFNESS", "MIRROR"])?;
        let stiffness = match b.require("STIFFNESS")?.parse::<f64>() {
            Ok(v) if v > 0.0 && v.is_finite() => v,
            _ => return b.err("STIFFNESS must be a positive number"),
        };
        let mut mirrored = [false; 3];
        for c in b.get("MIRROR")?.unwrap_or_default().chars() {
            match "XYZ".find(c) {
                Some(i) => mirrored[i] = true,
                None => return b.err("MIRROR takes the normals of planes of symmetry, e.g. XY"),
            }
        }
        for l in &b.data {
            let f = l.fields(3)?;
            let axis = l.label(f.get(1).unwrap_or(&""))? as usize;
            let positive = match name(f.get(2).unwrap_or(&"")).as_str() {
                "POSITIVE" => true,
                "NEGATIVE" => false,
                _ => {
                    return l
                        .loc
                        .err("needs a node, a direction 1-3, and POSITIVE or NEGATIVE");
                }
            };
            if !(1..=3).contains(&axis) {
                return l
                    .loc
                    .err("the normal of a plate is one of the directions 1 to 3");
            }
            (self.plates).push((target(l, f[0])?, axis - 1, positive, l.loc.clone()));
        }
        let contact = ShellContact {
            stiffness,
            mirrored,
            plates: Vec::new(),
        };
        if self.model.contact.replace(contact).is_some() {
            return b.err("the contact is defined twice");
        }
        self.warn(
            "*SHELL SELF CONTACT is an extension of Prisma. Abaqus and CalculiX do not read this \
             file",
        );
        Ok(())
    }

    fn new_time_points(&mut self, b: &Block) -> Result<()> {
        b.allow(&["NAME"])?;
        let mut times: Vec<f64> = Vec::new();
        for l in &b.data {
            for (i, s) in l.fields(8)?.iter().enumerate() {
                if s.is_empty() {
                    continue;
                }
                let t = l.real(&l.fields(8)?, i, 0.0)?;
                if t < 0.0 || times.last().is_some_and(|last| t <= *last) {
                    return l.loc.err("the times must increase");
                }
                times.push(t);
            }
        }
        if times.is_empty() {
            return b.err("the data lines are missing");
        }
        let n = b.require("NAME")?;
        match self.time_points.insert(n.clone(), times) {
            None => Ok(()),
            Some(_) => b.err(format!("time points '{n}' are defined twice")),
        }
    }

    /// Output at certain times makes increments end there, which changes the solution.
    fn use_time_points(&mut self, b: &Block) -> Result<()> {
        if b.get("TIME MARKS")?.is_some_and(|v| v == "NO") {
            return Ok(());
        }
        let n = b.require("TIME POINTS")?;
        let Some(times) = self.time_points.get(&n) else {
            return b.err(format!("time points '{n}' are not defined"));
        };
        let step = self.model.step.as_mut().expect("inside a step");
        step.time_points.extend(times);
        step.time_points.sort_by(f64::total_cmp);
        step.time_points.dedup();
        Ok(())
    }

    fn density(&mut self, b: &Block) -> Result<()> {
        b.allow(&[])?;
        let l = b.one_line()?;
        let rho = l.real(&l.fields(1)?, 0, 0.0)?;
        if rho <= 0.0 {
            return l.loc.err("density must be positive");
        }
        let m = self.current_material(b)?;
        if m.density.replace(rho).is_some() {
            return b.err("the material already has a density");
        }
        Ok(())
    }

    // ------------------------------------------- constraints, step, loads ---

    fn amplitude(&mut self, b: &Block) -> Result<()> {
        b.allow(&["NAME", "DEFINITION", "TIME", "VALUE"])?;
        for (key, only) in [("TIME", "STEP TIME"), ("VALUE", "RELATIVE")] {
            if let Some(v) = b.get(key)?
                && v != only
            {
                return b.err(format!("{key}={v} is not supported, only {only}"));
            }
        }
        // pairs of numbers, up to four on each line
        let pairs = |lines: &[Line]| -> Result<Vec<(f64, f64)>> {
            let mut pairs = Vec::new();
            for l in lines {
                let f = l.fields(8)?;
                if f.len() % 2 == 1 {
                    return l.loc.err("expected pairs of numbers");
                }
                for i in (0..f.len()).step_by(2) {
                    pairs.push((l.real(&f, i, 0.0)?, l.real(&f, i + 1, 0.0)?));
                }
            }
            Ok(pairs)
        };
        let amplitude = match b.get("DEFINITION")?.as_deref() {
            None | Some("TABULAR") => {
                let points = pairs(&b.data)?;
                if points.is_empty() || points.windows(2).any(|p| p[1].0 <= p[0].0) {
                    return b.err("needs pairs of time and factor with increasing times");
                }
                Amplitude::Tabular(points)
            }
            Some("PERIODIC") => {
                let Some((l, terms)) = b.data.split_first() else {
                    return b.err("data line is missing");
                };
                let f = l.fields(4)?;
                let terms = pairs(terms)?;
                let n = l.real(&f, 0, 0.0)?;
                if terms.is_empty() || n != terms.len() as f64 {
                    return l.loc.err(format!(
                        "{n} terms are announced, but {} pairs of coefficients follow",
                        terms.len()
                    ));
                }
                Amplitude::Periodic {
                    frequency: l.real(&f, 1, 0.0)?,
                    start: l.real(&f, 2, 0.0)?,
                    constant: l.real(&f, 3, 0.0)?,
                    terms,
                }
            }
            Some(v) => return b.err(format!("DEFINITION={v} is not supported")),
        };
        let name = b.require("NAME")?;
        if (self.model.amplitudes.insert(name.clone(), amplitude)).is_some() {
            return b.err(format!("'{name}' is defined twice"));
        }
        Ok(())
    }

    fn boundary(&mut self, b: &Block) -> Result<()> {
        b.allow(&["OP", "TYPE", "AMPLITUDE"])?;
        if let Some(t) = b.get("TYPE")?
            && t != "DISPLACEMENT"
        {
            return b.err(format!("TYPE={t} is not supported"));
        }
        let in_step = self.open_step.is_some();
        let step = if in_step { 1 + self.step_index() } else { 0 };
        let amplitude = b.get("AMPLITUDE")?;
        match &amplitude {
            Some(_) if !in_step => return b.err("AMPLITUDE is only allowed inside a *STEP"),
            Some(a) if !self.model.amplitudes.contains_key(a) => {
                return b.err(format!("AMPLITUDE={a} is not defined"));
            }
            _ => {}
        }
        if op_is_new(b)? {
            if step == 2 {
                return b.err("OP=NEW is not supported after a step with *GEOSTATIC");
            }
            if !in_step {
                return b.err("OP is only allowed inside a *STEP");
            }
            self.constraints.retain(|c| c.step > 0); // drop the initial conditions
        }
        for l in &b.data {
            let f = l.fields(4)?;
            let target = target(l, f[0])?;
            let kind = f.get(1).copied().unwrap_or("");
            // names constrain displacements 1-3 and rotations 4-6; `finish` drops the latter
            // for solids
            let named: Option<&[usize]> = match name(kind).as_str() {
                "ENCASTRE" => Some(&[0, 1, 2, 3, 4, 5]),
                "PINNED" => Some(&[0, 1, 2]),
                "XSYMM" => Some(&[0, 4, 5]),
                "YSYMM" => Some(&[1, 3, 5]),
                "ZSYMM" => Some(&[2, 3, 4]),
                "XASYMM" => Some(&[1, 2, 3]),
                "YASYMM" => Some(&[0, 2, 4]),
                "ZASYMM" => Some(&[0, 1, 5]),
                _ => None,
            };
            let (comps, value) = match named {
                Some(_) if f.len() > 2 => {
                    return l.loc.err(format!("{kind} takes no further values"));
                }
                Some(c) => (c.to_vec(), 0.0),
                None => {
                    let first = l.label(kind)?;
                    let last = match f.get(2) {
                        None | Some(&"") => first,
                        Some(s) => l.label(s)?,
                    };
                    let pressure = (first, last) == (8, 8);
                    if !pressure && (first > last || last > 6) {
                        return l
                            .loc
                            .err(format!("bad range of degrees of freedom {first}-{last}"));
                    }
                    let comps = (first..=last).map(|d| d as usize - 1).collect();
                    (comps, l.real(&f, 3, 0.0)?)
                }
            };
            if value != 0.0 && !in_step {
                return l
                    .loc
                    .err("a nonzero displacement must be prescribed inside a *STEP");
            }
            self.constraints.push(Constraint {
                target,
                comps,
                named: named.map(|_| name(kind)),
                value,
                // zero stays zero
                amplitude: amplitude.clone().filter(|_| value != 0.0),
                step,
                loc: l.loc.clone(),
            });
        }
        Ok(())
    }

    fn step(&mut self, b: &Block) -> Result<()> {
        b.allow(&["NAME", "NLGEOM", "INC", "UNSYMM", "AMPLITUDE"])?;
        // the materials decide which solver is used
        if let Some(v) = b.get("UNSYMM")?
            && !matches!(v.as_str(), "YES" | "NO")
        {
            return b.err(format!("UNSYMM={v} is not supported"));
        }
        if self.open_step.is_some() {
            return b.err("the previous step has no *END STEP");
        }
        if self.model.step.is_some() {
            return b.err("only one step is supported, and one with *GEOSTATIC before it");
        }
        let nlgeom = match b.has("NLGEOM") {
            false => self.geostatic.unwrap_or(false), // stays as it is
            true => match b.raw("NLGEOM").ok().flatten().map(name).as_deref() {
                None | Some("YES") => true, // the bare parameter means YES
                Some("NO") => false,
                Some(v) => return b.err(format!("NLGEOM={v} is not supported")),
            },
        };
        let load_history = match b.get("AMPLITUDE")?.as_deref() {
            None => None,
            Some("RAMP") => Some(LoadHistory::Ramp),
            Some("STEP") => Some(LoadHistory::Step),
            Some(v) => return b.err(format!("AMPLITUDE={v} is not supported")),
        };
        // data lines are a subtitle
        self.max_increments = match b.get("INC")?.map(|v| v.parse()) {
            None => Some(100), // the default of Abaqus
            Some(Ok(n)) if n > 0 => Some(n),
            Some(_) => return b.err("INC must be a positive number"),
        };
        self.model.step = Some(Step {
            name: b.get("NAME")?.unwrap_or_else(|| "STEP-1".into()),
            procedure: StepProcedure::Static,
            fixed_increments: false,
            nlgeom,
            increments: Increments {
                initial: 1.0,
                period: 1.0,
                min: 1e-5,
                max: 1.0,
            },
            load_history,
            point_loads: Vec::new(),
            gravity: Vec::new(),
            ..Default::default()
        });
        self.open_step = Some(b.loc.clone());
        Ok(())
    }

    fn soils(&mut self, b: &Block) -> Result<()> {
        b.allow(&["CONSOLIDATION"])?;
        if !b.has("CONSOLIDATION") {
            return b.err("only *SOILS, CONSOLIDATION is supported");
        }
        self.static_increments(b, StepProcedure::Consolidation)
    }

    fn static_(&mut self, b: &Block) -> Result<()> {
        b.allow(&["DIRECT", "RIKS"])?;
        if b.has("DIRECT") && b.has("RIKS") {
            return b.err("DIRECT and RIKS together are not supported");
        }
        match b.has("RIKS") {
            false => self.static_increments(b, StepProcedure::Static),
            true => {
                self.static_increments(b, StepProcedure::Riks)?;
                let step = self.model.step.as_mut().expect("inside a step");
                step.max_increments = self.max_increments;
                Ok(())
            }
        }
    }

    fn static_increments(&mut self, b: &Block, procedure: StepProcedure) -> Result<()> {
        if std::mem::replace(&mut self.has_procedure, true) || self.in_geostatic {
            return b.err("the step already has a procedure");
        }
        let step = self.model.step.as_mut().expect("inside a step");
        step.procedure = procedure;
        step.fixed_increments = b.has("DIRECT");
        let riks = procedure == StepProcedure::Riks;
        if riks && b.data.is_empty() {
            return b.err("the data line is missing");
        }
        if b.data.is_empty() {
            return Ok(());
        }
        let l = b.one_line()?;
        // the fifth value of Riks is the load factor at the end
        let f = l.fields(if riks { 5 } else { 4 })?;
        if riks && l.real(&f, 4, 0.0)? != 1.0 {
            return l.loc.err(
                "the fifth value, the load proportionality factor at the end, must be 1: the \
                 loads of the step are the largest ones",
            );
        }
        // zero means default
        let get = |i, default| match l.real(&f, i, 0.0) {
            Ok(0.0) => Ok(default),
            Ok(v) if v < 0.0 => l.loc.err("times must not be negative"),
            r => r,
        };
        let period = get(1, 1.0)?;
        let initial = get(0, period)?;
        let inc = Increments {
            initial,
            period,
            min: get(2, initial.min(1e-5 * period))?,
            max: get(3, period)?,
        };
        if inc.initial > inc.period {
            return l.loc.err("the initial increment is longer than the step");
        }
        if step.fixed_increments
            && (inc.count() as f64 * inc.initial - inc.period).abs()
                > 1e-9 * inc.period.max(inc.initial)
        {
            return l.loc.err(
                "*STATIC, DIRECT requires the period to be a multiple of the fixed increment",
            );
        }
        step.increments = inc;
        Ok(())
    }

    fn dynamic(&mut self, b: &Block) -> Result<()> {
        b.allow(&["EXPLICIT"])?;
        if std::mem::replace(&mut self.has_procedure, true) || self.in_geostatic {
            return b.err("the step already has a procedure");
        }
        if self.geostatic.is_some() {
            return b.err("not supported after a step with *GEOSTATIC");
        }
        let explicit = b.has("EXPLICIT");
        let step = self.model.step.as_mut().expect("inside a step");
        step.procedure = if explicit {
            StepProcedure::DynamicExplicit
        } else {
            StepProcedure::DynamicImplicit
        };
        if explicit {
            step.increments = explicit_increments(b)?;
            return Ok(());
        }
        let line = if b.data.is_empty() {
            None
        } else {
            Some(b.one_line()?)
        };
        let inc = if let Some(l) = line {
            let f = l.fields(4)?;
            let get = |i, default| match l.real(&f, i, 0.0) {
                Ok(0.0) => Ok(default),
                Ok(v) if v < 0.0 => l.loc.err("times must not be negative"),
                r => r,
            };
            let period = match l.real(&f, 1, 1.0)? {
                t if t > 0.0 => t,
                _ => return l.loc.err("time period must be positive"),
            };
            let initial = get(0, period)?;
            Increments {
                initial,
                period,
                min: get(2, initial.min(1e-5 * period))?,
                max: get(3, period)?,
            }
        } else {
            Increments {
                initial: 1.0,
                period: 1.0,
                min: 1e-5,
                max: 1.0,
            }
        };
        if let Some(l) = line {
            if inc.initial > inc.period {
                return l.loc.err("the initial increment is longer than the step");
            }
            if inc.min > inc.initial || inc.initial > inc.max {
                return l
                    .loc
                    .err("the initial increment must be between the minimum and maximum");
            }
            if inc.min > inc.max {
                return l
                    .loc
                    .err("the minimum increment is longer than the maximum");
            }
        }
        step.increments = inc;
        Ok(())
    }

    /// Loads that hold the initial stress. Times and tolerances have no meaning here: there
    /// is one increment.
    fn geostatic(&mut self, b: &Block) -> Result<()> {
        b.allow(&[])?;
        if self.has_procedure || std::mem::replace(&mut self.in_geostatic, true) {
            return b.err("the step already has a procedure");
        }
        if self.geostatic.is_some() {
            return b.err("only the first step can be geostatic");
        }
        match b.data.is_empty() {
            true => Ok(()),
            false => b.one_line()?.fields(4).map(|_| ()),
        }
    }

    /// Of the open step.
    fn step_index(&self) -> usize {
        usize::from(self.geostatic.is_some())
    }

    fn node_print(&mut self, b: &Block) -> Result<()> {
        if b.get("TOTALS")?.as_deref() != Some("YES") {
            return Ok(());
        }
        b.allow(&["NSET", "TOTALS"])?;
        if self.in_geostatic {
            return b.err("*NODE PRINT RF totals are only supported in the static step");
        }
        let set = b.require("NSET")?;
        let line = b.one_line()?;
        let fields = line.fields(1)?;
        if name(fields[0]) != "RF" {
            return line
                .loc
                .err("*NODE PRINT, TOTALS=YES supports only the RF variable");
        }
        if !self
            .reaction_force_sets
            .iter()
            .any(|(existing, _)| existing == &set)
        {
            self.reaction_force_sets.push((set, b.loc.clone()));
        }
        Ok(())
    }

    fn cload(&mut self, b: &Block) -> Result<()> {
        b.allow(&["OP", "AMPLITUDE"])?;
        let step = self.step_index();
        let amplitude = b.get("AMPLITUDE")?;
        if let Some(a) = &amplitude {
            if self.in_geostatic {
                return b.err("AMPLITUDE is not supported in a step with *GEOSTATIC");
            }
            if !self.model.amplitudes.contains_key(a) {
                return b.err(format!("AMPLITUDE={a} is not defined"));
            }
        }
        self.loads[step].new_points |= op_is_new(b)?;
        for l in &b.data {
            let f = l.fields(3)?;
            let target = target(l, f[0])?;
            let dof = l.label(f.get(1).unwrap_or(&""))? as usize;
            if dof > 6 {
                return l.loc.err(format!("bad degree of freedom {dof}"));
            }
            let value = l.real(&f, 2, 0.0)?;
            let (loads, loc) = (&mut self.loads[step], l.loc.clone());
            match &amplitude {
                None => loads.points.push((target, dof - 1, value, loc)),
                Some(a) => (loads.curves).push((a.clone(), target, dof - 1, value, loc)),
            }
        }
        Ok(())
    }

    fn dload(&mut self, b: &Block) -> Result<()> {
        b.allow(&["OP"])?;
        let step = self.step_index();
        self.loads[step].new_gravity |= op_is_new(b)?;
        for l in &b.data {
            let f = l.fields(6)?;
            let target = match f[0] {
                "" => Target::All,
                s => target(l, s)?,
            };
            let kind = name(f.get(1).unwrap_or(&""));
            if kind != "GRAV" {
                return l
                    .loc
                    .err(format!("load type '{kind}' is not supported, only GRAV"));
            }
            let g = l.real(&f, 2, 0.0)?;
            let d = [
                l.real(&f, 3, 0.0)?,
                l.real(&f, 4, 0.0)?,
                l.real(&f, 5, 0.0)?,
            ];
            let norm = d.iter().map(|c| c * c).sum::<f64>().sqrt();
            if norm == 0.0 {
                return l.loc.err("GRAV needs a direction");
            }
            self.loads[step]
                .gravity
                .push((target, d.map(|c| g * c / norm), l.loc.clone()));
        }
        Ok(())
    }

    // ---------------------------------------------------------- resolution ---

    /// Rotations exist on `S4` only. Solids ignore constraints of them, as in Abaqus, but not
    /// loads. Where they would clamp or tilt a NURBS shell, they are an error.
    fn check_rotations(&mut self) -> Result<()> {
        let types = &self.model.elem_types;
        // degree of freedom 8, the pressure of the water, is the one after the displacements
        let dim = types.first().map_or(3, |t| t.dim());
        for c in &mut self.constraints {
            let pressure = c.comps == [7];
            if !self.model.pore_pressure {
                if pressure {
                    return c.loc.err(
                        "degree of freedom 8 is the pore pressure, which only elements such as \
                         CPE8P have",
                    );
                }
                continue;
            }
            if c.named.is_none() && !pressure && c.comps.iter().any(|&i| i >= dim) {
                return c
                    .loc
                    .err("elements with pore pressure have displacements and degree of freedom 8");
            }
            match pressure {
                true if c.value != 0.0 => {
                    return c.loc.err("only a pore pressure of zero can be prescribed");
                }
                true => c.comps = vec![dim],
                false => c.comps.retain(|&i| i < dim),
            }
        }
        if types.contains(&ElementType::Shell) {
            return Ok(());
        }
        let curves = (self.loads.iter().flat_map(|l| &l.curves)).map(|c| (c.2, &c.4));
        let points = (self.loads.iter().flat_map(|l| &l.points)).map(|p| (p.1, &p.3));
        for (comp, loc) in points.chain(curves) {
            if comp > 2 {
                return loc.err(format!("solids have no degree of freedom {}", comp + 1));
            }
        }
        if self.model.pore_pressure {
            return Ok(()); // done above
        }
        let nurbs = types.iter().any(|t| t.is_shell());
        let mut ignored = false;
        for c in &mut self.constraints {
            if c.comps.iter().all(|&i| i < 3) {
                continue;
            }
            if nurbs {
                return c.loc.err(
                    "shells on NURBS have no rotations (4-6), which this constrains. Fix the \
                     displacements 1-3, for a clamped edge also of the second row of control \
                     points; for symmetry tie the first row to the second with *EQUATION",
                );
            }
            ignored |= c.named.is_none();
            c.comps.retain(|&i| i < 3);
        }
        if ignored {
            self.warn("*BOUNDARY: rotations (4-6) do not exist on solids and are ignored");
        }
        Ok(())
    }

    fn finish(mut self) -> Result<Model> {
        if let Some(loc) = &self.open_step {
            return loc.err("*STEP has no *END STEP");
        }
        if self.geostatic.is_some() && self.model.step.is_none() {
            return Err(Error::Input(
                "a step with *STATIC must follow the one with *GEOSTATIC".into(),
            ));
        }
        for (name, (n, loc)) in &self.depvar {
            match self
                .model
                .materials
                .get_mut(name)
                .and_then(|m| m.user.as_mut())
            {
                Some(u) => u.num_state = *n,
                None => return loc.err("*DEPVAR is only supported with *USER MATERIAL"),
            }
        }
        for (nodes, loc) in self.elem_nodes.iter().zip(&self.elem_locs) {
            let mut idx = Vec::with_capacity(nodes.len());
            for n in nodes {
                match self.node_index.get(n) {
                    Some(&i) => idx.push(i),
                    None => return loc.err(format!("node {n} is not defined")),
                };
            }
            self.model.elements.push(idx);
        }
        for (surface, (labels, loc)) in self.model.nurbs.iter_mut().zip(&self.nurbs) {
            for n in labels {
                match self.node_index.get(n) {
                    Some(&i) => surface.nodes.push(i),
                    None => return loc.err(format!("node {n} is not defined")),
                };
            }
        }
        self.check_rotations()?;
        for (s, (&shell, loc)) in
            (self.model.sections.iter()).zip(self.shell_sections.iter().zip(&self.section_locs))
        {
            let elems = self.elem_sets.get(&s.elem_set).map(|set| &set.labels);
            let types = (elems.into_iter().flatten())
                .filter_map(|e| Some(self.model.elem_types[*self.elem_index.get(e)? as usize]));
            if types.into_iter().any(|t| t.is_shell() != shell) {
                return loc.err(match shell {
                    true => "*SHELL SECTION is only for shells, solids need *SOLID SECTION",
                    false => "*SOLID SECTION is only for solids, shells need *SHELL SECTION",
                });
            }
        }
        let nlgeom = self.model.step.as_ref().is_some_and(|s| s.nlgeom);
        for (parameter, loc) in &self.averaged {
            match (*parameter, nlgeom) {
                ("BBAR", true) => {
                    return loc.err("*ELEMENT: BBAR is for small strain; use FBAR with NLGEOM");
                }
                ("FBAR", false) => {
                    return loc.err("*ELEMENT: FBAR needs a step with NLGEOM; use BBAR without");
                }
                _ => {}
            }
        }
        let elastic =
            |m: &Material| matches!(m.law, Some(Law::Elastic { .. })) && m.plasticity.is_none();
        if nlgeom
            && self
                .model
                .materials
                .values()
                .any(|m| m.plasticity.is_some() && m.voids.is_none())
        {
            self.warn(
                "*PLASTIC with NLGEOM: elastic law and yield stress refer to the Kirchhoff stress, \
                 in Abaqus to the Cauchy stress. They differ by the elastic change of volume, for \
                 metals usually less than 1 %",
            );
        }
        if nlgeom && self.model.materials.values().any(|m| m.voids.is_some()) {
            self.warn(
                "*POROUS METAL PLASTICITY with NLGEOM: the yield stress refers to the Cauchy \
                 stress, as in Abaqus, but the elastic law to the Kirchhoff stress. They differ by \
                 the change of volume, which grows with the voids",
            );
        }
        if nlgeom && self.model.materials.values().any(elastic) {
            self.warn(
                "*ELASTIC with NLGEOM: Prisma relates the 2nd Piola-Kirchhoff stress to the \
                 Green-Lagrange strain, Abaqus the Cauchy stress to the logarithmic strain. Both \
                 allow any rotation and agree at small strain, but differ by an amount of the \
                 order of the strain (at 1 % strain, up to about 3 % in stress)",
            );
        }
        let node_sets = resolve_sets("node", &self.node_sets, &self.node_index)?;
        let elem_sets = resolve_sets("element", &self.elem_sets, &self.elem_index)?;
        for (set, loc) in &self.reaction_force_sets {
            if !node_sets.contains_key(set) {
                return loc.err(format!("node set '{set}' is not defined"));
            }
        }
        if let Some((_, loc)) = self.reaction_force_sets.first()
            && self.model.step.as_ref().is_some_and(|s| {
                matches!(
                    s.procedure,
                    StepProcedure::DynamicImplicit | StepProcedure::DynamicExplicit
                )
            })
        {
            return loc.err("*NODE PRINT RF totals are only supported for *STATIC and *SOILS");
        }
        for (s, loc) in self.model.sections.iter().zip(&self.section_locs) {
            if !elem_sets.contains_key(&s.elem_set) {
                return loc.err(format!("element set '{}' is not defined", s.elem_set));
            }
            if !self.model.materials.contains_key(&s.material) {
                return loc.err(format!("material '{}' is not defined", s.material));
            }
        }
        let nodes = |t: &Target, loc: &Loc| resolve("node", t, &self.node_index, &node_sets, loc);

        for (t, w, loc) in &self.nurbs_weights {
            let weights = nodes(t, loc)?.into_iter().map(|n| (n, *w));
            self.model.nurbs_weights.extend(weights);
        }
        let mut ratios = Vec::new();
        for (t, e, loc) in &self.void_ratio {
            let covered = nodes(t, loc)?.len();
            ratios.push((covered, *e, loc));
        }
        if let Some(&(_, e, _)) = ratios.first() {
            let all = ratios.iter().map(|r| r.0).sum::<usize>() >= self.model.coords.len();
            if let Some(r) = ratios.iter().find(|r| r.1 != e || !all) {
                return r.2.err("the void ratio must be the same for all nodes");
            }
            self.model.void_ratio = Some(e);
        }
        if let Some(contact) = &mut self.model.contact {
            for (t, axis, positive, loc) in &self.plates {
                let [node] = nodes(t, loc)?[..] else {
                    return loc.err("a plate is held by one node");
                };
                contact.plates.push(((node, *axis), *positive));
            }
        }
        if let (Some(pair), Some((names, loc))) = (&mut self.model.contact_pair, &self.pair) {
            let mut faces = [Vec::new(), Vec::new()];
            for (name, faces) in names.iter().zip(&mut faces) {
                for (t, face, loc) in &self.surfaces[name] {
                    let elems = resolve("element", t, &self.elem_index, &elem_sets, loc)?;
                    faces.extend(elems.into_iter().map(|e| (e, *face)));
                }
                if faces.is_empty() {
                    return loc.err(format!("surface '{name}' has no elements"));
                }
            }
            [pair.slave, pair.master] = faces;
        }
        for ([(a, i), (b, j)], loc) in &self.equations {
            let (a, mut b) = (nodes(a, loc)?, nodes(b, loc)?);
            if b.len() == 1 {
                b.resize(a.len(), b[0]);
            }
            if a.len() != b.len() {
                return loc.err(format!(
                    "the sets of an equation have {} and {} nodes",
                    a.len(),
                    b.len()
                ));
            }
            let ties = a.into_iter().zip(b).map(|(a, b)| ((a, *i), (b, *j)));
            self.model.ties.extend(ties);
        }

        // a step overrides the initial conditions; otherwise values must agree
        let mut fixed: BTreeMap<(u32, usize), (f64, usize)> = BTreeMap::new();
        self.constraints.sort_by_key(|c| c.step);
        let mut amplitudes = BTreeMap::new();
        let mut held = Vec::new(); // while the initial stress acts alone
        for c in &self.constraints {
            if self.geostatic.is_some() && c.step == 1 && c.value != 0.0 {
                return (c.loc)
                    .err("only zero displacements are allowed in a step with *GEOSTATIC");
            }
            for n in nodes(&c.target, &c.loc)? {
                for &comp in &c.comps {
                    let old = fixed.insert((n, comp), (c.value, c.step));
                    let old_amplitude = match &c.amplitude {
                        Some(a) => amplitudes.insert((n, comp), a.clone()),
                        None => amplitudes.remove(&(n, comp)),
                    };
                    let same = |v| v == c.value && old_amplitude == c.amplitude;
                    if c.step < 2 {
                        held.push((n, comp));
                    }
                    if old.is_some_and(|(v, s)| s == c.step && !same(v)) {
                        return c.loc.err(format!(
                            "node {}, degree of freedom {} is prescribed twice with different values",
                            self.model.node_labels[n as usize],
                            comp + 1
                        ));
                    }
                }
            }
        }
        self.model.constraint_amplitudes = amplitudes;
        self.model.constraints = fixed.iter().map(|(&(n, c), &(v, _))| (n, c, v)).collect();

        // The loads of an earlier step stay, unless they are replaced
        let mut repeated = false;
        let mut points = PointLoads::new();
        let mut gravity: Vec<Gravity> = Vec::new();
        let steps = 1 + usize::from(self.geostatic.is_some());
        for (i, loads) in self.loads[..steps].iter().enumerate() {
            let mut own = PointLoads::new();
            for (t, comp, value, loc) in &loads.points {
                for n in nodes(t, loc)? {
                    let f = own.entry((n, *comp));
                    repeated |= matches!(f, std::collections::btree_map::Entry::Occupied(_));
                    *f.or_default() += value;
                }
            }
            if loads.new_points {
                points.clear();
            }
            points.extend(own);
            // those with an amplitude replace the others
            let mut curves: BTreeMap<&String, PointLoads> = BTreeMap::new();
            let mut taken = HashSet::new();
            for (amplitude, t, comp, value, loc) in &loads.curves {
                for n in nodes(t, loc)? {
                    if loads.points.iter().any(|p| {
                        p.1 == *comp && { matches!(nodes(&p.0, &p.3), Ok(v) if v.contains(&n)) }
                    }) || !taken.insert((n, *comp))
                    {
                        return loc.err(format!(
                            "node {} already has a load in this direction",
                            self.model.node_labels[n as usize]
                        ));
                    }
                    points.remove(&(n, *comp));
                    let curve = curves.entry(amplitude).or_default();
                    curve.insert((n, *comp), *value);
                }
            }
            if let Some(step) = &mut self.model.step {
                let curve = |(name, loads): (&String, PointLoads)| LoadCurve {
                    amplitude: name.clone(),
                    loads: loads.into_iter().map(|((n, c), f)| (n, c, f)).collect(),
                };
                step.load_curves.extend(curves.into_iter().map(curve));
            }

            let mut own = Vec::new();
            for (t, acceleration, loc) in &loads.gravity {
                own.push(Gravity {
                    elements: resolve("element", t, &self.elem_index, &elem_sets, loc)?,
                    acceleration: *acceleration,
                });
            }
            if loads.new_gravity {
                gravity.clear();
            }
            let replaced: HashSet<u32> = own.iter().flat_map(|g| g.elements.clone()).collect();
            for g in &mut gravity {
                g.elements.retain(|e| !replaced.contains(e));
            }
            gravity.retain(|g| !g.elements.is_empty());
            gravity.extend(own);

            let point_loads = points.iter().map(|(&(n, c), &f)| (n, c, f)).collect();
            if i + 1 < steps {
                held.sort_unstable();
                held.dedup();
                self.model.geostatic = Some(Geostatic {
                    point_loads,
                    gravity: gravity.clone(),
                    fixed: std::mem::take(&mut held),
                });
            } else if let Some(step) = &mut self.model.step {
                step.point_loads = point_loads;
                step.gravity = gravity.clone();
            }
        }
        for (t, stress, loc) in &self.initial_stress {
            self.model.initial_stress.push(InitialStress {
                elements: resolve("element", t, &self.elem_index, &elem_sets, loc)?,
                stress: *stress,
            });
        }
        if repeated {
            self.warn("*CLOAD: some nodes are loaded more than once; the forces are added");
        }
        self.model.node_sets = node_sets;
        self.model.reaction_force_sets = self
            .reaction_force_sets
            .into_iter()
            .map(|(set, _)| set)
            .collect();
        self.model.elem_sets = elem_sets;
        Ok(self.model)
    }
}

/// First, last and increment of `GENERATE`.
fn generate(l: &Line, v: &[u32]) -> Result<impl Iterator<Item = u32> + use<>> {
    let (first, last, inc) = match v[..] {
        [a, b] => (a, b, 1),
        [a, b, c] => (a, b, c),
        _ => return l.loc.err("GENERATE needs first, last and increment"),
    };
    if last < first || !(last - first).is_multiple_of(inc) {
        return l.loc.err(format!(
            "cannot get from {first} to {last} in steps of {inc}"
        ));
    }
    Ok((first..=last).step_by(inc as usize))
}

/// `OP=NEW`; `OP=MOD` is the default.
fn op_is_new(b: &Block) -> Result<bool> {
    match b.get("OP")?.as_deref() {
        None | Some("MOD") => Ok(false),
        Some("NEW") => Ok(true),
        Some(v) => b.err(format!("OP={v} is not supported")),
    }
}

/// Numbers are labels, everything else is a set name.
fn target(l: &Line, s: &str) -> Result<Target> {
    if s.is_empty() {
        l.loc.err("a label or set name is required")
    } else if s.bytes().all(|c| c.is_ascii_digit()) {
        Ok(Target::Label(l.label(s)?))
    } else {
        Ok(Target::Set(name(s)))
    }
}

fn extend_set(sets: &mut LabelSets, name: String, labels: Vec<u32>, loc: &Loc) {
    sets.entry(name)
        .or_insert_with(|| LabelSet {
            labels: Vec::new(),
            loc: loc.clone(),
        })
        .labels
        .extend(labels);
}

/// Data lines of `*NSET` / `*ELSET`. Repeated definitions extend the set.
fn read_set(b: &Block, key: &str, sets: &mut LabelSets) -> Result<()> {
    let set = b.require(key)?;
    let mut labels = Vec::new();
    for l in &b.data {
        if b.has("GENERATE") {
            let f = l.fields(3)?;
            let v = f.iter().map(|s| l.label(s)).collect::<Result<Vec<_>>>()?;
            labels.extend(generate(l, &v)?);
            continue;
        }
        for s in l.fields(16)? {
            match target(l, s)? {
                Target::Label(n) => labels.push(n),
                Target::Set(n) => match sets.get(&n) {
                    Some(s) => labels.extend(&s.labels),
                    None => return l.loc.err(format!("set '{n}' is not defined yet")),
                },
                Target::All => unreachable!(),
            }
        }
    }
    extend_set(sets, set, labels, &b.loc);
    Ok(())
}

fn resolve_sets(
    what: &str,
    sets: &LabelSets,
    index: &HashMap<u32, u32>,
) -> Result<BTreeMap<String, Vec<u32>>> {
    let mut out = BTreeMap::new();
    for (name, set) in sets {
        let mut v = Vec::with_capacity(set.labels.len());
        for l in &set.labels {
            match index.get(l) {
                Some(&i) => v.push(i),
                None => {
                    return set
                        .loc
                        .err(format!("set '{name}': {what} {l} is not defined"));
                }
            }
        }
        v.sort_unstable();
        v.dedup();
        out.insert(name.clone(), v);
    }
    Ok(out)
}

fn resolve(
    what: &str,
    target: &Target,
    index: &HashMap<u32, u32>,
    sets: &BTreeMap<String, Vec<u32>>,
    loc: &Loc,
) -> Result<Vec<u32>> {
    match target {
        Target::All => Ok((0..index.len() as u32).collect()),
        Target::Label(n) => match index.get(n) {
            Some(&i) => Ok(vec![i]),
            None => loc.err(format!("{what} {n} is not defined")),
        },
        Target::Set(s) => match sets.get(s) {
            Some(v) => Ok(v.clone()),
            None => loc.err(format!("{what} set '{s}' is not defined")),
        },
    }
}
