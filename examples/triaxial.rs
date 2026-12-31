//! Two laboratory tests on soil, compared with their exact solutions: the triaxial test, undrained
//! or drained, and the oedometer test, with one of four materials:
//!
//! | | | |
//! |---|---|---|
//! | `--mcc` (default) | [`ModifiedCamClay`] | clay that hardens and softens with its volume, up to the critical state |
//! | `--casm` | [`Casm`] | clay and sand: as Modified Cam Clay, with a yield surface of any shape |
//! | `--mohr-coulomb` | [`MohrCoulomb`] | linear elastic until the soil fails |
//! | `--hardening-soil` | [`HardeningSoil`] | yields from the start, stiffer the higher the stress, fails as Mohr-Coulomb |
//!
//! # Triaxial test
//!
//! A cylinder of saturated soil, 38 mm wide and 76 mm high, stands in a cell under the pressure
//! `p0` and is compressed from above. The model is a quarter of a section, axisymmetric. With smooth
//! ends all points do the same, and there is a closed form. `--rough` keeps the ends from sliding,
//! as plates without lubrication do. The sample then bulges, and the exact solution is only a
//! reference.
//!
//! ## Undrained: `--undrained` (default)
//!
//! No water can leave, as in a fast test. The volume therefore stays the same, and the soil can only
//! change its effective pressure `p` by shifting load to the water, whose pressure is
//! `u = p0 + q / 3 - p`. The water is incompressible unless `--bulk-modulus` is given.
//!
//! **Modified Cam Clay.** Normally consolidated clay wants to contract, so the water takes over
//! and `p` falls; strongly overconsolidated clay wants to dilate, and sucks at the water. All end
//! at the critical state `q = M p`. With `Lambda = 1 - kappa / lambda` and the ratio `eta = q / p`:
//!
//! ```text
//! until yield    p = p0,   q = 3 G eps,   up to  eta0 = M sqrt(OCR - 1)
//! stress path    p = p0 ((M^2 + eta0^2) / (M^2 + eta^2))^Lambda
//! strain         eps = eta0 p0 / (3 G) + [P(x) + E(x)] from eta0 to eta
//!                P = kappa* Lambda / M (ln|(M + x) / (M - x)| - 2 atan(x / M))
//!                E = kappa* K / (3 G) (x - 2 Lambda (x - M atan(x / M)))
//! strength       q = M p0 (OCR / 2)^Lambda,   su = q / 2
//! ```
//!
//! **CASM** ends at the critical state too, and takes the path
//!
//! ```text
//! until yield    p = p0,   up to  eta0 = M (ln(OCR) / ln(r))^(1/n)
//! stress path    p = p0 (OCR / r^((eta / M)^n))^Lambda
//! strength       q = M p0 (OCR / r)^Lambda
//! ```
//!
//! The strain has no closed form: the exact solution is that of the equations of the law at a point, integrated in very
//! small steps. Loose soil has a peak of `q` and then softens; loose sand, with a large `r`, loses most of its strength.
//!
//! **Mohr-Coulomb.** `p` does not change until the soil fails at `q = M p + k`, with the constants
//!
//! ```text
//! M = 6 sin(phi) / (3 - sin(phi)),   k = 6 c cos(phi) / (3 - sin(phi)),   N = 6 sin(psi) / (3 - sin(psi))
//! until failure  p = p0,   q = 3 G eps
//! after it       d p / d eps = N / (M N / (3 G) + 1 / K),   q = M p + k
//! ```
//!
//! * **Without dilation**, `psi = 0`, `p` stays, and `q = M p0 + k` is the strength. This is too high for
//!   soft clay, as the law does not know that such soil wants to contract: with the defaults of both
//!   materials, which have about the same `M`, it is 98.4 kPa instead of 57.4.
//! * **With dilation** there is no strength at all: `p` and `q` grow without end, as the water has to take
//!   more and more tension.
//!
//! **Hardening soil** yields long before it fails, and its cap makes it contract, so `p` falls as in
//! Cam Clay until the soil fails at the same line as Mohr-Coulomb. With the defaults `q` ends at 82.4 kPa,
//! between the two. There is no closed form: the exact solution is that of the equations of the law at a
//! point, integrated in very small steps.
//!
//! The sample counts as taken from the ground, where it was normally consolidated with `--k0` under the
//! largest cell pressure times the OCR. So the shear strain of that time is in its history, and with OCR 1
//! the first part of the test is elastic.
//!
//! ## Drained: `--drained`
//!
//! The test is slow enough for the water to leave without pressure, so the soil carries all and
//! changes its volume. The cell pressure stays, so `q = 3 (p - p0)`, whatever the material.
//!
//! **Modified Cam Clay** ends at the critical state again, at `q = 3 M p0 / (3 - M)`, which does not depend on the
//! OCR. Normally consolidated clay contracts all the way and needs a large strain to get there; strongly
//! overconsolidated clay goes above that, dilates and softens. With `M < 3`:
//!
//! ```text
//! pressure       p = p0 / (1 - eta / 3)
//! volume lost    eps_v = kappa* ln(p / p0) + (lambda* - kappa*) ln(pc / (OCR p0)),   pc = p (1 + eta^2 / M^2)
//! strain         eps = eps_v / 3 + kappa* K / G ln(p / p0) + (lambda* - kappa*) [S(x)] from eta0 to eta
//!                S = 6 ln(3 - x) / (9 - M^2) - ln|M - x| / (3 - M) - ln(M + x) / (3 + M)
//!                    + (ln|(M + x) / (M - x)| - 2 atan(x / M)) / M
//! ```
//!
//! where the last term of both begins when the clay yields, at `eta0`.
//!
//! **CASM** ends at the same `q` as Modified Cam Clay. The exact solution is integrated.
//!
//! **Mohr-Coulomb** is elastic, `q = E eps`, until it fails at `q = 3 (M p0 + k) / (3 - M)`. Then `q` stays, and
//! the volume grows by `N / (1 - N / 3)` per strain.
//!
//! **Hardening soil** follows a hyperbola to the same `q`. `E50` is the secant stiffness at half of it, of the cone
//! alone; the cap adds some strain.
//!
//! # Water
//!
//! The sample has the water of [`PoreWater`] in all tests, and its pressure is always among the results, in
//! excess of that before the test.
//!
//! * **`--permeability <m/s>`** makes the time count: with `--drained` and in the oedometer test the water
//!   leaves through the two ends of the sample, at zero pressure, while the test takes the time of `--duration` or
//!   `--stage-duration`. Only the permeability times the duration matters. If it is large the
//!   test is drained, if it is small nearly undrained. The exact solutions remain those for full drainage, as a
//!   reference. Without this option `--drained` and the oedometer test let the water out of every point
//!   at once. With `--undrained` the ends are closed, and water only moves within the sample, which
//!   makes a difference with `--rough`.
//! * **`--bulk-modulus <kPa>`** makes the water compressible. Real water has about 2.2e6, which hardly
//!   matters; a little air in it makes that much lower. Then the undrained test changes the volume, by
//!   `n u / Kw` with the porosity `n = e0 / (1 + e0)`. The exact solution includes this: in closed form for
//!   Mohr-Coulomb, and by integrating the equations of the law in very small steps for the others.
//!
//! # Loading path from a file: `--path <file>`
//!
//! Instead of a constant cell pressure, a path of the total stress in the plane of `p` and `q`, with
//! smooth ends. The first line of the file is the stress at the start, and each other line a segment:
//!
//! ```text
//! 100, 0                 # p, q in kPa
//! 200, 0, 20             # p, q, steps, days: straight to this stress
//! 200, 100, 40
//! strain, 20, 3, 60      # percent, dq/dp, steps, days: by this axial strain, in this direction
//! ```
//!
//! Steps are 20 and days 1 if not given; the days count only with `--permeability`. `dq/dp` is 3 for a constant
//! cell pressure and `inf` for a constant `p`.
//!
//! * **Pressures:** `p + 2 q / 3` on the top and `p - q / 3` on the side. `--undrained`, the pressure of the
//!   soil itself follows from the test. A segment without change of the stress lets the water drain.
//! * **Failure:** no stress beyond the strength has a solution. The test stops there and keeps its results.
//!   A segment with `strain` goes on, also through a peak: a plate moves the top, and the side pressure
//!   follows the axial one so that the stress keeps the direction.
//! * **Exact solution:** the equations of the law at a point, integrated in very small steps.
//!
//! Examples are in `examples/paths`. The results are in `output/triaxial/path`.
//!
//! # Oedometer test
//!
//! A disc of soil, 50 mm wide and 20 mm high, in a stiff ring is loaded from above in stages, each long
//! enough for the water to leave.
//!
//! **Modified Cam Clay.** Clay loaded for the first time follows the line `e = e0 - lambda ln(s / s0)`
//! with the vertical pressure `s`, at a constant ratio `K0` of the horizontal to the vertical pressure. This ratio
//! is not a parameter but follows from the law. Unloading and reloading are elastic, with
//! `d q / d p = 2 G / K`, along `kappa` over `ln p`. `K0` rises then, because the horizontal pressure stays
//! locked in.
//!
//! **CASM** does the same, but `K0` in first loading is a parameter, `--k0`, which gives the flow rule. That of the
//! original model, `--rowe`, has `K0 = 1` for usual parameters, and then no unique deformation, so it is only for the
//! triaxial test.
//!
//! **Mohr-Coulomb.** The settlement is linear in the pressure, with the stiffness
//! `E (1 - nu) / ((1 + nu) (1 - 2 nu))`, and the sample rises by the same amount when it is unloaded: `K0 = nu / (1 - nu)`.
//! Only where that would exceed the strength, for a small `nu`, soil yields sideways, and in unloading
//! too if the horizontal pressure stays locked in. The exact solution covers both.
//!
//! **Hardening soil** starts normally consolidated, with `--k0`. `Eoed` is the stiffness at the pressure `--pref`, and
//! grows with the power `m` of the pressure. Unloading and reloading follow `Eur`.
//!
//! # Accuracy
//!
//! * **Modified Cam Clay and CASM** integrate the stress path of the triaxial test and both lines of the oedometer
//!   test without an error of the step size. Errors of first order remain in the strain of the triaxial
//!   test once the soil yields, and in an oedometer increment that begins below the largest pressure of
//!   the past and ends above it. With the default pressures an increment ends there.
//! * **CASM** softens after the peak of the undrained test on loose soil. The even state is not the only solution any more
//!   then, and the mesh leaves it: hardly with the default clay, where `p` is off by 0.4 kPa at most, but by a lot for loose
//!   sand, and for very loose sand the run stops soon after the peak. With `--rowe` normally consolidated soil has
//!   no unique solution from the start, and runs stop; see [`prisma::materials::casm`].
//! * **Mohr-Coulomb** is exact for increments of any size. But where it fails here, the radial and the hoop stress
//!   are equal, so the stress is on an edge of the yield surface and can only move along it, and `K` is almost
//!   singular. Elements with reduced integration then deform without resistance: runs stop or leave the exact
//!   solution. So the default is `q8` with full integration, which does not lock in these even
//!   states. The triaxial test still takes many iterations and some halved increments. With a large friction angle
//!   and no dilation it can end slightly below the exact strength, 0.2 % for 35 degrees, drained.
//! * **Hardening soil** has errors of first order in the size of the increments, and fails on an edge as
//!   Mohr-Coulomb does. In the undrained test without dilation the even state is not the only solution any more
//!   once the soil has failed: with 4 cells `q` falls by 1.7 % from there, with 2 or 1 it stays on the exact
//!   solution. So 2 cells are the default.
//!
//! # Running
//!
//! `cargo run --release --example triaxial -- [--mcc | --casm | --mohr-coulomb | --hardening-soil] [options]`.
//! Options of another material are an error.
//!
//! | option | | default |
//! |---|---|---|
//! | `--triaxial`, `--oedometer` | only this test | both |
//! | `--cells <n>` | over the radius | 4, hardening soil 2 |
//! | `--poisson <nu>` | hardening soil: for unloading and reloading | 0.3, hardening soil 0.2 |
//! | `--void-ratio <e0>` | at the start; with Mohr-Coulomb and hardening soil it only turns the settlement into a void ratio and gives the porosity | 1 |
//! | `--shape <name>` | `q8`, `q9`, `t6`; append `r` for reduced integration (not `t6`) | `q8r`, Mohr-Coulomb and hardening soil `q8` |
//! | `--out <folder>` | for all results | `output/triaxial` |
//! | `--e <file>` | only export the test as an input file for `prisma --i <file>`, see below | |
//! | `--f32`, `--f64`, `--cpu` | assemble on the GPU in this precision, or on the CPU in f64 | GPU, f64 if it can |
//! | **water** | | |
//! | `--permeability <m/s>` | hydraulic conductivity; clay below about 1e-9 | time plays no part |
//! | `--duration <days>` | of the triaxial test, at a constant rate; needs `--permeability` | 1 |
//! | `--stage-duration <days>` | from each pressure of the oedometer test to the next; needs `--permeability` | 1 |
//! | `--bulk-modulus <kPa>` | of the water; about 2.2e6, much less with air in it | incompressible |
//! | **Modified Cam Clay and CASM** | | |
//! | `--m <M>` | `q / p` at the critical state | 1 |
//! | `--lambda`, `--kappa` | slopes of the void ratio over `ln p`, first loading and unloading | 0.2, 0.04 |
//! | `--ocr <OCR>` | largest pressure of the past over `p0`, triaxial test; also hardening soil | 1 |
//! | **CASM** | | |
//! | `--n <n>` | stress state coefficient, from 1: the shape of the yield surface | 4.5 |
//! | `--r <r>` | spacing ratio, more than 1: `pc / p` at the critical state | 2.7 |
//! | `--k0 <K0>` | of normally consolidated soil, less than 1: the general flow rule is fitted to it | 1 - sin(phi) |
//! | `--rowe` | flow rule of Rowe, of the original model, instead of `--k0`; only with `--triaxial` or `--path`, for an OCR from about 1.5 | |
//! | `--state-parameter <xi>` | void ratio less that at the critical state, triaxial test; negative is dense. Instead of `--ocr` | |
//! | **Mohr-Coulomb and hardening soil** | | |
//! | `--friction <deg>` | friction angle `phi` | 25 |
//! | `--dilatancy <deg>` | dilatancy angle `psi`, up to the friction angle; also `--dilation` | 0 |
//! | `--cohesion <kPa>` | | 0 |
//! | `--young <kPa>` | Mohr-Coulomb only: Young's modulus; the default is that of the default clay at 100 kPa | 6000 |
//! | **hardening soil** | | |
//! | `--e50 <kPa>` | secant stiffness at half the strength in the drained triaxial test at the cell pressure `pref` | 6000 |
//! | `--eoed <kPa>` | tangent stiffness in the oedometer test at the vertical pressure `pref` | `E50` |
//! | `--eur <kPa>` | Young's modulus for unloading and reloading at `pref` | 3 `E50` |
//! | `--power <m>`, `--pref <kPa>` | dependence of the stiffness on the pressure | 0.5, 100 |
//! | `--k0 <K0>` | of normally consolidated soil | 1 - sin(phi) |
//! | `--failure-ratio <Rf>` | strength over the asymptote of the hyperbola | 0.9 |
//! | **triaxial test** | | |
//! | `--undrained`, `--drained` | whether the water stays in the sample; the oedometer test is always drained | undrained |
//! | `--path <file>` | loading path, see above; not with the other options of both tests | constant cell pressure |
//! | `--cell-pressure <kPa>` | effective pressure `p0` at the start | 100 |
//! | `--strain <%>` | axial strain at the end | 20 |
//! | `--steps <n>` | increments, small at first | 100 |
//! | `--rough` | ends cannot slide | smooth |
//! | **oedometer test** | | |
//! | `--pressures <a,b,...>` | vertical pressures in kPa; the first is that of the start, where clay is normally consolidated | 50,400,100,1600 |
//! | `--stage-steps <n>` | increments from each pressure to the next | 10 |
//!
//! Strains are small in the sense of the theory: the area of the sample is not corrected for its
//! shape, as laboratories do.
//!
//! `K` is unsymmetric, and at failure almost singular, so the linear systems are solved with GMRES and a
//! complete LU on the CPU.
//!
//! # Input files
//!
//! `--e soil.inp` writes the test as an input file instead of running it, with its increments. As a file holds
//! one test, both tests become `soil_triaxial.inp` and `soil_oedometer.inp`; with `--triaxial`, `--oedometer`
//! or `--path` there is one file with the given name. The program stops with an error where the soil has
//! no solution, for example at the end of a path beyond the strength. Segments of a path with `strain` cannot be
//! exported, because their side pressure is a result.
//!
//! # Results
//!
//! In `output/triaxial/triaxial` and `output/triaxial/oedometer`: `triaxial.csv` and
//! `oedometer.csv` with the exact solution, and the state after each increment as
//! `step_*.vtk`. Open `steps.vtk.series` in ParaView; its time is the axial strain in percent, and the
//! number of the increment. The fields are those of the example `consolidation`, with
//! the pressure of the water in `pressure` (nodes) and `pore_pressure` (elements), and
//! `preconsolidation_pressure`, the size `pc` of the yield surface, or of the cap, `plastic_shear_strain`, or
//! `equivalent_plastic_strain`.
//!
//! All three CSV files, also `path.csv`, have these columns, each followed by its exact solution, `p_exact` and so on:
//!
//! | | |
//! |---|---|
//! | `p_kpa`, `q_kpa` | mean effective pressure, and axial minus radial pressure; averages of the sample |
//! | `ea_percent`, `ev_percent` | axial strain, and volume lost; positive in compression |
//! | `pc_kpa` | preconsolidation pressure, the size of the yield surface or of the cap; empty for Mohr-Coulomb |
//!
//! `q` becomes negative in the oedometer test when it is unloaded: the ring keeps the horizontal pressure, so
//! `K0` rises above 1. In the undrained triaxial test `q` stays positive.
//!
//! `python3 scripts/plot/triaxial_csv.py <files>` plots them against each other.
//! `python3 scripts/plot/triaxial.py [--mcc | --casm | --mohr-coulomb | --hardening-soil]` runs both tests and plots them against the exact
//! solutions.

#[path = "common/amg_pcg.rs"]
mod amg_pcg;
#[path = "common/export.rs"]
mod export;
#[path = "common/host.rs"]
mod host;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/precision.rs"]
mod precision;
#[path = "common/series.rs"]
mod series;
#[path = "common/stress_path.rs"]
mod stress_path;

use amg_pcg::Solver;
use prisma::elements::pore_water::{begin_step, idle_dofs, pressure_dof};
use prisma::elements::{
    Integration, PoreWater, PoreWaterParameters, PoreWaterPlugin, Shape, Solid, SolidPlugin,
    StressState,
};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{
    Casm, CasmFlow, CasmParameters, HardeningSoil, HardeningSoilParameters, ModifiedCamClay,
    ModifiedCamClayParameters, MohrCoulomb, MohrCoulombParameters,
};
use prisma::model::{
    Amplitude, ElementType, Geostatic, Increments, InitialStress, LoadCurve, Material, Plasticity,
    Step, StepProcedure, StressField,
};
use prisma::newton::{Criterion, NewtonStats};
use prisma::statics::{Statics, StaticsOptions};
use prisma::*;
use series::Series;
use std::f64::consts::PI;
use std::ops::Range;
use std::time::Instant;
use stress_path::{Control, Drive, Hardening, Law, Reference, StressPath, side_axial};

/// Radius and half of the height of the triaxial sample, m.
const CYLINDER: [f64; 2] = [0.019, 0.038];
/// Radius and height of the oedometer sample, m.
const DISC: [f64; 2] = [0.025, 0.020];
/// Weight of water, kN/m3, and seconds in a day.
const WATER: f64 = 9.81;
const DAY: f64 = 86400.0;
/// m/s, where no time passes, so that it makes no difference.
const ANY_PERMEABILITY: f64 = 1e-9;
/// An increment is halved at most this often.
const MAX_CUTS: usize = 8;

/// The materials.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    CamClay,
    Casm,
    MohrCoulomb,
    HardeningSoil,
}

impl Kind {
    const ALL: [Self; 4] = [
        Self::CamClay,
        Self::Casm,
        Self::MohrCoulomb,
        Self::HardeningSoil,
    ];
    fn option(self) -> &'static str {
        match self {
            Self::CamClay => "--mcc",
            Self::Casm => "--casm",
            Self::MohrCoulomb => "--mohr-coulomb",
            Self::HardeningSoil => "--hardening-soil",
        }
    }
    fn from_args() -> Result<Self> {
        let mut given = Self::ALL.into_iter().filter(|k| flag(k.option()));
        let kind = given.next().unwrap_or(Self::CamClay);
        match given.next() {
            None => Ok(kind),
            Some(_) => Err(Error::Input(
                "choose one of --mcc, --casm, --mohr-coulomb and --hardening-soil".into(),
            )),
        }
    }
}

/// Options with a value for all materials.
const VALUES: [&str; 15] = [
    "--e",
    "--path",
    "--permeability",
    "--duration",
    "--stage-duration",
    "--bulk-modulus",
    "--poisson",
    "--void-ratio",
    "--shape",
    "--out",
    "--cell-pressure",
    "--strain",
    "--steps",
    "--pressures",
    "--stage-steps",
];
/// Options with a value for some materials.
const MATERIAL_VALUES: [(&str, &[Kind]); 19] = [
    ("--m", &[Kind::CamClay, Kind::Casm]),
    ("--lambda", &[Kind::CamClay, Kind::Casm]),
    ("--kappa", &[Kind::CamClay, Kind::Casm]),
    ("--ocr", &[Kind::CamClay, Kind::Casm, Kind::HardeningSoil]),
    ("--n", &[Kind::Casm]),
    ("--r", &[Kind::Casm]),
    ("--state-parameter", &[Kind::Casm]),
    ("--friction", &[Kind::MohrCoulomb, Kind::HardeningSoil]),
    ("--dilatancy", &[Kind::MohrCoulomb, Kind::HardeningSoil]),
    ("--dilation", &[Kind::MohrCoulomb, Kind::HardeningSoil]),
    ("--cohesion", &[Kind::MohrCoulomb, Kind::HardeningSoil]),
    ("--young", &[Kind::MohrCoulomb]),
    ("--e50", &[Kind::HardeningSoil]),
    ("--eoed", &[Kind::HardeningSoil]),
    ("--eur", &[Kind::HardeningSoil]),
    ("--power", &[Kind::HardeningSoil]),
    ("--pref", &[Kind::HardeningSoil]),
    ("--k0", &[Kind::Casm, Kind::HardeningSoil]),
    ("--failure-ratio", &[Kind::HardeningSoil]),
];
const FLAGS: [&str; 11] = [
    "--casm",
    "--rowe",
    "--undrained",
    "--drained",
    "--mcc",
    "--mohr-coulomb",
    "--hardening-soil",
    "--triaxial",
    "--oedometer",
    "--rough",
    "--cpu",
];

/// The GPU and the precision of the assembly there, or the CPU.
type Gpu<'a> = Option<(&'a GpuContext, Precision)>;

fn flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}
fn text(name: &str) -> Option<String> {
    let mut args = std::env::args().skip_while(|a| a != name);
    args.next()?;
    Some(args.next().unwrap_or_default())
}
fn option(name: &str, default: f64) -> Result<f64> {
    let Some(v) = text(name) else {
        return Ok(default);
    };
    let value = v.parse().ok().filter(|v: &f64| *v > 0.0 && v.is_finite());
    value.ok_or_else(|| Error::Input(format!("{name} needs a positive number")))
}
/// The same for a value that may be zero, as it is by default.
fn from_zero(name: &str) -> Result<f64> {
    let Some(v) = text(name) else {
        return Ok(0.0);
    };
    let value = v.parse().ok().filter(|v: &f64| *v >= 0.0 && v.is_finite());
    value.ok_or_else(|| Error::Input(format!("{name} needs a number from 0")))
}
fn count(name: &str, default: usize) -> Result<usize> {
    let n = text(name).map_or(Ok(default), |v| v.parse());
    (n.ok().filter(|&n| n > 0))
        .ok_or_else(|| Error::Input(format!("{name} needs a positive whole number")))
}
/// The number of cells. Fails for options that do not exist, or not for this material.
fn cells(kind: Kind) -> Result<usize> {
    let mut cells = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let name = a.as_str();
        let owners = MATERIAL_VALUES.iter().find(|(option, _)| *option == name);
        if name == "--cells" {
            cells = Some(mesh_args::count(name, &mut args).map_err(Error::Input)?);
        } else if let Some((_, owners)) = owners {
            if !owners.contains(&kind) {
                let of: Vec<_> = owners.iter().map(|k| k.option()).collect();
                let e = format!("{name} is an option of {}", of.join(" and "));
                return Err(Error::Input(e));
            }
            args.next();
        } else if VALUES.contains(&name) {
            args.next();
        } else if !FLAGS.contains(&name) && !precision::FLAGS.contains(&name) {
            return Err(Error::Input(mesh_args::unknown(name, "--cells <n>")));
        }
    }
    // see Accuracy above
    let usual = if kind == Kind::HardeningSoil { 2 } else { 4 };
    Ok(cells.unwrap_or(usual))
}
fn element(soil: &Soil) -> Result<Solid> {
    // see Accuracy above
    let default = match soil {
        Soil::CamClay(_) | Soil::Casm(_) => "q8r",
        Soil::MohrCoulomb { .. } | Soil::HardeningSoil(_) => "q8",
    };
    let name = text("--shape").unwrap_or(default.into()).to_lowercase();
    let (shape, reduced) = match name.as_str() {
        "q8" => (Shape::Q8, false),
        "q8r" => (Shape::Q8, true),
        "t6" => (Shape::T6, false),
        "q9" => (Shape::Q9, false),
        "q9r" => (Shape::Q9, true),
        _ => {
            let e = format!("--shape: '{name}' is not q8, q8r, q9, q9r or t6");
            return Err(Error::Input(e));
        }
    };
    let e = match soil {
        Soil::CamClay(_) => Solid::new(shape, ModifiedCamClay),
        Soil::Casm(_) => Solid::new(shape, Casm),
        Soil::MohrCoulomb { .. } => Solid::new(shape, MohrCoulomb),
        Soil::HardeningSoil(_) => Solid::new(shape, HardeningSoil),
    };
    let e = e.axisymmetric()?;
    if reduced { e.reduced() } else { Ok(e) }
}
fn cannot_write(e: std::io::Error) -> Error {
    Error::Input(format!("cannot write the result: {e}"))
}

// ---------------------------------------------------------------------- water ---

/// Where the water in the pores can go.
#[derive(Clone, Copy, PartialEq)]
enum Drainage {
    /// Nowhere.
    Closed,
    /// Out of every point at once, so its pressure is zero.
    Free,
    /// Out of the two ends of the sample, which takes time.
    Ends,
}

/// The hydraulic properties.
#[derive(Clone, Copy)]
struct Water {
    /// m/s, if time plays a part.
    permeability: Option<f64>,
    /// kPa, infinite by default.
    bulk_modulus: f64,
    porosity: f64,
}

impl Water {
    fn from_args() -> Result<Self> {
        let permeability = match flag("--permeability") {
            true => Some(option("--permeability", 0.0)?),
            false => None,
        };
        if permeability.is_none() {
            for o in ["--duration", "--stage-duration"] {
                if flag(o) {
                    return Err(Error::Input(format!("{o} needs --permeability")));
                }
            }
        }
        let e0 = option("--void-ratio", 1.0)?;
        Ok(Self {
            permeability,
            bulk_modulus: option("--bulk-modulus", f64::INFINITY)?,
            porosity: e0 / (1.0 + e0),
        })
    }
    /// Volume of water, relative to that of the sample, that a pressure of 1 kPa takes away.
    fn storage(&self) -> f64 {
        self.porosity / self.bulk_modulus
    }
    /// Drainage of a test in which water may leave.
    fn drained(&self) -> Drainage {
        match self.permeability {
            Some(_) => Drainage::Ends,
            None => Drainage::Free,
        }
    }
    fn apply(&self, data: &mut GlobalData, elems: Range<usize>) -> Result<()> {
        // without a permeability no time passes, and any value does
        PoreWaterParameters::new(self.permeability.unwrap_or(ANY_PERMEABILITY), WATER)
            .compressible(self.bulk_modulus, self.porosity)?
            .apply(data, elems)
    }
    /// `days` is the duration of the test.
    fn print(&self, drainage: Drainage, days: f64, stage: &str) {
        println!(
            "water     : {}",
            match drainage {
                Drainage::Closed => "cannot leave",
                Drainage::Free => "leaves without pressure",
                Drainage::Ends => "leaves through both ends",
            }
        );
        if let Some(k) = self.permeability {
            println!("            permeability {k:.2e} m/s, {days} days {stage}");
        }
        if self.bulk_modulus.is_finite() && drainage != Drainage::Free {
            println!(
                "            bulk modulus {:.3e} kPa, porosity {:.4}",
                self.bulk_modulus, self.porosity
            );
        }
    }
}

// ---------------------------------------------------------------------- soils ---

/// Coefficient of the general flow rule of CASM, 0 for that of Rowe.
fn coefficient(c: &CasmParameters) -> f64 {
    (c.flow_coefficient().expect("checked when it was read")).unwrap_or(0.0)
}

/// The material and its parameters.
enum Soil {
    CamClay(ModifiedCamClayParameters),
    Casm(CasmParameters),
    MohrCoulomb {
        strength: MohrCoulombParameters,
        young: f64,
        poisson: f64,
    },
    HardeningSoil(HardeningSoilParameters),
}

impl Soil {
    fn from_args(kind: Kind) -> Result<Self> {
        if kind == Kind::CamClay {
            return Ok(Self::CamClay(ModifiedCamClayParameters {
                m: option("--m", 1.0)?,
                lambda: option("--lambda", 0.2)?,
                kappa: option("--kappa", 0.04)?,
                void_ratio: option("--void-ratio", 1.0)?,
                poisson: option("--poisson", 0.3)?,
            }));
        }
        if kind == Kind::Casm {
            let soil = CasmParameters {
                poisson: option("--poisson", 0.3)?,
                ..CasmParameters::new(
                    option("--m", 1.0)?,
                    option("--lambda", 0.2)?,
                    option("--kappa", 0.04)?,
                    option("--void-ratio", 1.0)?,
                    option("--n", 4.5)?,
                    option("--r", 2.7)?,
                )
            };
            let flow = match (flag("--rowe"), flag("--k0")) {
                (true, true) => {
                    return Err(Error::Input("choose one of --rowe and --k0".into()));
                }
                (true, false) => CasmFlow::Rowe,
                (false, true) => CasmFlow::K0(option("--k0", 1.0)?),
                (false, false) => soil.flow,
            };
            let soil = CasmParameters { flow, ..soil };
            soil.flow_coefficient()?; // checks the parameters
            return Ok(Self::Casm(soil));
        }
        let dilatancy = match text("--dilatancy") {
            Some(_) => "--dilatancy",
            None => "--dilation",
        };
        let strength = MohrCoulombParameters {
            cohesion: from_zero("--cohesion")?,
            friction_angle: option("--friction", 25.0)?,
            dilation_angle: from_zero(dilatancy)?,
        };
        if kind == Kind::HardeningSoil {
            let usual = HardeningSoilParameters::new(
                strength.cohesion,
                strength.friction_angle,
                strength.dilation_angle,
                option("--e50", 6000.0)?,
            );
            let soil = HardeningSoilParameters {
                eoed: option("--eoed", usual.eoed)?,
                eur: option("--eur", usual.eur)?,
                poisson_ur: option("--poisson", usual.poisson_ur)?,
                power: match text("--power") {
                    Some(_) => from_zero("--power")?,
                    None => usual.power,
                },
                reference_pressure: option("--pref", usual.reference_pressure)?,
                k0_nc: option("--k0", usual.k0_nc)?,
                failure_ratio: match text("--failure-ratio") {
                    Some(_) => from_zero("--failure-ratio")?,
                    None => usual.failure_ratio,
                },
                ..usual
            };
            soil.cap()?; // checks the parameters
            return Ok(Self::HardeningSoil(soil));
        }
        let poisson = option("--poisson", 0.3)?;
        if poisson >= 0.5 {
            return Err(Error::Input("--poisson has to be less than 0.5".into()));
        }
        Ok(Self::MohrCoulomb {
            strength,
            young: option("--young", 6000.0)?,
            poisson,
        })
    }
    /// The lines of failure of soil with a friction angle.
    fn lines(&self) -> Option<[Line; 2]> {
        let (cohesion, friction_angle, dilation_angle) = match self {
            Self::CamClay(_) | Self::Casm(_) => return None,
            Self::MohrCoulomb { strength: s, .. } => {
                (s.cohesion, s.friction_angle, s.dilation_angle)
            }
            Self::HardeningSoil(s) => (s.cohesion, s.friction_angle, s.dilation_angle),
        };
        let strength = MohrCoulombParameters {
            cohesion,
            friction_angle,
            dilation_angle,
        };
        Some([1.0, -1.0].map(|sign| Line::new(&strength, sign)))
    }
    /// The overconsolidation ratio at the start, also from the state parameter.
    fn ocr(&self, [p, q]: [f64; 2]) -> Result<f64> {
        let (Self::Casm(c), Some(xi)) = (self, text("--state-parameter")) else {
            return option("--ocr", 1.0);
        };
        if flag("--ocr") {
            return Err(Error::Input(
                "choose one of --ocr and --state-parameter".into(),
            ));
        }
        let xi = xi.parse().ok().filter(|v: &f64| v.is_finite());
        let xi = xi.ok_or_else(|| Error::Input("--state-parameter needs a number".into()))?;
        let ocr = c.ocr_for_state(xi, p, q.abs());
        match ocr >= 1.0 - 1e-9 {
            true => Ok(ocr.max(1.0)),
            false => Err(Error::Input(format!(
                "--state-parameter: at most {:.6} for this stress, that of normally consolidated soil",
                xi + (c.lambda - c.kappa) * ocr.ln()
            ))),
        }
    }
    /// Set the parameters of `elems` and the stress at the start.
    fn apply(
        &self,
        data: &mut GlobalData,
        element: &Solid,
        elems: Range<usize>,
        ocr: f64,
        stress: [f64; 6],
    ) -> Result<()> {
        match self {
            Self::CamClay(clay) => {
                clay.apply(data, elems.clone())?;
                clay.set_initial_stress(data, element, elems, ocr, |_| stress)
            }
            Self::Casm(soil) => {
                soil.apply(data, elems.clone())?;
                soil.set_initial_stress(data, element, elems, ocr, |_| stress)
            }
            Self::MohrCoulomb {
                strength,
                young,
                poisson,
            } => {
                data.field_mut("youngs_modulus")?.fill(*young);
                data.field_mut("poisson_ratio")?.fill(*poisson);
                strength.apply(data, elems.clone())?;
                strength.set_initial_stress(data, element, elems, |_| stress)
            }
            Self::HardeningSoil(soil) => {
                soil.apply(data, elems.clone())?;
                soil.set_initial_stress(data, element, elems, ocr, |_| stress)
            }
        }
    }
    /// The same for an input file.
    fn material(&self, water: &Water, ocr: f64) -> Material {
        use prisma::model::Law;
        let elastic = |young: f64, poisson: f64| Law::Elastic { young, poisson };
        let (law, plasticity) = match *self {
            Self::CamClay(clay) => (Law::CamClay { clay, ocr }, None),
            Self::Casm(soil) => (Law::Casm { soil, ocr }, None),
            Self::HardeningSoil(soil) => (Law::HardeningSoil { soil, ocr }, None),
            Self::MohrCoulomb {
                strength,
                young,
                poisson,
            } => (
                elastic(young, poisson),
                Some(Plasticity::MohrCoulomb(strength)),
            ),
        };
        Material {
            law: Some(law),
            plasticity,
            water: Some(prisma::model::Water {
                permeability: water.permeability.unwrap_or(ANY_PERMEABILITY),
                unit_weight: WATER,
                bulk_modulus: water.bulk_modulus,
            }),
            ..Default::default()
        }
    }
    /// Element fields of the history to write.
    fn history(&self) -> &'static [&'static str] {
        match self {
            Self::CamClay(_) | Self::Casm(_) => &["preconsolidation_pressure"],
            Self::MohrCoulomb { .. } => &["equivalent_plastic_strain"],
            Self::HardeningSoil(_) => &["preconsolidation_pressure", "plastic_shear_strain"],
        }
    }
    fn print(&self) {
        match self {
            Self::CamClay(c) => println!(
                "soil      : Modified Cam Clay, lambda = {}, kappa = {}, e0 = {}, nu = {}\n\
                 failure   : critical state q = M p, M = {}",
                c.lambda, c.kappa, c.void_ratio, c.poisson, c.m
            ),
            Self::Casm(c) => println!(
                "soil      : CASM, lambda = {}, kappa = {}, e0 = {}, nu = {}, n = {}, r = {}\n            \
                 flow rule {}, state parameter {:.5} if normally consolidated\n\
                 failure   : critical state q = M p, M = {}",
                c.lambda,
                c.kappa,
                c.void_ratio,
                c.poisson,
                c.n,
                c.r,
                match (c.flow, coefficient(c)) {
                    (CasmFlow::K0(k0), m) => format!("general, m = {m:.5} for K0 = {k0:.4}"),
                    (_, m) if m > 0.0 => format!("general, m = {m:.5}"),
                    _ => "of Rowe; no unique solution far below the critical state".into(),
                },
                c.reference_state(),
                c.m
            ),
            Self::MohrCoulomb {
                strength: s,
                young,
                poisson,
            } => println!(
                "soil      : Mohr-Coulomb, phi = {}, psi = {} degrees, c = {}, E = {young} kPa, nu = {poisson}",
                s.friction_angle, s.dilation_angle, s.cohesion,
            ),
            Self::HardeningSoil(s) => println!(
                "soil      : hardening soil, phi = {}, psi = {} degrees, c = {} kPa, nu = {}\n            \
                 E50 = {}, Eoed = {}, Eur = {} kPa at {} kPa, m = {}, K0 = {:.4}, Rf = {}",
                s.friction_angle,
                s.dilation_angle,
                s.cohesion,
                s.poisson_ur,
                s.e50,
                s.eoed,
                s.eur,
                s.reference_pressure,
                s.power,
                s.k0_nc,
                s.failure_ratio
            ),
        }
        if let Some([a, b]) = self.lines() {
            println!(
                "failure   : q = M p + k, M = {:.6}, k = {:.6} kPa; in extension -q = M' p + k', M' = {:.6}, k' = {:.6} kPa",
                a.m, a.k, b.m, b.k
            );
        }
    }
    /// `c cot(phi)`, by which the cap of hardening soil is shifted.
    fn shift(&self) -> f64 {
        match self {
            Self::HardeningSoil(s) => s.cohesion / s.friction_angle.to_radians().tan(),
            _ => 0.0,
        }
    }
    /// The preconsolidation pressure at the start; NaN for Mohr-Coulomb, which has none.
    fn preconsolidation(&self, start: [f64; 2], ocr: f64) -> f64 {
        match self {
            Self::MohrCoulomb { .. } => f64::NAN,
            _ => self.law(start, ocr).1[0] - self.shift(),
        }
    }
    /// The integration of the triaxial test at a constant cell pressure.
    fn follow(
        &self,
        p0: f64,
        ocr: f64,
        storage: f64,
    ) -> impl FnMut(f64) -> (f64, f64, f64, f64) + 'static {
        let (law, history) = self.law([p0, 0.0], ocr);
        let mut point = Reference::new(law, storage, [p0, 0.0], history);
        let (mut now, shift) = (0.0, self.shift());
        move |strain| {
            // steps of the order of 1e-6
            let parts = ((strain - now) / 1e-6).ceil().clamp(1.0, 1e5) as usize;
            point.advance(Control::Strain(strain - now, 1.0 / 3.0), parts);
            now = strain;
            let nan = f64::NAN;
            (point.state).map_or((nan, nan, nan, nan), |x| {
                (x.p, x.q, x.volume, x.size - shift)
            })
        }
    }
    /// `p`, `q`, the volume lost and `pc` in the drained triaxial test.
    fn drained(&self, p0: f64, ocr: f64) -> Exact<(f64, f64, f64, f64)> {
        match self {
            Self::CamClay(c) => {
                let clay = Clay::new(c);
                Box::new(move |strain| clay.drained(p0, ocr, strain))
            }
            Self::MohrCoulomb {
                strength,
                young,
                poisson,
            } => {
                let soil = Frictional::new(strength, *young, *poisson);
                Box::new(move |strain| {
                    let (p, q, volume) = soil.drained(p0, strain);
                    (p, q, volume, f64::NAN)
                })
            }
            Self::Casm(_) | Self::HardeningSoil(_) => Box::new(self.follow(p0, ocr, f64::INFINITY)),
        }
    }
    /// `p`, `q` and `pc` in the undrained one, for the `storage` of the water.
    fn undrained(&self, p0: f64, ocr: f64, storage: f64) -> Exact<(f64, f64, f64)> {
        match self {
            Self::CamClay(c) if storage == 0.0 => {
                let clay = Clay::new(c);
                Box::new(move |strain| clay.undrained(p0, ocr, strain))
            }
            Self::MohrCoulomb {
                strength,
                young,
                poisson,
            } => {
                let soil = Frictional::new(strength, *young, *poisson);
                Box::new(move |strain| {
                    let (p, q) = soil.undrained(p0, storage, strain);
                    (p, q, f64::NAN)
                })
            }
            Self::CamClay(_) | Self::Casm(_) | Self::HardeningSoil(_) => {
                let mut follow = self.follow(p0, ocr, storage);
                Box::new(move |strain| {
                    let (p, q, _, pc) = follow(strain);
                    (p, q, pc)
                })
            }
        }
    }
    /// Constants for the integration along any path, and the history for the stress at the start.
    fn law(&self, [p, q]: [f64; 2], ocr: f64) -> (Law, [f64; 2]) {
        match self {
            Self::CamClay(c) => {
                let clay = Clay::new(c);
                let law = Law::CamClay {
                    m: clay.m,
                    hardening: clay.lambda - clay.kappa,
                    kappa: clay.kappa,
                    ratio: clay.ratio,
                };
                (law, [ocr * c.yield_size(p, q), 0.0])
            }
            Self::Casm(c) => {
                let clay = Clay::of_casm(c);
                let law = Law::Casm {
                    m: clay.m,
                    hardening: clay.lambda - clay.kappa,
                    kappa: clay.kappa,
                    ratio: clay.ratio,
                    n: c.n,
                    ln_r: c.r.ln(),
                    flow: coefficient(c),
                };
                (law, [ocr * c.yield_size(p, q.abs()), 0.0])
            }
            Self::MohrCoulomb {
                strength,
                young,
                poisson,
            } => {
                let f = Frictional::new(strength, *young, *poisson);
                let law = Law::MohrCoulomb {
                    bulk: f.bulk,
                    shear: f.shear,
                    lines: [f.compression, f.extension].map(|l| [l.m, l.k, l.n]),
                };
                (law, [0.0; 2])
            }
            Self::HardeningSoil(s) => {
                let sin = |angle: f64| angle.to_radians().sin();
                let (phi, psi) = (sin(s.friction_angle), sin(s.dilation_angle));
                let shift = self.shift();
                let (alpha, cap) = s.cap().expect("checked when it was read");
                let law = Hardening {
                    shift,
                    pref: s.reference_pressure + shift,
                    slope: 2.0 * phi / (1.0 - phi),
                    sin_cv: (phi - psi) / (1.0 - phi * psi),
                    power: s.power,
                    rf: s.failure_ratio,
                    ei: 2.0 * s.e50 / (2.0 - s.failure_ratio),
                    eur: s.eur,
                    nu: s.poisson_ur,
                    alpha,
                    cap,
                };
                // Now, and when the soil was normally consolidated in the ground under the
                // largest pressure times the OCR
                let [side, axial] = side_axial([p, q]);
                let past = side.max(axial) * ocr;
                let states = [
                    [side.min(axial), q.abs()],
                    [s.k0_nc * past, (1.0 - s.k0_nc) * past],
                ];
                let means = [p, (1.0 + 2.0 * s.k0_nc) / 3.0 * past];
                let gamma = states.map(|[least, q]| law.gamma(least + shift, q));
                let size = [0, 1].map(|i| law.size(means[i] + shift, states[i][1]));
                let history = [size[0].max(size[1]), gamma[0].max(gamma[1])];
                (Law::HardeningSoil(law), history)
            }
        }
    }
    /// The oedometer test from the vertical pressure `first`.
    fn oedometer(&self, first: f64) -> Oedometer {
        match self {
            Self::CamClay(c) => Oedometer::CamClay(ClayOedometer {
                clay: Clay::new(c),
                surface: None,
                eta: Clay::new(c).oedometer_ratio(|x| 2.0 * x / (c.m * c.m - x * x)),
                first,
                largest: first,
                lost: false,
            }),
            Self::Casm(c) => Oedometer::CamClay(ClayOedometer {
                clay: Clay::of_casm(c),
                surface: Some(*c),
                eta: Clay::of_casm(c).oedometer_ratio(|x| match coefficient(c) {
                    0.0 => (9.0 + 3.0 * c.m - 2.0 * c.m * x) / (9.0 * (c.m - x)),
                    m => {
                        let z = x / c.m;
                        m * z.powf(c.n - 1.0) / (c.m * (1.0 - z.powf(c.n)))
                    }
                }),
                first,
                largest: first,
                lost: false,
            }),
            Self::MohrCoulomb {
                strength,
                young,
                poisson,
            } => Oedometer::MohrCoulomb(FrictionalOedometer::new(
                Frictional::new(strength, *young, *poisson),
                first,
            )),
            Self::HardeningSoil(s) => {
                let side = s.k0_nc * first;
                let start = [(first + 2.0 * side) / 3.0, first - side];
                let (law, history) = self.law(start, 1.0);
                Oedometer::HardeningSoil {
                    point: Reference::new(law, f64::INFINITY, start, history),
                    now: first,
                    shift: self.shift(),
                }
            }
        }
    }
}

// ------------------------------------------------------------ exact solutions ---

/// A solution for axial strains that do not decrease from call to call.
type Exact<T> = Box<dyn FnMut(f64) -> T>;

fn bisect(mut lo: f64, mut hi: f64, below: impl Fn(f64) -> bool) -> f64 {
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if below(mid) { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// Constants of the law in the notation of the exact solutions.
#[derive(Clone, Copy)]
struct Clay {
    m: f64,
    /// `lambda*`, `kappa*`
    lambda: f64,
    kappa: f64,
    /// `G / K`
    ratio: f64,
}

impl Clay {
    fn new(c: &ModifiedCamClayParameters) -> Self {
        let v = 1.0 + c.void_ratio;
        Self {
            m: c.m,
            lambda: c.lambda / v,
            kappa: c.kappa / v,
            ratio: 1.5 * (1.0 - 2.0 * c.poisson) / (1.0 + c.poisson),
        }
    }
    fn of_casm(c: &CasmParameters) -> Self {
        Self::new(&ModifiedCamClayParameters {
            m: c.m,
            lambda: c.lambda,
            kappa: c.kappa,
            void_ratio: c.void_ratio,
            poisson: c.poisson,
        })
    }
    fn big_lambda(&self) -> f64 {
        1.0 - self.kappa / self.lambda
    }
    /// `p`, `q` and `pc` in the undrained triaxial test at the axial strain `strain`.
    fn undrained(&self, p0: f64, ocr: f64, strain: f64) -> (f64, f64, f64) {
        let (m, big) = (self.m, self.big_lambda());
        let eta0 = m * (ocr - 1.0).sqrt();
        let elastic = self.kappa / (3.0 * self.ratio);
        if strain <= elastic * eta0 {
            return (p0, p0 * strain / elastic, ocr * p0);
        }
        let sum = |x: f64| {
            let angle = (x / m).atan();
            let log = ((m + x) / (m - x)).abs().ln();
            self.kappa * big / m * (log - 2.0 * angle) + elastic * (x - 2.0 * big * (x - m * angle))
        };
        // from eta0 the ratio goes to M, from below or from above, which takes an infinite strain
        let short = |x: f64| elastic * eta0 + sum(x) - sum(eta0) < strain;
        let eta = match eta0 < m {
            true => bisect(eta0, m, short),
            false if eta0 == m => m,
            false => bisect(m, eta0, |x| !short(x)),
        };
        let p = p0 * ((m * m + eta0 * eta0) / (m * m + eta * eta)).powf(big);
        (p, eta * p, p * (1.0 + (eta / m).powi(2)))
    }
    /// `p`, `q`, the volume lost and `pc` in the drained test. Water leaves, so `q = 3 (p - p0)`.
    fn drained(&self, p0: f64, ocr: f64, strain: f64) -> (f64, f64, f64, f64) {
        let (m, m2) = (self.m, self.m * self.m);
        let (soft, stiff) = (self.lambda - self.kappa, self.kappa);
        let pressure = |x: f64| p0 / (1.0 - x / 3.0); // for x = q / p
        let size = |x: f64| pressure(x) * (1.0 + x * x / m2);
        // axial strain without flow: a third of the volume, and the shear strain
        let elastic = |x: f64| stiff * (pressure(x) / p0).ln() * (1.0 / 3.0 + 1.0 / self.ratio);
        // the path meets the yield surface of the start, 9 (p - p0)^2 + M^2 p (p - OCR p0) = 0
        let (a, b) = (9.0 + m2, 18.0 + m2 * ocr);
        let p = p0 * (b + (b * b - 36.0 * a).max(0.0).sqrt()) / (2.0 * a);
        let eta0 = 3.0 * (1.0 - p0 / p);
        let state = |x: f64, volume: f64| {
            let p = pressure(x);
            let pc = ocr * p0 * (volume / soft).exp(); // for this plastic volume
            (p, x * p, stiff * (p / p0).ln() + volume, pc)
        };
        if strain <= elastic(eta0) {
            return state(bisect(0.0, eta0, |x| elastic(x) < strain), 0.0);
        }
        // shear strain of the flow over lambda* - kappa*, the integral of
        // 2 x / (M^2 - x^2) d ln(pc) with d ln(pc) = dx / (3 - x) + 2 x dx / (M^2 + x^2)
        let sum = |x: f64| {
            let volume = -(m - x).abs().ln() / (3.0 - m) - (m + x).ln() / (3.0 + m)
                + 6.0 / (9.0 - m2) * (3.0 - x).ln();
            volume + (((m + x) / (m - x)).abs().ln() - 2.0 * (x / m).atan()) / m
        };
        let volume = |x: f64| soft * (size(x) / (ocr * p0)).ln();
        let short = |x: f64| elastic(x) + soft * (sum(x) - sum(eta0)) + volume(x) / 3.0 < strain;
        let eta = match (eta0 - m).abs() < 1e-12 * m {
            true => m,
            false if eta0 < m => bisect(eta0, m, short),
            false => bisect(m, eta0, |x| !short(x)),
        };
        state(eta, volume(eta))
    }
    /// `q` at the critical state in the undrained test: where the volume that the soil loses,
    /// `kappa* ln(p / p0) + (lambda* - kappa*) ln(r p / (OCR p0))`, is that of the water. `r` is `pc / p`
    /// there, 2 for Modified Cam Clay.
    fn undrained_strength(&self, p0: f64, ocr: f64, storage: f64, r: f64) -> f64 {
        if storage == 0.0 {
            return self.m * p0 * (ocr / r).powf(self.big_lambda());
        }
        let water = |p: f64| storage * (p0 + self.m * p / 3.0 - p);
        let soil = |p: f64| {
            self.kappa * (p / p0).ln() + (self.lambda - self.kappa) * (r * p / (ocr * p0)).ln()
        };
        self.m * bisect(0.0, 1e3 * ocr * p0, |p| soil(p) < water(p))
    }
    /// `q / p` in the oedometer in first loading: where the flow, together with the elastic strain,
    /// allows no strain sideways, `d eps_q = 2/3 d eps_v`. `flow` is the plastic shear strain over the
    /// plastic volume and grows with `q / p`. 0 if it is too large even without shear stress.
    fn oedometer_ratio(&self, flow: impl Fn(f64) -> f64) -> f64 {
        let (m, l, k) = (self.m, self.lambda, self.kappa);
        bisect(0.0, m, |x| {
            flow(x) * (l - k) + x * k / (3.0 * self.ratio) < 2.0 / 3.0 * l
        })
    }
}

/// Follows the exact solution of the oedometer test.
enum Oedometer {
    CamClay(ClayOedometer),
    MohrCoulomb(FrictionalOedometer),
    /// No closed form: integrated, from the vertical pressure `now`.
    HardeningSoil {
        point: Reference,
        now: f64,
        shift: f64,
    },
}

impl Oedometer {
    /// Go to the vertical pressure `s`: volume lost, horizontal over vertical pressure, and `pc`.
    fn at(&mut self, s: f64) -> Option<[f64; 3]> {
        match self {
            Self::CamClay(c) => c.at(s),
            Self::MohrCoulomb(m) => {
                let (volume, k0) = m.at(s);
                Some([volume, k0, f64::NAN])
            }
            Self::HardeningSoil { point, now, shift } => {
                if s != *now {
                    point.advance(Control::Confined(s - *now), 50_000);
                    *now = s;
                }
                (point.state).map(|x| [x.volume, (x.p - x.q / 3.0) / s, x.size - *shift])
            }
        }
    }
}

/// Mohr-Coulomb in triaxial compression or extension: `|q| = m p + k`, and the plastic volume
/// grows by `n` per plastic shear strain.
#[derive(Clone, Copy)]
struct Line {
    m: f64,
    k: f64,
    n: f64,
}

impl Line {
    /// `sign` is 1 in compression and -1 in extension.
    fn new(s: &MohrCoulombParameters, sign: f64) -> Self {
        let (sin, cos) = s.friction_angle.to_radians().sin_cos();
        let psi = s.dilation_angle.to_radians().sin();
        Self {
            m: 6.0 * sin / (3.0 - sign * sin),
            k: 6.0 * s.cohesion * cos / (3.0 - sign * sin),
            n: 6.0 * psi / (3.0 - sign * psi),
        }
    }
}

/// Constants of Mohr-Coulomb in the notation of the exact solutions.
#[derive(Clone, Copy)]
struct Frictional {
    compression: Line,
    extension: Line,
    bulk: f64,
    shear: f64,
}

impl Frictional {
    fn new(s: &MohrCoulombParameters, young: f64, poisson: f64) -> Self {
        Self {
            compression: Line::new(s, 1.0),
            extension: Line::new(s, -1.0),
            bulk: young / (3.0 * (1.0 - 2.0 * poisson)),
            shear: young / (2.0 * (1.0 + poisson)),
        }
    }
    fn undrained(&self, p0: f64, storage: f64, strain: f64) -> (f64, f64) {
        let Line { m, k, n } = self.compression;
        let (bulk, shear) = (self.bulk, self.shear);
        // elastic: p rises by `share` q, the more the softer the water is
        let share = storage * bulk / (1.0 + storage * bulk) / 3.0;
        let per_q = 1.0 / (3.0 * shear) + share / (3.0 * bulk);
        let limit = (m * p0 + k) / (1.0 - m * share);
        let failure = limit * per_q;
        if strain <= failure {
            return (p0 + share * strain / per_q, strain / per_q);
        }
        // the plastic dilation is balanced by elastic compression, and by water that expands
        let expands = 1.0 / bulk + storage * (1.0 - m / 3.0);
        let rate = n / (n * (m / (3.0 * shear) + 1.0 / (3.0 * bulk)) + expands * (1.0 - n / 3.0));
        let p = p0 + share * limit + rate * (strain - failure);
        (p, m * p + k)
    }
    /// The same in the drained test, `q = 3 (p - p0)`, and the volume lost.
    fn drained(&self, p0: f64, strain: f64) -> (f64, f64, f64) {
        let Line { m, k, n } = self.compression;
        let young = 9.0 * self.bulk * self.shear / (3.0 * self.bulk + self.shear);
        let q = (young * strain).min((m * p0 + k) / (1.0 - m / 3.0));
        let flow = strain - q / young;
        let volume = q / (3.0 * self.bulk) - n / (1.0 - n / 3.0) * flow;
        (p0 + q / 3.0, q, volume)
    }
}

/// Elastic, then along one of the lines, without strain sideways.
struct FrictionalOedometer {
    soil: Frictional,
    p: f64,
    q: f64,
    volume: f64,
}

impl FrictionalOedometer {
    /// From the elastic ratio of the pressures, or the smallest one that the strength allows.
    fn new(soil: Frictional, first: f64) -> Self {
        let (slope, line) = (2.0 * soil.shear / soil.bulk, soil.compression);
        let mut p = first / (1.0 + 2.0 / 3.0 * slope);
        let mut q = slope * p;
        if q > line.m * p + line.k {
            p = (first - 2.0 / 3.0 * line.k) / (1.0 + 2.0 / 3.0 * line.m);
            q = line.m * p + line.k;
        }
        Self {
            soil,
            p,
            q,
            volume: 0.0,
        }
    }
    fn at(&mut self, s: f64) -> (f64, f64) {
        let Frictional { bulk, shear, .. } = self.soil;
        let step = s - (self.p + 2.0 / 3.0 * self.q);
        let slope = 2.0 * shear / bulk;
        // loading can fail in compression only, unloading in extension only
        let (sign, line) = match step >= 0.0 {
            true => (1.0, self.soil.compression),
            false => (-1.0, self.soil.extension),
        };
        let mut dp = step / (1.0 + 2.0 / 3.0 * slope);
        let room = line.m * self.p + line.k - sign * self.q;
        let approach = (sign * slope - line.m) * dp;
        let elastic = match approach > room {
            true => (room / approach).max(0.0),
            false => 1.0,
        };
        dp *= elastic;
        self.p += dp;
        self.q += slope * dp;
        self.volume += dp / bulk;
        if elastic < 1.0 {
            let along = sign * line.m; // d q / d p
            let dp = (1.0 - elastic) * step / (1.0 + 2.0 / 3.0 * along);
            let flow =
                dp * (2.0 / (3.0 * bulk) - along / (3.0 * shear)) / (sign + 2.0 / 3.0 * line.n);
            self.p += dp;
            self.q += along * dp;
            self.volume += dp / bulk - line.n * flow;
        }
        (self.volume, (self.p - self.q / 3.0) / s)
    }
}

/// Follows the exact solution for Modified Cam Clay and CASM.
struct ClayOedometer {
    clay: Clay,
    /// For the yield surface of CASM.
    surface: Option<CasmParameters>,
    eta: f64,
    /// Vertical pressure at the start, and the largest so far.
    first: f64,
    largest: f64,
    /// Whether the soil has yielded during unloading. Then there is no closed form.
    lost: bool,
}

impl ClayOedometer {
    /// Size of the yield surface through `p` and `q`.
    fn size(&self, p: f64, q: f64) -> f64 {
        match &self.surface {
            Some(casm) => casm.yield_size(p, q.abs()),
            None => p * (1.0 + (q / p / self.clay.m).powi(2)),
        }
    }
    /// Volume lost, horizontal over vertical pressure, and `pc`.
    fn at(&mut self, s: f64) -> Option<[f64; 3]> {
        let (c, eta) = (self.clay, self.eta);
        let mean = |s: f64| s / (1.0 + 2.0 * eta / 3.0);
        if !self.lost && s >= self.largest * (1.0 - 1e-12) {
            self.largest = s;
            let k0 = (3.0 - eta) / (3.0 + 2.0 * eta);
            let pc = self.size(mean(s), eta * mean(s));
            return Some([c.lambda * (s / self.first).ln(), k0, pc]);
        }
        // elastic, from the largest pressure
        let pm = mean(self.largest);
        let slope = 2.0 * c.ratio;
        let p = (s - 2.0 / 3.0 * (eta - slope) * pm) / (1.0 + 2.0 / 3.0 * slope);
        let q = eta * pm + slope * (p - pm);
        let pc = self.size(pm, eta * pm);
        self.lost |= p <= 0.0 || self.size(p, q) > pc;
        let volume = c.lambda * (self.largest / self.first).ln() + c.kappa * (p / pm).ln();
        (!self.lost).then_some([volume, (p - q / 3.0) / s, pc])
    }
}

// --------------------------------------------------------------------- sample ---

/// A sample with its mesh, solver and loads.
struct Sample<'a> {
    data: GlobalData,
    plugins: PluginManager,
    asm: Option<GpuAssembler<'a>>,
    solver: Solver<'a>,
    options: StaticsOptions,
    /// Relative tolerance of forces.
    balance: f64,
    history: &'static [&'static str],
    radius: f64,
    /// Dofs held at zero, and the vertical ones of the top.
    fixed: Vec<(usize, f64)>,
    top: Vec<usize>,
    /// Nodal forces that hold the initial stress.
    initial: Vec<f64>,
    /// Load parameter of the last accepted increment.
    reached: f64,
    /// For an input file.
    element: ElementType,
    material: Material,
    stress: [f64; 6],
    /// The first entries of `fixed` belong to nodes without a pressure.
    idle: usize,
}

/// The step of a test in an input file.
struct Test {
    name: &'static str,
    /// Seconds, or any unit if time plays no part.
    period: f64,
    /// Ends of the increments.
    times: Vec<f64>,
    /// Displacement of the top at the end, if it is moved.
    top: Option<f64>,
    /// Pressure over the initial one, on the side and the top, at some times. Without it the
    /// pressure on the side stays.
    pressure: [Option<Vec<(f64, f64)>>; 2],
}

/// A side pressure that depends on the axial one, which follows from a prescribed strain: the total
/// stress moves from `p`, `q` with the ratio `dp_dq`.
struct Follow {
    p: f64,
    q: f64,
    dp_dq: f64,
    /// Pressures at the start of the path, to which the initial forces belong.
    first: [f64; 2],
}

/// What one step took: Newton's method in its last part, and how often it was halved.
struct Taken {
    newton: NewtonStats,
    cuts: usize,
}

impl<'a> Sample<'a> {
    /// `size` is radius and height, `held` tells whether a displacement at a point is held, or, as
    /// component 2, whether no water leaves there though it is an end, and the last argument is the
    /// initial pressures in the radial and vertical direction.
    fn new(
        gpu: Gpu<'a>,
        soil: &Soil,
        (size, n): ([f64; 2], [usize; 2]),
        (water, drainage): (&Water, Drainage),
        held: impl Fn([bool; 4], usize) -> bool,
        ([side, axial], ocr): ([f64; 2], f64),
    ) -> Result<Self> {
        let element = element(soil)?;
        let shape = element.shape();
        let (coords, conn) = mesh_gen::box_mesh(shape, [n[0], n[1], 1], [size[0], size[1], 1.0]);
        let mut data = GlobalData::new(2, 3, coords)?;
        let pores = PoreWater::new(shape)?.axisymmetric()?;
        let kernel = ElementKernel::name(&element).to_string();
        let commit = format!("{kernel}_commit"); // accepts the history after each step
        let kernels = [kernel.as_str(), &commit, pores.name()];
        let elems = data.add_block("soil", shape.num_nodes(), &conn, &kernels)?;
        let mut plugins = PluginManager::new();
        plugins.add(SolidPlugin::from(element.clone()))?;
        plugins.add(PoreWaterPlugin::from(pores))?;
        plugins.setup(&mut data)?;
        water.apply(&mut data, elems.clone())?;
        let stress = [-side, -axial, -side, 0.0, 0.0, 0.0];
        soil.apply(&mut data, &element, elems, ocr, stress)?;

        // pressure: none at nodes between the corners, and zero where water leaves
        let mut fixed = idle_dofs(&data);
        let without = fixed.len();
        let mut idle = vec![false; data.num_nodes()];
        (fixed.iter()).for_each(|&(d, _)| idle[d / data.ndof_per_node] = true);
        let mut top = Vec::new();
        for (i, &idle) in idle.iter().enumerate() {
            let x = data.coords().entity(i);
            let near = |a: f64, b: f64| (a - b).abs() < 1e-9 * size[1];
            // axis, outside, base, top
            let place = [
                near(x[0], 0.0),
                near(x[0], size[0]),
                near(x[1], 0.0),
                near(x[1], size[1]),
            ];
            (0..2)
                .filter(|&c| held(place, c))
                .for_each(|c| fixed.push((data.dof(i, c), 0.0)));
            let open = match drainage {
                Drainage::Closed => false,
                Drainage::Free => true,
                Drainage::Ends => place[3] || (place[2] && !held(place, 2)),
            };
            if open && !idle {
                fixed.push((pressure_dof(&data, i), 0.0));
            }
            if place[3] {
                top.push(data.dof(i, 1));
            }
        }
        // The pressure around the sample is what keeps the initial stress in equilibrium.
        let initial = cpu::assemble(&mut data, &plugins)?.1;

        let precision = gpu.map_or(Precision::F64, |g| g.1);
        let asm = gpu
            .map(|(c, p)| GpuAssembler::with_precision(c, &data, &plugins, p))
            .transpose()?;
        println!(
            "device    : {} [{precision:?}]",
            gpu.map_or("CPU".to_string(), |(c, _)| c.describe())
        );
        println!(
            "mesh      : {} {kernel} elements, {} dofs",
            data.num_elements(),
            data.num_dofs()
        );
        soil.print();
        println!(
            "solver    : Newton, with line search if needed; GMRES with a complete LU on the CPU"
        );
        // Forces out of balance that do not matter. At failure soil hardly resists, so the
        // corrections stay large.
        let force = axial * PI * size[0] * size[0];
        // Mohr-Coulomb fails on an edge of the yield surface here, where `K` is almost singular and
        // Newton's method does not always settle below this.
        let balance = match soil {
            Soil::MohrCoulomb { .. } | Soil::HardeningSoil(_) => 1e-5,
            Soil::CamClay(_) | Soil::Casm(_) => 1e-8,
        };
        let (tol, balance) = match precision {
            Precision::F64 => (1e-8, balance),
            Precision::F32 => (1e-4, 1e-4),
        };
        Ok(Self {
            plugins,
            asm,
            solver: Solver::gmres(true, fixed.len() + top.len()).complete(),
            options: StaticsOptions {
                tol,
                residual_tol: balance * force,
                criterion: Criterion::Residual, // there is no potential energy
                ..Default::default()
            },
            balance,
            history: soil.history(),
            radius: size[0],
            fixed,
            top,
            initial,
            reached: 0.0,
            element: ElementType::solid(shape)
                .with_integration(match kernel.starts_with(&format!("{}r_", shape.name())) {
                    true => Integration::Reduced,
                    false => Integration::Full,
                })
                .with_stress_state(StressState::Axisymmetric),
            material: soil.material(water, ocr),
            stress,
            idle: without,
            data,
        })
    }

    /// The test as a model for an input file (`--e`).
    fn model(&self, test: Test, water: &Water) -> Model {
        let ndof = self.data.ndof_per_node;
        let node = |d: usize| ((d / ndof) as u32, d % ndof);
        let material = ("SOIL", self.material.clone());
        let (x, conn) = (&self.data.coords().data, &self.data.connectivity);
        let mut m = export::model(self.element, x, conn, "SOIL", material, 1.0);
        m.pore_pressure = true;
        if water.bulk_modulus.is_finite() {
            m.void_ratio = Some(water.porosity / (1.0 - water.porosity));
            let all = (0..self.data.num_nodes() as u32).collect();
            m.node_sets.insert("ALL".into(), all);
        }
        for (c, set) in ["FIX1", "FIX2", "DRAINED"].into_iter().enumerate() {
            let nodes = self.fixed[self.idle..].iter().map(|b| node(b.0));
            let nodes: Vec<u32> = nodes.filter(|n| n.1 == c).map(|n| n.0).collect();
            if !nodes.is_empty() {
                export::prescribe(&mut m, set, nodes, c, 0.0);
            }
        }
        m.initial_stress = vec![InitialStress {
            elements: (0..self.data.num_elements() as u32).collect(),
            stress: StressField::Uniform(self.stress),
        }];

        // the pressure around the sample, on what can move
        let mut free = vec![true; self.data.num_dofs()];
        self.fixed.iter().for_each(|b| free[b.0] = false);
        let largest = self.initial.iter().fold(0.0f64, |m, f| m.max(f.abs()));
        let loads: Vec<(u32, usize, f64)> = (self.initial.iter().enumerate())
            .filter(|&(d, f)| free[d] && f.abs() > 1e-10 * largest)
            .map(|(d, &f)| (node(d).0, node(d).1, f))
            .filter(|l| l.1 < 2)
            .collect();
        let on = |c: usize| -> Vec<_> { loads.iter().copied().filter(|l| l.1 == c).collect() };
        m.geostatic = Some(Geostatic {
            point_loads: loads.clone(),
            gravity: Vec::new(),
            fixed: m.constraints.iter().map(|c| (c.0, c.1)).collect(),
        });
        let point_loads = match test.pressure[0] {
            None => on(0),
            Some(_) => Vec::new(),
        };
        let curve = |(c, points): (usize, Option<Vec<(f64, f64)>>)| {
            let (points, loads) = (points?, on(c));
            if loads.is_empty() {
                return None;
            }
            let amplitude = ["SIDE", "TOP"][c].to_string();
            (m.amplitudes).insert(amplitude.clone(), Amplitude::Tabular(points));
            Some(LoadCurve { amplitude, loads })
        };
        let load_curves = (test.pressure.into_iter().enumerate())
            .filter_map(curve)
            .collect();
        if let Some(way) = test.top {
            let top = self.top.iter().map(|&d| node(d).0).collect();
            export::prescribe(&mut m, "TOP", top, 1, way);
        }
        let sizes = test.times.windows(2).map(|t| t[1] - t[0]);
        let longest = sizes.fold(test.times[0], f64::max).min(test.period);
        m.title = format!(
            "Laboratory test on soil: {} (m, kN, s, kPa), axisymmetric\n\
             Written by the example triaxial with --e",
            test.name
        );
        m.step = Some(Step {
            name: "TEST".into(),
            // without a permeability no time passes for the water
            procedure: match water.permeability {
                Some(_) => StepProcedure::Consolidation,
                None => StepProcedure::Static,
            },
            increments: Increments {
                initial: longest,
                period: test.period,
                min: 1e-3 * longest.min(test.times[0]),
                max: longest,
            },
            point_loads,
            load_curves,
            time_points: test.times,
            ..Default::default()
        });
        m
    }

    /// Go from the load parameter `from` to `to` in `time` seconds. `load` sets the forces and returns the prescribed
    /// displacements for a value in between. A step that does not converge is halved.
    fn step(
        &mut self,
        from: f64,
        to: f64,
        time: f64,
        follow: Option<&Follow>,
        load: impl Fn(&mut Self, f64) -> Result<Vec<(usize, f64)>>,
    ) -> Result<Taken> {
        let (mut done, mut part, mut cuts) = (0.0, 1.0f64, 0);
        self.reached = from;
        loop {
            let start = self.data.field(names::DISPLACEMENT)?.data.clone();
            let next = (done + part).min(1.0);
            begin_step(&mut self.data, self.asm.as_ref(), (next - done) * time)?;
            let mut bc = load(self, from + next * (to - from))?;
            bc.extend(&self.fixed);
            let forces = self.data.field(names::EXTERNAL_FORCE)?.data.clone();
            let result = match follow {
                None => self.solve(&bc),
                Some(follow) => self.solve_following(&bc, follow),
            };
            match result {
                Ok(newton) => {
                    self.accept()?;
                    done = next;
                    self.reached = from + next * (to - from);
                    if done == 1.0 {
                        return Ok(Taken { newton, cuts });
                    }
                }
                Err(e) => {
                    self.data.field_mut(names::DISPLACEMENT)?.data = start;
                    self.data.field_mut(names::EXTERNAL_FORCE)?.data = forces;
                    if cuts == MAX_CUTS {
                        self.evaluate()?;
                        return Err(e);
                    }
                    part *= 0.5;
                    cuts += 1;
                }
            }
        }
    }
    fn solve(&mut self, bc: &[(usize, f64)]) -> Result<NewtonStats> {
        let solver = &mut self.solver;
        let mut linear =
            |k: &CsrMatrix, d: &GlobalData, b: &[f64], x: &mut [f64]| solver.solve(k, d, b, x);
        let stats = Statics::new(&mut self.data, &self.plugins, bc)
            .gpu(self.asm.as_ref())
            .linear_solver(&mut linear)
            .solve(&self.options)?;
        Ok(stats.newton)
    }
    /// The same, with the side pressure that belongs to the axial one. Secant method.
    fn solve_following(&mut self, bc: &[(usize, f64)], f: &Follow) -> Result<NewtonStats> {
        let factor = f.dp_dq - 1.0 / 3.0; // d side / d q
        let mut side = self.side_pressure(f.first[0])?;
        let (mut iterations, mut linear) = (0, 0);
        let mut before: Option<(f64, f64)> = None;
        for _ in 0..25 {
            let now = self.solve(bc)?;
            iterations += now.iterations;
            linear += now.linear_iterations;
            self.evaluate()?;
            let q = self.axial_pressure()? - side;
            let error = f.p - f.q / 3.0 + factor * (q - f.q) - side;
            if error.abs() <= self.balance * (side.abs() + q.abs()) {
                return Ok(NewtonStats {
                    iterations,
                    linear_iterations: linear,
                    ..now
                });
            }
            let slope = before.map_or(-1.0, |(s, e)| (error - e) / (side - s));
            before = Some((side, error));
            side -= error / if slope < -1e-3 { slope } else { -1.0 };
            self.press([Some(side), None], f.first)?;
        }
        Err(Error::Solver("no side pressure found for the path".into()))
    }
    /// Set the pressure on the side and the top. `None` is unchanged for the side, and for the
    /// top it is a plate that is moved. `first` are the pressures at the start.
    fn press(&mut self, [side, axial]: [Option<f64>; 2], first: [f64; 2]) -> Result<()> {
        let mut held = vec![false; self.data.num_dofs()];
        self.fixed.iter().for_each(|b| held[b.0] = true);
        for node in 0..self.data.num_nodes() {
            let d = self.data.dof(node, 0);
            if let (Some(side), false) = (side, held[d]) {
                self.data.field_mut(names::EXTERNAL_FORCE)?.data[d] =
                    self.initial[d] * side / first[0];
            }
        }
        for &d in &self.top {
            self.data.field_mut(names::EXTERNAL_FORCE)?.data[d] =
                axial.map_or(0.0, |a| self.initial[d] * a / first[1]);
        }
        Ok(())
    }
    /// The present pressure on the side.
    fn side_pressure(&self, first: f64) -> Result<f64> {
        let largest = (0..self.data.num_nodes())
            .map(|n| self.data.dof(n, 0))
            .filter(|&d| !self.fixed.iter().any(|b| b.0 == d))
            .max_by(|&a, &b| self.initial[a].abs().total_cmp(&self.initial[b].abs()))
            .expect("the side is free");
        let now = self.data.field(names::EXTERNAL_FORCE)?.data[largest];
        Ok(now / self.initial[largest] * first)
    }

    /// Accept the history, and get the results from the GPU.
    fn accept(&mut self) -> Result<()> {
        self.evaluate()?;
        match &self.asm {
            Some(asm) => asm.run_stage(COMMIT_STATE),
            None => {
                cpu::run_stage(&mut self.data, &self.plugins, COMMIT_STATE)?;
            }
        }
        Ok(())
    }
    /// Stress, pressure and forces for the present displacement.
    fn evaluate(&mut self) -> Result<()> {
        let Some(asm) = &self.asm else {
            cpu::assemble(&mut self.data, &self.plugins)?;
            return Ok(());
        };
        asm.upload_field(&self.data, names::DISPLACEMENT)?;
        asm.assemble();
        for field in ["stress", "pore_pressure"].iter().chain(self.history) {
            asm.download_field(&mut self.data, field)?;
        }
        Ok(())
    }

    /// Average of an element field, weighted by the volume. All elements have the same section, so that is
    /// their distance from the axis.
    fn average(&self, field: &str, component: usize) -> Result<f64> {
        let f = self.data.field(field)?;
        let (mut sum, mut volume) = (0.0, 0.0);
        for e in 0..self.data.num_elements() {
            let corners = &self.data.element_nodes(e)[..4];
            let r = |&n: &u32| self.data.coords().get(n as usize, 0);
            let r = corners.iter().map(r).sum::<f64>();
            sum += r * f.get(e, component);
            volume += r;
        }
        Ok(sum / volume)
    }
    /// Average effective `p` and `q`.
    fn invariants(&self) -> Result<(f64, f64)> {
        let s = [0, 1, 2].map(|c| self.average("stress", c));
        let [r, z, t] = s;
        let (side, axial) = (-0.5 * (r? + t?), -z?);
        Ok(((axial + 2.0 * side) / 3.0, axial - side))
    }
    /// Average preconsolidation pressure; NaN for Mohr-Coulomb, which has none.
    fn preconsolidation(&self) -> Result<f64> {
        let name = "preconsolidation_pressure";
        match self.history.contains(&name) {
            true => self.average(name, 0),
            false => Ok(f64::NAN),
        }
    }
    /// Volume lost, relative, from the way of the top and of the outside.
    fn volume(&self) -> Result<f64> {
        let u = self.data.field(names::DISPLACEMENT)?;
        let at = |i: usize, c: usize| u.data[self.data.dof(i, c)];
        let mut outside: Vec<(f64, f64)> = (0..self.data.num_nodes())
            .filter(|&i| (self.data.coords().get(i, 0) - self.radius).abs() < 1e-9 * self.radius)
            .map(|i| (self.data.coords().get(i, 1), at(i, 0)))
            .collect();
        outside.sort_by(|a, b| a.0.total_cmp(&b.0));
        let height = outside[outside.len() - 1].0;
        // Simpson's rule over the quadratic edges
        let bulge: f64 = (outside.windows(3).step_by(2))
            .map(|e| (e[2].0 - e[0].0) / 6.0 * (e[0].1 + 4.0 * e[1].1 + e[2].1))
            .sum();
        Ok(self.axial_strain()? - 2.0 * bulge / (self.radius * height))
    }
    /// Axial strain, from the average way of the top.
    fn axial_strain(&self) -> Result<f64> {
        let u = self.data.field(names::DISPLACEMENT)?;
        let n = self.data.ndof_per_node;
        let mut top: Vec<(f64, f64, f64)> = (self.top.iter())
            .map(|&d| {
                let x = self.data.coords().entity(d / n);
                (x[0], x[1], u.data[d])
            })
            .collect();
        top.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Simpson's rule for r u over the quadratic edges
        let sum: f64 = (top.windows(3).step_by(2))
            .map(|e| {
                (e[2].0 - e[0].0) / 6.0
                    * (e[0].0 * e[0].2 + 4.0 * e[1].0 * e[1].2 + e[2].0 * e[2].2)
            })
            .sum();
        Ok(-2.0 * sum / (self.radius * self.radius) / top[0].1)
    }
    /// Total vertical pressure on the top, from the reactions.
    fn axial_pressure(&self) -> Result<f64> {
        let r = match &self.asm {
            Some(asm) => asm.download_residual()?,
            None => cpu::assemble(&mut self.data.clone(), &self.plugins)?.1,
        };
        let force: f64 = self.top.iter().map(|&d| r[d]).sum();
        Ok(-force / (PI * self.radius * self.radius))
    }
    fn finish(
        &self,
        series: &Series,
        time: &str,
        csv: (&str, String),
        clock: Instant,
    ) -> Result<()> {
        println!("\nsolve   : {:.1} s", clock.elapsed().as_secs_f64());
        self.solver.print_summary();
        let path = series.path(csv.0);
        std::fs::write(&path, csv.1).map_err(cannot_write)?;
        println!("output  : {}", path.display());
        series.print(time);
        self.solver.print_memory(&self.data, self.asm.as_ref());
        Ok(())
    }
}

/// A value for a CSV file, empty if there is none.
fn cell(x: f64) -> String {
    match x.is_nan() {
        true => String::new(),
        false => x.to_string(),
    }
}

// ----------------------------------------------------------------------- tests ---

/// Runs the test, or writes it to the file `export`.
fn triaxial(gpu: Gpu, n: usize, soil: &Soil, water: &Water, export: Option<&str>) -> Result<()> {
    let p0 = option("--cell-pressure", 100.0)?;
    let ocr = soil.ocr([p0, 0.0])?;
    let end = option("--strain", 20.0)? / 100.0;
    let (steps, rough) = (count("--steps", 100)?, flag("--rough"));

    let drained = flag("--drained");
    let kind = if drained { "drained" } else { "undrained" };
    println!("================ {kind} triaxial test ================\n");
    let drainage = if drained {
        water.drained()
    } else {
        Drainage::Closed
    };
    let days = match water.permeability {
        Some(_) => option("--duration", 1.0)?,
        None => 0.0,
    };
    // displacements in the first two directions; no water leaves at the base, by symmetry
    let held = |[axis, _, base, top]: [bool; 4], c: usize| match c {
        0 => axis || (top && rough),
        _ => base, // the middle of the sample
    };
    let mut s = Sample::new(
        gpu,
        soil,
        (CYLINDER, [n, 2 * n]),
        (water, drainage),
        held,
        ([p0; 2], ocr),
    )?;
    // the cell pressure acts all the time, and the top is moved
    let mut load = s.initial.clone();
    (s.fixed.iter().map(|b| b.0).chain(s.top.iter().copied())).for_each(|d| load[d] = 0.0);
    s.data.field_mut(names::EXTERNAL_FORCE)?.data = load;
    // the stiffness falls quickly at first
    let strain = |i: usize| end * (i as f64 / steps as f64).powi(2);
    if let Some(file) = export {
        let period = if days > 0.0 { days * DAY } else { 1.0 };
        let test = Test {
            name: if drained {
                "drained triaxial test"
            } else {
                "undrained triaxial test"
            },
            period,
            times: (1..=steps).map(|i| strain(i) / end * period).collect(),
            top: Some(-end * CYLINDER[1]),
            pressure: [None, None],
        };
        return export::write(&s.model(test, water), file);
    }
    match soil {
        Soil::MohrCoulomb { .. } => println!("start     : cell pressure {p0} kPa"),
        _ => println!("start     : cell pressure {p0} kPa, OCR {ocr}"),
    }
    water.print(drainage, days, "until the end");
    println!("ends      : {}", if rough { "rough" } else { "smooth" });
    println!(
        "
  strain      axial strain, prescribed
  q           axial minus cell pressure, from the force on the sample
  p           mean effective pressure, average of the sample
  u           pressure of the water in excess of that before the test, average of the sample
  volume      volume lost, in percent; negative where the soil dilates
  exact       {} for the column to its left
  Newton      iterations of Newton's method in this step
  GMRES       iterations of the linear solver, all Newton iterations together
  cuts        how often the step was halved because there was no convergence

step  strain %      q kPa    exact      p kPa    exact      u kPa    exact   volume %    exact  Newton  GMRES  cuts",
        match (rough, drainage) {
            (true, Drainage::Ends) => "solution for smooth ends and full drainage, a reference",
            (true, _) => "solution for smooth ends, a reference",
            (_, Drainage::Ends) => "solution for full drainage, a reference",
            _ => "exact solution",
        },
    );
    let mut series = Series::in_subfolder("triaxial", "triaxial")?;
    series.write(&s.data, 0.0)?;
    let mut csv = format!(
        "p_kpa,p_exact,q_kpa,q_exact,ea_percent,ea_exact,ev_percent,ev_exact,pc_kpa,pc_exact,u_kpa,u_exact,time_days\n\
         {p0},{p0},0,0,0,0,0,0,{pc},{pc},0,0,0\n",
        pc = cell(soil.preconsolidation([p0, 0.0], ocr))
    );
    let (mut undrained, mut full) = (
        soil.undrained(p0, ocr, water.storage()),
        soil.drained(p0, ocr),
    );
    let clock = Instant::now();
    let (mut worst, mut peak, mut last) = ([0.0f64; 4], 0.0f64, 0.0);
    for i in 1..=steps {
        // at a constant rate
        let time = (strain(i) - strain(i - 1)) / end * days * DAY;
        let taken = s.step(strain(i - 1), strain(i), time, None, |s, strain| {
            Ok(s.top.iter().map(|&d| (d, -strain * CYLINDER[1])).collect())
        })?;
        let q = s.axial_pressure()? - p0;
        let (p, _) = s.invariants()?;
        let (u, volume) = (s.average("pore_pressure", 0)?, 100.0 * s.volume()?);
        let (pe, qe, ue, ve, pce) = if drained {
            let (pe, qe, volume, pc) = full(strain(i));
            (pe, qe, 0.0, 100.0 * volume, pc)
        } else {
            let (pe, qe, pc) = undrained(strain(i));
            let ue = p0 + qe / 3.0 - pe;
            (pe, qe, ue, 100.0 * water.storage() * ue, pc)
        };
        for (w, (a, b)) in (worst.iter_mut()).zip([(q, qe), (p, pe), (u, ue), (volume, ve)]) {
            *w = w.max((a - b).abs());
        }
        let percent = 100.0 * strain(i);
        println!(
            "{i:4}  {percent:8.3}  {q:9.3}  {qe:7.3}  {p:9.3}  {pe:7.3}  {u:9.3}  {ue:7.3}  {volume:9.4}  {ve:7.4}  {:6}  {:5}  {:4}",
            taken.newton.iterations, taken.newton.linear_iterations, taken.cuts
        );
        let time = strain(i) / end * days;
        let [pc, pce] = [s.preconsolidation()?, pce].map(cell);
        csv += &format!(
            "{p},{pe},{q},{qe},{percent},{percent},{volume},{ve},{pc},{pce},{u},{ue},{time}\n"
        );
        series.write(&s.data, percent)?;
        peak = peak.max(q);
        last = q;
    }
    println!("\nlargest q                          : {peak:8.3} kPa");
    match drained {
        true => println!("q at the end                       : {last:8.3} kPa"),
        false => println!(
            "q at the end                       : {last:8.3} kPa, su = {:.3} kPa, su / p0 = {:.4}",
            0.5 * last,
            0.5 * last / p0
        ),
    }
    // the strength that the test tends to
    let (name, strength) = match soil {
        Soil::CamClay(ModifiedCamClayParameters { m, .. })
        | Soil::Casm(CasmParameters { m, .. })
            if drained =>
        {
            ("critical state, 3 M p0 / (3 - M)", 3.0 * m * p0 / (3.0 - m))
        }
        Soil::Casm(c) => (
            match water.storage() == 0.0 {
                true => "critical state, M p0 (OCR/r)^Lambda",
                false => "critical state",
            },
            Clay::of_casm(c).undrained_strength(p0, ocr, water.storage(), c.r),
        ),
        Soil::CamClay(c) => (
            match water.storage() == 0.0 {
                true => "critical state, M p0 (OCR/2)^Lambda",
                false => "critical state",
            },
            Clay::new(c).undrained_strength(p0, ocr, water.storage(), 2.0),
        ),
        _ if drained => {
            let [Line { m, k, .. }, _] = soil.lines().expect("soil with a friction angle");
            (
                "strength, 3 (M p0 + k) / (3 - M)",
                3.0 * (m * p0 + k) / (3.0 - m),
            )
        }
        Soil::MohrCoulomb { strength: m, .. } if m.dilation_angle == 0.0 => {
            ("strength", soil.undrained(p0, ocr, water.storage())(1e9).1)
        }
        _ => ("", f64::NAN),
    };
    match (strength.is_nan(), soil) {
        (false, _) => println!(
            "{name:<35}: {strength:8.3} kPa, ratio {:.4}",
            last / strength
        ),
        (true, Soil::HardeningSoil(s)) if s.dilation_angle == 0.0 => {
            println!("strength                           : no closed form, see the exact q")
        }
        (true, _) => println!(
            "strength                           : none, as soil that dilates sucks at the water"
        ),
    }
    if !rough && drainage != Drainage::Ends {
        println!(
            "largest error of q, p, u, volume   : {:.3}, {:.3}, {:.3} kPa, {:.4} %",
            worst[0], worst[1], worst[2], worst[3]
        );
    }
    s.finish(
        &series,
        "the axial strain in %",
        ("triaxial.csv", csv),
        clock,
    )
}

/// The path as a test for an input file.
fn path_test(path: &StressPath, water: &Water) -> Result<Test> {
    let first = side_axial(path.start);
    let mut now = 0.0;
    let (mut times, mut pressure) = (Vec::new(), [vec![(0.0, 1.0)], vec![(0.0, 1.0)]]);
    for (k, segment) in path.segments.iter().enumerate() {
        let Drive::Stress { p, q } = segment.drive else {
            return Err(Error::Input(format!(
                "--e: segment {} of the path is driven by the strain. Its side pressure is a \
                 result, which an input file cannot give",
                k + 1
            )));
        };
        // without a permeability any time will do
        let time = match water.permeability {
            Some(_) => segment.days * DAY,
            None => 1.0,
        };
        let steps = segment.steps;
        times.extend((1..=steps).map(|i| now + time * i as f64 / steps as f64));
        now += time;
        let at = side_axial([p, q]);
        for c in 0..2 {
            pressure[c].push((now, at[c] / first[c]));
        }
    }
    let [side, top] = pressure;
    Ok(Test {
        name: "along a path of the stress",
        period: now,
        times,
        top: None,
        pressure: [Some(side), Some(top)],
    })
}

/// The triaxial test along a path from a file.
fn along_path(
    gpu: Gpu,
    n: usize,
    soil: &Soil,
    water: &Water,
    (file, path): (&str, &StressPath),
    export: Option<&str>,
) -> Result<()> {
    let ocr = soil.ocr(path.start)?;
    let drained = flag("--drained");
    let kind = if drained { "drained" } else { "undrained" };
    println!("================ {kind} triaxial test along a path ================\n");
    let (drainage, storage) = match drained {
        true => (water.drained(), f64::INFINITY),
        false => (Drainage::Closed, water.storage()),
    };
    let held = |[axis, _, base, _]: [bool; 4], c: usize| match c {
        0 => axis,
        _ => base, // the middle of the sample
    };
    let first = side_axial(path.start);
    let mut s = Sample::new(
        gpu,
        soil,
        (CYLINDER, [n, 2 * n]),
        (water, drainage),
        held,
        (first, ocr),
    )?;
    s.press([Some(first[0]), Some(first[1])], first)?;
    if let Some(export) = export {
        return export::write(&s.model(path_test(path, water)?, water), export);
    }
    let [p0, q0] = path.start;
    match soil {
        Soil::MohrCoulomb { .. } => println!("start     : p = {p0} kPa, q = {q0} kPa"),
        _ => println!("start     : p = {p0} kPa, q = {q0} kPa, OCR {ocr}"),
    }
    println!("path      : {file}, {} segments", path.segments.len());
    let timed = water.permeability.is_some();
    let days: f64 = path.segments.iter().map(|s| s.days).sum();
    water.print(drainage, if timed { days } else { 0.0 }, "until the end");
    println!(
        "
  segment     of the path; s: driven by the total stress, e: by the axial strain
  P           mean total pressure, in excess of that of the water before the test
  q           axial minus radial pressure
  p           mean effective pressure, average of the sample
  u           pressure of the water in excess of that before the test, average of the sample
  strain      axial strain, in percent
  volume      volume lost, in percent; negative where the soil dilates
  exact       {} for the column to its left, from the equations of the law in very small steps;
              none (-) once the soil has failed there
  Newton      iterations of Newton's method in this step
  GMRES       iterations of the linear solver, all Newton iterations together
  cuts        how often the step was halved because there was no convergence

segment  step      P kPa      q kPa    exact      p kPa    exact      u kPa    exact  strain %    exact  volume %    exact  Newton  GMRES  cuts",
        match drainage {
            Drainage::Ends => "solution for full drainage, a reference",
            _ => "solution",
        },
    );
    let mut series = Series::in_subfolder("triaxial", "path")?;
    series.write(&s.data, 0.0)?;
    let mut csv = format!(
        "segment,p_total_kpa,p_total_exact,q_kpa,q_exact,p_kpa,p_exact,u_kpa,u_exact,\
         ea_percent,ea_exact,ev_percent,ev_exact,pc_kpa,pc_exact,time_days\n\
         0,{p0},{p0},{q0},{q0},{p0},{p0},0,0,0,0,0,0,{pc},{pc},0\n",
        pc = cell(soil.preconsolidation(path.start, ocr))
    );
    let (law, history) = soil.law(path.start, ocr);
    let mut exact = Reference::new(law, storage, path.start, history);
    let clock = Instant::now();
    let (mut now, mut time, mut number) = (path.start, 0.0, 0u32);
    let mut worst = [0.0f64; 6];
    let mut stopped = None;
    'path: for (k, segment) in path.segments.iter().enumerate() {
        let from = now;
        let steps = segment.steps as f64;
        let days = if timed { segment.days / steps } else { 0.0 };
        let stress = matches!(segment.drive, Drive::Stress { .. });
        // displacements at the start, from which a plate moves the top
        let u = s.data.field(names::DISPLACEMENT)?;
        let plate: Vec<(usize, f64)> = s.top.iter().map(|&d| (d, u.data[d])).collect();
        for i in 1..=segment.steps {
            let (a, b) = ((i - 1) as f64, i as f64);
            let result = match segment.drive {
                Drive::Stress { p, q } => s.step(a, b, days * DAY, None, |s, x| {
                    let part = x / steps;
                    let at = [0, 1].map(|c| from[c] + part * ([p, q][c] - from[c]));
                    let [side, axial] = side_axial(at);
                    s.press([Some(side), Some(axial)], first)?;
                    Ok(Vec::new())
                }),
                Drive::Strain { strain, dp_dq } => {
                    let follow = Follow {
                        p: from[0],
                        q: from[1],
                        dp_dq,
                        first,
                    };
                    s.step(a, b, days * DAY, Some(&follow), |s, x| {
                        s.press([None, None], first)?;
                        let way = strain * x / steps * CYLINDER[1];
                        Ok(plate.iter().map(|&(d, u)| (d, u - way)).collect())
                    })
                }
            };
            // the part of the increment that was reached
            let part = match &result {
                Ok(_) => 1.0,
                Err(_) => (s.reached - a).clamp(0.0, 1.0),
            };
            now = match segment.drive {
                Drive::Stress { p, q } => {
                    let x = (a + part) / steps;
                    [from[0] + x * (p - from[0]), from[1] + x * (q - from[1])]
                }
                Drive::Strain { .. } => {
                    let side = s.side_pressure(first[0])?;
                    let q = s.axial_pressure()? - side;
                    [side + q / 3.0, q]
                }
            };
            time += part * days;
            let (p, _) = s.invariants()?;
            let values = [
                now[0],
                now[1],
                p,
                s.average("pore_pressure", 0)?,
                100.0 * s.axial_strain()?,
                100.0 * s.volume()?,
            ];
            let x = part / steps;
            let control = match segment.drive {
                Drive::Stress { p, q } => Control::Stress([x * (p - from[0]), x * (q - from[1])]),
                Drive::Strain { strain, dp_dq } => Control::Strain(x * strain, dp_dq),
            };
            if part > 0.0 {
                exact.advance(control, 20_000);
            }
            let solution = exact.state.map(|x| {
                [
                    x.total,
                    x.q,
                    x.p,
                    x.total - x.p,
                    100.0 * x.strain,
                    100.0 * x.volume,
                ]
            });
            if part > 0.0 {
                number += 1;
                let text = match solution {
                    Some(x) => {
                        for ((w, a), b) in worst.iter_mut().zip(values).zip(x) {
                            *w = w.max((a - b).abs());
                        }
                        x.map(|x| format!("{x:.3}"))
                    }
                    None => std::array::from_fn(|_| "-".into()),
                };
                let (newton, linear, cuts) = match &result {
                    Ok(t) => (t.newton.iterations, t.newton.linear_iterations, t.cuts),
                    Err(_) => (0, 0, MAX_CUTS),
                };
                println!(
                    "{:5} {}  {i:4}  {:9.3}  {:9.3}  {:>7}  {:9.3}  {:>7}  {:9.3}  {:>7}  {:8.3}  {:>7}  {:8.3}  {:>7}  {newton:6}  {linear:5}  {cuts:4}",
                    k + 1,
                    if stress { "s" } else { "e" },
                    values[0],
                    values[1],
                    text[1],
                    values[2],
                    text[2],
                    values[3],
                    text[3],
                    values[4],
                    text[4],
                    values[5],
                    text[5]
                );
                csv += &format!("{}", k + 1);
                for c in 0..6 {
                    let x = solution.map_or(String::new(), |x| x[c].to_string());
                    csv += &format!(",{},{x}", values[c]);
                }
                let pc = s.preconsolidation()?;
                // the reference has no size of a yield surface for Mohr-Coulomb
                let pce = (exact.state).map_or(f64::NAN, |x| x.size - soil.shift());
                let pce = if pc.is_nan() { pc } else { pce };
                csv += &format!(",{},{},{time}\n", cell(pc), cell(pce));
                series.write(&s.data, f64::from(number))?;
            }
            if let Err(e) = result {
                stopped = Some((k + 1, stress, e));
                break 'path;
            }
        }
    }
    println!(
        "\nend of the test     : P = {:.3} kPa, q = {:.3} kPa",
        now[0], now[1]
    );
    if let Some((k, stress, e)) = &stopped {
        println!("stopped in segment  : {k}, no solution beyond this stress ({e})");
        if *stress {
            println!(
                "                      The soil may have failed. Go on with a line 'strain, ...'."
            );
        }
    }
    if drainage != Drainage::Ends {
        println!(
            "largest error       : P {:.3}, q {:.3}, p {:.3}, u {:.3} kPa, strain {:.4}, volume {:.4} %",
            worst[0], worst[1], worst[2], worst[3], worst[4], worst[5]
        );
    }
    s.finish(&series, "the number of the step", ("path.csv", csv), clock)
}

/// The vertical pressures of the oedometer test.
fn pressures() -> Result<Vec<f64>> {
    let list = text("--pressures").unwrap_or("50,400,100,1600".into());
    let pressures: Option<Vec<f64>> = (list.split(','))
        .map(|p| {
            p.trim()
                .parse()
                .ok()
                .filter(|p: &f64| *p > 0.0 && p.is_finite())
        })
        .collect();
    (pressures.filter(|p| p.len() > 1)).ok_or_else(|| {
        Error::Input("--pressures needs two or more positive numbers, such as 50,400,100".into())
    })
}

fn oedometer(
    gpu: Gpu,
    n: usize,
    soil: &Soil,
    water: &Water,
    pressures: &[f64],
    export: Option<&str>,
) -> Result<()> {
    let steps = count("--stage-steps", 10)?;
    let first = pressures[0];
    let mut exact = soil.oedometer(first);
    let k0 = exact.at(first).map_or(f64::NAN, |x| x[1]);

    println!("================ oedometer test ================\n");
    let drainage = water.drained();
    let days = match water.permeability {
        Some(_) => option("--stage-duration", 1.0)?,
        None => 0.0,
    };
    let held = |[axis, outside, base, _]: [bool; 4], c: usize| match c {
        0 => axis || outside,
        1 => base,
        _ => false, // water leaves at the base too
    };
    let mut s = Sample::new(
        gpu,
        soil,
        (DISC, [n, n]),
        (water, drainage),
        held,
        ([k0 * first, first], 1.0),
    )?;
    if let Some(file) = export {
        let time = if days > 0.0 { days * DAY } else { 1.0 } / steps as f64;
        let mut top = vec![(0.0, 1.0)];
        for stage in pressures.windows(2) {
            for i in 1..=steps {
                let s = stage[0] * (stage[1] / stage[0]).powf(i as f64 / steps as f64);
                top.push((top.len() as f64 * time, s / first));
            }
        }
        let test = Test {
            name: "oedometer test",
            period: top.last().expect("not empty").0,
            times: top[1..].iter().map(|t| t.0).collect(),
            top: None,
            pressure: [None, Some(top)],
        };
        return export::write(&s.model(test, water), file);
    }
    println!("pressures : {pressures:?} kPa, {steps} increments from each to the next");
    water.print(drainage, days, "from each pressure to the next");
    println!("K0        : {k0:.4} at the start, from the law");
    println!(
        "
  s           vertical pressure, prescribed
  settlement  of the top
  e           void ratio, from the settlement
  K0          horizontal over vertical effective pressure, averages of the sample; above 1 after
              much unloading, as the ring holds the soil, and then q is negative
  u           pressure of the water in excess of that before the test, average of the sample
  exact       {} for the column to its left; none (-) once clay has yielded
              while it was unloaded
  Newton      iterations of Newton's method in this step
  GMRES       iterations of the linear solver, all Newton iterations together
  cuts        how often the step was halved because there was no convergence

step      s kPa  settlement mm        e    exact       K0    exact     u kPa  Newton  GMRES  cuts",
        match drainage {
            Drainage::Ends => "solution for full drainage, a reference",
            _ => "exact solution",
        }
    );
    let mut series = Series::in_subfolder("triaxial", "oedometer")?;
    series.write(&s.data, 0.0)?;
    let e0 = option("--void-ratio", 1.0)?;
    let mut csv = format!(
        "s_kpa,settlement_mm,p_kpa,p_exact,q_kpa,q_exact,ea_percent,ea_exact,ev_percent,ev_exact,\
         pc_kpa,pc_exact,void_ratio,void_ratio_exact,k0,k0_exact,u_kpa,time_days\n\
         {first},0,{p},{p},{q},{q},0,0,0,0,{pc},{pc},{e0},{e0},{k0},{k0},0,0\n",
        p = (1.0 + 2.0 * k0) / 3.0 * first,
        q = (1.0 - k0) * first,
        pc = cell(soil.preconsolidation([(1.0 + 2.0 * k0) / 3.0 * first, (1.0 - k0) * first], 1.0))
    );
    let clock = Instant::now();
    let (mut worst, mut step) = ([0.0f64; 2], 0);
    for stage in pressures.windows(2) {
        // equal ratios, as the void ratio is linear in the logarithm
        let pressure = |i: usize| stage[0] * (stage[1] / stage[0]).powf(i as f64 / steps as f64);
        for i in 1..=steps {
            step += 1;
            let time = days * DAY / steps as f64;
            let taken = s.step(pressure(i - 1), pressure(i), time, None, |s, pressure| {
                let forces: Vec<_> = (s.top.iter())
                    .map(|&d| (d, s.initial[d] * pressure / first))
                    .collect();
                let f = &mut s.data.field_mut(names::EXTERNAL_FORCE)?.data;
                forces.into_iter().for_each(|(d, v)| f[d] = v);
                Ok(Vec::new())
            })?;
            let now = pressure(i);
            let settlement = -s.data.field(names::DISPLACEMENT)?.data[s.top[0]];
            let e = e0 - (1.0 + e0) * settlement / DISC[1];
            let (p, q) = s.invariants()?;
            let k = (p - q / 3.0) / (p + 2.0 * q / 3.0);
            let u = s.average("pore_pressure", 0)?;
            let solution = exact.at(now).map(|[v, k, pc]| [e0 - (1.0 + e0) * v, k, pc]);
            let [ee, ke] = match solution {
                Some(x) => {
                    worst = [
                        worst[0].max((e - x[0]).abs()),
                        worst[1].max((k - x[1]).abs()),
                    ];
                    [x[0], x[1]].map(|x| format!("{x:.4}"))
                }
                None => ["-".into(), "-".into()],
            };
            let mm = 1000.0 * settlement;
            println!(
                "{step:4}  {now:9.2}  {mm:13.4}  {e:7.4}  {ee:>7}  {k:7.4}  {ke:>7}  {u:8.3}  {:6}  {:5}  {:4}",
                taken.newton.iterations, taken.newton.linear_iterations, taken.cuts
            );
            // p, q, strain, void ratio and K0; without strain sideways both strains are the same
            let strain = 100.0 * settlement / DISC[1];
            let [pe, qe, ea, ee, ke, pce] = match solution {
                Some([e, k, pc]) => {
                    let strain = 100.0 * (e0 - e) / (1.0 + e0);
                    [
                        (1.0 + 2.0 * k) / 3.0 * now,
                        (1.0 - k) * now,
                        strain,
                        e,
                        k,
                        pc,
                    ]
                    .map(cell)
                }
                None => std::array::from_fn(|_| String::new()),
            };
            let time = f64::from(step) / steps as f64 * days;
            let pc = cell(s.preconsolidation()?);
            csv += &format!(
                "{now},{mm},{p},{pe},{q},{qe},{strain},{ea},{strain},{ea},{pc},{pce},{e},{ee},{k},{ke},{u},{time}\n"
            );
            series.write(&s.data, f64::from(step))?;
        }
    }
    println!();
    if let Soil::CamClay(ModifiedCamClayParameters { lambda, .. })
    | Soil::Casm(CasmParameters { lambda, .. }) = soil
    {
        let index = lambda * 10f64.ln();
        println!("compression index, lambda ln(10) : {index:.4}");
    }
    if drainage != Drainage::Ends {
        println!("largest error of e               : {:.1e}", worst[0]);
        println!("largest error of K0              : {:.1e}", worst[1]);
    }
    s.finish(
        &series,
        "the number of the step",
        ("oedometer.csv", csv),
        clock,
    )
}

fn main() -> Result<()> {
    let kind = Kind::from_args()?;
    if flag("--drained") && flag("--undrained") {
        return Err(Error::Input(
            "choose one of --undrained and --drained".into(),
        ));
    }
    if flag("--undrained") && flag("--oedometer") && !flag("--triaxial") {
        return Err(Error::Input(
            "--undrained is for the triaxial test; the oedometer test is always drained".into(),
        ));
    }
    let n = cells(kind)?;
    if flag("--rowe") {
        if kind != Kind::Casm {
            return Err(Error::Input("--rowe is an option of --casm".into()));
        }
        if (flag("--oedometer") || !flag("--triaxial")) && !flag("--path") {
            return Err(Error::Input(
                "--rowe needs --triaxial or --path: in the oedometer test this flow rule has no unique solution; \
                 without it --k0 gives the ratio of the pressures there"
                    .into(),
            ));
        }
    }
    let soil = Soil::from_args(kind)?;
    let water = Water::from_args()?;
    let pressures = pressures()?;
    let both = flag("--triaxial") == flag("--oedometer");
    let undrained = (both || flag("--triaxial")) && !flag("--drained");
    if water.bulk_modulus.is_finite() && water.permeability.is_none() && !undrained {
        return Err(Error::Input(
            "--bulk-modulus needs water under pressure: --undrained or --permeability".into(),
        ));
    }
    if matches!(&soil, Soil::CamClay(ModifiedCamClayParameters { m, .. })
        | Soil::Casm(CasmParameters { m, .. }) if *m >= 3.0)
        && flag("--drained")
    {
        return Err(Error::Input(
            "--drained needs --m less than 3, or the clay never fails".into(),
        ));
    }
    let file = text("--path");
    let path = file.as_deref().map(StressPath::read).transpose()?;
    if path.is_some() {
        let others = [
            "--oedometer",
            "--rough",
            "--cell-pressure",
            "--strain",
            "--steps",
            "--duration",
            "--stage-duration",
            "--pressures",
            "--stage-steps",
        ];
        if let Some(o) = others.into_iter().find(|o| flag(o)) {
            return Err(Error::Input(format!("{o} does not work with --path")));
        }
    }
    let export = export::file()?;
    let (ctx, precision) =
        precision::device(flag("--cpu") || export.is_some(), precision::Default::F64)?;
    let gpu = ctx.as_ref().map(|c| (c, precision));
    if export.is_none() {
        host::print(10);
    }
    if let (Some(file), Some(path)) = (&file, &path) {
        let export = export.as_deref();
        return along_path(gpu, n, &soil, &water, (file, path), export);
    }
    // a file holds one test
    let name = |test: &str| {
        let file = std::path::Path::new(export.as_ref()?);
        if !both {
            return Some(file.display().to_string());
        }
        let stem = file.file_stem()?.to_string_lossy();
        let end = (file.extension()).map_or("inp".into(), |e| e.to_string_lossy());
        let file = file.with_file_name(format!("{stem}_{test}.{end}"));
        Some(file.display().to_string())
    };
    if both || flag("--triaxial") {
        let export = name("triaxial");
        triaxial(gpu, n, &soil, &water, export.as_deref())?;
    }
    if both {
        println!();
    }
    if both || flag("--oedometer") {
        let export = name("oedometer");
        oedometer(gpu, n, &soil, &water, &pressures, export.as_deref())?;
    }
    Ok(())
}
