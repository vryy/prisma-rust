//! Bearing capacity of a strip footing on soil, with Mohr-Coulomb plasticity or hardening
//! soil.
//!
//! A long, rigid footing is pushed into the ground until the soil below fails and is
//! squeezed out sideways. The soil has cohesion and friction.
//!
//! | option | material | stiffness |
//! |---|---|---|
//! | `--mohr-coulomb` (default) | [`MohrCoulomb`] | linear elastic until the soil fails |
//! | `--hardening-soil` | [`HardeningSoil`] | yields from the start, stiffer the higher the stress and several times stiffer for unloading |
//!
//! The strength is the same, so the pressure at failure is too, but not the way there.
//!
//! # Parameters of Mohr-Coulomb
//!
//! | option | | default |
//! |---|---|---|
//! | `--cohesion <kPa>` | cohesion `c` | 10 |
//! | `--friction <deg>` | friction angle `phi` | 20 |
//! | `--dilatancy <deg>` | dilatancy angle `psi`, up to the friction angle, which is associated flow; also `--dilation` | 10 |
//! | `--young <kPa>` | Young's modulus | 50000 |
//! | `--poisson <nu>` | Poisson's ratio, below 0.5 | 0.3 |
//!
//! # Additional parameters of hardening soil
//!
//! `--cohesion`, `--friction` (above 0) and `--dilatancy` (reached at failure) are those above, with
//! the same defaults. These take the place of `--young` and `--poisson`:
//!
//! | option | | default |
//! |---|---|---|
//! | `--e50 <kPa>` | `E50`: secant stiffness in the triaxial test at half the strength, cell pressure `pref` | 15000 |
//! | `--eoed <kPa>` | `Eoed`: tangent stiffness in the oedometer at the vertical pressure `pref` | `E50` |
//! | `--eur <kPa>` | `Eur`: Young's modulus for unloading and reloading at the pressure `pref` | 3 `E50` |
//! | `--poisson <nu>` | Poisson's ratio for unloading and reloading, below 0.5 | 0.2 |
//! | `--power <m>` | exponent `m` of the dependence of the three stiffnesses on the stress, 0 to 1 | 0.5 |
//! | `--pref <kPa>` | reference pressure `pref` | 100 |
//! | `--k0 <ratio>` | `K0`: horizontal over vertical pressure of normally consolidated soil | 1 - sin(phi) |
//! | `--failure-ratio <Rf>` | strength over the asymptote of the hyperbola in the triaxial test, 0 to below 1 | 0.9 |
//!
//! And the state of the ground at the start:
//!
//! | option | | default |
//! |---|---|---|
//! | `--surcharge <kPa>` | weight of the soil beside the footing, above its base | 20 |
//! | `--weight <kN/m3>` | weight of the soil below | 0 |
//! | `--ocr <ratio>` | overconsolidation ratio: largest vertical pressure in the past over the present one | 1 |
//!
//! Options of the other material are an error.
//!
//! **Initial stress.** The stiffness of hardening soil depends on the stress, so the ground does
//! not start without. The vertical pressure is that of the surcharge and the weight, and the
//! horizontal one `K0` times that. Settlements count from this state, and the pressure below
//! the footing starts at the surcharge. With Mohr-Coulomb the ground has neither weight nor
//! surcharge.
//!
//! # Pore water
//!
//! With `--permeability` the ground is saturated with water, which the footing puts under
//! pressure and which flows out at the surface beside the footing, with either material:
//!
//! | option | | default |
//! |---|---|---|
//! | `--permeability <m/s>` | hydraulic conductivity `k`; clay below about 1e-9, sand above 1e-5 | dry soil |
//! | `--duration <days>` | time until the settlement at the end is reached, at a constant rate | 1 |
//! | `--bulk-modulus <kPa>` | of the water; about 2.2e6, much less with air in it | incompressible |
//! | `--porosity <n>` | part of the volume that is water, between 0 and 1, for `--bulk-modulus` | 0.4 |
//!
//! `k` times the duration decides. If it is large the water leaves and the pressure at
//! failure is that of dry soil (**drained**). If it is small the soil keeps its volume
//! (**undrained**): the mean effective stress cannot grow under the footing, and neither can the
//! friction. Mohr-Coulomb soil without dilation, weight and surcharge has then the shear strength
//! `cu = c cos(phi)` everywhere, and the exact pressure at failure is
//!
//! ```text
//! q = (2 + pi) cu
//! ```
//!
//! With the default soil that is a third of the drained one: the same footing fails if it is
//! loaded fast and stands if it is loaded slowly. Use `--dilatancy 0`. Soil that dilates
//! without end sucks in water, or cannot, and then gets stronger without limit. In between, where
//! part of the water leaves, the run without dilation can stop as described under *Limits*; other
//! `--steps` help.
//!
//! The pressure of the water is that in excess of the hydrostatic one, so `--weight` is the weight
//! under buoyancy. The pressure below the footing includes that of the water. The footing itself,
//! the sides and the base are impermeable. Needs a quadratic `--shape` and small strain, and has no
//! `--e` and `--amg`.
//!
//! ## Fields in the VTK files
//!
//! Those that have to do with the water, besides `displacement`:
//!
//! | field | at | |
//! |---|---|---|
//! | `pressure` | nodes | pressure of the water in kPa, positive in compression, in excess of the hydrostatic one: 0 is the state before loading, not soil without water. Smooth, the best one for contours |
//! | `pore_pressure` | elements | the same, average of the element |
//! | `stress` | elements | effective stress, that of the soil skeleton, positive in tension: xx, yy, zz, xy, yz, xz. The total stress is `stress` minus `pore_pressure` in xx, yy and zz |
//! | `water_velocity` | elements | Darcy's velocity in m/s, where the water flows to |
//! | `external_flow` | nodes | volume of water supplied, here 0 |
//! | `pore_water` | elements | not a result but the parameters: `k / gamma_w` in x, y and z, the storage `S = n / Kw` (0 if incompressible), and the weight of the water in x, y and z, here 0 because the pressure is the excess one |
//! | `pore_water_old` | nodes | displacement and pressure at the start of the step, for the time integration |
//!
//! # Exact solution
//!
//! For weightless soil and associated flow the pressure at failure is that of
//! Prandtl (1921) and, with the surcharge `p`, Reissner (1924),
//!
//! ```text
//! q = c Nc + p Nq,   Nq = tan(45 + phi/2)^2 exp(pi tan(phi)),   Nc = (Nq - 1) / tan(phi)
//! ```
//!
//! Real soil dilates less than that (nonassociated flow) and then carries less. There is
//! no exact solution; the estimate of Davis (1968) puts reduced strength parameters
//! into this formula,
//!
//! ```text
//! c* = b c,   tan(phi*) = b tan(phi),   b = cos(psi) cos(phi) / (1 - sin(psi) sin(phi))
//! ```
//!
//! Hardening soil needs more settlement to fail than the default:
//! `--settlement 1000 --steps 200`.
//!
//! # Model
//!
//! One half of the ground in plane strain, 6 footing widths to the side and
//! 4 deep, with rollers at the sides and a fixed base. The settlement of the footing is
//! prescribed, not its load, because `K` is singular at failure. An increment that does
//! not converge is halved.
//!
//! **Finite strain** (`--updated-lagrangian` or `--total-lagrangian`). The solutions above are for
//! small strain: failure means that the pressure stays constant. With large deformation it does
//! not, because the footing sinks into the soil and pushes up the ground beside it. Use a larger
//! `--settlement` to see the difference. The pressure and the surcharge refer to the undeformed
//! area.
//!
//! # Limits
//!
//! * **Much less dilation than friction:** the equilibrium is not unique, and
//!   Newton's method has trouble at failure, the more so the finer the mesh. With 20 degrees
//!   of friction and less than 10 of dilation, expect many halved increments and long runs,
//!   and with more friction or almost no dilation also errors; other `--steps` can help.
//!   With the default of 10 degrees that begins with twice the default number of cells: 12 for
//!   `q8r` or `t6`, 6 for `t15`, which then needs hundreds of increments.
//!   This is a property of nonassociated plasticity without regularisation, not of the
//!   element. Associated flow has no such problem.
//! * **Increments:** `Eur` and the dilatancy of hardening soil are those of the start of an
//!   increment, so the curve depends a little on `--steps`.
//! * **Hardening soil in finite strain** can stop with an error at 300 to 500 mm: the surcharge
//!   pushes on the soft element beside the edge of the footing until it folds over. With
//!   `--surcharge 0`, `--rough` or `--shape q4` it goes on to 1000 mm.
//! * **`h20r` with hardening soil** needs `--ocr` above 1: normally consolidated soil has no
//!   shear stiffness between the two horizontal directions, whose stresses are equal, and that
//!   frees the modes without strain of this element.
//!
//! # Running
//!
//! `cargo run --release --example strip_footing -- [--mohr-coulomb | --hardening-soil] [options]`.
//! Besides those of the materials:
//!
//! | option | | default |
//! |---|---|---|
//! | `--cells <n>` | below half the footing | 6, `t15` 3 |
//! | `--settlement <mm>`, `--steps <n>` | of the footing, and in how many increments | 60, 60; with pore water 40, 80; hardening soil 200, 100 |
//! | `--unload` | unload to a fifth of the pressure at half the settlement, then go on | |
//! | `--small-strain`, `--updated-lagrangian`, `--total-lagrangian` | the last two are for large deformation, `NLGEOM` in Abaqus, and give the same pressure; `stress` is the Cauchy or the second Piola-Kirchhoff stress | small strain |
//! | `--bbar`, `--fbar` | with small and with finite strain: average the volume change over the element, for `--shape` `q4` (then the default) and `h8` | |
//! | `--shape <name>` | shape functions, see below | `q8r` |
//! | `--rough` | glue the soil to the footing | slides without friction |
//! | `--amg` | SA-AMG instead of an incomplete LU | |
//! | `--gpu-solve` | solve the linear systems on the GPU, directly ([`GpuLu`](prisma::gpu::GpuLu)), and on the CPU only those that fail there | on the CPU |
//! | `--e <file>` | only write the model as an input file, not with `--unload`. Mohr-Coulomb: for Abaqus, CalculiX or the program `prisma`; `--bbar`, `--fbar`: for `prisma` only; hardening soil: for `prisma` only, 2-D shapes | |
//! | `--out <folder>` | for all results | `output/strip_footing` |
//! | `--f32`, `--f64`, `--cpu` | assemble on the GPU in this precision, or on the CPU in f64 | GPU, f64 if it can |
//!
//! `--shape` is `t3`, `t6`, `t6m`, `t15`, `q4`, `q8`, `q9`, or in 3-D `h8`, `h20`, `h27`, `t4`, `t10`,
//! `t10m`, `w6`, `w15`, `p5`, `p13`: a slice of one cell without strain across it, which is the
//! same problem. Append `r` for reduced integration (not `t3`, `t6`, `t15`, `q4`, `t4`,
//! wedges and pyramids); `m` is for the modified elements, without `--permeability`. `q8r`, `q9r`, `h20r`, `h27r` and `t10` are the best here;
//! linear elements are too stiff by far, with `--bbar` or `--fbar` less so. Incompatible modes
//! do not work with these laws.
//!
//! Newton's method takes full steps, and if that fails starts again with line search. `K`
//! is unsymmetric, so the linear systems are solved with GMRES on the CPU, preconditioned
//! by an incomplete LU, which needs far fewer iterations here than SA-AMG (`--amg`), and with pore
//! water by a complete one. Assembly
//! runs on the GPU, or with `--cpu` on the CPU.
//!
//! All results are written to the folder of `--out`, `output/strip_footing` if not given:
//! `strip_footing.vtk`, the state at the end, `strip_footing.csv`, the curve, and `step_*.vtk`, the
//! state after each increment. Open `steps.vtk.series` there in ParaView; its time is the
//! settlement in mm (with `--unload` the path, down and up), with pore water the days since the
//! start. Step 0 is the ground before the footing moves.
//!
//! [`MohrCoulomb`]: prisma::materials::MohrCoulomb
//! [`HardeningSoil`]: prisma::materials::HardeningSoil

#[path = "common/amg_pcg.rs"]
mod amg_pcg;
#[path = "common/export.rs"]
mod export;
#[path = "common/host.rs"]
mod host;
#[path = "common/lagrangian.rs"]
mod lagrangian;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/precision.rs"]
mod precision;
#[path = "common/series.rs"]
mod series;

use amg_pcg::Solver;
use lagrangian::Strain;
use prisma::elements::pore_water::{begin_step, idle_dofs, interpolate_pressure, pressure_dof};
use prisma::elements::{
    Integration, PoreWater, PoreWaterParameters, PoreWaterPlugin, Shape, Solid, SolidPlugin,
};
use prisma::gpu::{GpuAssembler, Precision};
use prisma::materials::{
    FiniteHardeningSoil, FiniteMohrCoulomb, HardeningSoil, HardeningSoilParameters, MohrCoulomb,
    MohrCoulombParameters,
};
use prisma::model::{
    ElementType, Geostatic, Gravity, Increments, InitialStress, Law, Plasticity, Step, StressField,
};
use prisma::newton::Criterion;
use prisma::statics::{LineSearch, Statics, StaticsOptions};
use prisma::*;
use series::Series;
use std::cell::Cell;
use std::ops::Range;
use std::time::Instant;

/// Footing width and size of the ground, m.
const WIDTH: f64 = 2.0;
const SIDE: f64 = 6.0 * WIDTH;
const DEPTH: f64 = 4.0 * WIDTH;
/// Every cell is larger than its neighbour by this factor, away from the footing.
const GROWTH: f64 = 1.12;
/// m/s2, to split the weight for `--e`.
const GRAVITY: f64 = 9.81;
/// Unit weight of water, kN/m3.
const WATER: f64 = 9.81;
/// s
const DAY: f64 = 86400.0;
/// An increment is halved at most this often.
const MAX_CUTS: usize = 8;
/// With pore water, forces out of balance may be this part of the load on the footing.
const WET_TOL: f64 = 1e-5;
/// `--unload` stops at this part of the pressure, in increments smaller by this factor.
const UNLOAD_TO: f64 = 0.2;
const UNLOAD_STEP: f64 = 0.25;

/// The material with its parameters.
#[derive(Clone, Copy)]
enum Soil {
    MohrCoulomb {
        strength: MohrCoulombParameters,
        young: f64,
        poisson: f64,
    },
    Hardening {
        soil: HardeningSoilParameters,
        ocr: f64,
    },
}

impl Soil {
    fn from_args(hardening: bool) -> Result<Self> {
        let cohesion = option("--cohesion", 10.0)?;
        let friction_angle = option("--friction", 20.0)?;
        let dilation_angle = option("--dilatancy", option("--dilation", 10.0)?)?;
        if hardening {
            let e50 = option("--e50", 15e3)?;
            let usual = HardeningSoilParameters::new(cohesion, friction_angle, dilation_angle, e50);
            let soil = HardeningSoilParameters {
                eoed: option("--eoed", usual.eoed)?,
                eur: option("--eur", usual.eur)?,
                poisson_ur: option("--poisson", usual.poisson_ur)?,
                power: option("--power", usual.power)?,
                reference_pressure: option("--pref", usual.reference_pressure)?,
                k0_nc: option("--k0", usual.k0_nc)?,
                failure_ratio: option("--failure-ratio", usual.failure_ratio)?,
                ..usual
            };
            soil.cap()?; // checks the parameters
            let ocr = option("--ocr", 1.0)?;
            return Ok(Self::Hardening { soil, ocr });
        }
        let (young, poisson) = (option("--young", 50e3)?, option("--poisson", 0.3)?);
        if young == 0.0 || poisson >= 0.5 {
            let e = "needs --young above 0 and --poisson below 0.5";
            return Err(Error::Input(e.into()));
        }
        let strength = MohrCoulombParameters {
            cohesion,
            friction_angle,
            dilation_angle,
        };
        Ok(Self::MohrCoulomb {
            strength,
            young,
            poisson,
        })
    }
    /// Cohesion, friction and dilatancy angle.
    fn strength(&self) -> [f64; 3] {
        match self {
            Self::MohrCoulomb { strength: s, .. } => {
                [s.cohesion, s.friction_angle, s.dilation_angle]
            }
            Self::Hardening { soil: s, .. } => [s.cohesion, s.friction_angle, s.dilation_angle],
        }
    }
    /// The field with the plastic strain, its symbol and description.
    fn plastic_strain(&self) -> [&'static str; 3] {
        match self {
            Self::MohrCoulomb { .. } => [
                "equivalent_plastic_strain",
                "max p",
                "largest equivalent plastic strain (element average)",
            ],
            Self::Hardening { .. } => [
                "plastic_shear_strain",
                "max gamma",
                "largest plastic shear strain (element average)",
            ],
        }
    }
    fn solid(&self, shape: Shape, strain: Strain) -> Result<Solid> {
        match (self, strain.is_small()) {
            (Self::MohrCoulomb { .. }, true) => strain.solid(shape, MohrCoulomb),
            (Self::MohrCoulomb { .. }, false) => strain.solid(shape, FiniteMohrCoulomb),
            (Self::Hardening { .. }, true) => strain.solid(shape, HardeningSoil),
            (Self::Hardening { .. }, false) => strain.solid(shape, FiniteHardeningSoil),
        }
    }
    /// Parameters and initial stress. `vertical` is the vertical stress at a height.
    fn apply(
        &self,
        data: &mut GlobalData,
        element: &Solid,
        elems: Range<usize>,
        vertical: impl Fn(f64) -> f64,
    ) -> Result<()> {
        match *self {
            Self::MohrCoulomb {
                strength,
                young,
                poisson,
            } => {
                data.field_mut("youngs_modulus")?.fill(young);
                data.field_mut("poisson_ratio")?.fill(poisson);
                strength.apply(data, elems)
            }
            Self::Hardening { soil, ocr } => {
                soil.apply(data, elems.clone())?;
                soil.set_initial_stress(data, element, elems, ocr, |x| {
                    let v = vertical(x[1]);
                    [soil.k0_nc * v, v, soil.k0_nc * v, 0.0, 0.0, 0.0]
                })
            }
        }
    }
    /// For an input file.
    fn material(&self) -> model::Material {
        let (law, plasticity) = match *self {
            Self::MohrCoulomb {
                strength,
                young,
                poisson,
            } => (
                Law::Elastic { young, poisson },
                Some(Plasticity::MohrCoulomb(strength)),
            ),
            Self::Hardening { soil, ocr } => (Law::HardeningSoil { soil, ocr }, None),
        };
        model::Material {
            law: Some(law),
            plasticity,
            ..Default::default()
        }
    }
    fn print(&self) -> Result<()> {
        let [c, phi, psi] = self.strength();
        let flow = match psi == phi {
            true => "associated",
            false => "nonassociated",
        };
        let name = match self {
            Self::MohrCoulomb { .. } => "Mohr-Coulomb",
            Self::Hardening { .. } => "hardening soil",
        };
        println!("material  : {name}");
        println!("strength  : c = {c} kPa, phi = {phi} deg, psi = {psi} deg ({flow})");
        match self {
            Self::MohrCoulomb { young, poisson, .. } => {
                println!("stiffness : E = {young} kPa, nu = {poisson}");
            }
            Self::Hardening { soil: s, ocr } => {
                println!(
                    "stiffness : E50 = {} kPa, Eoed = {} kPa, Eur = {} kPa at pref = {} kPa",
                    s.e50, s.eoed, s.eur, s.reference_pressure
                );
                println!(
                    "            m = {}, nu_ur = {}, Rf = {}",
                    s.power, s.poisson_ur, s.failure_ratio
                );
                let (alpha, h) = s.cap()?;
                println!("cap       : alpha = {alpha:.3}, H = {h:.0} kPa, from Eoed and K0");
                println!("history   : K0 = {:.3}, OCR = {ocr}", s.k0_nc);
            }
        }
        Ok(())
    }
}

/// Whether the material is hardening soil, and the number of cells, if given. Fails for options
/// that do not exist or belong to the other material.
fn arguments() -> Result<(bool, Option<usize>)> {
    let bad = |m: String| Err(Error::Input(m));
    if let Some(other) = ["--amg", "--cpu"]
        .into_iter()
        .find(|o| flag("--gpu-solve") && flag(o))
    {
        return bad(format!("choose one of --gpu-solve and {other}"));
    }
    let hardening = flag("--hardening-soil");
    if hardening && flag("--mohr-coulomb") {
        return bad("choose one of --mohr-coulomb and --hardening-soil".into());
    }
    // options with a value, and those without
    let common = [
        "--e",
        "--friction",
        "--dilatancy",
        "--dilation",
        "--cohesion",
        "--poisson",
        "--settlement",
        "--steps",
        "--shape",
        "--permeability",
        "--duration",
        "--bulk-modulus",
        "--porosity",
        "--out",
    ];
    let mohr_coulomb = ["--young"];
    let hardening_soil = [
        "--e50",
        "--eoed",
        "--eur",
        "--power",
        "--pref",
        "--k0",
        "--failure-ratio",
        "--surcharge",
        "--weight",
        "--ocr",
    ];
    let flags = [
        "--mohr-coulomb",
        "--hardening-soil",
        "--unload",
        "--rough",
        "--amg",
        "--gpu-solve",
        "--cpu",
    ];
    let mut cells = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let a = a.as_str();
        if a == "--cells" {
            cells = Some(mesh_args::count(a, &mut args).map_err(Error::Input)?);
        } else if common.contains(&a) {
            args.next();
        } else if mohr_coulomb.contains(&a) || hardening_soil.contains(&a) {
            if hardening != hardening_soil.contains(&a) {
                let other = match hardening {
                    true => "--mohr-coulomb",
                    false => "--hardening-soil",
                };
                return bad(format!("{a} is an option of {other}"));
            }
            args.next();
        } else if !flags.contains(&a)
            && !precision::FLAGS.contains(&a)
            && !Strain::FLAGS.contains(&a)
            && !Strain::MEAN_DILATATION_FLAGS.contains(&a)
        {
            return bad(mesh_args::unknown(a, "--cells <n>"));
        }
    }
    precision::wanted().map_err(Error::Input)?;
    Ok((hardening, cells))
}
fn flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}
fn option(name: &str, default: f64) -> Result<f64> {
    let mut args = std::env::args().skip_while(|a| a != name);
    if args.next().is_none() {
        return Ok(default);
    }
    let value = args.next().and_then(|v| v.parse().ok());
    (value.filter(|v| *v >= 0.0))
        .ok_or_else(|| Error::Input(format!("{name} needs a number that is not negative")))
}
fn element(soil: &Soil, strain: Strain) -> Result<(Solid, Shape)> {
    let mut args = std::env::args().skip_while(|a| a != "--shape");
    let mean = strain.mean_dilatation()?;
    let name = match args.next() {
        None => if mean { "q4" } else { "q8r" }.to_string(),
        Some(_) => args.next().unwrap_or_default().to_lowercase(),
    };
    let base = name.trim_end_matches(['r', 'm']);
    let shape = match base {
        "t3" => Shape::T3,
        "t6" => Shape::T6,
        "t15" => Shape::T15,
        "q4" => Shape::Q4,
        "q8" => Shape::Q8,
        "q9" => Shape::Q9,
        "h8" => Shape::H8,
        "h20" => Shape::H20,
        "h27" => Shape::H27,
        "t4" => Shape::T4,
        "t10" => Shape::T10,
        "w6" => Shape::W6,
        "w15" => Shape::W15,
        "p5" => Shape::P5,
        "p13" => Shape::P13,
        _ => return Err(Error::Input(format!("--shape: unknown element '{name}'"))),
    };
    let e = soil.solid(shape, strain)?;
    let e = match &name[base.len()..] {
        "" if mean && matches!(shape, Shape::Q4 | Shape::H8) => e.mean_dilatation()?,
        _ if mean => return Strain::no_mean_dilatation(&name, "q4 or h8"),
        "" => e,
        "r" => e.reduced()?,
        "m" => e.modified()?,
        _ => return Err(Error::Input(format!("--shape: unknown element '{name}'"))),
    };
    Ok((e, shape))
}

/// Area of half the footing: 1 m thick in 2-D, one cell in 3-D.
fn footing_area(dim: usize, data: &GlobalData) -> f64 {
    let z = (dim == 3).then(|| (0..data.num_nodes()).map(|i| data.coords().get(i, 2)));
    0.5 * WIDTH * z.map_or(1.0, |z| z.fold(0.0, f64::max))
}

/// Edges of cells from `start` to `end`, the first one about `size` long.
fn graded(start: f64, end: f64, size: f64) -> Vec<f64> {
    let length = end - start;
    let n = (1.0 + length / size * (GROWTH - 1.0)).ln() / GROWTH.ln();
    let n = (n.round() as i32).max(1);
    let total = GROWTH.powi(n) - 1.0;
    (0..=n)
        .map(|i| start + length * (GROWTH.powi(i) - 1.0) / total)
        .collect()
}

/// Factors `Nc` and `Nq` of Prandtl and Reissner for `tan(phi)`.
fn bearing_capacity(tan_phi: f64) -> (f64, f64) {
    if tan_phi < 1e-9 {
        return (2.0 + std::f64::consts::PI, 1.0);
    }
    let n = (std::f64::consts::FRAC_PI_4 + 0.5 * tan_phi.atan()).tan();
    let nq = n * n * (std::f64::consts::PI * tan_phi).exp();
    ((nq - 1.0) / tan_phi, nq)
}

/// The element for an input file.
fn element_type(kernel: &str, shape: Shape, soil: &Soil) -> Result<ElementType> {
    let ends = |c| kernel.split('_').next().is_some_and(|e| e.ends_with(c));
    let reduced = ends('r');
    if shape.dim() == 3 && matches!(soil, Soil::Hardening { .. }) {
        let e = "--e needs a 2-D --shape for hardening soil";
        return Err(Error::Input(e.into()));
    }
    Ok(match (shape, reduced) {
        _ if ends('b') => ElementType::solid(shape).mean_dilatation(),
        _ if ends('m') => ElementType::solid(shape).with_integration(Integration::Modified),
        (Shape::H8, false) => ElementType::Hex8,
        (_, false) => ElementType::solid(shape),
        (_, true) => ElementType::solid(shape).with_integration(Integration::Reduced),
    })
}

/// The model for an input file. For hardening soil the loads that hold the initial stress are in
/// a step of their own.
struct Deck<'a> {
    data: &'a GlobalData,
    element: ElementType,
    soil: Soil,
    strain: Strain,
    surcharge: f64,
    weight: f64,
    settlement: f64,
    steps: f64,
    fixed: &'a [(usize, f64)],
    footing: &'a [usize],
}

impl Deck<'_> {
    fn hardening(&self) -> Option<HardeningSoilParameters> {
        match self.soil {
            Soil::Hardening { soil, .. } => Some(soil),
            Soil::MohrCoulomb { .. } => None,
        }
    }
    /// Nodal forces of the surcharge beside the footing.
    fn surcharge_forces(&self) -> Vec<(u32, usize, f64)> {
        let x = self.data.coords();
        let mut top: Vec<usize> = (0..self.data.num_nodes())
            .filter(|&i| x.get(i, 1).abs() < 1e-9 && x.get(i, 0) > 0.5 * WIDTH - 1e-9)
            .collect();
        top.sort_by(|&a, &b| x.get(a, 0).total_cmp(&x.get(b, 0)));
        let modified = ElementType::solid(Shape::T6).with_integration(Integration::Modified);
        let weights: &[f64] = match self.element.num_nodes() {
            _ if self.element == modified => &[0.25, 0.5, 0.25], // two linear parts
            4 => &[0.5, 0.5],
            _ => &[1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0], // Simpson's rule
        };
        let mut forces = vec![0.0; top.len()];
        let n = weights.len() - 1; // nodes per edge without the first
        for i in (0..top.len() - 1).step_by(n) {
            let length = x.get(top[i + n], 0) - x.get(top[i], 0);
            (weights.iter().enumerate())
                .for_each(|(k, w)| forces[i + k] -= self.surcharge * length * w);
        }
        (top.iter().zip(forces))
            .map(|(&n, f)| (n as u32, 1, f))
            .collect()
    }

    fn model(&self) -> Model {
        let dim = self.data.dim;
        let dofs = |d: &usize| ((d / dim) as u32, d % dim);
        let soil = model::Material {
            density: (self.weight > 0.0).then_some(self.weight / GRAVITY),
            ..self.soil.material()
        };
        let x = &self.data.coords().data;
        let conn = &self.data.connectivity;
        let mut m = export::model(self.element, x, conn, "SOIL", ("SOIL", soil), 1.0);
        for c in 0..dim {
            let nodes = self.fixed.iter().map(|b| dofs(&b.0)).filter(|d| d.1 == c);
            let nodes = nodes.map(|d| d.0).collect();
            export::prescribe(&mut m, &format!("FIX{}", c + 1), nodes, c, 0.0);
        }
        let footing: Vec<u32> = self.footing.iter().map(|d| dofs(d).0).collect();
        let geostatic = self.hardening().map(|_| Geostatic {
            point_loads: match self.surcharge > 0.0 {
                true => self.surcharge_forces(),
                false => Vec::new(),
            },
            gravity: match self.weight > 0.0 {
                true => vec![Gravity {
                    elements: (0..self.data.num_elements() as u32).collect(),
                    acceleration: [0.0, -GRAVITY, 0.0],
                }],
                false => Vec::new(),
            },
            fixed: (m.constraints.iter().map(|c| (c.0, c.1)))
                .chain(footing.iter().map(|&n| (n, 1)))
                .collect(),
        });
        export::prescribe(&mut m, "FOOTING", footing, 1, -self.settlement);

        let all: Vec<u32> = (0..self.data.num_elements() as u32).collect();
        let (name, option, note) = match self.soil {
            Soil::MohrCoulomb { .. } => ("Mohr-Coulomb soil", "--mohr-coulomb", ""),
            Soil::Hardening { .. } => (
                "hardening soil",
                "--hardening-soil",
                "The material is an extension of Prisma, not a keyword of Abaqus.\n",
            ),
        };
        let loads = geostatic.clone().unwrap_or_default();
        Model {
            title: format!(
                "Rigid strip footing on {name} (kN, m, kPa)\n\
                 One half in plane strain, {WIDTH} m wide footing.\n\
                 Written by the example strip_footing with {option} --e.\n{note}\
                 Pressure below the footing: minus its vertical force, divided by {} m2.",
                footing_area(dim, self.data)
            ),
            initial_stress: (self.hardening().into_iter())
                .map(|soil| InitialStress {
                    elements: all.clone(),
                    stress: StressField::Layered {
                        vertical: [
                            (-self.surcharge - self.weight * DEPTH, -DEPTH),
                            (-self.surcharge, 0.0),
                        ],
                        lateral: [soil.k0_nc; 2],
                    },
                })
                .collect(),
            step: Some(Step {
                name: "SETTLEMENT".into(),
                procedure: model::StepProcedure::Static,
                fixed_increments: false,
                nlgeom: !self.strain.is_small(),
                increments: Increments {
                    initial: 1.0 / self.steps,
                    period: 1.0,
                    min: 1e-6,
                    max: 1.0 / self.steps,
                },
                load_history: None,
                point_loads: loads.point_loads,
                gravity: loads.gravity,
            }),
            geostatic,
            ..m
        }
    }
}

/// What the footing does.
#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Load,
    Unload,
    Reload,
}

#[path = "common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "Bearing capacity of a strip footing on soil, with Mohr-Coulomb plasticity or hardening soil.",
        "[--mohr-coulomb | --hardening-soil] [--cohesion <kPa>] [--friction <deg>]
         [--dilatancy <deg>] [--young <kPa>] [--poisson <nu>] [--e50 <kPa>]
         [--eoed <kPa>] [--eur <kPa>] [--power <m>] [--pref <kPa>] [--k0 <ratio>]
         [--failure-ratio <Rf>] [--surcharge <kPa>] [--weight <value>] [--ocr <OCR>]
         [--permeability <m/s>] [--duration <days>] [--bulk-modulus <kPa>]
         [--porosity <n>] [--cells <n>] [--settlement <mm>] [--steps <n>] [--unload]
         [--small-strain] [--updated-lagrangian] [--total-lagrangian] [--bbar] [--fbar]
         [--shape <name>] [--rough] [--amg] [--gpu-solve] [--e <file>] [--out <folder>]
         [--f32] [--f64] [--cpu]",
    ) {
        return Ok(());
    }
    let strain = Strain::from_args(&[Strain::Small, Strain::Updated, Strain::Total])?;
    let (hardening, cells) = arguments()?;
    let soil = Soil::from_args(hardening)?;
    let wet = flag("--permeability");
    let (settlement, steps, surcharge) = match (hardening, wet) {
        (true, _) => (200.0, 100.0, 20.0),
        (false, false) => (60.0, 60.0, 0.0),
        // undrained soil fails after a few mm
        (false, true) => (40.0, 80.0, 0.0),
    };
    let settlement = option("--settlement", settlement)? / 1000.0;
    let steps = option("--steps", steps)?;
    let surcharge = option("--surcharge", surcharge)?;
    let weight = option("--weight", 0.0)?;
    let [cohesion, friction, dilatancy] = soil.strength();
    if steps < 1.0 || settlement == 0.0 {
        return Err(Error::Input("no steps or settlement".into()));
    }
    if hardening && cohesion + surcharge == 0.0 {
        let e = "soil without cohesion needs a --surcharge";
        return Err(Error::Input(e.into()));
    }

    // water in the pores: permeability and time until the end
    let permeability = option("--permeability", 0.0)?;
    let duration = option("--duration", 1.0)? * DAY;
    if wet {
        let dry_only = ["--amg", "--e"].into_iter().find(|f| flag(f));
        if let Some(f) = dry_only.or((!strain.is_small()).then_some("finite strain")) {
            let e = format!("--permeability does not work with {f}");
            return Err(Error::Input(e));
        }
    } else if let Some(o) =
        (["--duration", "--bulk-modulus", "--porosity"].into_iter()).find(|o| flag(o))
    {
        return Err(Error::Input(format!("{o} needs --permeability")));
    }
    let mut water_parameters = PoreWaterParameters::new(permeability, WATER);
    let porosity = option("--porosity", 0.4)?;
    let bulk_modulus = option("--bulk-modulus", f64::INFINITY)?;
    if flag("--bulk-modulus") {
        water_parameters = water_parameters.compressible(bulk_modulus, porosity)?;
    } else if flag("--porosity") {
        return Err(Error::Input("--porosity needs --bulk-modulus".into()));
    }

    // mesh: box with unit cells, then moved to the graded positions
    let (element, shape) = element(&soil, strain)?;
    // T15 has twice as many nodes along an edge as the quadratic elements
    let n = cells.unwrap_or(if shape == Shape::T15 { 3 } else { 6 });
    let dim = shape.dim();
    let size = 0.5 * WIDTH / n as f64;
    let mut xs: Vec<f64> = (0..n).map(|i| i as f64 * size).collect();
    xs.extend(graded(0.5 * WIDTH, SIDE, size));
    let ys: Vec<f64> = (graded(0.0, DEPTH, size).iter().rev())
        .map(|d| -d)
        .collect();
    let zs = vec![0.0, size]; // only in 3-D
    let (nx, ny) = (xs.len() - 1, ys.len() - 1);
    let (mut coords, conn) = mesh_gen::box_mesh(shape, [nx, ny, 1], [nx as f64, ny as f64, 1.0]);
    for x in coords.chunks_mut(dim) {
        // nodes between the corners keep their place in the cell
        for (x, at) in x.iter_mut().zip([&xs, &ys, &zs]) {
            let i = (*x + 1e-6).floor() as usize;
            let j = (*x - 1e-6).ceil() as usize;
            *x = at[i] + (*x - i as f64) * (at[j] - at[i]);
        }
    }

    // model
    let kernel = ElementKernel::name(&element).to_string();
    let commit = format!("{kernel}_commit"); // accepts the history after each step
    let mut data = GlobalData::new(dim, dim + usize::from(wet), coords)?;
    let mut kernels = vec![kernel.as_str(), &commit];
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element.clone()))?;
    if wet && kernel.split('_').next().is_some_and(|e| e.ends_with('m')) {
        return Err(Error::Input(
            "--permeability needs another --shape: the water has the displacements of t6, not \
             those of t6m"
                .into(),
        ));
    }
    let water = wet.then(|| PoreWater::new(shape)).transpose()?;
    let water_kernel = water.as_ref().map(|w| w.name().to_string());
    kernels.extend(water_kernel.as_deref());
    if let Some(water) = water {
        plugins.add(PoreWaterPlugin::from(water))?;
    }
    let elems = data.add_block("soil", shape.num_nodes(), &conn, &kernels)?;
    plugins.setup(&mut data)?;
    if wet {
        water_parameters.apply(&mut data, elems.clone())?;
    }
    soil.apply(&mut data, &element, elems, |y| weight * y - surcharge)?;

    // boundary conditions
    let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
    let mut fixed = Vec::new();
    let mut footing = Vec::new(); // vertical dofs
    for i in 0..data.num_nodes() {
        let (x, y) = (data.coords().get(i, 0), data.coords().get(i, 1));
        let below = near(y, 0.0) && x < 0.5 * WIDTH + 1e-9;
        let base = near(y, -DEPTH);
        if near(x, 0.0) || near(x, SIDE) || base || (below && flag("--rough")) {
            fixed.push((data.dof(i, 0), 0.0));
        }
        if dim == 3 {
            fixed.push((data.dof(i, 2), 0.0)); // plane strain
        }
        if base {
            fixed.push((data.dof(i, 1), 0.0));
        }
        if below {
            footing.push(data.dof(i, 1));
        }
        if wet && near(y, 0.0) && !below {
            fixed.push((pressure_dof(&data, i), 0.0)); // the water leaves here
        }
    }
    if wet {
        fixed.extend(idle_dofs(&data));
        fixed.sort_by_key(|b| b.0);
        fixed.dedup_by_key(|b| b.0);
    }

    if let Some(file) = export::file()? {
        if flag("--unload") {
            return Err(Error::Input("an input file has no --unload".into()));
        }
        let deck = Deck {
            data: &data,
            element: element_type(&kernel, shape, &soil)?,
            soil,
            strain,
            surcharge,
            weight,
            settlement,
            steps: steps.round(),
            fixed: &fixed,
            footing: &footing,
        };
        return export::write(&deck.model(), &file);
    }

    // The forces that hold the initial stress are the surcharge, the weight and the reactions.
    // So the residual without displacement is the load of all dofs that are free. Without initial stress it
    // is zero.
    let area = footing_area(dim, &data);
    let initial = cpu::assemble(&mut data, &plugins)?.1;
    let mut load = initial.clone();
    for d in fixed.iter().map(|b| b.0).chain(footing.iter().copied()) {
        load[d] = 0.0;
    }
    data.field_mut(names::EXTERNAL_FORCE)?.data = load;
    // Pressure below the footing. The outermost node also carries surcharge beside the
    // footing, so take the change of the reactions, from a pressure equal to the surcharge.
    let mean_pressure =
        |r: &[f64]| surcharge - footing.iter().map(|&d| r[d] - initial[d]).sum::<f64>() / area;

    // device
    let (ctx, precision) = precision::device(flag("--cpu"), precision::Default::F64)?;
    let gpu_solve = flag("--gpu-solve");
    if gpu_solve && ctx.is_none() {
        return Err(Error::Input("--gpu-solve: no GPU".into()));
    }
    let asm = (ctx.as_ref())
        .map(|c| GpuAssembler::with_precision(c, &data, &plugins, precision))
        .transpose()?;
    let options = StaticsOptions {
        tol: match precision {
            Precision::F64 => 1e-7,
            Precision::F32 => 1e-4,
        },
        residual_tol: 0.0,
        line_search: LineSearch::WhenNeeded,
        max_iter: 15,
        max_iter_line_search: 30,
        criterion: Criterion::Residual, // there is no potential energy
    };

    let (sin_phi, cos_phi) = friction.to_radians().sin_cos();
    let (sin_psi, cos_psi) = dilatancy.to_radians().sin_cos();
    let davis = cos_psi * cos_phi / (1.0 - sin_psi * sin_phi);
    let failure = |b: f64| {
        let (nc, nq) = bearing_capacity(b * sin_phi / cos_phi);
        (b * cohesion * nc + surcharge * nq, nc, nq)
    };
    let (exact, nc, nq) = failure(1.0);
    let estimate = failure(davis).0;
    println!(
        "device    : {} [{precision:?}]",
        (ctx.as_ref()).map_or("CPU".to_string(), |c| c.describe())
    );
    host::print(10);
    println!(
        "mesh      : {} {kernel} elements, {} dofs, {n} cells below half the footing",
        data.num_elements(),
        data.num_dofs()
    );
    soil.print()?;
    println!("ground    : surcharge {surcharge} kPa, weight {weight} kN/m3");
    if wet {
        println!(
            "water     : permeability {permeability:.2e} m/s, {} days until the end",
            duration / DAY
        );
        match water_parameters.storage {
            0.0 => println!("            incompressible"),
            _ => println!("            bulk modulus {bulk_modulus:.3e} kPa, porosity {porosity}"),
        }
    }
    println!("strain    : {}", strain.describe());
    println!(
        "footing   : {WIDTH} m wide, rigid, {}",
        if flag("--rough") { "rough" } else { "smooth" }
    );
    println!(
        "solver    : Newton, with line search if needed; GMRES with {}",
        if gpu_solve {
            "a complete LU on the GPU (if that fails, on the CPU)"
        } else if flag("--amg") {
            "SA-AMG on the CPU"
        } else if wet {
            "a complete LU on the CPU"
        } else {
            "an incomplete LU on the CPU (if that fails, a complete one in 2-D, SA-AMG in 3-D)"
        }
    );
    let [plastic_strain, symbol, description] = soil.plastic_strain();
    // one more column with water
    let (water_text, water_head) = match wet {
        true => (
            "\n  max water   largest pressure of the water in excess of the hydrostatic one",
            "  max water kPa",
        ),
        false => ("", ""),
    };
    println!(
        "
  settlement  of the footing, prescribed
  pressure    mean pressure below the footing, from the reactions
  q/Prandtl   the same relative to Prandtl and Reissner's solution for weightless soil and
              associated flow, {exact:.2} kPa{water_text}
  stiffness   change of the pressure over that of the settlement, in this increment
  {symbol:<10}  {description}
  Newton      iterations of Newton's method in this increment
  short       those whose step the line search shortened; 0 if full steps converged
  GMRES       iterations of the linear solver, all Newton iterations together
  cuts        how often the increment was halved because there was no convergence

step  settlement mm  pressure kPa  q/Prandtl{water_head}  stiffness MPa/m  {symbol:>9}  Newton  short  GMRES  cuts"
    );

    let mut solver = Solver::gmres(!flag("--amg"), fixed.len() + footing.len());
    if wet {
        // undrained soil at failure is too close to singular for an incomplete one
        solver = solver.complete();
    }
    if let (true, Some(ctx)) = (gpu_solve, &ctx) {
        solver = solver.on_gpu(ctx, precision);
    }
    let mut csv = format!("settlement_mm,pressure_kpa\n0,{surcharge}\n");
    let mut series = Series::from_args("strip_footing")?;
    series.write(&data, 0.0)?;
    let mut path = 0.0; // of the footing, down and up
    let time = Instant::now();
    let full = settlement / steps.round();
    let (mut done, mut increment, mut step) = (0.0, full, 0);
    let mut last: Option<(f64, Vec<f64>)> = None; // increment and its displacement
    let (mut newton, mut discarded, mut cuts) = (0, 0, 0);
    let (mut pressure, mut peak) = (surcharge, surcharge);
    let mut phase = Phase::Load;
    let mut stiffness = Vec::new(); // of the increments, with their phase
    while done < settlement * (1.0 - 1e-9) {
        let start = data.field(names::DISPLACEMENT)?.data.clone();
        let mut tries = 0;
        let solves = Cell::new(0);
        let direction = if phase == Phase::Unload { -1.0 } else { 1.0 };
        let stats = loop {
            if phase != Phase::Unload {
                increment = increment.min(settlement - done);
            }
            // start with the last increment: the same soil goes on yielding
            if let Some((size, du)) = &last {
                let u = &mut data.field_mut(names::DISPLACEMENT)?.data;
                (u.iter_mut().zip(du)).for_each(|(u, d)| *u += d * increment / size);
            }
            let mut bc = fixed.clone();
            let target = done + direction * increment;
            bc.extend(footing.iter().map(|&d| (d, -target)));
            if wet {
                // with the state before the step, not the guess for its end
                let guess = std::mem::replace(
                    &mut data.field_mut(names::DISPLACEMENT)?.data,
                    start.clone(),
                );
                begin_step(&mut data, asm.as_ref(), duration * increment / settlement)?;
                data.field_mut(names::DISPLACEMENT)?.data = guess;
            }
            let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
                solves.set(solves.get() + 1);
                solver.solve(k, d, rhs, du)
            };
            solves.set(0);
            // Undrained soil at failure hardly resists, so corrections stay large.
            let options = StaticsOptions {
                residual_tol: if wet { WET_TOL * pressure * area } else { 0.0 },
                ..options
            };
            let result = Statics::new(&mut data, &plugins, &bc)
                .gpu(asm.as_ref())
                .linear_solver(&mut linear)
                .solve(&options);
            match result {
                Ok(stats) => {
                    discarded += stats.discarded;
                    break stats.newton;
                }
                Err(e) if tries == MAX_CUTS => return Err(e),
                Err(_) => discarded += solves.get(),
            }
            data.field_mut(names::DISPLACEMENT)?.data = start.clone();
            tries += 1;
            increment *= 0.5;
        };
        done += direction * increment;
        step += 1;
        newton += stats.iterations;
        cuts += tries;
        let u = &data.field(names::DISPLACEMENT)?.data;
        let du = u.iter().zip(&start).map(|(u, s)| u - s).collect();
        last = Some((increment, du));

        // the last assembly of Newton's method was at the solution
        let r = match &asm {
            Some(asm) => {
                asm.assemble();
                let r = asm.download_residual()?;
                let mut results = vec!["stress", plastic_strain];
                if hardening {
                    results.push("preconsolidation_pressure");
                }
                if wet {
                    results.extend(["pore_pressure", "water_velocity"]);
                }
                for field in results {
                    asm.download_field(&mut data, field)?;
                }
                asm.run_stage(COMMIT_STATE);
                r
            }
            None => {
                let r = cpu::assemble(&mut data, &plugins)?.1;
                cpu::run_stage(&mut data, &plugins, COMMIT_STATE)?;
                r
            }
        };
        let before = std::mem::replace(&mut pressure, mean_pressure(&r));
        peak = pressure.max(peak);
        let k = (pressure - before) / (direction * increment) / 1000.0;
        stiffness.push((phase, k));
        let water = match wet {
            true => {
                let u = &data.field(names::DISPLACEMENT)?.data;
                let p = u.iter().skip(dim).step_by(dim + 1);
                format!("  {:13.2}", p.copied().fold(0.0, f64::max))
            }
            false => String::new(),
        };
        let p = &data.field(plastic_strain)?.data;
        println!(
            "{step:4}  {:13.3}  {pressure:12.2}  {:9.4}{water}  {k:15.2}  {:9.4}  {:6}  {:5}  {:5}  {tries:4}",
            1000.0 * done,
            pressure / exact,
            p.iter().copied().fold(0.0, f64::max),
            stats.iterations,
            stats.steps.iter().filter(|&&s| s < 1.0).count(),
            stats.linear_iterations,
        );
        csv += &format!("{},{pressure}\n", 1000.0 * done);
        path += increment;
        let time = match wet {
            true => path / settlement * duration / DAY,
            false => 1000.0 * path,
        };
        series.write(&data, time)?;

        let next = match phase {
            Phase::Load if flag("--unload") && done >= 0.5 * settlement => Phase::Unload,
            Phase::Unload if pressure <= UNLOAD_TO * peak => Phase::Reload,
            _ => phase,
        };
        if next != phase {
            phase = next;
            last = None; // the soil turns round
            increment = UNLOAD_STEP * full;
        } else if tries == 0 && phase != Phase::Unload {
            increment = (2.0 * increment).min(full);
        }
    }

    println!("\npressure at the end            : {pressure:8.2} kPa");
    println!(
        "Prandtl-Reissner, associated   : {exact:8.2} kPa  (Nc = {nc:.2}, Nq = {nq:.2}), ratio {:.4}",
        pressure / exact
    );
    if dilatancy != friction {
        println!(
            "Davis' estimate for psi = {dilatancy:<5}: {estimate:8.2} kPa, ratio {:.4}",
            pressure / estimate
        );
    }
    if wet && !hardening && dilatancy == 0.0 && surcharge == 0.0 && weight == 0.0 {
        let undrained = bearing_capacity(0.0).0 * cohesion * cos_phi;
        println!(
            "undrained, (2 + pi) c cos(phi) : {undrained:8.2} kPa, ratio {:.4}",
            pressure / undrained
        );
    }
    println!(
        "stiffness, first increment     : {:8.2} MPa/m",
        stiffness[0].1
    );
    if let Some(i) = stiffness.iter().position(|s| s.0 == Phase::Unload) {
        let (loading, unloading) = (stiffness[i - 1].1, stiffness[i].1);
        println!(
            "stiffness, loading / unloading : {loading:8.2} / {unloading:.2} MPa/m, ratio {:.1}",
            unloading / loading
        );
    }
    println!(
        "\nsolve   : {step} increments, {cuts} cuts, {newton} Newton iterations \
         and {discarded} more in tries that failed, {:.1} s",
        time.elapsed().as_secs_f64()
    );
    solver.print_summary();
    if wet {
        interpolate_pressure(&mut data)?;
    }
    let io_error = |e: std::io::Error| Error::Input(format!("cannot write the result: {e}"));
    io::write_vtk(&data, series.path("strip_footing.vtk")).map_err(io_error)?;
    std::fs::write(series.path("strip_footing.csv"), csv).map_err(io_error)?;
    println!(
        "output  : {}, {}",
        series.path("strip_footing.vtk").display(),
        series.path("strip_footing.csv").display()
    );
    series.print(match (wet, flag("--unload")) {
        (true, _) => "in days",
        (false, false) => "the settlement in mm",
        (false, true) => "the path of the footing in mm, down and up",
    });
    solver.print_memory(&data, asm.as_ref());
    Ok(())
}
