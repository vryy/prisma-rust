//! Settlement and bearing capacity of a strip footing on hardening soil.
//!
//! The problem of `strip_footing`, a rigid footing pushed into the ground until the soil
//! fails, with [`HardeningSoil`] instead of Mohr-Coulomb plasticity. The strength is the
//! same, so the pressure at failure is too. The way there is not: the soil yields from
//! the start, so the settlement curve is bent all along, the stiffness depends on the stress,
//! and unloading (`--unload`) is several times stiffer than loading.
//!
//! **Initial stress.** The stiffness depends on it, so the ground does not start without. The
//! footing lies below the surface of the ground, and the soil beside it is replaced by its
//! weight, the `--surcharge`. `--weight` adds the weight of the soil below. The horizontal
//! pressure is `K0 = 1 - sin(phi)` times the vertical one. Settlements count from this state,
//! and the pressure below the footing starts at the surcharge.
//!
//! **Failure.** For weightless soil and associated flow (dilatancy angle = friction angle)
//! the pressure at failure is exactly that of Prandtl (1921) and Reissner (1924),
//!
//! ```text
//! q = c Nc + p Nq,   Nq = tan(45 + phi/2)^2 exp(pi tan(phi)),   Nc = (Nq - 1) / tan(phi)
//! ```
//!
//! with the surcharge `p`. With less dilation soil carries a little less, and with weight more.
//!
//! The model is one half of the ground in plane strain, 6 footing widths to the side and
//! 4 deep, with rollers at the sides and a fixed base. The settlement of the footing is
//! prescribed. An increment that does not converge is halved. The stiffness for unloading
//! and the dilatancy are those of the start of an increment, so the curve depends a little on
//! `--steps`.
//!
//! Run: `cargo run --release --example strip_footing_hardening_soil [cells] [options]`, with
//! `cells` below half the footing, default 6.
//!
//! | option | | default |
//! |---|---|---|
//! | `--friction <deg>` | friction angle | 20 |
//! | `--dilatancy <deg>` | dilatancy angle at failure, up to the friction angle; also `--dilation` | 10 |
//! | `--cohesion <kPa>` | | 10 |
//! | `--e50 <kPa>` | secant stiffness in the triaxial test at 100 kPa | 15000 |
//! | `--eoed <kPa>` | tangent stiffness in the oedometer at 100 kPa | `e50` |
//! | `--eur <kPa>` | stiffness for unloading and reloading at 100 kPa | 3 `e50` |
//! | `--power <m>` | exponent of the dependence on the stress, 0 to 1 | 0.5 |
//! | `--poisson <nu>` | Poisson's ratio for unloading and reloading | 0.2 |
//! | `--surcharge <kPa>` | weight of the soil beside the footing | 20 |
//! | `--weight <kN/m3>` | of the soil below | 0 |
//! | `--ocr <ratio>` | largest vertical pressure in the past over the present one | 1 |
//! | `--settlement <mm>`, `--steps <n>` | of the footing, and in how many increments | 200, 100 |
//! | `--unload` | unload to a fifth of the pressure at half the settlement, then go on | |
//! | `--shape <name>` | shape functions, as for `strip_footing` | `q8r` |
//! | `--rough` | glue the soil to the footing | slides without friction |
//! | `--amg` | SA-AMG instead of an incomplete LU | |
//! | `--inp <file>` | only write the model as an input file for the program `prisma`; 2-D shapes, not with `--unload` | |
//! | `--f32`, `--cpu` | assemble in f32, on the CPU | GPU, f64 if it can |
//!
//! Solver, choice of elements and trouble with much less dilation than friction are those of
//! `strip_footing`: sand with 32 degrees of friction and 2 of dilation stops with an error at a
//! settlement of about 140 mm. `h20r` needs `--ocr` above 1: normally consolidated soil has no
//! shear stiffness between the two horizontal directions, whose stresses are equal, and that
//! frees the modes without strain of this element. Failure needs more than the default settlement:
//! `--settlement 1000 --steps 200`.
//!
//! Writes `strip_footing_hardening_soil.vtk` and `.csv`, the curve.
//!
//! [`HardeningSoil`]: prisma::materials::HardeningSoil

#[path = "common/amg_pcg.rs"]
mod amg_pcg;

use amg_pcg::Solver;
use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{HardeningSoil, HardeningSoilParameters};
use prisma::newton::Criterion;
use prisma::statics::{LineSearch, Statics, StaticsOptions};
use prisma::*;
use std::cell::Cell;
use std::time::Instant;

/// Footing width and size of the ground, m.
const WIDTH: f64 = 2.0;
const SIDE: f64 = 6.0 * WIDTH;
const DEPTH: f64 = 4.0 * WIDTH;
/// Options with a value, and those without.
const OPTIONS: [&str; 16] = [
    "--inp",
    "--friction",
    "--dilatancy",
    "--dilation",
    "--cohesion",
    "--e50",
    "--eoed",
    "--eur",
    "--power",
    "--poisson",
    "--surcharge",
    "--weight",
    "--ocr",
    "--settlement",
    "--steps",
    "--shape",
];
const FLAGS: [&str; 5] = ["--unload", "--rough", "--amg", "--f32", "--cpu"];
/// Every cell is larger than its neighbour by this factor, away from the footing.
const GROWTH: f64 = 1.12;
/// m/s2, to split the weight for `--inp`.
const GRAVITY: f64 = 9.81;
/// An increment is halved at most this often.
const MAX_CUTS: usize = 8;
/// `--unload` stops at this part of the pressure, in increments smaller by this factor.
const UNLOAD_TO: f64 = 0.2;
const UNLOAD_STEP: f64 = 0.25;

/// Fields to fetch from the GPU after each increment.
const RESULTS: [&str; 3] = [
    "stress",
    "plastic_shear_strain",
    "preconsolidation_pressure",
];

/// The number of cells. Fails for options that do not exist.
fn arguments() -> Result<usize> {
    let mut cells = 6;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if OPTIONS.contains(&a.as_str()) {
            args.next();
        } else if !FLAGS.contains(&a.as_str()) {
            cells = (a.parse().ok().filter(|&n| n > 0))
                .ok_or_else(|| Error::Input(format!("unknown argument '{a}'")))?;
        }
    }
    Ok(cells)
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
fn element() -> Result<(Solid, Shape)> {
    let mut args = std::env::args().skip_while(|a| a != "--shape");
    let name = match args.next() {
        None => "q8r".to_string(),
        Some(_) => args.next().unwrap_or_default().to_lowercase(),
    };
    let base = name.trim_end_matches('r');
    let shape = match base {
        "q4" => Shape::Q4,
        "q8" => Shape::Q8,
        "q9" => Shape::Q9,
        "h8" => Shape::H8,
        "h20" => Shape::H20,
        "h27" => Shape::H27,
        "t4" => Shape::T4,
        "t10" => Shape::T10,
        _ => return Err(Error::Input(format!("--shape: unknown element '{name}'"))),
    };
    let e = Solid::new(shape, HardeningSoil);
    let e = match &name[base.len()..] {
        "" => e,
        "r" => e.reduced()?,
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

/// Factors `Nc` and `Nq` of Prandtl and Reissner for the friction angle in degrees.
fn bearing_capacity(friction_angle: f64) -> (f64, f64) {
    let phi = friction_angle.to_radians();
    let n = (std::f64::consts::FRAC_PI_4 + 0.5 * phi).tan();
    let nq = n * n * (std::f64::consts::PI * phi.tan()).exp();
    ((nq - 1.0) / phi.tan(), nq)
}

/// The element of an input file.
fn deck_type(shape: Shape, kernel: &str) -> Result<&'static str> {
    Ok(
        match (
            shape,
            kernel.starts_with("q8r") || kernel.starts_with("q9r"),
        ) {
            (Shape::Q4, _) => "CPE4",
            (Shape::Q8, false) => "CPE8",
            (Shape::Q8, true) => "CPE8R",
            (Shape::Q9, false) => "CPE9",
            (Shape::Q9, true) => "CPE9R",
            _ => return Err(Error::Input("--inp needs a 2-D --shape".into())),
        },
    )
}

/// The model as an input file for the program `prisma`.
struct Deck<'a> {
    data: &'a GlobalData,
    element: &'a str,
    soil: HardeningSoilParameters,
    surcharge: f64,
    weight: f64,
    ocr: f64,
    settlement: f64,
    steps: f64,
    fixed: &'a [(usize, f64)],
    footing: &'a [usize],
}

impl Deck<'_> {
    /// Nodal forces of the surcharge beside the footing.
    fn surcharge_forces(&self) -> Vec<(usize, f64)> {
        let x = self.data.coords();
        let mut top: Vec<usize> = (0..self.data.num_nodes())
            .filter(|&i| x.get(i, 1).abs() < 1e-9 && x.get(i, 0) > 0.5 * WIDTH - 1e-9)
            .collect();
        top.sort_by(|&a, &b| x.get(a, 0).total_cmp(&x.get(b, 0)));
        let weights: &[f64] = match self.element {
            "CPE4" => &[0.5, 0.5],
            _ => &[1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0], // Simpson's rule
        };
        let mut forces = vec![0.0; top.len()];
        let n = weights.len() - 1; // nodes per edge without the first
        for i in (0..top.len() - 1).step_by(n) {
            let length = x.get(top[i + n], 0) - x.get(top[i], 0);
            (weights.iter().enumerate())
                .for_each(|(k, w)| forces[i + k] -= self.surcharge * length * w);
        }
        top.into_iter().zip(forces).collect()
    }
}

impl std::fmt::Display for Deck<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let s = self.soil;
        let lines = |v: &[String], end: &str| {
            let v: Vec<String> = v.chunks(12).map(|c| c.join(", ")).collect();
            v.join(end)
        };
        let set = |dofs: Vec<usize>| {
            let nodes: Vec<String> = dofs.iter().map(|d| (d / 2 + 1).to_string()).collect();
            lines(&nodes, "\n")
        };
        writeln!(f, "*HEADING")?;
        writeln!(f, "Rigid strip footing on hardening soil (kN, m, kPa)")?;
        writeln!(f, "** One half in plane strain, {WIDTH} m wide footing.")?;
        writeln!(
            f,
            "** Written by the example strip_footing_hardening_soil with --inp. Run with"
        )?;
        writeln!(f, "**   cargo run --release -- -i <this file>")?;
        writeln!(
            f,
            "** *HARDENING SOIL is an extension of Prisma, not a keyword of Abaqus."
        )?;
        writeln!(
            f,
            "** Pressure below the footing: minus the vertical force printed, divided by"
        )?;
        writeln!(f, "** {} m2.", 0.5 * WIDTH)?;
        writeln!(f, "*NODE")?;
        for i in 0..self.data.num_nodes() {
            let x = self.data.coords();
            writeln!(f, "{}, {:.9}, {:.9}", i + 1, x.get(i, 0), x.get(i, 1))?;
        }
        writeln!(f, "*ELEMENT, TYPE={}, ELSET=SOIL", self.element)?;
        for e in 0..self.data.num_elements() {
            let nodes = self.data.element_nodes(e).iter().map(|n| n + 1);
            let v: Vec<String> = std::iter::once(e as u32 + 1)
                .chain(nodes)
                .map(|n| n.to_string())
                .collect();
            writeln!(f, "{}", lines(&v, ",\n"))?;
        }
        for c in 0..2 {
            let dofs = self.fixed.iter().map(|b| b.0).filter(|d| d % 2 == c);
            writeln!(f, "*NSET, NSET=FIX{}\n{}", c + 1, set(dofs.collect()))?;
        }
        writeln!(f, "*NSET, NSET=FOOTING\n{}", set(self.footing.to_vec()))?;
        writeln!(f, "*SOLID SECTION, ELSET=SOIL, MATERIAL=SOIL")?;
        writeln!(f, "*MATERIAL, NAME=SOIL")?;
        writeln!(f, "** c, phi, psi, E50, Eoed, Eur, nu_ur, m")?;
        writeln!(f, "** pref, K0, Rf")?;
        writeln!(f, "*HARDENING SOIL, OCR={:?}", self.ocr)?;
        let v = [
            s.cohesion,
            s.friction_angle,
            s.dilation_angle,
            s.e50,
            s.eoed,
            s.eur,
        ];
        let v = v.map(|v| format!("{v:?}")).join(", ");
        writeln!(f, "{v}, {:?}, {:?}", s.poisson_ur, s.power)?;
        let (pref, k0) = (s.reference_pressure, s.k0_nc);
        writeln!(f, "{pref:?}, {k0:?}, {:?}", s.failure_ratio)?;
        if self.weight > 0.0 {
            writeln!(f, "** t/m3\n*DENSITY\n{:?}", self.weight / GRAVITY)?;
        }
        writeln!(f, "** vertical stress and height at two points, K0")?;
        writeln!(f, "*INITIAL CONDITIONS, TYPE=STRESS, GEOSTATIC")?;
        let (top, base) = (-self.surcharge, -self.surcharge - self.weight * DEPTH);
        writeln!(f, "SOIL, {base:?}, {:?}, {top:?}, 0., {k0:?}", -DEPTH)?;
        writeln!(f, "*BOUNDARY\nFIX1, 1, 1\nFIX2, 2, 2")?;
        writeln!(f, "** The loads that hold the initial stress")?;
        writeln!(f, "*STEP, NAME=INITIAL, UNSYMM=YES\n*GEOSTATIC")?;
        writeln!(f, "*BOUNDARY\nFOOTING, 2, 2")?;
        if self.surcharge > 0.0 {
            writeln!(f, "** surcharge beside the footing\n*CLOAD")?;
            for (n, force) in self.surcharge_forces() {
                writeln!(f, "{}, 2, {force:.12}", n + 1)?;
            }
        }
        if self.weight > 0.0 {
            writeln!(f, "*DLOAD\nSOIL, GRAV, {GRAVITY:?}, 0., -1.")?;
        }
        writeln!(f, "*END STEP")?;
        writeln!(f, "*STEP, NAME=SETTLEMENT, INC=10000, UNSYMM=YES")?;
        let size = 1.0 / self.steps;
        writeln!(f, "*STATIC\n{size:.15}, 1., 1e-6, {size:.15}")?;
        writeln!(f, "*BOUNDARY\nFOOTING, 2, 2, {:?}", -self.settlement)?;
        writeln!(f, "*NODE PRINT, NSET=FOOTING, TOTALS=YES\nRF\n*END STEP")
    }
}

/// What the footing does.
#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Load,
    Unload,
    Reload,
}

fn main() -> Result<()> {
    let n = arguments()?;
    let mut soil = HardeningSoilParameters::new(
        option("--cohesion", 10.0)?,
        option("--friction", 20.0)?,
        option("--dilatancy", option("--dilation", 10.0)?)?,
        option("--e50", 15e3)?,
    );
    soil.eoed = option("--eoed", soil.eoed)?;
    soil.eur = option("--eur", soil.eur)?;
    soil.power = option("--power", soil.power)?;
    soil.poisson_ur = option("--poisson", soil.poisson_ur)?;
    let (alpha, hardening) = soil.cap()?; // also checks the parameters
    let surcharge = option("--surcharge", 20.0)?;
    let weight = option("--weight", 0.0)?;
    let ocr = option("--ocr", 1.0)?;
    let settlement = option("--settlement", 200.0)? / 1000.0;
    let steps = option("--steps", 100.0)?;
    if steps < 1.0 || settlement == 0.0 {
        return Err(Error::Input("no steps or settlement".into()));
    }
    if soil.cohesion + surcharge == 0.0 {
        let e = "soil without cohesion needs a --surcharge";
        return Err(Error::Input(e.into()));
    }

    // mesh: box with unit cells, then moved to the graded positions
    let (element, shape) = element()?;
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
        // midside nodes stay in the middle
        for (x, at) in x.iter_mut().zip([&xs, &ys, &zs]) {
            let i = (*x + 1e-6).floor() as usize;
            let j = (*x - 1e-6).ceil() as usize;
            *x = 0.5 * (at[i] + at[j]);
        }
    }

    // model
    let kernel = ElementKernel::name(&element).to_string();
    let commit = format!("{kernel}_commit"); // accepts the history after each step
    let mut data = GlobalData::new(dim, dim, coords)?;
    let elems = data.add_block("soil", shape.num_nodes(), &conn, &[&kernel, &commit])?;
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element.clone()))?;
    plugins.setup(&mut data)?;
    soil.apply(&mut data, elems.clone())?;
    // vertical stress from the soil above, and K0 times that to the sides
    soil.set_initial_stress(&mut data, &element, elems, ocr, |x| {
        let v = weight * x[1] - surcharge;
        [soil.k0_nc * v, v, soil.k0_nc * v, 0.0, 0.0, 0.0]
    })?;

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
    }

    let mut args = std::env::args().skip_while(|a| a != "--inp");
    if args.next().is_some() {
        let file = args
            .next()
            .ok_or_else(|| Error::Input("--inp needs a file name".into()))?;
        if flag("--unload") {
            return Err(Error::Input("an input file has no --unload".into()));
        }
        let deck = Deck {
            data: &data,
            element: deck_type(shape, &kernel)?,
            soil,
            surcharge,
            weight,
            ocr,
            settlement,
            steps: steps.round(),
            fixed: &fixed,
            footing: &footing,
        };
        std::fs::write(&file, deck.to_string())
            .map_err(|e| Error::Input(format!("cannot write {file}: {e}")))?;
        println!("output  : {file}");
        return Ok(());
    }

    // The forces that hold the initial stress are the surcharge, the weight and the reactions.
    // So the residual without displacement is the load of all dofs that are free.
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
    let ctx = match flag("--cpu") {
        true => None,
        false => GpuContext::new()
            .inspect_err(|e| println!("{e}; using the CPU"))
            .ok(),
    };
    let precision = match &ctx {
        Some(c) if !c.supports_f64() || flag("--f32") => Precision::F32,
        _ => Precision::F64,
    };
    let asm = (ctx.as_ref())
        .map(|c| GpuAssembler::with_precision(c, &data, &plugins, precision))
        .transpose()?;
    let options = StaticsOptions {
        tol: match precision {
            Precision::F64 => 1e-7,
            Precision::F32 => 1e-4,
        },
        line_search: LineSearch::WhenNeeded,
        max_iter: 15,
        max_iter_line_search: 30,
        criterion: Criterion::Residual, // there is no potential energy
    };

    let (nc, nq) = bearing_capacity(soil.friction_angle);
    let exact = soil.cohesion * nc + surcharge * nq;
    let associated = soil.dilation_angle == soil.friction_angle;
    println!(
        "device    : {} [{precision:?}]",
        (ctx.as_ref()).map_or("CPU".to_string(), |c| c.describe())
    );
    println!(
        "mesh      : {} {kernel} elements, {} dofs, {n} cells below half the footing",
        data.num_elements(),
        data.num_dofs()
    );
    println!(
        "strength  : c = {} kPa, phi = {} deg, psi = {} deg at failure ({})",
        soil.cohesion,
        soil.friction_angle,
        soil.dilation_angle,
        if associated {
            "associated"
        } else {
            "nonassociated"
        }
    );
    println!(
        "stiffness : E50 = {} kPa, Eoed = {} kPa, Eur = {} kPa, nu = {}, at {} kPa, exponent {}",
        soil.e50, soil.eoed, soil.eur, soil.poisson_ur, soil.reference_pressure, soil.power
    );
    println!("cap       : alpha = {alpha:.3}, H = {hardening:.0} kPa, from Eoed and K0");
    println!(
        "ground    : surcharge {surcharge} kPa, weight {weight} kN/m3, K0 = {:.3}, OCR = {ocr}",
        soil.k0_nc
    );
    println!(
        "footing   : {WIDTH} m wide, rigid, {}",
        if flag("--rough") { "rough" } else { "smooth" }
    );
    println!(
        "solver    : Newton, with line search if needed; GMRES with {} on the CPU",
        if flag("--amg") {
            "SA-AMG"
        } else {
            "an incomplete LU (SA-AMG if that fails)"
        }
    );
    println!(
        "
  settlement  of the footing, prescribed
  pressure    mean pressure below the footing, from the reactions
  q/Prandtl   the same relative to Prandtl and Reissner's solution for weightless soil and
              associated flow, {exact:.2} kPa
  stiffness   change of the pressure over that of the settlement, in this increment
  max gamma   largest plastic shear strain (element average)
  Newton      iterations of Newton's method in this increment
  short       those whose step the line search shortened; 0 if full steps converged
  GMRES       iterations of the linear solver, all Newton iterations together
  cuts        how often the increment was halved because there was no convergence

step  settlement mm  pressure kPa  q/Prandtl  stiffness MPa/m  max gamma  Newton  short  GMRES  cuts"
    );

    let mut solver = Solver::gmres(!flag("--amg"), fixed.len() + footing.len());
    let mut csv = format!("settlement_mm,pressure_kpa\n0,{surcharge}\n");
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
            let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
                solves.set(solves.get() + 1);
                solver.solve(k, d, rhs, du)
            };
            solves.set(0);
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
                for field in RESULTS {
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
        let gamma = &data.field("plastic_shear_strain")?.data;
        println!(
            "{step:4}  {:13.3}  {pressure:12.2}  {:9.4}  {k:15.2}  {:9.4}  {:6}  {:5}  {:5}  {tries:4}",
            1000.0 * done,
            pressure / exact,
            gamma.iter().copied().fold(0.0, f64::max),
            stats.iterations,
            stats.steps.iter().filter(|&&s| s < 1.0).count(),
            stats.linear_iterations,
        );
        csv += &format!("{},{pressure}\n", 1000.0 * done);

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
    let io_error = |e: std::io::Error| Error::Input(format!("cannot write the result: {e}"));
    let name = "strip_footing_hardening_soil";
    io::write_vtk(&data, format!("{name}.vtk")).map_err(io_error)?;
    std::fs::write(format!("{name}.csv"), csv).map_err(io_error)?;
    println!("output  : {name}.vtk, {name}.csv");
    solver.print_memory(&data, asm.as_ref());
    Ok(())
}
