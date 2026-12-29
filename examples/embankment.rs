//! A road embankment is built in two lifts on soft, saturated soil, which consolidates.
//!
//! After the tutorial *Construction of a road embankment* of PLAXIS 2D. The embankment, 4 m high and
//! 16 m wide at the top, stands on 3 m of peat and 3 m of clay above dense sand. Its weight first
//! goes into the water of the soft layers, so building it at once could make the ground fail. It is built
//! 2 m high, the soil consolidates for a month and gets stronger, and then the second lift follows.
//!
//! ```text
//!   y
//!   4  +--------.                      embankment, loose sand
//!   2  |---------- - .                 slope 1 : 3
//!   0  +---------------------+-----------------------------+
//!  -1  |- - - - - - - - - - - water table - - - - - - - - -|   peat
//!  -3  +---------------------------------------------------+
//!  -6  +---------------------------------------------------+   clay
//! -10  +---------------------------------------------------+   dense sand
//!      x = 0    8           20                             60
//! ```
//!
//! # How far this is the tutorial
//!
//! **The data are from memory, not copied from the tutorial: compare them with yours**,
//! they are all in [`PEAT`], [`CLAY`], [`sand`], [`fill`] and [`Schedule`]. Known differences:
//!
//! * **Peat and clay** are the *Soft Soil* model there. Here they are
//!   [`ModifiedCamClay`] with the same `lambda*`, `kappa*` and friction angle. Soft Soil fails by Mohr
//!   and Coulomb and has a separate, steeper cap that gives `K0`; Cam Clay has one ellipse for both.
//!   So the undrained strength and the movement to the side differ.
//! * **Cohesion** `c`, which Cam Clay does not have, is an attraction `c cot(phi)` added to the
//!   effective pressure, as in Soft Soil. It is taken off again in the results.
//! * **Above the water table** soil is dry and drained: it has no pressure of water. There is no suction,
//!   and the ground that settles below the water table does not lose weight by buoyancy.
//! * **Permeability** falls with the void ratio, `log10(k / k0) = (e - e0) / ck`, as there, but a step has
//!   that of its start. `--constant-permeability` turns this off.
//! * **Small strain**, as in the first calculation of the tutorial.
//! * Drains, the updated mesh and the safety factor of the tutorial are not covered.
//!
//! # Model
//!
//! One half in plane strain, with rollers at the sides and a fixed base. Water leaves at the
//! water table, at the right side, and through the base into the sand below, not across the
//! symmetry plane. Its pressure is that in excess of the hydrostatic one, so soil below the
//! water table has its weight under buoyancy.
//!
//! The ground starts with the stress of its weight, with `K0 = 1 - sin(phi)`. The peat once carried
//! 5 kPa more (preoverburden pressure), the rest is normally consolidated. A lift is not part of the model before it is built. It is placed without stress up to its design
//! height on ground that has settled, and then its weight grows in proportion to time
//! ([`HardeningSoilParameters::place`]).
//!
//! The time steps are those of [`Consolidation`], which adapt to the changes of the pressure.
//!
//! # Running
//!
//! `cargo run --release --example embankment -- [options]`
//!
//! | option | | default |
//! |---|---|---|
//! | `--cells <n>` | below half the embankment, 20 m; the other sizes follow | 10 |
//! | `--first-lift <days>`, `--second-lift <days>` | time to build each | 2, 1 |
//! | `--wait <days>` | between the lifts | 30 |
//! | `--end-pressure <kPa>` | stop when the excess pressure is nowhere larger | 1 |
//! | `--pressure-change <kPa>` | largest change of the pressure in a time step | 2 |
//! | `--constant-permeability` | see above | |
//! | `--shape <name>` | `q8`, `q8r` or `q9`; `r` is reduced integration | `q8` |
//! | `--out <folder>` | for all results | `output/embankment` |
//! | `--f32`, `--cpu` | assemble in f32, on the CPU | GPU, f64 if it can |
//!
//! `K` is indefinite and unsymmetric, so the linear systems are solved with GMRES on the CPU,
//! preconditioned by a complete LU.
//!
//! Writes `embankment.csv` and `step_*.vtk`, the state after each step. Open `steps.vtk.series` in
//! ParaView; its time is in days, and the lifts appear when they are built.
//! `scripts/plot/embankment.py` plots the CSV file.
//!
//! # How exact the results are
//!
//! With `q8` and `q9` and 10 or 20 cells the settlement in the middle is within 0.2 %, the movement of the
//! toe between 429 and 442 mm. With `q8r` that is 390 mm, on both meshes: near the toe
//! the fill is torn, and the result depends on the integration. Do not rely on it to better than 10 %.
//!
//! # Fields in the VTK files
//!
//! | field | at | |
//! |---|---|---|
//! | `displacement` | nodes | in m; that of a lift counts from when it was placed |
//! | `pressure` | nodes | of the water in kPa, in excess of the hydrostatic one, positive in compression |
//! | `stress` | elements | effective, positive in tension: xx, yy, zz, xy, yz, xz |
//! | `water_velocity` | elements | Darcy's velocity in m/day |
//! | `preconsolidation_pressure` | elements | in peat and clay with the attraction |
//! | `pore_water` | elements | the first two components are the present permeability over the weight of water |
//! | `layer` | elements | 0 sand, 1 clay, 2 peat, 3 peat above the water table, 4 and 5 the lifts |

#[path = "common/amg_pcg.rs"]
mod amg_pcg;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/series.rs"]
mod series;

use amg_pcg::Solver;
use prisma::dynamics::{Consolidation, ConsolidationOptions, Until};
use prisma::elements::pore_water::pressure_dof;
use prisma::elements::{
    PoreWater, PoreWaterParameters, PoreWaterPlugin, Shape, Solid, SolidPlugin,
};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::modified_cam_clay::critical_state_ratio;
use prisma::materials::{
    HardeningSoil, HardeningSoilParameters, ModifiedCamClay, ModifiedCamClayParameters,
};
use prisma::newton::Criterion;
use prisma::statics::StaticsOptions;
use prisma::*;
use series::Series;
use std::collections::HashMap;
use std::ops::Range;
use std::time::Instant;

// Units: kN, m, days.

const WATER: f64 = 9.81;
/// Half of the base of the embankment, height of a lift, and run of the slope per rise.
const HALF_BASE: f64 = 20.0;
const LIFT: f64 = 2.0;
const SLOPE: f64 = 3.0;
/// Right side of the model.
const SIDE: f64 = 60.0;
const WATER_TABLE: f64 = -1.0;
const PEAT_BASE: f64 = -3.0;
const CLAY_BASE: f64 = -6.0;
const BASE: f64 = -10.0;

/// Soft soil.
struct Soft {
    name: &'static str,
    /// Weight above the water table, and saturated.
    dry: f64,
    saturated: f64,
    void_ratio: f64,
    /// `lambda* = lambda / (1 + e0)`, `kappa*`.
    lambda: f64,
    kappa: f64,
    cohesion: f64,
    friction_angle: f64,
    /// Horizontal and vertical, m/day.
    permeability: [f64; 2],
    /// `ck`, change of the void ratio for a tenth of the permeability.
    change: f64,
    /// By how much the vertical pressure was once larger, kPa.
    preoverburden: f64,
}

const PEAT: Soft = Soft {
    name: "peat",
    dry: 8.0,
    saturated: 12.0,
    void_ratio: 2.0,
    lambda: 0.15,
    kappa: 0.03,
    cohesion: 2.0,
    friction_angle: 23.0,
    permeability: [0.1, 0.05],
    change: 1.0,
    preoverburden: 5.0,
};
const CLAY: Soft = Soft {
    name: "clay",
    dry: 15.0,
    saturated: 18.0,
    void_ratio: 1.0,
    lambda: 0.05,
    kappa: 0.01,
    cohesion: 1.0,
    friction_angle: 25.0,
    permeability: [0.04752, 0.04752],
    change: 0.2,
    preoverburden: 0.0,
};
const SAND_SATURATED: f64 = 20.0;
const SAND_PERMEABILITY: f64 = 7.128;
const FILL_WEIGHT: f64 = 16.0;

fn sand() -> HardeningSoilParameters {
    HardeningSoilParameters::new(0.0, 33.0, 3.0, 35e3)
}
fn fill() -> HardeningSoilParameters {
    HardeningSoilParameters::new(1.0, 30.0, 0.0, 25e3)
}

impl Soft {
    fn parameters(&self) -> ModifiedCamClayParameters {
        let volume = 1.0 + self.void_ratio;
        ModifiedCamClayParameters {
            poisson: 0.15,
            ..ModifiedCamClayParameters::new(
                critical_state_ratio(self.friction_angle),
                self.lambda * volume,
                self.kappa * volume,
                self.void_ratio,
            )
        }
    }
    /// `c cot(phi)`, by which the pressure is raised in the material.
    fn attraction(&self) -> f64 {
        self.cohesion / self.friction_angle.to_radians().tan()
    }
    fn k0(&self) -> f64 {
        1.0 - self.friction_angle.to_radians().sin()
    }
    /// Yield surface through the largest stress so far, relative to that through the present one,
    /// at the vertical pressure `v`.
    fn overconsolidation(&self, v: f64) -> f64 {
        let size = |v: f64| {
            let p = v * (1.0 + 2.0 * self.k0()) / 3.0 + self.attraction();
            self.parameters().yield_size(p, v * (1.0 - self.k0()))
        };
        size(v + self.preoverburden) / size(v)
    }
    /// After the soil has lost the part `compaction` of its volume.
    fn water(&self, compaction: f64) -> PoreWaterParameters {
        let factor = 10f64.powf(-compaction * (1.0 + self.void_ratio) / self.change);
        let [x, y] = self.permeability.map(|k| k * factor);
        PoreWaterParameters {
            permeability: [x, y, x],
            ..PoreWaterParameters::new(1.0, WATER)
        }
    }
}

/// Initial effective vertical pressure at the height `y`.
fn vertical_pressure(y: f64) -> f64 {
    // thickness of the soil above y that lies between two heights
    let between = |top: f64, bottom: f64| (top - y.max(bottom)).max(0.0);
    PEAT.dry * between(0.0, WATER_TABLE)
        + (PEAT.saturated - WATER) * between(WATER_TABLE, PEAT_BASE)
        + (CLAY.saturated - WATER) * between(PEAT_BASE, CLAY_BASE)
        + (SAND_SATURATED - WATER) * between(CLAY_BASE, BASE)
}

const LAYERS: [&str; 6] = ["sand", "clay", "peat", "crust", "lift_1", "lift_2"];
const GROUND: usize = 4;

/// Quadratic quadrilaterals with straight edges. Nodes of the ground come first, then those of each lift, so
/// a model with fewer lifts is the start of the next one.
struct Mesh {
    coords: Vec<f64>,
    layers: Vec<Vec<u32>>,
}

impl Mesh {
    fn new(shape: Shape, n: usize, lifts: usize) -> Self {
        let mut mesh = Self {
            coords: Vec::new(),
            layers: Vec::new(),
        };
        let size = HALF_BASE / n as f64;
        let rows = |height: f64| (height / (0.8 * size)).ceil().max(1.0) as usize;
        let mut xs: Vec<f64> = (0..=n).map(|i| i as f64 * size).collect();
        // cells beside the embankment, each 1.2 times as wide as the last
        let (mut beside, mut width) = (vec![0.0], size);
        while beside[beside.len() - 1] < SIDE - HALF_BASE {
            width *= 1.2;
            beside.push(beside[beside.len() - 1] + width);
        }
        let scale = (SIDE - HALF_BASE) / beside[beside.len() - 1];
        xs.extend(beside[1..].iter().map(|x| HALF_BASE + x * scale));

        let mut ids = HashMap::new();
        let ground = [BASE, CLAY_BASE, PEAT_BASE, WATER_TABLE, 0.0];
        for y in ground.windows(2) {
            let ny = rows(y[1] - y[0]);
            let at = |i: usize, j: usize| [xs[i], y[0] + (y[1] - y[0]) * j as f64 / ny as f64];
            mesh.add(shape, [xs.len() - 1, ny], at, &mut ids);
        }
        for lift in 0..lifts {
            let ny = rows(LIFT);
            let at = |i: usize, j: usize| {
                let y = LIFT * (lift as f64 + j as f64 / ny as f64);
                [half_width(y) * i as f64 / n as f64, y]
            };
            mesh.add(shape, [n, ny], at, &mut ids);
        }
        mesh
    }
    fn add(
        &mut self,
        shape: Shape,
        n: [usize; 2],
        at: impl Fn(usize, usize) -> [f64; 2],
        ids: &mut HashMap<[i64; 2], u32>,
    ) {
        let mut conn = Vec::new();
        let middle =
            |x: &[[f64; 2]]| [0, 1].map(|c| x.iter().map(|x| x[c]).sum::<f64>() / x.len() as f64);
        for j in 0..n[1] {
            for i in 0..n[0] {
                let c = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                let mut nodes = c.to_vec();
                nodes.extend((0..4).map(|e| middle(&[c[e], c[(e + 1) % 4]])));
                nodes.push(middle(&c));
                for x in &nodes[..shape.num_nodes()] {
                    let next = ids.len() as u32;
                    conn.push(
                        *ids.entry(x.map(|x| (x * 1e6).round() as i64))
                            .or_insert_with(|| {
                                self.coords.extend(x);
                                next
                            }),
                    );
                }
            }
        }
        self.layers.push(conn);
    }
}

/// Half the width of the embankment at the height `y`.
fn half_width(y: f64) -> f64 {
    HALF_BASE - SLOPE * y
}

/// The model with the lifts that are built so far.
struct Site {
    data: GlobalData,
    plugins: PluginManager,
    /// Elements of each of [`LAYERS`].
    layers: Vec<Range<usize>>,
    prescribed: Vec<(usize, f64)>,
    /// Kernels of the two solids.
    soft: Solid,
    hard: Solid,
}

impl Site {
    fn new(n: usize, shape: Shape, reduced: bool, lifts: usize) -> Result<Self> {
        let solid = |s: Solid| if reduced { s.reduced() } else { Ok(s) };
        let soft = solid(Solid::new(shape, ModifiedCamClay))?;
        let hard = solid(Solid::new(shape, HardeningSoil))?;
        let water = PoreWater::new(shape)?;
        let mesh = Mesh::new(shape, n, lifts);
        let mut data = GlobalData::new(2, 3, mesh.coords)?; // displacement and pressure
        let mut layers = Vec::new();
        for (i, conn) in mesh.layers.iter().enumerate() {
            let element = if (1..GROUND).contains(&i) {
                &soft
            } else {
                &hard
            };
            let mut kernels = vec![ElementKernel::name(element).to_string()];
            kernels.extend(element.required_kernels());
            if i < 3 {
                kernels.push(water.name().to_string());
            }
            let kernels: Vec<&str> = kernels.iter().map(String::as_str).collect();
            layers.push(data.add_block(LAYERS[i], shape.num_nodes(), conn, &kernels)?);
        }
        let mut plugins = PluginManager::new();
        plugins.add(SolidPlugin::from(soft.clone()))?;
        plugins.add(SolidPlugin::from(hard.clone()))?;
        plugins.add(PoreWaterPlugin::from(water))?;
        plugins.setup(&mut data)?;

        sand().apply(&mut data, layers[0].clone())?;
        CLAY.parameters().apply(&mut data, layers[1].clone())?;
        PEAT.parameters()
            .apply(&mut data, layers[2].start..layers[3].end)?;
        for lift in &layers[GROUND..] {
            fill().apply(&mut data, lift.clone())?;
        }
        let sand_water = PoreWaterParameters::new(SAND_PERMEABILITY, WATER);
        for (water, layer) in [sand_water, CLAY.water(0.0), PEAT.water(0.0)]
            .iter()
            .zip(&layers)
        {
            water.apply(&mut data, layer.clone())?;
        }
        data.register_field(FieldSpec::element("layer", 1))?;
        for (i, layer) in layers.iter().enumerate() {
            data.field_mut("layer")?.data[layer.clone()].fill(i as f64);
        }

        let near = |a: f64, b: f64| (a - b).abs() < 1e-6;
        let mut prescribed = Vec::new();
        for i in 0..data.num_nodes() {
            let (x, y) = (data.coords().get(i, 0), data.coords().get(i, 1));
            if near(x, 0.0) || near(x, SIDE) || near(y, BASE) {
                prescribed.push((data.dof(i, 0), 0.0));
            }
            if near(y, BASE) {
                prescribed.push((data.dof(i, 1), 0.0));
            }
            if near(y, WATER_TABLE) || near(y, BASE) || near(x, SIDE) {
                prescribed.push((pressure_dof(&data, i), 0.0));
            }
        }
        Ok(Self {
            data,
            plugins,
            layers,
            prescribed,
            soft,
            hard,
        })
    }

    /// Stress of the ground's own weight, and the load that is in equilibrium with it.
    fn start(&mut self) -> Result<()> {
        for (i, soil) in [&CLAY, &PEAT, &PEAT].into_iter().enumerate() {
            let (k0, a) = (soil.k0(), soil.attraction());
            let stress = |x: [f64; 3]| {
                let v = vertical_pressure(x[1]);
                [-k0 * v - a, -v - a, -k0 * v - a, 0.0, 0.0, 0.0]
            };
            for e in self.layers[i + 1].clone() {
                let points = self.soft.integration_points(&self.data, e);
                let y = points.iter().map(|x| x[1]).sum::<f64>() / points.len() as f64;
                let ocr = soil.overconsolidation(vertical_pressure(y));
                (soil.parameters()).set_initial_stress(
                    &mut self.data,
                    &self.soft,
                    e..e + 1,
                    ocr,
                    stress,
                )?;
            }
        }
        let k0 = sand().k0_nc;
        let stress = |x: [f64; 3]| {
            let v = vertical_pressure(x[1]);
            [-k0 * v, -v, -k0 * v, 0.0, 0.0, 0.0]
        };
        let elems = self.layers[0].clone();
        sand().set_initial_stress(&mut self.data, &self.hard, elems, 1.0, stress)?;
        let load = cpu::assemble(&mut self.data, &self.plugins)?.1;
        self.data.field_mut(names::EXTERNAL_FORCE)?.data = load;
        Ok(())
    }

    /// Go on from the state of `old`, which has one lift less. Returns the load before the
    /// new lift has weight; `external_force` includes it.
    fn build_on(&mut self, old: &GlobalData) -> Result<Vec<f64>> {
        let nodes = old.num_nodes();
        for name in [names::DISPLACEMENT, names::EXTERNAL_FORCE] {
            let f = &old.field(name)?.data;
            self.data.field_mut(name)?.data[..f.len()].copy_from_slice(f);
        }
        for solid in [&self.soft, &self.hard] {
            for suffix in ["_state", "_state_old"] {
                let name = format!("{}{suffix}", ElementKernel::name(solid));
                let f = &old.field(&name)?.data;
                self.data.field_mut(&name)?.data[..f.len()].copy_from_slice(f);
            }
        }
        // The lift is filled up to its design height: its base has the displacement of the
        // ground, its top none.
        let layer = self.layers[self.layers.len() - 1].clone();
        let bottom = LIFT * (self.layers.len() - 1 - GROUND) as f64;
        let x = self.data.coords().data.clone();
        for i in nodes..self.data.num_nodes() {
            let (xi, y) = (x[2 * i] / half_width(x[2 * i + 1]), x[2 * i + 1]);
            let below = (find(old, [xi * half_width(bottom), bottom]))
                .ok_or_else(|| Error::Mesh("no node below the new lift".into()))?;
            let part = 1.0 - (y - bottom) / LIFT;
            for c in 0..2 {
                let u = old.field(names::DISPLACEMENT)?.get(below, c);
                self.data
                    .field_mut(names::DISPLACEMENT)?
                    .set(i, c, part * u);
            }
        }
        fill().place(&mut self.data, &self.hard, layer.clone())?;

        let before = self.data.field(names::EXTERNAL_FORCE)?.data.clone();
        for (node, volume) in volumes(&self.data, self.hard.shape(), layer) {
            let d = self.data.dof(node, 1);
            self.data.field_mut(names::EXTERNAL_FORCE)?.data[d] -= FILL_WEIGHT * volume;
        }
        Ok(before)
    }

    /// A copy for output, with the effective stress of soft soil without the attraction.
    fn results(data: &GlobalData, layers: &[Range<usize>]) -> Result<GlobalData> {
        let mut out = data.clone();
        for (soil, layer) in [&CLAY, &PEAT, &PEAT].into_iter().zip(&layers[1..]) {
            for e in layer.clone() {
                let s = &mut out.field_mut("stress")?.entity_mut(e)[..3];
                s.iter_mut().for_each(|s| *s += soil.attraction());
            }
        }
        Ok(out)
    }
}

/// Give peat and clay below the water table the permeability of their present void ratio.
fn update_permeability(data: &mut GlobalData, soft: &Solid, layers: &[Range<usize>]) -> Result<()> {
    for (soil, layer) in [&CLAY, &PEAT].into_iter().zip(&layers[1..]) {
        for e in layer.clone() {
            let strains = soft.small_strains(data, e)?;
            let sum: f64 = strains.iter().map(|s| s[0] + s[1] + s[2]).sum();
            let compaction = -sum / strains.len() as f64;
            soil.water(compaction).apply(data, e..e + 1)?;
        }
    }
    Ok(())
}

/// The node at a position.
fn find(data: &GlobalData, at: [f64; 2]) -> Option<usize> {
    let x = data.coords();
    (0..data.num_nodes()).find(|&i| (0..2).all(|c| (x.get(i, c) - at[c]).abs() < 1e-6))
}

/// Integrals of the shape functions, as `(node, volume)`, per metre of the road.
fn volumes(data: &GlobalData, shape: Shape, elems: Range<usize>) -> Vec<(usize, f64)> {
    let mut all = Vec::new();
    for e in elems {
        let nodes = data.element_nodes(e);
        for (xi, w) in shape.quadrature() {
            let (n, dn) = shape.eval(xi);
            let j = |i: usize, k: usize| -> f64 {
                let x = nodes.iter().map(|&n| data.coords().get(n as usize, i));
                x.zip(&dn).map(|(x, d)| x * d[k]).sum()
            };
            let w = w * (j(0, 0) * j(1, 1) - j(0, 1) * j(1, 0));
            all.extend(nodes.iter().zip(n).map(|(&i, n)| (i as usize, n * w)));
        }
    }
    all
}

const OPTIONS: [&str; 7] = [
    "--first-lift",
    "--second-lift",
    "--wait",
    "--end-pressure",
    "--pressure-change",
    "--shape",
    "--out",
];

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
/// The number of cells. Fails for options that do not exist.
fn cells() -> Result<usize> {
    let mut cells = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--cells" {
            cells = Some(mesh_args::count(&a, &mut args).map_err(Error::Input)?);
        } else if OPTIONS.contains(&a.as_str()) {
            args.next();
        } else if !["--f32", "--cpu", "--constant-permeability"].contains(&a.as_str()) {
            return Err(Error::Input(mesh_args::unknown(&a, "--cells <n>")));
        }
    }
    Ok(cells.unwrap_or(10))
}
fn shape() -> Result<(Shape, bool)> {
    match text("--shape").as_deref().unwrap_or("q8") {
        "q8" => Ok((Shape::Q8, false)),
        "q8r" => Ok((Shape::Q8, true)),
        "q9" => Ok((Shape::Q9, false)),
        other => Err(Error::Input(format!(
            "--shape {other}: must be q8, q8r or q9; pore water needs quadratic elements"
        ))),
    }
}

/// Days, and kPa at the end.
struct Schedule {
    first_lift: f64,
    wait: f64,
    second_lift: f64,
    end_pressure: f64,
}

fn main() -> Result<()> {
    let n = cells()?;
    let (shape, reduced) = shape()?;
    let schedule = Schedule {
        first_lift: option("--first-lift", 2.0)?,
        wait: option("--wait", 30.0)?,
        second_lift: option("--second-lift", 1.0)?,
        end_pressure: option("--end-pressure", 1.0)?,
    };
    let pressure_change = option("--pressure-change", 2.0)?;
    let last = Until::Pressure {
        pressure: schedule.end_pressure,
        limit: 1e5,
    };
    // lifts, whether the last one is being built, and until when
    let stages = [
        ("first lift", 1, true, Until::Time(schedule.first_lift)),
        ("consolidation", 1, false, Until::Time(schedule.wait)),
        ("second lift", 2, true, Until::Time(schedule.second_lift)),
        ("consolidation", 2, false, last),
    ];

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

    let mut site = Site::new(n, shape, reduced, 0)?;
    site.start()?;
    println!(
        "device    : {} [{precision:?}]",
        (ctx.as_ref()).map_or("CPU".to_string(), |c| c.describe())
    );
    let whole = Mesh::new(shape, n, 2);
    println!(
        "mesh      : {} elements {}{} with both lifts, {} dofs",
        whole.layers.iter().map(Vec::len).sum::<usize>() / shape.num_nodes(),
        shape.name(),
        if reduced { "r" } else { "" },
        whole.coords.len() / 2 * 3
    );
    for s in [&PEAT, &CLAY] {
        println!(
            "{:<10}: Modified Cam Clay, lambda* = {}, kappa* = {}, phi = {}, c = {} kPa, k = {:?} m/day",
            s.name, s.lambda, s.kappa, s.friction_angle, s.cohesion, s.permeability
        );
    }
    for (name, s) in [("sand", sand()), ("fill", fill())] {
        println!(
            "{name:<10}: hardening soil, E50 = {} kPa, phi = {}, c = {} kPa",
            s.e50, s.friction_angle, s.cohesion
        );
    }
    println!("data      : after a PLAXIS 2D tutorial, from memory; see the head of the example");
    println!("solver    : Newton; GMRES with a complete LU on the CPU");
    println!(
        "
  time        since the start of construction
  fill        height of the embankment whose weight acts
  settlement  of the ground surface in the middle
  toe         horizontal displacement of the toe of the embankment, outwards
  p middle    excess pressure of the water below the middle, between peat and clay
  p max       the largest anywhere
  Newton      iterations of Newton's method in this step
  GMRES       iterations of the linear solver, all Newton iterations together
  cuts        how often the step was repeated with a shorter one

step   time days  step days  fill m  settlement mm    toe mm  p middle kPa  p max kPa  Newton  GMRES  cuts"
    );

    let mut csv = String::from(
        "stage,days,fill_m,settlement_mm,toe_outward_mm,toe_settlement_mm,p_middle_kpa,p_max_kpa\n",
    );
    let mut series = Series::from_args("embankment")?;
    series.write(&Site::results(&site.data, &site.layers)?, 0.0)?;
    let mut solver = Solver::gmres(true, 0).complete();
    let clock = Instant::now();
    let (mut start, mut count, mut newton, mut cuts) = (0.0, 0, 0, 0);
    let mut summary = Vec::new();
    for (i, &(name, lifts, building, until)) in stages.iter().enumerate() {
        let mut before = None;
        if building {
            let mut next = Site::new(n, shape, reduced, lifts)?;
            before = Some(next.build_on(&site.data)?);
            site = next;
        }
        println!("--- {name}");
        let Site {
            data,
            plugins,
            layers,
            prescribed,
            soft,
            hard,
        } = &mut site;
        if !flag("--constant-permeability") {
            update_permeability(data, soft, layers)?;
        }
        let nodes = [[0.0, 0.0], [HALF_BASE, 0.0], [0.0, PEAT_BASE]]
            .map(|x| find(data, x).expect("a corner of the mesh"));
        solver.new_mesh(prescribed.len());
        let asm = (ctx.as_ref())
            .map(|c| GpuAssembler::with_precision(c, data, plugins, precision))
            .transpose()?;
        let weight: f64 = LIFT * FILL_WEIGHT * HALF_BASE;
        let options = ConsolidationOptions {
            until,
            first_step: 0.05,
            min_step: 1e-4,
            max_step: 1e4,
            pressure_change,
            growth: 1.5,
            statics: StaticsOptions {
                tol: match precision {
                    Precision::F64 => 1e-7,
                    Precision::F32 => 1e-4,
                },
                // The fill has almost no cohesion and is torn by the ground that spreads below it, so
                // corrections stay large. With 1e-5 of the weight the results change by 0.1 %,
                // for half as many iterations again.
                residual_tol: 1e-3 * weight,
                max_iter: 15,
                max_iter_line_search: 30,
                criterion: Criterion::Residual,
                ..Default::default()
            },
        };
        let mut linear =
            |k: &CsrMatrix, d: &GlobalData, b: &[f64], x: &mut [f64]| solver.solve(k, d, b, x);
        let mut solve = Consolidation::new(data, plugins, prescribed)
            .gpu(asm.as_ref())
            .linear_solver(&mut linear);
        if let Some(before) = before {
            solve = solve.load_from(before);
        }
        let mut state = Vec::new();
        let stats = solve.solve(&options, |step, data| {
            if let Some(asm) = &asm {
                for field in [
                    "stress",
                    "pore_pressure",
                    "water_velocity",
                    "preconsolidation_pressure",
                    "plastic_shear_strain",
                ] {
                    asm.download_field(data, field)?;
                }
            }
            if !flag("--constant-permeability") {
                update_permeability(data, soft, layers)?;
                if let Some(asm) = &asm {
                    asm.upload_field(data, "pore_water")?;
                }
            }
            count += 1;
            let days = start + step.time;
            series.write(&Site::results(data, layers)?, days)?;
            let u = data.field(names::DISPLACEMENT)?;
            let height = LIFT
                * match until {
                    Until::Time(t) if building => (lifts - 1) as f64 + step.time / t,
                    _ => lifts as f64,
                };
            let row = [
                days,
                height,
                -1000.0 * u.get(nodes[0], 1),
                1000.0 * u.get(nodes[1], 0),
                -1000.0 * u.get(nodes[1], 1),
                u.get(nodes[2], 2),
                step.pressure,
            ];
            println!(
                "{count:4}  {days:10.3}  {:9.3}  {height:6.2}  {:13.2}  {:8.2}  {:12.2}  {:9.2}  {:6}  {:5}  {:4}",
                step.step, row[2], row[3], row[5], row[6], step.newton, step.linear, step.cuts
            );
            csv += &format!("{}", i + 1);
            row.iter().for_each(|v| csv += &format!(",{v}"));
            csv += "\n";
            state = row.to_vec();
            Ok(())
        })?;
        start += stats.time;
        newton += stats.newton;
        cuts += stats.cuts;
        summary.push((name, state));
        if let Some(asm) = &asm {
            // the next lift is built on this
            for solid in [&*soft, &*hard] {
                for suffix in ["_state", "_state_old"] {
                    asm.download_field(data, &format!("{}{suffix}", ElementKernel::name(solid)))?;
                }
            }
        }
        if i + 1 == stages.len() {
            println!(
                "\nsolve   : {count} steps, {newton} Newton iterations, {cuts} repeated steps, {:.1} s",
                clock.elapsed().as_secs_f64()
            );
            solver.print_summary();
            println!("\nafter the stage    time days  settlement mm    toe mm  p max kPa");
            for (name, s) in &summary {
                println!(
                    "{name:<17} {:10.2}  {:13.1}  {:8.1}  {:9.2}",
                    s[0], s[2], s[3], s[6]
                );
            }
            let path = series.path("embankment.csv");
            std::fs::write(&path, &csv)
                .map_err(|e| Error::Input(format!("cannot write {}: {e}", path.display())))?;
            println!("\noutput  : {}", path.display());
            series.print("in days");
            solver.print_memory(data, asm.as_ref());
        }
    }
    Ok(())
}
