//! Water in the pores of a saturated soil: consolidation after Biot (1941).
//!
//! [`PoreWater`] is a kernel that runs on the same block as a [`Solid`](super::Solid). The
//! solid computes the **effective stress** `sigma'` of the soil skeleton, with any material that
//! is written for small strain, and knows nothing of the water. This kernel adds the pressure `p`
//! of the water to the equilibrium, and the balance of the water:
//!
//! ```text
//! div(sigma' - p I) + b = 0
//! div(du/dt) + S dp/dt + div(v) = 0,   v = -k / gamma_w (grad(p) - g)
//! ```
//!
//! Tension is positive for stresses, compression for `p`. `k` is the permeability (hydraulic
//! conductivity, a velocity), `gamma_w` the unit weight of water, `S` the storage (porosity over
//! the bulk modulus of water, almost zero) and `v` Darcy's velocity.
//!
//! How fast the soil is loaded compared to the flow decides what happens:
//!
//! | | time step | water |
//! |---|---|---|
//! | undrained | short, or zero | cannot leave; the soil keeps its volume and `p` carries what it can |
//! | consolidation | in between | is squeezed out, the load moves from the water to the skeleton |
//! | drained | long | leaves without resistance; `p` is that of steady flow |
//!
//! # Excess or total pressure
//!
//! With `g = 0`, the default, `p` is the pressure in excess of the hydrostatic one, and the
//! weight of the soil is that under buoyancy. With [`PoreWaterParameters::gravity`] `p` is the whole
//! pressure, and the weight that of the saturated soil. Both give the same effective stress.
//!
//! # Unknowns
//!
//! The model has one more dof per node than coordinates: `GlobalData::new(dim, dim + 1, coords)`.
//! The last one, [`pressure_dof`], is the pressure.
//!
//! The pressure is linear (Q8, Q9: bilinear, T6, T10: linear, H20, H27: trilinear,
//! W15, P13: that of W6, P5), one order less than
//! the displacement (Taylor and Hood). With equal orders it would oscillate where the soil is
//! undrained, so linear elements are refused. **Only corner nodes have a
//! pressure.** That of the other nodes is not used and has no equation: prescribe
//! [`idle_dofs`] in every step, and call [`interpolate_pressure`] before output.
//!
//! # Time
//!
//! Implicit Euler: stable for any step, exact for zero (undrained) and infinite ones (drained), and of
//! first order in between. [`begin_step`] starts a step. Shortly after a sudden load the
//! pressure changes only within a thin layer at the drained surface. Steps shorter than
//! `h^2 / (6 cv)`, with the element size `h` and the coefficient of consolidation
//! `cv = k Eoed / gamma_w`, do not resolve it, and `p` overshoots there (Vermeer and Verruijt
//! 1981).
//!
//! # Boundary conditions
//!
//! Without any, no water passes. A drained surface has `p = 0` prescribed at its nodes. The residual
//! at a prescribed pressure is minus the volume of water that flows in there during
//! the step; `external_force` at a pressure dof is minus the volume supplied there.
//!
//! # Fields
//!
//! Reads:  `coords`, `displacement` (with the pressure), `pore_water` (elem, see
//!         [`PoreWaterParameters::apply`]), `pore_water_old` (node, `displacement` at the start
//!         of the step), `time_step` (global), `thickness` (elem, plane strain)
//! Writes: `R`, `K`, `pore_pressure` (elem, average), `water_velocity` (elem, average of `v`)
//!
//! `K` is symmetric if that of the solid is, but indefinite: solve with GMRES and
//! [`Criterion::Residual`](crate::newton::Criterion::Residual), as for soils without water.
//! [`Statics`](crate::statics::Statics) scales the equations, whose units differ.

use super::common::dot;
use super::shape::{Shape, gradients, radius};
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::gpu::GpuAssembler;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput};
use crate::plugin::Plugin;
use std::f64::consts::TAU;
use std::ops::Range;
use std::sync::Arc;

/// Components of the field `pore_water`.
const NUM_PARAMETERS: usize = 7;
const NAME: &str = "pore_water";
const OLD: &str = "pore_water_old";

const WGSL: &str = r#"
fn element_kernel(e: u32) {
    const N1 = DIM + 1u;
    var u: array<vec3<real>, NEN>;   // since the start of the step
    var x: array<vec3<real>, NEN>;
    var p: array<real, NC>;
    var p0: array<real, NC>;
    for (var a = 0u; a < NEN; a++) {
        let n = node_of(e, a);
        for (var c = 0u; c < DIM; c++) {
            x[a][c] = coords_get(n, c);
            u[a][c] = displacement_get(n, c) - pore_water_old_get(n, c);
        }
        if (a < NC) {
            p[a] = displacement_get(n, DIM);
            p0[a] = pore_water_old_get(n, DIM);
        }
    }
    let dt = time_step_get(0u, 0u);
    let mobility = vec3<real>(pore_water_get(e, 0u), pore_water_get(e, 1u), pore_water_get(e, 2u));
    let storage = pore_water_get(e, 3u);
    let weight = vec3<real>(pore_water_get(e, 4u), pore_water_get(e, 5u), pore_water_get(e, 6u));

    var volume = real(0.0);
    var mean = real(0.0);
    var velocity = vec3<real>(0.0);
    for (var q = 0u; q < NQP; q++) {
        var c0 = vec3<real>(0.0);   // columns of J
        var c1 = vec3<real>(0.0);
        var c2 = vec3<real>(0.0);
        if (DIM == 2u) { c2.z = 1.0; }
        for (var a = 0u; a < NEN; a++) {
            let d = water_dshape(q, a);
            c0 += x[a] * d.x;  c1 += x[a] * d.y;  c2 += x[a] * d.z;
        }
        let det = dot(c0, cross(c1, c2));
        let jit = mat3x3<real>(cross(c1, c2), cross(c2, c0), cross(c0, c1)) * (1.0 / det);
        var w = det * TABLE_weight_get(0u, q) * THICKNESS;
        var r = real(1.0);
        if (AXISYMMETRIC) {
            r = 0.0;
            for (var a = 0u; a < NEN; a++) { r += TABLE_shape_get(0u, q * NEN + a) * x[a].x; }
            w *= TAU * r;
        }
        var g: array<vec3<real>, NEN>;    // d div(u) / d u_a
        var dvol = real(0.0);
        for (var a = 0u; a < NEN; a++) {
            g[a] = jit * water_dshape(q, a);
            if (AXISYMMETRIC) { g[a].x += TABLE_shape_get(0u, q * NEN + a) / r; }
            dvol += dot(g[a], u[a]);
        }
        var h: array<vec3<real>, NC>;     // grad Np_a
        var n: array<real, NC>;
        var pq = real(0.0);
        var dp = real(0.0);
        var grad = vec3<real>(0.0);
        for (var a = 0u; a < NC; a++) {
            n[a] = TABLE_pressure_get(0u, q * NC + a);
            var d = vec3<real>(0.0);
            for (var c = 0u; c < DIM; c++) { d[c] = TABLE_dpressure_get(0u, (q * NC + a) * DIM + c); }
            h[a] = jit * d;
            pq += n[a] * p[a];
            dp += n[a] * (p[a] - p0[a]);
            grad += h[a] * p[a];
        }
        let v = mobility * (weight - grad);
        volume += w;
        mean += w * pq;
        velocity += w * v;

        for (var a = 0u; a < NEN; a++) {
            for (var i = 0u; i < DIM; i++) {
                add_r(e, N1 * a + i, -w * pq * g[a][i]);
                for (var b = 0u; b < NC; b++) {
                    let k = -w * n[b] * g[a][i];
                    add_k(e, N1 * a + i, N1 * b + DIM, k);
                    add_k(e, N1 * b + DIM, N1 * a + i, k);
                }
            }
        }
        for (var a = 0u; a < NC; a++) {
            add_r(e, N1 * a + DIM, w * (dt * dot(h[a], v) - n[a] * (dvol + storage * dp)));
            for (var b = 0u; b < NC; b++) {
                let k = storage * n[a] * n[b] + dt * dot(h[a], mobility * h[b]);
                add_k(e, N1 * a + DIM, N1 * b + DIM, -w * k);
            }
        }
    }
    pore_pressure_set(e, 0u, mean / volume);
    for (var c = 0u; c < 3u; c++) { water_velocity_set(e, c, velocity[c] / volume); }
}
"#;

/// The soil's permeability and the water in it. Lengths, forces and times in the units of the
/// model, for example m, kN and s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoreWaterParameters {
    /// Hydraulic conductivity `k` in each direction, a velocity. Clay has less than about 1e-9 m/s,
    /// sand 1e-5 to 1e-3 m/s.
    pub permeability: [f64; 3],
    /// `gamma_w`, 9.81 kN/m3.
    pub unit_weight: f64,
    /// `S`, porosity over the bulk modulus of water. Zero for incompressible water; see
    /// [`compressible`](Self::compressible).
    pub storage: f64,
    /// Direction of gravity, a unit vector, if the pressure is the whole one. Zero if it is the one
    /// in excess of the hydrostatic pressure.
    pub gravity: [f64; 3],
}

impl PoreWaterParameters {
    /// The same permeability in all directions, incompressible water, excess pressure.
    pub fn new(permeability: f64, unit_weight: f64) -> Self {
        Self {
            permeability: [permeability; 3],
            unit_weight,
            storage: 0.0,
            gravity: [0.0; 3],
        }
    }
    /// The same with compressible water, `S = porosity / bulk_modulus`. Water has a bulk modulus of
    /// about 2.2e6 kPa; a little air in it makes that much lower. Fails unless the bulk modulus is
    /// positive and the porosity between 0 and 1.
    pub fn compressible(self, bulk_modulus: f64, porosity: f64) -> Result<Self> {
        if !(bulk_modulus > 0.0 && porosity > 0.0 && porosity < 1.0) {
            return Err(Error::Input(format!(
                "water needs a positive bulk modulus and a porosity between 0 and 1, not \
                 {bulk_modulus} and {porosity}"
            )));
        }
        let storage = porosity / bulk_modulus; // zero for an infinite bulk modulus
        Ok(Self { storage, ..self })
    }
    /// Set the parameters of some elements, after
    /// [`PluginManager::setup`](crate::PluginManager::setup). The field
    /// `pore_water` holds `k / gamma_w` for each direction, `S`, and the vector of the weight of water.
    pub fn apply(&self, data: &mut GlobalData, elems: Range<usize>) -> Result<()> {
        let valid = |v: f64| v.is_finite() && v >= 0.0;
        let ok = self.permeability.iter().all(|&k| valid(k))
            && valid(self.storage)
            && valid(self.unit_weight)
            && self.unit_weight > 0.0
            && self.gravity.iter().all(|g| g.is_finite());
        if !ok {
            return Err(Error::Input(format!(
                "pore water needs a positive unit weight, and permeability and storage that are not negative: {self:?}"
            )));
        }
        let field = data.field_mut(NAME)?;
        let k = self.permeability.map(|k| k / self.unit_weight);
        let g = self.gravity.map(|g| g * self.unit_weight);
        for e in elems {
            let v = field.entity_mut(e);
            v[..3].copy_from_slice(&k);
            v[3] = self.storage;
            v[4..].copy_from_slice(&g);
        }
        Ok(())
    }
}

/// Dof of the pore pressure at a node, the last one of the node.
pub fn pressure_dof(data: &GlobalData, node: usize) -> usize {
    data.dof(node, data.dim)
}

/// Pressure dofs without an equation, each with the value 0, to be prescribed: those of nodes that
/// are not a corner of an element with a [`PoreWater`] kernel.
pub fn idle_dofs(data: &GlobalData) -> Vec<(usize, f64)> {
    let mut used = vec![false; data.num_nodes()];
    for (shape, elems) in wet_blocks(data) {
        let corners = shape.corners().num_nodes();
        for e in elems {
            (data.element_nodes(e)[..corners].iter()).for_each(|&n| used[n as usize] = true);
        }
    }
    (0..data.num_nodes())
        .filter(|&n| !used[n])
        .map(|n| (pressure_dof(data, n), 0.0))
        .collect()
}

/// Give the nodes between the corners the pressure that the elements have there, for output.
pub fn interpolate_pressure(data: &mut GlobalData) -> Result<()> {
    let mut values = Vec::new();
    let p = data.field(names::DISPLACEMENT)?;
    for (shape, elems) in wet_blocks(data) {
        let linear = shape.corners();
        let corners = linear.num_nodes();
        let weights: Vec<Vec<f64>> = (shape.node_coords()[corners..].iter())
            .map(|&x| linear.eval(x).0)
            .collect();
        for e in elems {
            let nodes = data.element_nodes(e);
            for (&n, w) in nodes[corners..].iter().zip(&weights) {
                let at = |&n: &u32| p.get(n as usize, data.dim);
                let v = nodes.iter().zip(w).map(|(n, w)| w * at(n)).sum::<f64>();
                values.push((pressure_dof(data, n as usize), v));
            }
        }
    }
    let p = &mut data.field_mut(names::DISPLACEMENT)?.data;
    values.into_iter().for_each(|(d, v)| p[d] = v);
    Ok(())
}

/// Start a step of length `dt`, 0 if no water flows: the present `displacement`
/// becomes that at the start of the step. `asm` is the assembler if that runs on the GPU.
pub fn begin_step(data: &mut GlobalData, asm: Option<&GpuAssembler>, dt: f64) -> Result<()> {
    if !(dt.is_finite() && dt >= 0.0) {
        return Err(Error::Input(format!("a time step cannot be {dt}")));
    }
    let now = data.field(names::DISPLACEMENT)?.data.clone();
    data.field_mut(OLD)?.data = now;
    data.field_mut("time_step")?.fill(dt);
    if let Some(asm) = asm {
        asm.upload_field(data, OLD)?;
        asm.upload_field(data, "time_step")?;
    }
    Ok(())
}

/// Shape and elements of the blocks with a [`PoreWater`] kernel.
fn wet_blocks(data: &GlobalData) -> Vec<(Shape, Range<usize>)> {
    let shape_of = |kernel: &String| {
        let start = kernel.strip_suffix(NAME)?;
        let start = start.strip_suffix("_ax_").or(start.strip_suffix('_'))?;
        Shape::ALL.into_iter().find(|s| s.name() == start)
    };
    (data.blocks.iter())
        .filter_map(|b| Some((b.kernels.iter().find_map(shape_of)?, b.elems.clone())))
        .collect()
}

/// An integration point.
struct Point {
    weight: f64,
    n: Vec<f64>,
    dn: Vec<[f64; 3]>,
    /// The same of the pressure.
    np: Vec<f64>,
    dnp: Vec<[f64; 3]>,
}

/// Kernel `<shape>_pore_water`, `<shape>_ax_pore_water` if axisymmetric; see the
/// [module docs](self).
pub struct PoreWater {
    name: String,
    shape: Shape,
    axisymmetric: bool,
    points: Vec<Point>,
}

impl PoreWater {
    /// In plane strain or 3-D, for a block with any quadratic [`Solid`](super::Solid) of this
    /// shape, with full or reduced integration. Fails for linear shapes.
    pub fn new(shape: Shape) -> Result<Self> {
        if !shape.is_quadratic() {
            return Err(Error::Mesh(format!(
                "pore water needs a quadratic element (t6, q8, q9, t10, h20, h27, \
                 w15 or p13), not {}: with linear displacements the pressure would oscillate",
                shape.name()
            )));
        }
        if shape == Shape::T15 {
            return Err(Error::Mesh(
                "pore water is not available for t15: its pressure would be linear, three orders \
                 less than the displacement; use t6, q8 or q9"
                    .into(),
            ));
        }
        // Two points per direction integrate all terms exactly on parallelograms, as the pressure is linear.
        let rule = match shape {
            Shape::T6 | Shape::T10 | Shape::W15 | Shape::P13 => shape.quadrature(),
            _ => shape.reduced_quadrature().expect("quadratic"),
        };
        let point = |(xi, weight)| {
            let ((n, dn), (np, dnp)) = (shape.eval(xi), shape.corners().eval(xi));
            Point {
                weight,
                n,
                dn,
                np,
                dnp,
            }
        };
        Ok(Self {
            name: format!("{}_{NAME}", shape.name()),
            shape,
            axisymmetric: false,
            points: rule.into_iter().map(point).collect(),
        })
    }
    /// For a block with an [axisymmetric](super::Solid::axisymmetric) solid. Fails for 3-D shapes.
    pub fn axisymmetric(mut self) -> Result<Self> {
        if self.shape.dim() != 2 {
            let e = "axisymmetry needs a 2-D shape";
            return Err(Error::Mesh(format!("{}: {e}", self.name)));
        }
        self.axisymmetric = true;
        self.name = format!("{}_ax_{NAME}", self.shape.name());
        Ok(self)
    }
    /// Name of the kernel.
    pub fn name(&self) -> &str {
        &self.name
    }
    fn tables(&self) -> [(String, Vec<f64>); 5] {
        let dim = self.shape.dim();
        let all = |f: &dyn Fn(&Point) -> Vec<f64>| self.points.iter().flat_map(f).collect();
        let flat = |d: &[[f64; 3]]| d.iter().flat_map(|d| d[..dim].to_vec()).collect();
        let name = |t: &str| format!("{}_water_{t}", self.shape.name());
        [
            (name("weight"), all(&|p| vec![p.weight])),
            (name("shape"), all(&|p| p.n.clone())),
            (name("dshape"), all(&|p| flat(&p.dn))),
            (name("pressure"), all(&|p| p.np.clone())),
            (name("dpressure"), all(&|p| flat(&p.dnp))),
        ]
    }
}

impl ElementKernel for PoreWater {
    fn name(&self) -> &str {
        &self.name
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some(self.shape.num_nodes())
    }
    fn dim(&self) -> Option<usize> {
        Some(self.shape.dim())
    }
    fn fields(&self) -> Vec<FieldSpec> {
        let n = self.shape.dim() + 1;
        let mut f = vec![
            // fails unless the model has a dof for the pressure
            FieldSpec::node(names::DISPLACEMENT, n),
            FieldSpec::node(OLD, n),
            FieldSpec::element(NAME, NUM_PARAMETERS),
            FieldSpec::global("time_step", 1),
            FieldSpec::element("pore_pressure", 1),
            FieldSpec::element("water_velocity", 3),
        ];
        if self.shape.dim() == 2 && !self.axisymmetric {
            f.push(FieldSpec::element("thickness", 1).with_default(1.0));
        }
        f.extend((self.tables().into_iter()).map(|(name, v)| FieldSpec::global(name, v.len())));
        f
    }
    fn init_fields(&self, data: &mut GlobalData) -> Result<()> {
        for (name, values) in self.tables() {
            data.field_mut(&name)?.data = values;
        }
        Ok(())
    }
    fn wgsl(&self) -> String {
        let table = format!("{}_water", self.shape.name());
        let thickness = match self.shape.dim() {
            2 if !self.axisymmetric => "thickness_get(e, 0u)",
            _ => "1.0",
        };
        format!(
            "const NEN: u32 = {}u;\nconst NC: u32 = {}u;\nconst NQP: u32 = {}u;\n\
             const AXISYMMETRIC: bool = {};\nconst TAU: real = {TAU:?};\n\
             fn water_dshape(q: u32, a: u32) -> vec3<real> {{\n\
             \x20   var d = vec3<real>(0.0);\n\
             \x20   for (var c = 0u; c < DIM; c++) {{ d[c] = {table}_dshape_get(0u, (q * NEN + a) * DIM + c); }}\n\
             \x20   return d;\n}}\n{}",
            self.shape.num_nodes(),
            self.shape.corners().num_nodes(),
            self.points.len(),
            self.axisymmetric,
            WGSL.replace("TABLE", &table)
                .replace("THICKNESS", thickness),
        )
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        Some(self)
    }
}

impl CpuElementKernel for PoreWater {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let (dim, nen) = (self.shape.dim(), self.shape.num_nodes());
        let (n1, nc) = (dim + 1, self.shape.corners().num_nodes());
        let nd = nen * n1;
        let nodes = data.element_nodes(e);
        let [x, now, old] = [names::COORDS, names::DISPLACEMENT, OLD].map(|name| {
            let f = data.field(name).unwrap();
            (nodes.iter())
                .map(|&n| [0, 1, 2].map(|c| if c < dim { f.get(n as usize, c) } else { 0.0 }))
                .collect::<Vec<_>>()
        });
        let pressure = |name: &str, a: usize| data.field(name).unwrap().get(nodes[a] as usize, dim);
        let p: Vec<f64> = (0..nc).map(|a| pressure(names::DISPLACEMENT, a)).collect();
        let p0: Vec<f64> = (0..nc).map(|a| pressure(OLD, a)).collect();
        let dt = data.field("time_step").unwrap().data[0];
        let water = data.field(NAME).unwrap().entity(e);
        let (mobility, storage, weight) = (&water[..3], water[3], &water[4..]);
        let thickness = match dim {
            2 if !self.axisymmetric => data.field("thickness").unwrap().get(e, 0),
            _ => 1.0,
        };

        out.ke = vec![0.0; nd * nd];
        out.re = vec![0.0; nd];
        let (mut volume, mut mean, mut velocity) = (0.0, 0.0, [0.0; 3]);
        let mut g = vec![[0.0; 3]; nen]; // d div(u) / d u_a
        for point in &self.points {
            let mut w = point.weight * thickness * gradients(dim, &x, &point.dn, &mut g);
            // J^-T from the gradients of the coordinates' own interpolation
            let natural = self.natural_gradients(&x, &point.dn);
            let h: Vec<[f64; 3]> = (point.dnp.iter())
                .map(|d| [0, 1, 2].map(|i| (0..dim).map(|j| natural[j][i] * d[j]).sum()))
                .collect();
            if self.axisymmetric {
                let r = radius(&point.n, &x);
                w *= TAU * r;
                (g.iter_mut().zip(&point.n)).for_each(|(g, n)| g[0] += n / r);
            }
            let dvol: f64 = (0..nen)
                .map(|a| dot(g[a], [0, 1, 2].map(|i| now[a][i] - old[a][i])))
                .sum();
            let n = &point.np;
            let pq: f64 = n.iter().zip(&p).map(|(n, p)| n * p).sum();
            let dp = pq - n.iter().zip(&p0).map(|(n, p)| n * p).sum::<f64>();
            let v = [0, 1, 2].map(|i| {
                let grad: f64 = h.iter().zip(&p).map(|(h, p)| h[i] * p).sum();
                mobility[i] * (weight[i] - grad)
            });
            volume += w;
            mean += w * pq;
            (0..3).for_each(|i| velocity[i] += w * v[i]);

            for a in 0..nen {
                for i in 0..dim {
                    let row = n1 * a + i;
                    out.re[row] -= w * pq * g[a][i];
                    for b in 0..nc {
                        let k = -w * n[b] * g[a][i];
                        let col = n1 * b + dim;
                        out.ke[row * nd + col] += k;
                        out.ke[col * nd + row] += k;
                    }
                }
            }
            for a in 0..nc {
                let row = n1 * a + dim;
                out.re[row] += w * (dt * dot(h[a], v) - n[a] * (dvol + storage * dp));
                for b in 0..nc {
                    let flow: f64 = (0..3).map(|i| h[a][i] * mobility[i] * h[b][i]).sum();
                    out.ke[row * nd + n1 * b + dim] -= w * (storage * n[a] * n[b] + dt * flow);
                }
            }
        }
        let writes = &mut out.field_writes;
        writes.push(("pore_pressure".into(), vec![mean / volume]));
        let velocity = velocity.map(|v| v / volume).to_vec();
        writes.push(("water_velocity".into(), velocity));
    }
}

impl PoreWater {
    /// Gradients of the natural coordinates.
    fn natural_gradients(&self, x: &[[f64; 3]], dn: &[[f64; 3]]) -> [[f64; 3]; 3] {
        let dim = self.shape.dim();
        let mut c = [[0.0; 3]; 3];
        // `gradients` maps derivatives in natural coordinates, here those of the coordinates
        let unit = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for (x, d) in x.iter().zip(dn) {
            for j in 0..dim {
                for i in 0..dim {
                    c[j][i] += x[i] * d[j];
                }
            }
        }
        let mut g = [[0.0; 3]; 3];
        gradients(dim, &c[..dim], &unit[..dim], &mut g[..dim]);
        g
    }
}

/// Plugin providing one [`PoreWater`] kernel.
pub struct PoreWaterPlugin(Arc<PoreWater>);

impl PoreWaterPlugin {
    /// See [`PoreWater::new`].
    pub fn new(shape: Shape) -> Result<Self> {
        Ok(PoreWater::new(shape)?.into())
    }
}

impl From<PoreWater> for PoreWaterPlugin {
    fn from(e: PoreWater) -> Self {
        Self(Arc::new(e))
    }
}

impl Plugin for PoreWaterPlugin {
    fn name(&self) -> &str {
        &self.0.name
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![self.0.clone()]
    }
}
