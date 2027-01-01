//! Element of the Cahn-Hilliard equation in mixed form.
//!
//! ```text
//! dc/dt = div(M grad mu)              no flux through the boundary
//! mu    = W (c^3 - c) - kappa lap c   grad c . n = 0 on the boundary
//! ```
//!
//! These lower the free energy `integral W/4 (c^2 - 1)^2 + kappa/2 |grad c|^2`
//! and conserve `integral c`. The phases are `c = -1` and `c = 1`, and a flat
//! interface is `c = tanh(x / sqrt(2 kappa / W))`.
//!
//! Splitting the fourth-order equation in two makes standard shape functions
//! sufficient. Each node has two dofs, `c` and then `mu`. With backward Euler,
//!
//! ```text
//! R_c  = integral N (W (c^3 - c) - mu) + kappa grad N . grad c
//! R_mu = integral -N (c - c_old) - dt M grad N . grad mu
//! ```
//!
//! The signs and the order make `K` symmetric. It is indefinite, so conjugate
//! gradients do not work; [`crate::cahn_hilliard`] has a solver.
//!
//! | field | | |
//! |---|---|---|
//! | `displacement` | node, 2 | the primary unknowns `c` and `mu` |
//! | `concentration_old` | node | `c` at the start of the time step |
//! | `time_step` | global | `dt`; 0 until it is set |
//! | `mobility`, `well_height`, `gradient_energy` | element | `M`, `W` and `kappa`, default 1 |
//! | `free_energy`, `concentration_integral` | element | output of the assembly |
//!
//! A source `s` in `dc/dt = ... + s` is a load `-dt integral N s` on the second
//! dof in `external_force`.

use super::Shape;
use super::common::dot;
use super::shape::{gradients, triangle_points};
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput};
use crate::plugin::Plugin;
use std::sync::Arc;

const WGSL: &str = r#"
fn element_kernel(e: u32) {
    let dt_m = time_step_get(0u, 0u) * mobility_get(e, 0u);
    let well = well_height_get(e, 0u);
    let kappa = gradient_energy_get(e, 0u);
    var r: array<vec2<real>, NEN>;
    var kcc: array<array<real, NEN>, NEN>;
    var kcm: array<array<real, NEN>, NEN>;
    var kmm: array<array<real, NEN>, NEN>;
    var energy = real(0.0);
    var content = real(0.0);
    for (var q = 0u; q < NQP; q++) {
        var c0 = vec3<real>(0.0);   // columns of J
        var c1 = vec3<real>(0.0);
        var c2 = vec3<real>(0.0);
        if (DIM == 2u) { c2.z = 1.0; }
        var n: array<real, NEN>;
        var g: array<vec3<real>, NEN>;
        var c = real(0.0);
        var dc = real(0.0);         // c - c_old
        var mu = real(0.0);
        for (var a = 0u; a < NEN; a++) {
            let node = node_of(e, a);
            var x = vec3<real>(0.0);
            for (var i = 0u; i < DIM; i++) {
                x[i] = coords_get(node, i);
                g[a][i] = SHAPE_dshape_get(0u, (q * NEN + a) * DIM + i);
            }
            c0 += x * g[a].x;  c1 += x * g[a].y;  c2 += x * g[a].z;
            n[a] = SHAPE_shape_get(0u, q * NEN + a);
            let ca = displacement_get(node, 0u);
            c += n[a] * ca;
            dc += n[a] * (ca - concentration_old_get(node, 0u));
            mu += n[a] * displacement_get(node, 1u);
        }
        let det = dot(c0, cross(c1, c2));
        let jit = mat3x3<real>(cross(c1, c2), cross(c2, c0), cross(c0, c1)) * (1.0 / det);
        let w = det * SHAPE_weight_get(0u, q);
        var grad_c = vec3<real>(0.0);
        var grad_mu = vec3<real>(0.0);
        for (var a = 0u; a < NEN; a++) {
            g[a] = jit * g[a];
            grad_c += g[a] * displacement_get(node_of(e, a), 0u);
            grad_mu += g[a] * displacement_get(node_of(e, a), 1u);
        }
        let s = c * c - 1.0;
        let df = well * c * s;
        let ddf = well * (3.0 * c * c - 1.0);
        energy += w * (0.25 * well * s * s + 0.5 * kappa * dot(grad_c, grad_c));
        content += w * c;
        for (var a = 0u; a < NEN; a++) {
            r[a] += w * vec2<real>(n[a] * (df - mu) + kappa * dot(g[a], grad_c),
                                   -n[a] * dc - dt_m * dot(g[a], grad_mu));
            for (var b = 0u; b < NEN; b++) {
                let m = w * n[a] * n[b];
                let l = w * dot(g[a], g[b]);
                kcc[a][b] += ddf * m + kappa * l;
                kcm[a][b] -= m;
                kmm[a][b] -= dt_m * l;
            }
        }
    }
    for (var a = 0u; a < NEN; a++) {
        add_r(e, 2u * a, r[a].x);
        add_r(e, 2u * a + 1u, r[a].y);
        for (var b = 0u; b < NEN; b++) {
            add_k(e, 2u * a, 2u * b, kcc[a][b]);
            add_k(e, 2u * a, 2u * b + 1u, kcm[a][b]);
            add_k(e, 2u * a + 1u, 2u * b, kcm[a][b]);
            add_k(e, 2u * a + 1u, 2u * b + 1u, kmm[a][b]);
        }
    }
    free_energy_set(e, 0u, energy);
    concentration_integral_set(e, 0u, content);
}
"#;

/// Cahn-Hilliard element `<shape>_cahn_hilliard`; see the [module docs](self).
pub struct CahnHilliard {
    name: String,
    shape: Shape,
}

impl CahnHilliard {
    /// Works for triangles, quadrilaterals and hexahedra. Fails for tetrahedra, wedges
    /// and pyramids, whose quadrature has too few points for a mass matrix.
    pub fn new(shape: Shape) -> Result<Self> {
        let name = format!("{}_cahn_hilliard", shape.name());
        if shape == Shape::T15 {
            return Err(Error::Mesh(format!(
                "{name}: not available, use t6, q8 or q9"
            )));
        }
        if shape.is_tetrahedron() || shape.is_wedge() || shape.is_pyramid() {
            return Err(Error::Mesh(format!(
                "{name}: the quadrature of this shape cannot integrate a mass matrix"
            )));
        }
        Ok(Self { name, shape })
    }

    /// Integration points. Triangles need more than [`Shape::quadrature`] has, as the
    /// residual is of order 4 in the shape functions.
    fn points(&self) -> Vec<([f64; 3], f64)> {
        match self.shape {
            Shape::T3 => (triangle_points().into_iter())
                .map(|([r, s], w)| ([r, s, 0.0], w))
                .collect(),
            Shape::T6 => Shape::T6.mass_quadrature(),
            shape => shape.quadrature(),
        }
    }

    /// Start of the names of the tables.
    fn prefix(&self) -> String {
        match self.shape {
            Shape::T3 | Shape::T6 => self.name.clone(),
            shape => shape.name().into(),
        }
    }

    /// Shape functions, their derivatives and the weights. Except for triangles, name
    /// and layout are those of the tables of [`Solid`](super::Solid), so both can share
    /// them.
    fn tables(&self) -> [(String, Vec<f64>); 3] {
        let dim = self.shape.dim();
        let (mut n, mut dn, mut w) = (Vec::new(), Vec::new(), Vec::new());
        for (x, weight) in self.points() {
            let (shape, dshape) = self.shape.eval(x);
            n.extend(shape);
            dn.extend(dshape.iter().flat_map(|d| d[..dim].to_vec()));
            w.push(weight);
        }
        let s = self.prefix();
        [
            (format!("{s}_shape"), n),
            (format!("{s}_dshape"), dn),
            (format!("{s}_weight"), w),
        ]
    }
}

impl ElementKernel for CahnHilliard {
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
        let mut f = vec![
            // a conflict if the model does not have two dofs per node
            FieldSpec::node(names::DISPLACEMENT, 2),
            FieldSpec::node("concentration_old", 1),
            FieldSpec::global("time_step", 1),
            FieldSpec::element("free_energy", 1),
            FieldSpec::element("concentration_integral", 1),
        ];
        for name in ["mobility", "well_height", "gradient_energy"] {
            f.push(FieldSpec::element(name, 1).with_default(1.0));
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
        format!(
            "const NEN: u32 = {}u;\nconst NQP: u32 = {}u;\n{}",
            self.shape.num_nodes(),
            self.points().len(),
            WGSL.replace("SHAPE", &self.prefix()),
        )
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        Some(self)
    }
}

impl CpuElementKernel for CahnHilliard {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let (dim, nen) = (self.shape.dim(), self.shape.num_nodes());
        let nd = 2 * nen;
        let field = |name: &str| data.field(name).unwrap();
        let dt_m = field("time_step").data[0] * field("mobility").get(e, 0);
        let well = field("well_height").get(e, 0);
        let kappa = field("gradient_energy").get(e, 0);
        let nodes = data.element_nodes(e);
        let at_nodes = |name: &str, c: usize| -> Vec<f64> {
            let f = field(name);
            nodes.iter().map(|&n| f.get(n as usize, c)).collect()
        };
        let x: Vec<[f64; 3]> = (nodes.iter())
            .map(|&n| {
                let x = data.coords().entity(n as usize);
                [0, 1, 2].map(|i| if i < dim { x[i] } else { 0.0 })
            })
            .collect();
        let (ca, mua) = (
            at_nodes(names::DISPLACEMENT, 0),
            at_nodes(names::DISPLACEMENT, 1),
        );
        let old = at_nodes("concentration_old", 0);

        out.ke = vec![0.0; nd * nd];
        out.re = vec![0.0; nd];
        let (mut energy, mut content) = (0.0, 0.0);
        let mut g = vec![[0.0; 3]; nen];
        for (xi, weight) in self.points() {
            let (n, dn) = self.shape.eval(xi);
            let w = weight * gradients(dim, &x, &dn, &mut g);
            let value = |v: &[f64]| n.iter().zip(v).map(|(n, v)| n * v).sum::<f64>();
            let grad =
                |v: &[f64]| [0, 1, 2].map(|i| g.iter().zip(v).map(|(g, v)| g[i] * v).sum::<f64>());
            let (c, mu, dc) = (value(&ca), value(&mua), value(&ca) - value(&old));
            let (grad_c, grad_mu) = (grad(&ca), grad(&mua));
            let s = c * c - 1.0;
            energy += w * (0.25 * well * s * s + 0.5 * kappa * dot(grad_c, grad_c));
            content += w * c;
            for a in 0..nen {
                out.re[2 * a] += w * (n[a] * (well * c * s - mu) + kappa * dot(g[a], grad_c));
                out.re[2 * a + 1] -= w * (n[a] * dc + dt_m * dot(g[a], grad_mu));
                for b in 0..nen {
                    let m = w * n[a] * n[b];
                    let l = w * dot(g[a], g[b]);
                    let ddf = well * (3.0 * c * c - 1.0);
                    out.ke[2 * a * nd + 2 * b] += ddf * m + kappa * l;
                    out.ke[2 * a * nd + 2 * b + 1] -= m;
                    out.ke[(2 * a + 1) * nd + 2 * b] -= m;
                    out.ke[(2 * a + 1) * nd + 2 * b + 1] -= dt_m * l;
                }
            }
        }
        out.field_writes.push(("free_energy".into(), vec![energy]));
        (out.field_writes).push(("concentration_integral".into(), vec![content]));
    }
}

/// Plugin providing one [`CahnHilliard`] element.
pub struct CahnHilliardPlugin(Arc<CahnHilliard>);

impl CahnHilliardPlugin {
    /// See [`CahnHilliard::new`].
    pub fn new(shape: Shape) -> Result<Self> {
        Ok(Self(Arc::new(CahnHilliard::new(shape)?)))
    }
}

impl Plugin for CahnHilliardPlugin {
    fn name(&self) -> &str {
        &self.0.name
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![self.0.clone()]
    }
}
