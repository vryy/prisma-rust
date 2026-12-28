//! Kirchhoff-Love shell for thin shells and plates, on NURBS.
//!
//! Material lines normal to the surface stay straight, normal and as long as they
//! are. So there is no transverse shear, and the displacement `u` of the middle
//! surface describes everything. With the tangents `a_1`, `a_2`, the unit normal
//! `a_3` and commas for derivatives by the parameters of the surface,
//!
//! ```text
//! strain     e_ab = (a_a . u,b + a_b . u,a) / 2
//! curvature  k_ab = -(u,ab . a_3 + a_a,b . da_3)      da_3: change of the normal
//! R          = integral of h de : C e + h^3/12 dk : C k
//! ```
//!
//! * **Dofs.** Each node has only the displacement: `GlobalData::new(3, 3, coords)`.
//! * **Shape functions.** The second derivatives need shape functions with continuous
//!   first derivatives. This is the isogeometric element of Kiendl et al. (2009): the
//!   nodes are the control points of a [`NurbsMesh`], degree 2 or higher. The surface
//!   is exact on any mesh.
//! * **Degree.** Use 3. Degree 2 locks on coarse meshes of thin, curved shells.
//! * **Material.** Isotropic linear elasticity in plane stress, small strain.
//! * **Clamped edges and symmetry** need no rotation of the edge. The tangent across
//!   the edge goes to the next row of control points, so fix that row, too, or let it
//!   move with the first; see [`solver::tie_dofs`](crate::solver::tie_dofs).
//!
//! | field | | |
//! |---|---|---|
//! | `youngs_modulus`, `poisson_ratio` | element | default 1 and 0.3 |
//! | `thickness` | element | `h`, default 1 |
//! | `nurbs_weight` | node | weights of the control points |
//! | `kl<p>_extraction` | element | Bézier extraction in both directions |
//! | `stress_top`, `stress_bottom` | element, 6 | output: stress at the centre on both faces, global axes, order xx yy zz xy yz xz |
//!
//! [`KirchhoffLove::add_block`] and [`KirchhoffLove::init_block`] fill those of the
//! mesh. The top face is on the side of `a_1 x a_2`.
//!
//! **Precision.** Assemble in f64, like all thin shells: see [`super::reissner_mindlin`].

use crate::data::{GlobalData, names};
use crate::elements::common::{cross, dot};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput};
use crate::nurbs::{NurbsMesh, bernstein};
use crate::plugin::Plugin;
use std::ops::Range;
use std::sync::Arc;

// NP: shape functions in one direction, NQ = NP: integration points in one
// direction; table row NQ is the centre. KL: prefix of the fields.
const WGSL: &str = r#"
const NEN: u32 = NP * NP;
const ND: u32 = 3u * NEN;
alias Vec3 = vec3<real>;

var<private> x: array<Vec3, NEN>;
var<private> weight: array<real, NEN>;
var<private> b: array<array<real, ND>, 6>;    // strain 11, 22, 2 12, curvature 11, 22, 2 12
var<private> ke: array<array<real, ND>, ND>;

struct Local { e1: Vec3, e2: Vec3, area: real };

// shape function i of direction `dir` with its derivatives at table row q
fn along(e: u32, dir: u32, i: u32, q: u32) -> Vec3 {
    var f = Vec3(0.0);
    for (var m = 0u; m < NP; m++) {
        let c = KL_extraction_get(e, (dir * NP + i) * NP + m);
        for (var k = 0u; k < 3u; k++) { f[k] += c * KL_bernstein_get(0u, (q * NP + m) * 3u + k); }
    }
    return f;
}

// fills `b` at table rows q1, q2
fn strain(e: u32, q1: u32, q2: u32) -> Local {
    // rational shape functions: derivatives 1, 2, 11, 22, 12
    var n: array<array<real, 6>, NEN>;
    var w: array<real, 6>;
    var f1: array<Vec3, NP>;
    var f2: array<Vec3, NP>;
    for (var i = 0u; i < NP; i++) { f1[i] = along(e, 0u, i, q1); f2[i] = along(e, 1u, i, q2); }
    for (var a = 0u; a < NEN; a++) {
        let f = f1[a % NP] * weight[a];
        let g = f2[a / NP];
        n[a] = array<real, 6>(f.x * g.x, f.y * g.x, f.x * g.y, f.z * g.x, f.x * g.z, f.y * g.y);
        for (var k = 0u; k < 6u; k++) { w[k] += n[a][k]; }
    }
    var d: array<Vec3, 6>;    // derivatives of x
    for (var a = 0u; a < NEN; a++) {
        let r = n[a][0] / w[0];
        let r1 = (n[a][1] - r * w[1]) / w[0];
        let r2 = (n[a][2] - r * w[2]) / w[0];
        n[a] = array<real, 6>(r, r1, r2,
            (n[a][3] - 2.0 * r1 * w[1] - r * w[3]) / w[0],
            (n[a][4] - 2.0 * r2 * w[2] - r * w[4]) / w[0],
            (n[a][5] - r1 * w[2] - r2 * w[1] - r * w[5]) / w[0]);
        for (var k = 1u; k < 6u; k++) { d[k] += n[a][k] * x[a]; }
    }
    let a1 = d[1];
    let a2 = d[2];
    let normal = cross(a1, a2);
    let area = length(normal);
    let a3 = normal / area;
    let e1 = normalize(a1);
    let e2 = cross(a3, e1);
    let c1 = cross(a2, a3) / area;   // contravariant
    let c2 = cross(a3, a1) / area;
    let r1 = dot(c1, e1); let r2 = dot(c1, e2);
    let s1 = dot(c2, e1); let s2 = dot(c2, e2);
    // change of the normal in a_a,b . da_3
    var p1: array<Vec3, 3>;
    var p2: array<Vec3, 3>;
    for (var k = 0u; k < 3u; k++) {
        let q = (d[3u + k] - dot(a3, d[3u + k]) * a3) / area;
        p1[k] = cross(a2, q);
        p2[k] = cross(q, a1);
    }
    for (var a = 0u; a < NEN; a++) {
        let n1 = n[a][1];
        let n2 = n[a][2];
        let k11 = -(n[a][3] * a3 + n1 * p1[0] + n2 * p2[0]);
        let k22 = -(n[a][4] * a3 + n1 * p1[1] + n2 * p2[1]);
        let k12 = -2.0 * (n[a][5] * a3 + n1 * p1[2] + n2 * p2[2]);
        let m11 = n1 * a1;
        let m22 = n2 * a2;
        let m12 = n1 * a2 + n2 * a1;
        for (var i = 0u; i < 3u; i++) {
            let j = 3u * a + i;
            b[0][j] = r1 * r1 * m11[i] + s1 * s1 * m22[i] + r1 * s1 * m12[i];
            b[1][j] = r2 * r2 * m11[i] + s2 * s2 * m22[i] + r2 * s2 * m12[i];
            b[2][j] = 2.0 * (r1 * r2 * m11[i] + s1 * s2 * m22[i]) + (r1 * s2 + s1 * r2) * m12[i];
            b[3][j] = r1 * r1 * k11[i] + s1 * s1 * k22[i] + r1 * s1 * k12[i];
            b[4][j] = r2 * r2 * k11[i] + s2 * s2 * k22[i] + r2 * s2 * k12[i];
            b[5][j] = 2.0 * (r1 * r2 * k11[i] + s1 * s2 * k22[i]) + (r1 * s2 + s1 * r2) * k12[i];
        }
    }
    return Local(e1, e2, area);
}

fn element_kernel(e: u32) {
    var u: array<real, ND>;
    for (var a = 0u; a < NEN; a++) {
        let node = node_of(e, a);
        weight[a] = nurbs_weight_get(node, 0u);
        for (var i = 0u; i < 3u; i++) {
            x[a][i] = coords_get(node, i);
            // relative to the first node, against round-off
            u[3u * a + i] = displacement_get(node, i) - displacement_get(node_of(e, 0u), i);
        }
    }
    let h = thickness_get(e, 0u);
    let nu = poisson_ratio_get(e, 0u);
    let em = youngs_modulus_get(e, 0u);
    let c = em / (1.0 - nu * nu);
    let g = 0.5 * em / (1.0 + nu);

    var re: array<real, ND>;
    for (var i = 0u; i < ND; i++) { for (var j = 0u; j < ND; j++) { ke[i][j] = 0.0; } }
    for (var q = 0u; q < NP * NP; q++) {
        let l = strain(e, q % NP, q / NP);
        let w = l.area * KL_gauss_get(0u, q % NP) * KL_gauss_get(0u, q / NP);
        let wm = w * h;
        let wb = w * h * h * h / 12.0;
        var eps: array<real, 6>;
        for (var k = 0u; k < 6u; k++) { for (var j = 0u; j < ND; j++) { eps[k] += b[k][j] * u[j]; } }
        for (var j = 0u; j < ND; j++) {
            let s0 = wm * c * (b[0][j] + nu * b[1][j]);
            let s1 = wm * c * (b[1][j] + nu * b[0][j]);
            let s2 = wm * g * b[2][j];
            let s3 = wb * c * (b[3][j] + nu * b[4][j]);
            let s4 = wb * c * (b[4][j] + nu * b[3][j]);
            let s5 = wb * g * b[5][j];
            re[j] += s0 * eps[0] + s1 * eps[1] + s2 * eps[2] + s3 * eps[3] + s4 * eps[4] + s5 * eps[5];
            for (var i = 0u; i <= j; i++) {
                ke[i][j] += b[0][i] * s0 + b[1][i] * s1 + b[2][i] * s2
                          + b[3][i] * s3 + b[4][i] * s4 + b[5][i] * s5;
            }
        }
    }
    for (var j = 0u; j < ND; j++) {
        add_r(e, j, re[j]);
        for (var i = 0u; i < j; i++) {
            add_k(e, i, j, ke[i][j]);
            add_k(e, j, i, ke[i][j]);
        }
        add_k(e, j, j, ke[j][j]);
    }

    let l = strain(e, NP, NP);
    var eps: array<real, 6>;
    for (var k = 0u; k < 6u; k++) { for (var j = 0u; j < ND; j++) { eps[k] += b[k][j] * u[j]; } }
    for (var face = 0u; face < 2u; face++) {
        let z = select(-0.5 * h, 0.5 * h, face == 0u);
        let e11 = eps[0] + z * eps[3];
        let e22 = eps[1] + z * eps[4];
        let s1 = c * (e11 + nu * e22);
        let s2 = c * (e22 + nu * e11);
        let s12 = g * (eps[2] + z * eps[5]);
        for (var v = 0u; v < 6u; v++) {
            let i = select(v, select(0u, 1u, v == 4u), v > 2u);
            let j = select(v, select(1u, 2u, v > 3u), v > 2u);
            let sig = s1 * l.e1[i] * l.e1[j] + s2 * l.e2[i] * l.e2[j]
                    + s12 * (l.e1[i] * l.e2[j] + l.e2[i] * l.e1[j]);
            if (face == 0u) { stress_top_set(e, v, sig); } else { stress_bottom_set(e, v, sig); }
        }
    }
}
"#;

fn sum<const N: usize>(terms: [(f64, [f64; 3]); N]) -> [f64; 3] {
    [0, 1, 2].map(|i| terms.iter().map(|(f, a)| f * a[i]).sum())
}

/// Gauss points and weights on 0 to 1, exact for polynomials of degree `2 n - 1`.
fn gauss(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            // Newton's method for the roots of the Legendre polynomial
            let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut slope = 0.0;
            for _ in 0..20 {
                let (mut p, mut last) = (1.0, 0.0);
                for k in 0..n {
                    let k = k as f64;
                    (p, last) = (((2.0 * k + 1.0) * x * p - k * last) / (k + 1.0), p);
                }
                slope = n as f64 * (x * p - last) / (x * x - 1.0);
                x -= p / slope;
            }
            (0.5 * (1.0 - x), 1.0 / ((1.0 - x * x) * slope * slope))
        })
        .collect()
}

/// Kirchhoff-Love shell of degree `p`, kernel `kl<p>_elastic`; see the
/// [module docs](self).
pub struct KirchhoffLove {
    name: String,
    degree: usize,
}

/// Strain and curvature from the displacements of the nodes: rows 11, 22, 2 12 of
/// both, with the axes 1 and 2 and the area at the point.
struct Strain {
    b: [Vec<f64>; 6],
    e1: [f64; 3],
    e2: [f64; 3],
    area: f64,
}

impl KirchhoffLove {
    /// Degree 2 to 4.
    pub fn new(degree: usize) -> Result<Self> {
        if !(2..=4).contains(&degree) {
            return Err(Error::Mesh(format!(
                "Kirchhoff-Love shells need a degree from 2 to 4, not {degree}"
            )));
        }
        let name = format!("kl{degree}_elastic");
        Ok(Self { name, degree })
    }

    fn field(&self, name: &str) -> String {
        format!("kl{}_{name}", self.degree)
    }

    /// Add the elements of `mesh` to `data`, whose first nodes are its control points.
    /// Call [`Self::init_block`] after `setup`.
    pub fn add_block(
        &self,
        data: &mut GlobalData,
        name: &str,
        mesh: &NurbsMesh,
    ) -> Result<Range<usize>> {
        self.check(mesh)?;
        data.add_block(name, mesh.nodes_per_element(), &mesh.conn, &[&self.name])
    }

    /// Store the shape functions of `mesh` for its elements, as returned by
    /// [`Self::add_block`]. Call it after `setup`, which registers the fields.
    pub fn init_block(
        &self,
        data: &mut GlobalData,
        elems: Range<usize>,
        mesh: &NurbsMesh,
    ) -> Result<()> {
        self.check(mesh)?;
        if elems.len() != mesh.num_elements() {
            return Err(Error::Mesh("elements and NURBS mesh do not match".into()));
        }
        let weights = &mut data.field_mut("nurbs_weight")?.data;
        weights[..mesh.weights.len()].copy_from_slice(&mesh.weights);
        let field = data.field_mut(&self.field("extraction"))?;
        let (c, half) = (&mesh.extraction, (self.degree + 1).pow(2));
        for (i, e) in elems.enumerate() {
            let (first, second) = field.entity_mut(e).split_at_mut(half);
            first.copy_from_slice(&c[0][i % mesh.n[0]]);
            second.copy_from_slice(&c[1][i / mesh.n[0]]);
        }
        Ok(())
    }

    fn check(&self, mesh: &NurbsMesh) -> Result<()> {
        if mesh.degree == self.degree {
            return Ok(());
        }
        Err(Error::Mesh(format!(
            "'{}' cannot use a mesh of degree {}",
            self.name, mesh.degree
        )))
    }

    /// Rational shape functions of element `e` at `r`, `s` from 0 to 1: value and
    /// derivatives 1, 2, 11, 22, 12 for each node.
    fn shape(&self, data: &GlobalData, e: usize, r: f64, s: f64) -> Vec<[f64; 6]> {
        let np = self.degree + 1;
        let c = data.field(&self.field("extraction")).unwrap().entity(e);
        let weight = data.field("nurbs_weight").unwrap();
        let along = |dir: usize, r: f64| -> Vec<[f64; 3]> {
            let b = bernstein(self.degree, r);
            (0..np)
                .map(|i| {
                    let c = &c[(dir * np + i) * np..][..np];
                    [0, 1, 2].map(|k| c.iter().zip(&b).map(|(c, b)| c * b[k]).sum())
                })
                .collect()
        };
        let (f1, f2) = (along(0, r), along(1, s));
        let mut n: Vec<[f64; 6]> = (data.element_nodes(e).iter().enumerate())
            .map(|(a, &node)| {
                let (f, g) = (f1[a % np], f2[a / np]);
                let w = weight.get(node as usize, 0);
                let products = [(0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1)];
                products.map(|(i, j)| w * f[i] * g[j])
            })
            .collect();
        let w = [0, 1, 2, 3, 4, 5].map(|k| n.iter().map(|n| n[k]).sum::<f64>());
        for n in &mut n {
            let r = n[0] / w[0];
            let r1 = (n[1] - r * w[1]) / w[0];
            let r2 = (n[2] - r * w[2]) / w[0];
            *n = [
                r,
                r1,
                r2,
                (n[3] - 2.0 * r1 * w[1] - r * w[3]) / w[0],
                (n[4] - 2.0 * r2 * w[2] - r * w[4]) / w[0],
                (n[5] - r1 * w[2] - r2 * w[1] - r * w[5]) / w[0],
            ];
        }
        n
    }

    fn strain(&self, data: &GlobalData, e: usize, r: f64, s: f64) -> Strain {
        let n = self.shape(data, e, r, s);
        let mut d = [[0.0; 3]; 6]; // derivatives of x
        for (n, &node) in n.iter().zip(data.element_nodes(e)) {
            let x = data.coords().entity(node as usize);
            for (d, n) in d.iter_mut().zip(n) {
                d.iter_mut().zip(x).for_each(|(d, x)| *d += n * x);
            }
        }
        let (a1, a2) = (d[1], d[2]);
        let normal = cross(a1, a2);
        let area = dot(normal, normal).sqrt();
        let a3 = normal.map(|v| v / area);
        let length = dot(a1, a1).sqrt();
        let e1 = a1.map(|v| v / length);
        let e2 = cross(a3, e1);
        // components of the contravariant base vectors
        let c1 = [e1, e2].map(|e| dot(cross(a2, a3), e) / area);
        let c2 = [e1, e2].map(|e| dot(cross(a3, a1), e) / area);
        // change of the normal in a_a,b . da_3
        let turn = [d[3], d[4], d[5]].map(|d| {
            let q = sum([(1.0 / area, d), (-dot(a3, d) / area, a3)]);
            (cross(a2, q), cross(q, a1))
        });
        let mut b: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(3 * n.len()));
        for n in &n {
            let k = |i: usize| {
                let (p1, p2) = turn[i];
                sum([(-n[3 + i], a3), (-n[1], p1), (-n[2], p2)])
            };
            let membrane = [
                sum([(n[1], a1)]),
                sum([(n[2], a2)]),
                sum([(0.5 * n[1], a2), (0.5 * n[2], a1)]),
            ];
            for (first, t) in [(0, membrane), (3, [k(0), k(1), k(2)])] {
                let component = |p: usize, q: usize| {
                    sum([
                        (c1[p] * c1[q], t[0]),
                        (c2[p] * c2[q], t[1]),
                        (c1[p] * c2[q] + c2[p] * c1[q], t[2]),
                    ])
                };
                b[first].extend(component(0, 0));
                b[first + 1].extend(component(1, 1));
                b[first + 2].extend(component(0, 1).map(|v| 2.0 * v));
            }
        }
        Strain { b, e1, e2, area }
    }

    /// Add a load per area of the middle surface, such as self-weight or snow, on
    /// `elems` to `external_force`, consistently integrated.
    pub fn add_area_load(
        &self,
        data: &mut GlobalData,
        elems: Range<usize>,
        load: [f64; 3],
    ) -> Result<()> {
        let points = gauss(self.degree + 1);
        let mut forces = Vec::new();
        for e in elems {
            for &(s, ws) in &points {
                for &(r, wr) in &points {
                    let area = self.strain(data, e, r, s).area * wr * ws;
                    let n = self.shape(data, e, r, s);
                    let nodes = data.element_nodes(e).iter();
                    forces.extend(nodes.zip(n).map(|(&a, n)| (a as usize, n[0] * area)));
                }
            }
        }
        let field = data.field_mut(names::EXTERNAL_FORCE)?;
        for (a, area) in forces {
            let f = field.entity_mut(a);
            f.iter_mut().zip(load).for_each(|(f, q)| *f += area * q);
        }
        Ok(())
    }
}

impl ElementKernel for KirchhoffLove {
    fn name(&self) -> &str {
        &self.name
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some((self.degree + 1).pow(2))
    }
    fn dim(&self) -> Option<usize> {
        Some(3)
    }
    fn fields(&self) -> Vec<FieldSpec> {
        let np = self.degree + 1;
        vec![
            // a conflict if the model does not have three dofs per node
            FieldSpec::node(names::DISPLACEMENT, 3),
            FieldSpec::node("nurbs_weight", 1).with_default(1.0),
            FieldSpec::element("youngs_modulus", 1).with_default(1.0),
            FieldSpec::element("poisson_ratio", 1).with_default(0.3),
            FieldSpec::element("thickness", 1).with_default(1.0),
            FieldSpec::element("stress_top", 6),
            FieldSpec::element("stress_bottom", 6),
            FieldSpec::element(self.field("extraction"), 2 * np * np),
            FieldSpec::global(self.field("bernstein"), (np + 1) * np * 3),
            FieldSpec::global(self.field("gauss"), np),
        ]
    }
    fn init_fields(&self, data: &mut GlobalData) -> Result<()> {
        let points = gauss(self.degree + 1);
        data.field_mut(&self.field("bernstein"))?.data = (points.iter().map(|p| p.0))
            .chain([0.5])
            .flat_map(|r| bernstein(self.degree, r).concat())
            .collect();
        data.field_mut(&self.field("gauss"))?.data = points.iter().map(|p| p.1).collect();
        Ok(())
    }
    fn wgsl(&self) -> String {
        let source = WGSL.replace("KL_", &self.field(""));
        format!("const NP: u32 = {}u;\n{source}", self.degree + 1)
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        Some(self)
    }
}

impl CpuElementKernel for KirchhoffLove {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let value = |name: &str| data.field(name).unwrap().get(e, 0);
        let (em, nu, h) = (
            value("youngs_modulus"),
            value("poisson_ratio"),
            value("thickness"),
        );
        let (c, g) = (em / (1.0 - nu * nu), 0.5 * em / (1.0 + nu));
        let displacement = data.field(names::DISPLACEMENT).unwrap();
        let u: Vec<f64> = (data.element_nodes(e).iter())
            .flat_map(|&n| displacement.entity(n as usize).iter().copied())
            .collect();
        let apply = |b: &[Vec<f64>; 6]| -> [f64; 6] {
            std::array::from_fn(|k| b[k].iter().zip(&u).map(|(b, u)| b * u).sum())
        };
        let nd = u.len();
        out.ke = vec![0.0; nd * nd];
        out.re = vec![0.0; nd];
        let points = gauss(self.degree + 1);
        for &(s, ws) in &points {
            for &(r, wr) in &points {
                let Strain { b, area, .. } = self.strain(data, e, r, s);
                let eps = apply(&b);
                let w = area * wr * ws;
                for (first, w) in [(0, w * h), (3, w * h.powi(3) / 12.0)] {
                    let b = &b[first..first + 3];
                    for j in 0..nd {
                        let stress = [
                            w * c * (b[0][j] + nu * b[1][j]),
                            w * c * (b[1][j] + nu * b[0][j]),
                            w * g * b[2][j],
                        ];
                        for (k, s) in stress.into_iter().enumerate() {
                            out.re[j] += s * eps[first + k];
                            for i in 0..=j {
                                out.ke[nd * i + j] += b[k][i] * s;
                            }
                        }
                    }
                }
            }
        }
        for j in 0..nd {
            for i in 0..j {
                out.ke[nd * j + i] = out.ke[nd * i + j];
            }
        }
        let Strain { b, e1, e2, .. } = self.strain(data, e, 0.5, 0.5);
        let eps = apply(&b);
        for (name, z) in [("stress_top", 0.5 * h), ("stress_bottom", -0.5 * h)] {
            let at = |k: usize| eps[k] + z * eps[3 + k];
            let s1 = c * (at(0) + nu * at(1));
            let s2 = c * (at(1) + nu * at(0));
            let s12 = g * at(2);
            let stress = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)].map(|(i, j)| {
                s1 * e1[i] * e1[j] + s2 * e2[i] * e2[j] + s12 * (e1[i] * e2[j] + e2[i] * e1[j])
            });
            out.field_writes.push((name.into(), stress.to_vec()));
        }
    }
}

/// Plugin providing one [`KirchhoffLove`] element.
pub struct KirchhoffLovePlugin(Arc<KirchhoffLove>);

impl KirchhoffLovePlugin {
    /// See [`KirchhoffLove::new`].
    pub fn new(degree: usize) -> Result<Self> {
        Ok(Self(Arc::new(KirchhoffLove::new(degree)?)))
    }
}

impl Plugin for KirchhoffLovePlugin {
    fn name(&self) -> &str {
        &self.0.name
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![self.0.clone()]
    }
}
