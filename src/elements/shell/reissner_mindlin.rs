//! Four-node Reissner-Mindlin shell for thin and moderately thick shells, plates
//! and folded structures.
//!
//! The element is the MITC4 of Dvorkin and Bathe (1984), a solid with the
//! assumptions of Reissner and Mindlin. A material line through the thickness,
//! the director `d`, stays straight and keeps its length, but it need not stay
//! normal to the surface, so there is transverse shear:
//!
//! ```text
//! x = sum_a N_a (x_a + t h/2 d_a)              -1 <= t <= 1, thickness h
//! u = sum_a N_a (u_a + t h/2 theta_a x d_a)
//! ```
//!
//! * **Dofs.** Each node has six: the displacement `u`, then the rotation vector
//!   `theta`, both in global axes. Use `GlobalData::new(3, 6, coords)`.
//! * **Shear locking** is avoided by interpolating the transverse shear strains
//!   from the midpoints of the edges.
//! * **Stress.** Plane stress in the surface; the transverse shear stiffness has
//!   the factor 5/6. 2x2x2 points, small strain, isotropic linear elasticity.
//! * **Rotation about the normal** has no stiffness in shell theory. A penalty
//!   ties it to the rotation of the surface, with `drilling_stiffness` times the
//!   shear modulus. Rigid body motions and constant strains are not affected.
//!
//! | field | | |
//! |---|---|---|
//! | `youngs_modulus`, `poisson_ratio` | element | default 1 and 0.3 |
//! | `thickness` | element | `h`, default 1 |
//! | `drilling_stiffness` | element | default 1e-3 |
//! | `director` | element, 4x3 | unit vectors at the nodes, see below |
//! | `stress_top`, `stress_bottom` | element, 6 | output: stress at the centre on both faces, global axes, order xx yy zz xy yz xz |
//!
//! **Precision.** The bending stiffness of a thin shell is a small difference of large
//! numbers, so assemble in f64. With `K` in f32 the thin hemisphere of
//! the example `shell` (radius / thickness = 250, 32x32 elements) deflects 2.3 times
//! too much, without any warning from the solver.
//!
//! **Directors.** [`PluginManager::setup`](crate::PluginManager::setup) computes
//! them: the average normal of the elements at a node, without those at more than
//! 30 degrees, so that folds stay sharp. Neighbours must therefore be numbered in
//! the same sense. The top face is the one the director points to. For a surface
//! with known normals, set the field after `setup`: at the edge of the mesh, such
//! as a plane of symmetry, the average is only as good as the normal of a facet.

use crate::data::{GlobalData, names};
use crate::elements::common::{cross, dot};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput};
use crate::plugin::Plugin;
use std::ops::Range;
use std::sync::Arc;

/// Name of the kernel.
pub const SHELL_KERNEL: &str = "shell4_elastic";

/// Natural coordinates of the nodes.
const CORNERS: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
/// Cosine of the largest angle between normals that are averaged.
const SMOOTH: f64 = 0.866_025_403_784_438_6;

const WGSL: &str = r#"
const GP: real = 0.57735026918962576;
alias Vec3 = vec3<real>;

struct Basis { n: array<real, 4>, dr: array<real, 4>, ds: array<real, 4> };
struct Frame { gr: Vec3, gs: Vec3, gt: Vec3 };

var<private> x: array<Vec3, 4>;
var<private> d: array<Vec3, 4>;      // directors times half the thickness
var<private> cov: array<array<real, 24>, 5>;  // covariant strains rr, ss, 2rs, 2rt, 2st
var<private> b: array<array<real, 24>, 6>;    // 11, 22, 2 12, 2 13, 2 23, drilling
var<private> ke: array<array<real, 24>, 24>;

fn basis(r: real, s: real) -> Basis {
    var o: Basis;
    for (var a = 0u; a < 4u; a++) {
        let ra = select(real(-1.0), real(1.0), a == 1u || a == 2u);
        let sa = select(real(-1.0), real(1.0), a >= 2u);
        o.n[a] = 0.25 * (1.0 + ra * r) * (1.0 + sa * s);
        o.dr[a] = 0.25 * ra * (1.0 + sa * s);
        o.ds[a] = 0.25 * sa * (1.0 + ra * r);
    }
    return o;
}
fn frame(f: Basis, t: real) -> Frame {
    var o: Frame;
    var n = f;
    for (var a = 0u; a < 4u; a++) {
        o.gr += n.dr[a] * (x[a] + t * d[a]);
        o.gs += n.ds[a] * (x[a] + t * d[a]);
        o.gt += n.n[a] * d[a];
    }
    return o;
}
fn put(row: u32, a: u32, u: Vec3, rot: Vec3) {
    for (var i = 0u; i < 3u; i++) {
        cov[row][6u * a + i] += u[i];
        cov[row][6u * a + 3u + i] += rot[i];
    }
}
// transverse shear strain of direction r (or s) at one tying point, times `weight`
fn tie(row: u32, r: real, s: real, t: real, weight: real) {
    var f = basis(r, s);
    let g = frame(f, t);
    for (var a = 0u; a < 4u; a++) {
        let dn = select(f.dr[a], f.ds[a], row == 4u);
        let gi = select(g.gr, g.gs, row == 4u);
        put(row, a, weight * dn * g.gt, weight * cross(d[a], f.n[a] * gi + t * dn * g.gt));
    }
}
// fills `b`; returns the axes 1, 2 and the volume at the point
struct Local { e1: Vec3, e2: Vec3, det: real };
fn strain(r: real, s: real, t: real) -> Local {
    var f = basis(r, s);
    let g = frame(f, t);
    let normal = cross(g.gr, g.gs);
    let det = dot(normal, g.gt);
    let cr = cross(g.gs, g.gt) / det;   // contravariant
    let cs = cross(g.gt, g.gr) / det;
    let ct = normal / det;
    let e1 = normalize(g.gr);
    let e3 = normalize(normal);
    let e2 = cross(e3, e1);
    for (var i = 0u; i < 5u; i++) { for (var j = 0u; j < 24u; j++) { cov[i][j] = 0.0; } }
    for (var a = 0u; a < 4u; a++) {
        put(0u, a, f.dr[a] * g.gr, t * f.dr[a] * cross(d[a], g.gr));
        put(1u, a, f.ds[a] * g.gs, t * f.ds[a] * cross(d[a], g.gs));
        let m = f.dr[a] * g.gs + f.ds[a] * g.gr;
        put(2u, a, m, t * cross(d[a], m));
    }
    tie(3u, 0.0, 1.0, t, 0.5 * (1.0 + s));
    tie(3u, 0.0, -1.0, t, 0.5 * (1.0 - s));
    tie(4u, 1.0, 0.0, t, 0.5 * (1.0 + r));
    tie(4u, -1.0, 0.0, t, 0.5 * (1.0 - r));
    let r1 = dot(cr, e1); let r2 = dot(cr, e2); let r3 = dot(cr, e3);
    let s1 = dot(cs, e1); let s2 = dot(cs, e2); let s3 = dot(cs, e3);
    let t3 = dot(ct, e3);
    for (var j = 0u; j < 24u; j++) {
        let rr = cov[0][j]; let ss = cov[1][j]; let rs = cov[2][j];
        let rt = cov[3][j]; let st = cov[4][j];
        b[0][j] = r1 * r1 * rr + s1 * s1 * ss + r1 * s1 * rs;
        b[1][j] = r2 * r2 * rr + s2 * s2 * ss + r2 * s2 * rs;
        b[2][j] = 2.0 * (r1 * r2 * rr + s1 * s2 * ss) + (r1 * s2 + s1 * r2) * rs;
        b[3][j] = 2.0 * (r1 * r3 * rr + s1 * s3 * ss) + (r1 * s3 + s1 * r3) * rs
                + t3 * (r1 * rt + s1 * st);
        b[4][j] = 2.0 * (r2 * r3 * rr + s2 * s3 * ss) + (r2 * s3 + s2 * r3) * rs
                + t3 * (r2 * rt + s2 * st);
    }
    // theta . e3 - (du2/dx1 - du1/dx2) / 2
    for (var a = 0u; a < 4u; a++) {
        let v = 0.5 * ((f.dr[a] * r2 + f.ds[a] * s2) * e1 - (f.dr[a] * r1 + f.ds[a] * s1) * e2);
        let w = f.n[a] * e3 + t * cross(d[a], v);
        for (var i = 0u; i < 3u; i++) {
            b[5][6u * a + i] = v[i];
            b[5][6u * a + 3u + i] = w[i];
        }
    }
    return Local(e1, e2, det);
}

fn element_kernel(e: u32) {
    let half = 0.5 * thickness_get(e, 0u);
    var u: array<real, 24>;
    for (var a = 0u; a < 4u; a++) {
        let node = node_of(e, a);
        for (var i = 0u; i < 3u; i++) {
            x[a][i] = coords_get(node, i);
            d[a][i] = half * director_get(e, 3u * a + i);
            // relative to the first node, against round-off
            u[6u * a + i] = displacement_get(node, i) - displacement_get(node_of(e, 0u), i);
            u[6u * a + 3u + i] = displacement_get(node, 3u + i);
        }
    }
    let nu = poisson_ratio_get(e, 0u);
    let em = youngs_modulus_get(e, 0u);
    let c = em / (1.0 - nu * nu);
    let g = 0.5 * em / (1.0 + nu);
    let gs = g * 5.0 / 6.0;
    let gd = g * drilling_stiffness_get(e, 0u);

    var re: array<real, 24>;
    for (var i = 0u; i < 24u; i++) { for (var j = 0u; j < 24u; j++) { ke[i][j] = 0.0; } }
    for (var q = 0u; q < 8u; q++) {
        let r = select(-GP, GP, (q & 1u) != 0u);
        let s = select(-GP, GP, (q & 2u) != 0u);
        let t = select(-GP, GP, (q & 4u) != 0u);
        let w = strain(r, s, t).det;
        var eps: array<real, 6>;
        for (var i = 0u; i < 6u; i++) { for (var j = 0u; j < 24u; j++) { eps[i] += b[i][j] * u[j]; } }
        for (var j = 0u; j < 24u; j++) {
            // column j of D B, times the volume
            let s0 = w * c * (b[0][j] + nu * b[1][j]);
            let s1 = w * c * (b[1][j] + nu * b[0][j]);
            let s2 = w * g * b[2][j];
            let s3 = w * gs * b[3][j];
            let s4 = w * gs * b[4][j];
            let s5 = w * gd * b[5][j];
            re[j] += s0 * eps[0] + s1 * eps[1] + s2 * eps[2] + s3 * eps[3] + s4 * eps[4] + s5 * eps[5];
            for (var i = 0u; i <= j; i++) {
                ke[i][j] += b[0][i] * s0 + b[1][i] * s1 + b[2][i] * s2
                          + b[3][i] * s3 + b[4][i] * s4 + b[5][i] * s5;
            }
        }
    }
    for (var j = 0u; j < 24u; j++) {
        add_r(e, j, re[j]);
        for (var i = 0u; i < j; i++) {
            add_k(e, i, j, ke[i][j]);
            add_k(e, j, i, ke[i][j]);
        }
        add_k(e, j, j, ke[j][j]);
    }

    for (var face = 0u; face < 2u; face++) {
        let l = strain(0.0, 0.0, select(real(-1.0), real(1.0), face == 0u));
        var eps: array<real, 3>;
        for (var i = 0u; i < 3u; i++) { for (var j = 0u; j < 24u; j++) { eps[i] += b[i][j] * u[j]; } }
        let s1 = c * (eps[0] + nu * eps[1]);
        let s2 = c * (eps[1] + nu * eps[0]);
        let s12 = g * eps[2];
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

fn add(a: &mut [f64; 3], f: f64, b: [f64; 3]) {
    a.iter_mut().zip(b).for_each(|(a, b)| *a += f * b);
}
fn scale(f: f64, a: [f64; 3]) -> [f64; 3] {
    a.map(|v| f * v)
}
fn unit(a: [f64; 3]) -> [f64; 3] {
    scale(1.0 / dot(a, a).sqrt(), a)
}

/// Shape functions with their derivatives by `r` and `s`, for each node.
fn basis(r: f64, s: f64) -> [[f64; 3]; 4] {
    CORNERS.map(|[ra, sa]| {
        [
            0.25 * (1.0 + ra * r) * (1.0 + sa * s),
            0.25 * ra * (1.0 + sa * s),
            0.25 * sa * (1.0 + ra * r),
        ]
    })
}

type Row = [f64; 24];

/// Geometry of an element: nodes, and directors times half the thickness.
struct Geometry {
    x: [[f64; 3]; 4],
    d: [[f64; 3]; 4],
}

/// Strain-displacement rows 11, 22, 2 12, 2 13, 2 23 and drilling at a point,
/// with the axes 1 and 2 and the determinant of the Jacobian.
struct Strain {
    b: [Row; 6],
    e1: [f64; 3],
    e2: [f64; 3],
    det: f64,
}

fn put(row: &mut Row, a: usize, f: f64, u: [f64; 3], rot: [f64; 3]) {
    for i in 0..3 {
        row[6 * a + i] += f * u[i];
        row[6 * a + 3 + i] += f * rot[i];
    }
}

impl Geometry {
    fn new(data: &GlobalData, e: usize) -> Self {
        let half = 0.5 * data.field("thickness").unwrap().get(e, 0);
        let director = data.field("director").unwrap().entity(e);
        let nodes = data.element_nodes(e);
        let vec = |v: &[f64]| [v[0], v[1], v[2]];
        Self {
            x: [0, 1, 2, 3].map(|a| vec(data.coords().entity(nodes[a] as usize))),
            d: [0, 1, 2, 3].map(|a| scale(half, vec(&director[3 * a..]))),
        }
    }

    /// Covariant base vectors for r, s and t.
    fn frame(&self, f: &[[f64; 3]; 4], t: f64) -> [[f64; 3]; 3] {
        let mut g = [[0.0; 3]; 3];
        for a in 0..4 {
            for (i, dn) in [f[a][1], f[a][2]].into_iter().enumerate() {
                add(&mut g[i], dn, self.x[a]);
                add(&mut g[i], dn * t, self.d[a]);
            }
            add(&mut g[2], f[a][0], self.d[a]);
        }
        g
    }

    /// Add the shear strain between `t` and direction `i` (0: r, 1: s) at a tying
    /// point.
    fn tie(&self, row: &mut Row, i: usize, r: f64, s: f64, t: f64, weight: f64) {
        let f = basis(r, s);
        let g = self.frame(&f, t);
        for a in 0..4 {
            let dn = f[a][1 + i];
            let mut q = scale(f[a][0], g[i]);
            add(&mut q, t * dn, g[2]);
            put(row, a, weight, scale(dn, g[2]), cross(self.d[a], q));
        }
    }

    fn strain(&self, r: f64, s: f64, t: f64) -> Strain {
        let f = basis(r, s);
        let g = self.frame(&f, t);
        let normal = cross(g[0], g[1]);
        let det = dot(normal, g[2]);
        let (e1, e3) = (unit(g[0]), unit(normal));
        let e2 = cross(e3, e1);
        let mut cov = [[0.0; 24]; 5]; // rr, ss, 2 rs, 2 rt, 2 st
        for a in 0..4 {
            let (dr, ds) = (f[a][1], f[a][2]);
            let mut m = scale(dr, g[1]);
            add(&mut m, ds, g[0]);
            for (row, q) in [scale(dr, g[0]), scale(ds, g[1]), m]
                .into_iter()
                .enumerate()
            {
                put(&mut cov[row], a, 1.0, q, scale(t, cross(self.d[a], q)));
            }
        }
        self.tie(&mut cov[3], 0, 0.0, 1.0, t, 0.5 * (1.0 + s));
        self.tie(&mut cov[3], 0, 0.0, -1.0, t, 0.5 * (1.0 - s));
        self.tie(&mut cov[4], 1, 1.0, 0.0, t, 0.5 * (1.0 + r));
        self.tie(&mut cov[4], 1, -1.0, 0.0, t, 0.5 * (1.0 - r));

        // components of the contravariant base vectors; those of t along the
        // axes 1 and 2 are zero
        let axes = [e1, e2, e3];
        let cr = axes.map(|e| dot(cross(g[1], g[2]), e) / det);
        let cs = axes.map(|e| dot(cross(g[2], g[0]), e) / det);
        let t3 = dot(normal, e3) / det;
        let mut b = [[0.0; 24]; 6];
        for j in 0..24 {
            let [rr, ss, rs, rt, st] = [0, 1, 2, 3, 4].map(|i| cov[i][j]);
            let in_plane = |p: usize, q: usize| {
                cr[p] * cr[q] * rr + cs[p] * cs[q] * ss + 0.5 * (cr[p] * cs[q] + cs[p] * cr[q]) * rs
            };
            b[0][j] = in_plane(0, 0);
            b[1][j] = in_plane(1, 1);
            b[2][j] = 2.0 * in_plane(0, 1);
            b[3][j] = 2.0 * in_plane(0, 2) + t3 * (cr[0] * rt + cs[0] * st);
            b[4][j] = 2.0 * in_plane(1, 2) + t3 * (cr[1] * rt + cs[1] * st);
        }
        // theta . e3 - (du2/dx1 - du1/dx2) / 2
        for a in 0..4 {
            let along = |p: usize| f[a][1] * cr[p] + f[a][2] * cs[p];
            let mut v = scale(0.5 * along(1), e1);
            add(&mut v, -0.5 * along(0), e2);
            let mut w = scale(f[a][0], e3);
            add(&mut w, t, cross(self.d[a], v));
            put(&mut b[5], a, 1.0, v, w);
        }
        Strain { b, e1, e2, det }
    }
}

/// The element; see the [module docs](self).
pub struct Shell;

impl ElementKernel for Shell {
    fn name(&self) -> &str {
        SHELL_KERNEL
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some(4)
    }
    fn dim(&self) -> Option<usize> {
        Some(3)
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            // a conflict if the model does not have six dofs per node
            FieldSpec::node(names::DISPLACEMENT, 6),
            FieldSpec::element("youngs_modulus", 1).with_default(1.0),
            FieldSpec::element("poisson_ratio", 1).with_default(0.3),
            FieldSpec::element("thickness", 1).with_default(1.0),
            FieldSpec::element("drilling_stiffness", 1).with_default(1e-3),
            FieldSpec::element("director", 12),
            FieldSpec::element("stress_top", 6),
            FieldSpec::element("stress_bottom", 6),
        ]
    }
    fn init_fields(&self, data: &mut GlobalData) -> Result<()> {
        let blocks = data.blocks.iter();
        let elems: Vec<usize> = blocks
            .filter(|b| b.nodes_per_element == 4 && b.kernels.iter().any(|k| k == SHELL_KERNEL))
            .flat_map(|b| b.elems.clone())
            .collect();
        // normals at the corners, and the corners at each node
        let mut normals = vec![[[0.0; 3]; 4]; elems.len()];
        let mut at_node = vec![Vec::new(); data.num_nodes()];
        for (i, &e) in elems.iter().enumerate() {
            let nodes = data.element_nodes(e);
            let x = |a: usize| data.coords().entity(nodes[a % 4] as usize);
            let edge = |a: usize, b: usize| [0, 1, 2].map(|c| x(b)[c] - x(a)[c]);
            for a in 0..4 {
                let n = unit(cross(edge(a, a + 1), edge(a, a + 3)));
                if !n[0].is_finite() {
                    return Err(Error::Mesh(format!(
                        "shell element {e} has no area at node {}",
                        nodes[a]
                    )));
                }
                normals[i][a] = n;
                at_node[nodes[a] as usize].push((i, a));
            }
        }
        let directors: Vec<f64> = (elems.iter().zip(&normals))
            .flat_map(|(&e, own)| {
                let nodes = data.element_nodes(e);
                let average = |a: usize| {
                    let mut sum = [0.0; 3];
                    for &(i, b) in &at_node[nodes[a] as usize] {
                        if dot(normals[i][b], own[a]) > SMOOTH {
                            add(&mut sum, 1.0, normals[i][b]);
                        }
                    }
                    unit(sum)
                };
                [0, 1, 2, 3].map(average)
            })
            .flatten()
            .collect();
        let field = data.field_mut("director")?;
        for (&e, d) in elems.iter().zip(directors.chunks(12)) {
            field.entity_mut(e).copy_from_slice(d);
        }
        Ok(())
    }
    fn wgsl(&self) -> String {
        WGSL.into()
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        Some(self)
    }
}

impl CpuElementKernel for Shell {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let geometry = Geometry::new(data, e);
        let value = |name: &str| data.field(name).unwrap().get(e, 0);
        let (em, nu) = (value("youngs_modulus"), value("poisson_ratio"));
        let (c, g) = (em / (1.0 - nu * nu), 0.5 * em / (1.0 + nu));
        let gs = g * 5.0 / 6.0;
        let gd = g * value("drilling_stiffness");
        let displacement = data.field(names::DISPLACEMENT).unwrap();
        let nodes = data.element_nodes(e);
        let u: Vec<f64> = (nodes.iter())
            .flat_map(|&n| displacement.entity(n as usize).iter().copied())
            .collect();
        let apply = |row: &Row| row.iter().zip(&u).map(|(b, u)| b * u).sum::<f64>();

        out.ke = vec![0.0; 24 * 24];
        out.re = vec![0.0; 24];
        for q in 0..8 {
            let at = |bit: usize| if q & bit != 0 { 1.0 } else { -1.0 } / 3f64.sqrt();
            let Strain { b, det: w, .. } = geometry.strain(at(1), at(2), at(4));
            let eps = [0, 1, 2, 3, 4, 5].map(|i| apply(&b[i]));
            for j in 0..24 {
                let s = [
                    c * (b[0][j] + nu * b[1][j]),
                    c * (b[1][j] + nu * b[0][j]),
                    g * b[2][j],
                    gs * b[3][j],
                    gs * b[4][j],
                    gd * b[5][j],
                ];
                for k in 0..6 {
                    out.re[j] += w * s[k] * eps[k];
                    for i in 0..=j {
                        out.ke[24 * i + j] += w * b[k][i] * s[k];
                    }
                }
            }
        }
        for j in 0..24 {
            for i in 0..j {
                out.ke[24 * j + i] = out.ke[24 * i + j];
            }
        }
        for (name, t) in [("stress_top", 1.0), ("stress_bottom", -1.0)] {
            let Strain { b, e1, e2, .. } = geometry.strain(0.0, 0.0, t);
            let eps = [0, 1, 2].map(|i| apply(&b[i]));
            let s1 = c * (eps[0] + nu * eps[1]);
            let s2 = c * (eps[1] + nu * eps[0]);
            let s12 = g * eps[2];
            let stress = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)].map(|(i, j)| {
                s1 * e1[i] * e1[j] + s2 * e2[i] * e2[j] + s12 * (e1[i] * e2[j] + e2[i] * e1[j])
            });
            out.field_writes.push((name.into(), stress.to_vec()));
        }
    }
}

/// Add a load per area of the middle surface, such as self-weight or snow, on the
/// shell elements `elems` to `external_force`, consistently integrated.
pub fn add_area_load(data: &mut GlobalData, elems: Range<usize>, load: [f64; 3]) -> Result<()> {
    let mut forces = Vec::with_capacity(4 * elems.len());
    for e in elems {
        let nodes = data.element_nodes(e);
        if nodes.len() != 4 {
            return Err(Error::Mesh(format!("element {e} is not a shell")));
        }
        for [r, s] in CORNERS {
            let f = basis(r / 3f64.sqrt(), s / 3f64.sqrt());
            let mut g = [[0.0; 3]; 2];
            for (f, &n) in f.iter().zip(nodes) {
                let x = data.coords().entity(n as usize);
                add(&mut g[0], f[1], [x[0], x[1], x[2]]);
                add(&mut g[1], f[2], [x[0], x[1], x[2]]);
            }
            let normal = cross(g[0], g[1]);
            let area = dot(normal, normal).sqrt();
            forces.extend(f.iter().zip(nodes).map(|(f, &n)| (n as usize, f[0] * area)));
        }
    }
    let field = data.field_mut(names::EXTERNAL_FORCE)?;
    for (n, area) in forces {
        let f = field.entity_mut(n);
        f.iter_mut().zip(load).for_each(|(f, q)| *f += area * q);
    }
    Ok(())
}

/// Plugin providing the [`Shell`] element, kernel [`SHELL_KERNEL`].
pub struct ShellPlugin;

impl Plugin for ShellPlugin {
    fn name(&self) -> &str {
        SHELL_KERNEL
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![Arc::new(Shell)]
    }
}
