//! Reissner-Mindlin shell with four or three nodes for thin and moderately thick shells, plates
//! and folded structures, in small strain or with large displacements and rotations.
//!
//! The elements are the MITC4 of Dvorkin and Bathe (1984) and, with [`Shell::triangle`], the
//! MITC3 of Lee and Bathe (2004). Both are solids with the assumptions of Reissner and Mindlin. A material line through the thickness,
//! the director `d`, stays straight and keeps its length, but it need not stay
//! normal to the surface, so there is transverse shear:
//!
//! ```text
//! X = sum_a N_a (X_a + t h/2 d_a)                    -1 <= t <= 1, thickness h
//! x = sum_a N_a (X_a + u_a + t h/2 R(theta_a) d_a)   large rotation
//! u = sum_a N_a (u_a + t h/2 theta_a x d_a)          small strain
//! ```
//!
//! * **Dofs.** Each node has six: the displacement `u`, then the rotation vector
//!   `theta`, both in global axes. Use `GlobalData::new(3, 6, coords)`.
//! * **Shear locking** is avoided by interpolating the transverse shear strains
//!   from the midpoints of the edges. On the same nodes the triangle is a
//!   little stiffer: 0.953 of the reference for the pinched cylinder on 32x32 cells, against
//!   0.989.
//! * **Rotation about the normal** has no stiffness in shell theory. A penalty
//!   ties it to the rotation of the surface, with `drilling_stiffness` times the
//!   shear modulus. Rigid body motions and constant strains are not affected.
//!
//! # Formulations
//!
//! With `shell3` in place of `shell4` for triangles:
//!
//! | | kernel | `stress_top`, `stress_bottom` |
//! |---|---|---|
//! | [`Shell::new`] | `shell4_<law>` | stress of the linear theory |
//! | [`Shell::finite_strain`] | `shell4_tl_<law>` | second Piola-Kirchhoff |
//! | [`Shell::updated_lagrangian`] of that | `shell4_ul_<law>` | Cauchy |
//!
//! The last two are the same element: displacements, forces, `K` and history are
//! identical and only the stress in the output differs. The strain is Green-Lagrange,
//! `E = (F^T F - I) / 2`, and all integrals are taken over the undeformed shell. For
//! the updated formulation, the integral over the current shell is transformed back,
//! which changes nothing: `J sigma : e = S : E`.
//!
//! * **Any displacement and rotation.** Whether the strain may be large too depends on
//!   the law, see below. The surface gets thinner as the law says, which the forces in it
//!   follow. The directors keep their length, so the lever arm in bending does not.
//! * **`theta` is the total rotation** from the undeformed shell, so it is added up
//!   like the displacement: [`Statics`](crate::statics::Statics) and
//!   [`LoadPath`](crate::statics::LoadPath) work unchanged, and nothing but
//!   `displacement` describes the state. The rotation of a node must stay below a
//!   full turn, where `K` becomes singular.
//! * **Convergence.** Round-off limits the displacement of a thin shell in f64 too. If
//!   Newton's method stalls just above its tolerance, raise that from 1e-8 to 1e-7 or 1e-6.
//! * **Moments** in `external_force` are the forces that belong to `theta`. About a
//!   fixed axis, with `theta` along it, that is the ordinary moment.
//! * `K` is the exact derivative of `R`, and symmetric if the tangent of the law is.
//!
//! # Material
//!
//! Any isotropic [`ConstitutiveLaw`], in plane stress. It works in axes fixed to the
//! undeformed shell: 1 and 2 in the surface, 3 along its normal. A rigid rotation does not
//! change the strain in them, nor tensors in the history. The normal strain 33 is found at
//! every point so that the stress 33 vanishes, and the tangent is condensed. The
//! transverse shear stiffness has the factor 5/6.
//!
//! | | laws | strain |
//! |---|---|---|
//! | [`Shell::new`] | for small strain: [`LinearElastic`](crate::materials::LinearElastic), [`MetalPlasticity::small_strain`](crate::materials::MetalPlasticity::small_strain), ... | small |
//! | [`Shell::finite_strain`] | for [`TotalLagrangian`] or [`UpdatedLagrangian`](crate::UpdatedLagrangian): [`StVenantKirchhoff`](crate::materials::StVenantKirchhoff), [`NeoHookean`](crate::materials::NeoHookean), [`MetalPlasticity::finite_strain`](crate::materials::MetalPlasticity::finite_strain), ... | large |
//! | [`Shell::new`] with [`Shell::total_lagrangian`] or [`Shell::updated_lagrangian`] | those for small strain | about 1 %, but any rotation |
//!
//! **Laws for finite strain** need a deformation gradient, but the shell has only its strain
//! `E`. It gives them the upper triangular `F` with `F^T F = I + 2 E`. This differs from
//! the true one by a rotation, which changes nothing in the second Piola-Kirchhoff stress
//! of an isotropic law. Plasticity is thus multiplicative, `F = F_e F_p`, as in solids,
//! and holds for large shear too. Laws for the updated formulation are wrapped in
//! [`PullBack`].
//!
//! **Laws for small strain** with large rotation take `E` for the strain and return `S`. In
//! tension with the stretch `l`, the yield stress is then wrong by the factor `l^2`: 2 %
//! at a strain of 1 %, 22 % at 10 %.
//!
//! Where no strain 33 makes the stress vanish, `R` is not finite, and the solvers try a
//! shorter step; the laws for soils can do that under strong tension in both directions.
//!
//! There are 2x2 points in the surface, or 3 in a triangle. Through the thickness there are two, exact for
//! a linear material, or five for a law with history, see [`Shell::thickness_points`].
//! The faces have a point each at the centre of the element, for the output only. It
//! has its own history. The commit kernel, `<name>_commit`, is needed on the block as
//! for solids, see [`crate::constitutive`].
//!
//! # Fields
//!
//! | field | | |
//! |---|---|---|
//! | those of the law | | `youngs_modulus`, `poisson_ratio`, ... |
//! | `thickness` | element | `h`, default 1 |
//! | `drilling_stiffness` | element | default 1e-3 |
//! | `director` | element, nodes x 3 | unit vectors at the nodes, see below |
//! | `stress_top`, `stress_bottom` | element, 6 | output: stress at the centre on both faces, global axes, order xx yy zz xy yz xz |
//! | averages of the law | element | output: such as `equivalent_plastic_strain`, over the volume |
//!
//! **Precision.** The bending stiffness of a thin shell is a small difference of large
//! numbers, so assemble in f64. With `K` in f32 the thin hemisphere of
//! the example `shell` (radius / thickness = 250, 32x32 elements) is wrong by a factor of
//! two, without any warning from the solver.
//!
//! **Directors.** [`PluginManager::setup`](crate::PluginManager::setup) computes
//! them: the average normal of the elements at a node, without those at more than
//! 30 degrees, so that folds stay sharp. Neighbours must therefore be numbered in
//! the same sense. The top face is the one the director points to. For a surface
//! with known normals, set the field after `setup`: at the edge of the mesh, such
//! as a plane of symmetry, the average is only as good as the normal of a facet.

use super::rotation::{self, Rotation};
use crate::constitutive::ConstitutiveLaw;
use crate::data::{GlobalData, names};
use crate::elements::common::{cross, dot};
use crate::elements::solid::{CommitState, Formulation};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput};
use crate::kinematics::{SmallStrain, StrainMeasure, TotalLagrangian};
use crate::materials::PullBack;
use crate::plugin::Plugin;
use crate::tensor::Mat3;
use std::ops::Range;
use std::sync::Arc;

/// Name of the kernel in small strain with
/// [`LinearElastic`](crate::materials::LinearElastic).
pub const SHELL_KERNEL: &str = "shell4_elastic";

/// Natural coordinates of the nodes of the quadrilateral. Those of the triangle are
/// `(0, 0)`, `(1, 0)`, `(0, 1)`.
const CORNERS: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
/// Cosine of the largest angle between normals that are averaged.
const SMOOTH: f64 = 0.866_025_403_784_438_6;
/// Root of the shear correction 5/6. It scales the strain for the law and the stress
/// from it, so that the energy stays a potential for any law.
const SHEAR: f64 = 0.912_870_929_175_276_9;
/// Voigt index of the strains 11, 22, 12, 13, 23.
const VOIGT: [usize; 5] = [0, 1, 3, 5, 4];

/// Shape functions, integration points in the surface with the weight `WQ` each, and tying
/// points for the shear strains at a point: of the quadrilateral.
const QUAD_WGSL: &str = r#"
const NQ: u32 = 4u;
const WQ: real = 1.0;
const NTIE: u32 = 4u;
const CENTRE: real = 0.0;
const GP: real = 0.57735026918962576;
fn surface_point(q: u32) -> vec2<real> {
    return vec2<real>(select(-GP, GP, (q & 1u) != 0u), select(-GP, GP, (q & 2u) != 0u));
}
fn tying_point(i: u32, r: real, s: real) -> Tie {
    let side = select(real(1.0), real(-1.0), (i & 1u) == 1u);
    if (i < 2u) { return Tie(3u, 3u, real(0.0), side, 0.5 * (1.0 + side * s)); }
    return Tie(4u, 4u, side, real(0.0), 0.5 * (1.0 + side * r));
}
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
"#;

/// The same of the triangle.
const TRIANGLE_WGSL: &str = r#"
const NQ: u32 = 3u;
const WQ: real = 0.16666666666666666;
const NTIE: u32 = 8u;
const CENTRE: real = 0.33333333333333333;
fn surface_point(q: u32) -> vec2<real> {
    return vec2<real>(select(real(WQ), real(0.66666666666666667), q == 1u),
                      select(real(WQ), real(0.66666666666666667), q == 2u));
}
fn tying_point(i: u32, r: real, s: real) -> Tie {
    let h = real(0.5);
    let z = real(0.0);
    switch (i) {
        case 0u: { return Tie(3u, 3u, h, z, 1.0 - s); }
        case 1u: { return Tie(3u, 4u, z, h, s); }
        case 2u: { return Tie(3u, 4u, h, h, -s); }
        case 3u: { return Tie(3u, 3u, h, h, s); }
        case 4u: { return Tie(4u, 4u, z, h, 1.0 - r); }
        case 5u: { return Tie(4u, 3u, h, z, r); }
        case 6u: { return Tie(4u, 4u, h, h, r); }
        default: { return Tie(4u, 3u, h, h, -r); }
    }
}
fn basis(r: real, s: real) -> Basis {
    var o: Basis;
    o.n[0] = 1.0 - r - s;  o.n[1] = r;  o.n[2] = s;
    o.dr[0] = -1.0;  o.dr[1] = 1.0;
    o.ds[0] = -1.0;  o.ds[2] = 1.0;
    return o;
}
"#;

const WGSL: &str = r#"
alias Vec3 = vec3<real>;

struct Basis { n: array<real, NEN>, dr: array<real, NEN>, ds: array<real, NEN> };
// contribution to a transverse shear strain (row 3 or 4) of the strain between direction r (3)
// or s (4) and the thickness at a tying point
struct Tie { row: u32, dir: u32, r: real, s: real, weight: real };
// covariant base vectors, and their change with the deformation
struct Frame { gr: Vec3, gs: Vec3, gt: Vec3, ur: Vec3, us: Vec3, ut: Vec3 };
// local axes at a point, and components in them of the contravariant base vectors
struct Axes { e1: Vec3, e2: Vec3, cr: Vec3, cs: Vec3, t3: real, det: real };

var<private> x: array<Vec3, NEN>;
var<private> d: array<Vec3, NEN>;       // directors times half the thickness
var<private> u: array<Vec3, NEN>;       // displacement relative to the first node
var<private> du: array<Vec3, NEN>;      // change of d
var<private> rot: array<Rotation, NEN>;
var<private> dd: array<array<Vec3, 3>, NEN>;    // derivatives of the current d by theta
var<private> cov: array<array<real, ND>, 5>;  // covariant strains rr, ss, 2rs, 2rt, 2st
var<private> ecov: array<real, 5>;
var<private> b: array<array<real, ND>, 5>;    // 11, 22, 2 12, 2 13, 2 23
var<private> ke: array<array<real, ND>, ND>;
var<private> re: array<real, ND>;
// geometric stiffness of a pair of nodes: u with u, u with d, d with d
var<private> kuu: array<array<real, NEN>, NEN>;
var<private> kud: array<array<real, NEN>, NEN>;
var<private> kdd: array<array<real, NEN>, NEN>;
// derivative of the energy by the rotation matrix of a node, by rows
var<private> pr: array<array<vec3<real>, 3>, NEN>;

fn frame(f: Basis, t: real) -> Frame {
    var o: Frame;
    var n = f;
    for (var a = 0u; a < NEN; a++) {
        o.gr += n.dr[a] * (x[a] + t * d[a]);
        o.gs += n.ds[a] * (x[a] + t * d[a]);
        o.gt += n.n[a] * d[a];
        o.ur += n.dr[a] * (u[a] + t * du[a]);
        o.us += n.ds[a] * (u[a] + t * du[a]);
        o.ut += n.n[a] * du[a];
    }
    return o;
}
// base vectors that the strain is linearized at
fn current(g: Frame) -> Frame {
    var o = g;
    if (FINITE) { o.gr += g.ur;  o.gs += g.us;  o.gt += g.ut; }
    return o;
}
// twice the strain between two directions
fn strain2(gi: Vec3, ui: Vec3, gj: Vec3, uj: Vec3) -> real {
    var e = dot(gi, uj) + dot(gj, ui);
    if (FINITE) { e += dot(ui, uj); }
    return e;
}
fn put(row: u32, a: u32, w: real, by_u: Vec3, by_d: Vec3) {
    for (var i = 0u; i < 3u; i++) {
        cov[row][6u * a + i] += w * by_u[i];
        cov[row][6u * a + 3u + i] += w * dot(by_d, dd[a][i]);
    }
}
fn tie(p: Tie, t: real) {
    let row = p.row;
    let along_s = p.dir == 4u;
    let weight = p.weight;
    var f = basis(p.r, p.s);
    let g = frame(f, t);
    let c = current(g);
    ecov[row] += weight * strain2(select(g.gr, g.gs, along_s), select(g.ur, g.us, along_s), g.gt, g.ut);
    let gi = select(c.gr, c.gs, along_s);
    for (var a = 0u; a < NEN; a++) {
        let dn = select(f.dr[a], f.ds[a], along_s);
        put(row, a, weight, dn * c.gt, f.n[a] * gi + t * dn * c.gt);
    }
}
// geometric stiffness of `tie` for the stress `stress`
fn tie_geometric(p: Tie, t: real, stress: real) {
    let along_s = p.dir == 4u;
    let sig = p.weight * stress;
    var f = basis(p.r, p.s);
    let c = current(frame(f, t));
    let gi = select(c.gr, c.gs, along_s);
    for (var a = 0u; a < NEN; a++) {
        let da = select(f.dr[a], f.ds[a], along_s);
        add_pr(a, sig * (f.n[a] * gi + t * da * c.gt), d[a]);
        for (var c = 0u; c < NEN; c++) {
            let dc = select(f.dr[c], f.ds[c], along_s);
            kud[a][c] += sig * da * f.n[c];
            kdd[a][c] += sig * t * (da * f.n[c] + f.n[a] * dc);
        }
    }
}
fn add_pr(a: u32, v: Vec3, w: Vec3) {
    for (var i = 0u; i < 3u; i++) { pr[a][i] += v[i] * w; }
}
fn axes(g: Frame) -> Axes {
    var o: Axes;
    let normal = cross(g.gr, g.gs);
    o.det = dot(normal, g.gt);
    let cr = cross(g.gs, g.gt) / o.det;
    let cs = cross(g.gt, g.gr) / o.det;
    o.e1 = normalize(g.gr);
    let e3 = normalize(normal);
    o.e2 = cross(e3, o.e1);
    o.cr = Vec3(dot(cr, o.e1), dot(cr, o.e2), dot(cr, e3));
    o.cs = Vec3(dot(cs, o.e1), dot(cs, o.e2), dot(cs, e3));
    o.t3 = dot(normal, e3) / o.det;
    return o;
}
// local strains from the covariant ones
fn transformation(l: Axes) -> array<array<real, 5>, 5> {
    let r = l.cr;
    let s = l.cs;
    var m: array<array<real, 5>, 5>;
    m[0] = array<real, 5>(r.x * r.x, s.x * s.x, r.x * s.x, 0.0, 0.0);
    m[1] = array<real, 5>(r.y * r.y, s.y * s.y, r.y * s.y, 0.0, 0.0);
    m[2] = array<real, 5>(2.0 * r.x * r.y, 2.0 * s.x * s.y, r.x * s.y + s.x * r.y, 0.0, 0.0);
    m[3] = array<real, 5>(2.0 * r.x * r.z, 2.0 * s.x * s.z, r.x * s.z + s.x * r.z, l.t3 * r.x, l.t3 * s.x);
    m[4] = array<real, 5>(2.0 * r.y * r.z, 2.0 * s.y * s.z, r.y * s.z + s.y * r.z, l.t3 * r.y, l.t3 * s.y);
    for (var i = 0u; i < 5u; i++) { m[3][i] *= SHEAR;  m[4][i] *= SHEAR; }
    return m;
}
// in-plane part of `ecov`
fn in_plane(g: Frame) {
    ecov[0] = 0.5 * strain2(g.gr, g.ur, g.gr, g.ur);
    ecov[1] = 0.5 * strain2(g.gs, g.us, g.gs, g.us);
    ecov[2] = strain2(g.gr, g.ur, g.gs, g.us);
}
// sqrt(1 + x) - 1
fn root_change(x: real) -> real { return x / (1.0 + sqrt(1.0 + x)); }
fn displacement_gradient(m: ptr<function, array<array<real, 5>, 5>>) -> mat3x3<real> {
    var e: array<real, 5>;
    for (var i = 0u; i < 5u; i++) { for (var j = 0u; j < 5u; j++) { e[i] += (*m)[i][j] * ecov[j]; } }
    if (FINITE_LAW) {   // F - I for the upper triangular F with F^T F = I + 2 E
        let h11 = root_change(2.0 * e[0]);
        let f12 = e[2] / (1.0 + h11);
        let f13 = e[3] / (1.0 + h11);
        let h22 = root_change(2.0 * e[1] - f12 * f12);
        let f23 = (e[4] - f12 * f13) / (1.0 + h22);
        let area = h11 + h22 + h11 * h22;
        // the first guess for the thickness keeps the volume
        return mat3x3<real>(Vec3(h11, 0.0, 0.0), Vec3(f12, h22, 0.0), Vec3(f13, f23, -area / (1.0 + area)));
    }
    // upper triangle, so that its symmetric part has the strains
    return mat3x3<real>(Vec3(e[0], 0.0, 0.0), Vec3(e[2], e[1], 0.0), Vec3(e[3], e[4], 0.0));
}

fn element_kernel(e: u32) {
    let half = 0.5 * thickness_get(e, 0u);
    for (var a = 0u; a < NEN; a++) {
        let node = node_of(e, a);
        var theta: Vec3;
        for (var i = 0u; i < 3u; i++) {
            x[a][i] = coords_get(node, i);
            d[a][i] = half * director_get(e, 3u * a + i);
            // relative to the first node, against round-off
            u[a][i] = displacement_get(node, i) - displacement_get(node_of(e, 0u), i);
            theta[i] = displacement_get(node, 3u + i);
        }
        if (FINITE) {
            rot[a] = rotation(theta);
            du[a] = rotation_change(rot[a], d[a]);
        } else {
            rot[a] = rotation(Vec3(0.0));
            du[a] = cross(theta, d[a]);
        }
        for (var k = 0u; k < 3u; k++) { dd[a][k] = rotation_derivative(rot[a], k, d[a]); }
    }
    for (var i = 0u; i < ND; i++) {
        re[i] = 0.0;
        for (var j = 0u; j < ND; j++) { ke[i][j] = 0.0; }
    }
    for (var i = 0u; i < NEN; i++) {
        for (var j = 0u; j < NEN; j++) { kuu[i][j] = 0.0;  kud[i][j] = 0.0;  kdd[i][j] = 0.0; }
        for (var j = 0u; j < 3u; j++) { pr[i][j] = Vec3(0.0); }
    }
    var tp = array<real, NT>(T_POINTS);
    var tw = array<real, NT>(T_WEIGHTS);
    var voigt = array<u32, 5>(0u, 1u, 3u, 5u, 4u);
    var avg: array<real, NAVG1>;   // integrals of history variables
    var volume = real(0.0);

    for (var q = 0u; q < NQ * NT; q++) {
        let at = surface_point(q % NQ);
        let r = at.x;
        let s = at.y;
        let t = tp[q / NQ];
        var f = basis(r, s);
        let g = frame(f, t);
        let l = axes(g);
        let w = l.det * WQ * tw[q / NQ];
        var m = transformation(l);

        // covariant strains and their derivatives by the dofs
        for (var i = 0u; i < 5u; i++) {
            ecov[i] = 0.0;
            for (var j = 0u; j < ND; j++) { cov[i][j] = 0.0; }
        }
        in_plane(g);
        let c = current(g);
        for (var a = 0u; a < NEN; a++) {
            put(0u, a, f.dr[a], c.gr, t * c.gr);
            put(1u, a, f.ds[a], c.gs, t * c.gs);
            let v = f.dr[a] * c.gs + f.ds[a] * c.gr;
            put(2u, a, 1.0, v, t * v);
        }
        for (var i = 0u; i < NTIE; i++) { tie(tying_point(i, r, s), t); }
        for (var i = 0u; i < 5u; i++) {
            for (var j = 0u; j < ND; j++) {
                var v = real(0.0);
                for (var k = 0u; k < 5u; k++) { v += m[i][k] * cov[k][j]; }
                b[i][j] = v;
            }
        }

        var kp = KinematicPoint();
        var mp = MaterialPoint();
        shell_point(e, q, displacement_gradient(&m), &kp, &mp);
        shell_store_state(e, q, &kp, &mp);
SHELL_ADD_AVERAGES        volume += w;

        for (var j = 0u; j < ND; j++) {
            // column j of D B, times the volume
            var db: array<real, 5>;
            for (var i = 0u; i < 5u; i++) {
                var v = real(0.0);
                for (var k = 0u; k < 5u; k++) { v += mp.tangent[6u * voigt[i] + voigt[k]] * b[k][j]; }
                db[i] = w * v;
                re[j] += w * b[i][j] * mp.stress[voigt[i]];
            }
            for (var i = 0u; i < ND; i++) {
                ke[i][j] += b[0][i] * db[0] + b[1][i] * db[1] + b[2][i] * db[2]
                          + b[3][i] * db[3] + b[4][i] * db[4];
            }
        }
        if (FINITE) {
            var sc: array<real, 5>;   // stress for the covariant strains, times the volume
            for (var i = 0u; i < 5u; i++) {
                for (var k = 0u; k < 5u; k++) { sc[i] += w * m[k][i] * mp.stress[voigt[k]]; }
            }
            for (var a = 0u; a < NEN; a++) {
                let v = (sc[0] * f.dr[a] + sc[2] * f.ds[a]) * c.gr + (sc[1] * f.ds[a] + sc[2] * f.dr[a]) * c.gs;
                add_pr(a, t * v, d[a]);
                for (var c = 0u; c < NEN; c++) {
                    let k = sc[0] * f.dr[a] * f.dr[c] + sc[1] * f.ds[a] * f.ds[c]
                          + sc[2] * (f.dr[a] * f.ds[c] + f.ds[a] * f.dr[c]);
                    kuu[a][c] += k;
                    kud[a][c] += t * k;
                    kdd[a][c] += t * t * k;
                }
            }
            for (var i = 0u; i < NTIE; i++) {
                let p = tying_point(i, r, s);
                tie_geometric(p, t, sc[p.row]);
            }
        }
    }

    // Rotation about the normal: (f1 . R e2 - f2 . R e1) / 2 with the current tangents
    // f1, f2 of the middle surface along e1, e2
    let gd = shell_shear_modulus(e) * drilling_stiffness_get(e, 0u);
    for (var q = 0u; q < NQ; q++) {
        let at = surface_point(q);
        var f = basis(at.x, at.y);
        let l = axes(frame(f, 0.0));
        let w = 2.0 * l.det * WQ * gd;
        var m1: array<real, NEN>;
        var m2: array<real, NEN>;
        var u1 = Vec3(0.0);
        var u2 = Vec3(0.0);
        var w1 = Vec3(0.0);   // change of e1 and e2 with the rotation
        var w2 = Vec3(0.0);
        for (var a = 0u; a < NEN; a++) {
            m1[a] = f.dr[a] * l.cr.x + f.ds[a] * l.cs.x;
            m2[a] = f.dr[a] * l.cr.y + f.ds[a] * l.cs.y;
            u1 += m1[a] * u[a];
            u2 += m2[a] * u[a];
            if (FINITE) {
                w1 += f.n[a] * rotation_change(rot[a], l.e1);
                w2 += f.n[a] * rotation_change(rot[a], l.e2);
            } else {
                var theta: Vec3;
                for (var i = 0u; i < 3u; i++) { theta[i] = displacement_get(node_of(e, a), 3u + i); }
                w1 += f.n[a] * cross(theta, l.e1);
                w2 += f.n[a] * cross(theta, l.e2);
            }
        }
        var drill = 0.5 * (dot(u1, l.e2) + dot(l.e1, w2) - dot(u2, l.e1) - dot(l.e2, w1));
        var f1 = l.e1;  var f2 = l.e2;
        var r1 = l.e1;  var r2 = l.e2;
        if (FINITE) {
            drill += 0.5 * (dot(u1, w2) - dot(u2, w1));
            f1 += u1;  f2 += u2;  r1 += w1;  r2 += w2;
        }
        let sig = w * drill;
        var row: array<real, ND>;
        for (var a = 0u; a < NEN; a++) {
            let v = 0.5 * (m1[a] * r2 - m2[a] * r1);
            for (var k = 0u; k < 3u; k++) {
                let d1 = rotation_derivative(rot[a], k, l.e1);
                let d2 = rotation_derivative(rot[a], k, l.e2);
                row[6u * a + k] = v[k];
                row[6u * a + 3u + k] = 0.5 * f.n[a] * (dot(f1, d2) - dot(f2, d1));
                if (FINITE) {
                    for (var c = 0u; c < NEN; c++) {
                        let v = 0.5 * sig * f.n[a] * (m1[c] * d2 - m2[c] * d1);
                        for (var i = 0u; i < 3u; i++) {
                            ke[6u * c + i][6u * a + 3u + k] += v[i];
                            ke[6u * a + 3u + k][6u * c + i] += v[i];
                        }
                    }
                }
            }
            if (FINITE) {
                add_pr(a, 0.5 * sig * f.n[a] * f1, l.e2);
                add_pr(a, -0.5 * sig * f.n[a] * f2, l.e1);
            }
        }
        for (var j = 0u; j < ND; j++) {
            re[j] += sig * row[j];
            for (var i = 0u; i < ND; i++) { ke[i][j] += w * row[i] * row[j]; }
        }
    }

    if (FINITE) {
        for (var a = 0u; a < NEN; a++) {
            for (var c = 0u; c < NEN; c++) {
                for (var i = 0u; i < 3u; i++) {
                    ke[6u * a + i][6u * c + i] += kuu[a][c];
                    for (var k = 0u; k < 3u; k++) {
                        ke[6u * a + i][6u * c + 3u + k] += kud[a][c] * dd[c][k][i];
                        ke[6u * a + 3u + k][6u * c + i] += kud[c][a] * dd[a][k][i];
                        ke[6u * a + 3u + i][6u * c + 3u + k] += kdd[a][c] * dot(dd[a][i], dd[c][k]);
                    }
                }
            }
            var p = pr[a];
            for (var i = 0u; i < 3u; i++) {
                let h = rotation_hessian(rot[a], &p, i);
                for (var k = 0u; k < 3u; k++) { ke[6u * a + 3u + i][6u * a + 3u + k] += h[k]; }
            }
        }
    }
    for (var i = 0u; i < ND; i++) {
        add_r(e, i, re[i]);
        for (var j = 0u; j < ND; j++) { add_k(e, i, j, ke[i][j]); }
    }
SHELL_STORE_AVERAGES
    // stress at the centre of both faces, where there is no transverse shear
    for (var face = 0u; face < 2u; face++) {
        let g = frame(basis(CENTRE, CENTRE), select(real(-1.0), real(1.0), face == 0u));
        let l = axes(g);
        var m = transformation(l);
        in_plane(g);
        for (var i = 0u; i < 5u; i++) { m[3][i] = 0.0;  m[4][i] = 0.0; }
        let h = displacement_gradient(&m);
        var kp = KinematicPoint();
        var mp = MaterialPoint();
        shell_point(e, NQ * NT + face, h, &kp, &mp);
        shell_store_state(e, NQ * NT + face, &kp, &mp);
        var f1 = l.e1;
        var f2 = l.e2;
        var j = real(1.0);
        if (CAUCHY) {   // F S F^T / J
            f1 += l.cr.x * g.ur + l.cs.x * g.us;
            f2 += l.cr.y * g.ur + l.cs.y * g.us;
            let area = cross(f1, f2);
            j = sqrt(dot(area, area) * (1.0 + 2.0 * kp.strain[2]));
        }
        for (var v = 0u; v < 6u; v++) {
            let i = select(v, select(0u, 1u, v == 4u), v > 2u);
            let k = select(v, select(1u, 2u, v > 3u), v > 2u);
            let sig = (mp.stress[0] * f1[i] * f1[k] + mp.stress[1] * f2[i] * f2[k]
                    + mp.stress[3] * (f1[i] * f2[k] + f2[i] * f1[k])) / j;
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

/// Shape functions with their derivatives by `r` and `s`, for each of `nen` nodes. On the
/// host a triangle has a fourth node, which is all zero and has no effect.
fn basis(nen: usize, r: f64, s: f64) -> [[f64; 3]; 4] {
    if nen == 3 {
        return [
            [1.0 - r - s, -1.0, -1.0],
            [r, 1.0, 0.0],
            [s, 0.0, 1.0],
            [0.0; 3],
        ];
    }
    CORNERS.map(|[ra, sa]| {
        [
            0.25 * (1.0 + ra * r) * (1.0 + sa * s),
            0.25 * ra * (1.0 + sa * s),
            0.25 * sa * (1.0 + ra * r),
        ]
    })
}

/// `n` points and weights of Gauss on -1 to 1.
fn gauss(n: usize) -> Vec<(f64, f64)> {
    let mut points: Vec<_> = (0..n)
        .map(|i| {
            // Newton's method for the zeros of the Legendre polynomial
            let mut x = -(std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut slope = 1.0;
            for _ in 0..20 {
                let (mut p, mut last) = (1.0, 0.0);
                for k in 0..n {
                    let k = k as f64;
                    (p, last) = (((2.0 * k + 1.0) * x * p - k * last) / (k + 1.0), p);
                }
                slope = n as f64 * (x * p - last) / (x * x - 1.0);
                x -= p / slope;
            }
            (x, 2.0 / ((1.0 - x * x) * slope * slope))
        })
        .collect();
    // exactly symmetric, so that bending does not stretch the surface by round-off
    for i in 0..n / 2 {
        points[n - 1 - i] = (-points[i].0, points[i].1);
    }
    if n % 2 == 1 {
        points[n / 2].0 = 0.0;
    }
    points
}

type Row = [f64; 24];

/// Covariant base vectors for r, s and t in the undeformed shell, and their change.
struct Frame {
    g: Mat3,
    u: Mat3,
}

/// Local axes at a point, the third along the normal.
struct Axes {
    e: Mat3,
    /// Components of the contravariant base vectors for r and s.
    cr: [f64; 3],
    cs: [f64; 3],
    /// Component 3 of the one for t. The others are zero.
    t3: f64,
    /// Determinant of the Jacobian.
    det: f64,
}

impl Axes {
    fn new(g: &Mat3) -> Self {
        let normal = cross(g[0], g[1]);
        let det = dot(normal, g[2]);
        let (e1, e3) = (unit(g[0]), unit(normal));
        let e = [e1, cross(e3, e1), e3];
        Self {
            e,
            cr: e.map(|e| dot(cross(g[1], g[2]), e) / det),
            cs: e.map(|e| dot(cross(g[2], g[0]), e) / det),
            t3: dot(normal, e3) / det,
            det,
        }
    }
    /// Matrix that turns the covariant strains rr, ss, 2 rs, 2 rt, 2 st into the local
    /// ones 11, 22, 2 12, 2 13, 2 23, the last two times [`SHEAR`].
    fn transformation(&self) -> [[f64; 5]; 5] {
        let (r, s, t3) = (self.cr, self.cs, self.t3);
        let row = |f: f64, i: usize, j: usize, rt: f64, st: f64| {
            let mixed = 0.5 * (r[i] * s[j] + s[i] * r[j]);
            [r[i] * r[j], s[i] * s[j], mixed, rt, st].map(|v| f * v)
        };
        [
            row(1.0, 0, 0, 0.0, 0.0),
            row(1.0, 1, 1, 0.0, 0.0),
            row(2.0, 0, 1, 0.0, 0.0),
            row(2.0 * SHEAR, 0, 2, 0.5 * t3 * r[0], 0.5 * t3 * s[0]),
            row(2.0 * SHEAR, 1, 2, 0.5 * t3 * r[1], 0.5 * t3 * s[1]),
        ]
    }
}

/// Covariant strains rr, ss, 2 rs, 2 rt, 2 st at a point, with derivatives by the dofs.
struct Strain {
    e: [f64; 5],
    b: [Row; 5],
}

/// Second derivatives of the strain energy that do not come from the law.
#[derive(Default)]
struct Geometric {
    /// For a pair of nodes: displacement with displacement, displacement with
    /// director, director with director. Each is a multiple of the unit matrix.
    uu: [[f64; 4]; 4],
    ud: [[f64; 4]; 4],
    dd: [[f64; 4]; 4],
    /// Derivative of the energy by the rotation matrix of each node.
    p: [Mat3; 4],
}

impl Geometric {
    fn add_p(&mut self, a: usize, f: f64, v: [f64; 3], w: [f64; 3]) {
        for i in 0..3 {
            add(&mut self.p[a][i], f * v[i], w);
        }
    }
}

/// An element in its undeformed and its current position.
struct Geometry {
    /// 3 or 4 nodes.
    nen: usize,
    finite: bool,
    x: Mat43,
    /// Directors times half the thickness.
    d: Mat43,
    /// Displacement relative to the first node, against round-off.
    u: Mat43,
    /// Rotation vectors in small strain, and the change of `d`.
    theta: Mat43,
    du: Mat43,
    rotation: [Rotation; 4],
    /// Derivatives of the current directors by the rotation vector.
    dd: [Mat3; 4],
}
type Mat43 = [[f64; 3]; 4];

/// Contribution to a transverse shear strain (`row` 0: rt, 1: st) at some point: the strain
/// of the direction `dir` (0: r, 1: s) at the tying point `at`, times `weight`.
struct Tie {
    row: usize,
    dir: usize,
    at: [f64; 2],
    weight: f64,
}

/// The tying points for the shear strains at the point `r`, `s`.
fn ties(nen: usize, r: f64, s: f64) -> Vec<Tie> {
    let tie = |(row, dir, at, weight)| Tie {
        row,
        dir,
        at,
        weight,
    };
    if nen == 3 {
        // rt = rt1 + c s and st = st2 - c r with c = st2 - rt1 - st3 + rt3 and the middles 1, 2
        // and 3 of the edges
        let [one, two, three] = [[0.5, 0.0], [0.0, 0.5], [0.5, 0.5]];
        return [
            (0, 0, one, 1.0 - s),
            (0, 1, two, s),
            (0, 1, three, -s),
            (0, 0, three, s),
            (1, 1, two, 1.0 - r),
            (1, 0, one, r),
            (1, 1, three, r),
            (1, 0, three, -r),
        ]
        .map(tie)
        .into();
    }
    [
        (0, 0, [0.0, 1.0], 0.5 * (1.0 + s)),
        (0, 0, [0.0, -1.0], 0.5 * (1.0 - s)),
        (1, 1, [1.0, 0.0], 0.5 * (1.0 + r)),
        (1, 1, [-1.0, 0.0], 0.5 * (1.0 - r)),
    ]
    .map(tie)
    .into()
}

impl Geometry {
    fn new(data: &GlobalData, e: usize, finite: bool) -> Self {
        let half = 0.5 * data.field("thickness").unwrap().get(e, 0);
        let director = data.field("director").unwrap().entity(e);
        let displacement = data.field(names::DISPLACEMENT).unwrap();
        let nodes = data.element_nodes(e);
        let vec = |v: &[f64]| [v[0], v[1], v[2]];
        let nen = nodes.len();
        let at = |a: usize| match a < nen {
            true => displacement.entity(nodes[a] as usize),
            false => &[0.0; 6][..],
        };
        let all = [0, 1, 2, 3];
        let d = all.map(|a| match a < nen {
            true => scale(half, vec(&director[3 * a..])),
            false => [0.0; 3],
        });
        let theta = all.map(|a| vec(&at(a)[3..]));
        let rotation = theta.map(|t| Rotation::new(if finite { t } else { [0.0; 3] }));
        Self {
            nen,
            finite,
            x: all.map(|a| match a < nen {
                true => vec(data.coords().entity(nodes[a] as usize)),
                false => [0.0; 3],
            }),
            u: all.map(|a| [0, 1, 2].map(|i| at(a)[i] - at(0)[i])),
            du: all.map(|a| match finite {
                true => rotation[a].change(d[a]),
                false => cross(theta[a], d[a]),
            }),
            dd: all.map(|a| rotation[a].derivatives(d[a])),
            d,
            theta,
            rotation,
        }
    }

    fn frame(&self, f: &[[f64; 3]; 4], t: f64) -> Frame {
        let base = |x: &Mat43, d: &Mat43| {
            let mut g = [[0.0; 3]; 3];
            for a in 0..4 {
                for i in 0..2 {
                    add(&mut g[i], f[a][1 + i], x[a]);
                    add(&mut g[i], f[a][1 + i] * t, d[a]);
                }
                add(&mut g[2], f[a][0], d[a]);
            }
            g
        };
        Frame {
            g: base(&self.x, &self.d),
            u: base(&self.u, &self.du),
        }
    }

    /// Base vectors that the strain is linearized at: those of the current shell, or in
    /// small strain of the undeformed one.
    fn current(&self, f: &Frame) -> Mat3 {
        let mut g = f.g;
        if self.finite {
            (0..3).for_each(|i| add(&mut g[i], 1.0, f.u[i]));
        }
        g
    }

    /// Twice the strain between the directions `i` and `j`.
    fn strain2(&self, f: &Frame, i: usize, j: usize) -> f64 {
        let linear = dot(f.g[i], f.u[j]) + dot(f.g[j], f.u[i]);
        let quadratic = if self.finite {
            dot(f.u[i], f.u[j])
        } else {
            0.0
        };
        linear + quadratic
    }

    /// In-plane strains rr, ss, 2 rs.
    fn in_plane(&self, f: &Frame) -> [f64; 3] {
        let e = |i, j| self.strain2(f, i, j);
        [0.5 * e(0, 0), 0.5 * e(1, 1), e(0, 1)]
    }

    /// Add derivatives of a strain by the displacement and the director of node `a`.
    fn put(&self, row: &mut Row, a: usize, f: f64, by_u: [f64; 3], by_d: [f64; 3]) {
        for i in 0..3 {
            row[6 * a + i] += f * by_u[i];
            row[6 * a + 3 + i] += f * dot(by_d, self.dd[a][i]);
        }
    }

    /// `f` and `frame` are the shape functions and base vectors at the point.
    fn strain(&self, f: &[[f64; 3]; 4], frame: &Frame, [r, s, t]: [f64; 3]) -> Strain {
        let [rr, ss, rs] = self.in_plane(frame);
        let mut e = [rr, ss, rs, 0.0, 0.0];
        let mut b = [[0.0; 24]; 5];
        let g = self.current(frame);
        for (a, &[_, dr, ds]) in f.iter().enumerate() {
            let mut v = scale(dr, g[1]);
            add(&mut v, ds, g[0]);
            for (row, v) in [scale(dr, g[0]), scale(ds, g[1]), v]
                .into_iter()
                .enumerate()
            {
                self.put(&mut b[row], a, 1.0, v, scale(t, v));
            }
        }
        for tie in ties(self.nen, r, s) {
            let (i, row, weight) = (tie.dir, 3 + tie.row, tie.weight);
            let f = basis(self.nen, tie.at[0], tie.at[1]);
            let frame = self.frame(&f, t);
            let g = self.current(&frame);
            e[row] += weight * self.strain2(&frame, i, 2);
            for a in 0..4 {
                let dn = f[a][1 + i];
                let mut by_d = scale(f[a][0], g[i]);
                add(&mut by_d, t * dn, g[2]);
                self.put(&mut b[row], a, weight, scale(dn, g[2]), by_d);
            }
        }
        Strain { e, b }
    }

    /// Geometric stiffness of a point; `sig` are the stresses for the covariant strains,
    /// times the volume.
    fn add_geometric(
        &self,
        f: &[[f64; 3]; 4],
        frame: &Frame,
        [r, s, t]: [f64; 3],
        sig: [f64; 5],
        k: &mut Geometric,
    ) {
        let g = self.current(frame);
        for a in 0..4 {
            let [_, dr, ds] = f[a];
            k.add_p(a, t * (sig[0] * dr + sig[2] * ds), g[0], self.d[a]);
            k.add_p(a, t * (sig[1] * ds + sig[2] * dr), g[1], self.d[a]);
            for b in 0..4 {
                let [_, er, es] = f[b];
                let v = sig[0] * dr * er + sig[1] * ds * es + sig[2] * (dr * es + ds * er);
                k.uu[a][b] += v;
                k.ud[a][b] += t * v;
                k.dd[a][b] += t * t * v;
            }
        }
        for tie in ties(self.nen, r, s) {
            let (i, sig) = (tie.dir, tie.weight * sig[3 + tie.row]);
            let f = basis(self.nen, tie.at[0], tie.at[1]);
            let g = self.current(&self.frame(&f, t));
            for a in 0..4 {
                let (n, dn) = (f[a][0], f[a][1 + i]);
                k.add_p(a, sig * n, g[i], self.d[a]);
                k.add_p(a, sig * t * dn, g[2], self.d[a]);
                for b in 0..4 {
                    k.ud[a][b] += sig * dn * f[b][0];
                    k.dd[a][b] += sig * t * (dn * f[b][0] + n * f[b][1 + i]);
                }
            }
        }
    }

    /// Penalty for the rotation about the normal relative to the surface,
    /// `(f1 . R e2 - f2 . R e1) / 2` with the current tangents `f1`, `f2` along `e1`, `e2`.
    /// It does not change in a rigid rotation.
    fn add_drilling(&self, stiffness: f64, k: &mut Geometric, out: &mut ElementOutput) {
        for ([r, s], weight) in in_surface(self.nen) {
            let f = basis(self.nen, r, s);
            let axes = Axes::new(&self.frame(&f, 0.0).g);
            let [e1, e2, _] = axes.e;
            let w = 2.0 * axes.det * weight * stiffness;
            let along = |i: usize| f.map(|f| f[1] * axes.cr[i] + f[2] * axes.cs[i]);
            let m = [along(0), along(1)];
            let mut u = [[0.0; 3]; 2];
            let mut change = [[0.0; 3]; 2]; // of e1 and e2 with the rotation
            for a in 0..4 {
                for (i, e) in [e1, e2].into_iter().enumerate() {
                    add(&mut u[i], m[i][a], self.u[a]);
                    let c = match self.finite {
                        true => self.rotation[a].change(e),
                        false => cross(self.theta[a], e),
                    };
                    add(&mut change[i], f[a][0], c);
                }
            }
            let [c1, c2] = change;
            let mut drill = 0.5 * (dot(u[0], e2) + dot(e1, c2) - dot(u[1], e1) - dot(e2, c1));
            let (mut f1, mut f2, mut r1, mut r2) = (e1, e2, e1, e2);
            if self.finite {
                drill += 0.5 * (dot(u[0], c2) - dot(u[1], c1));
                add(&mut f1, 1.0, u[0]);
                add(&mut f2, 1.0, u[1]);
                add(&mut r1, 1.0, c1);
                add(&mut r2, 1.0, c2);
            }
            let sig = w * drill;
            let mut row = [0.0; 24];
            for a in 0..4 {
                let half = 0.5 * f[a][0];
                let d = [e1, e2].map(|e| self.rotation[a].derivatives(e));
                for i in 0..3 {
                    row[6 * a + i] = 0.5 * (m[0][a] * r2[i] - m[1][a] * r1[i]);
                    row[6 * a + 3 + i] = half * (dot(f1, d[1][i]) - dot(f2, d[0][i]));
                }
                if self.finite {
                    k.add_p(a, sig * half, f1, e2);
                    k.add_p(a, -sig * half, f2, e1);
                    for b in 0..4 {
                        for i in 0..3 {
                            for j in 0..3 {
                                let v = sig * half * (m[0][b] * d[1][j][i] - m[1][b] * d[0][j][i]);
                                let (p, q) = (6 * b + i, 6 * a + 3 + j);
                                out.ke[24 * p + q] += v;
                                out.ke[24 * q + p] += v;
                            }
                        }
                    }
                }
            }
            for i in 0..24 {
                out.re[i] += sig * row[i];
                for j in 0..24 {
                    out.ke[24 * i + j] += w * row[i] * row[j];
                }
            }
        }
    }

    /// Add the sum `k` over the points to the element matrix.
    fn finish(&self, k: &Geometric, out: &mut ElementOutput) {
        for a in 0..4 {
            let hessian = self.rotation[a].hessian(&k.p[a]);
            for b in 0..4 {
                for i in 0..3 {
                    out.ke[24 * (6 * a + i) + 6 * b + i] += k.uu[a][b];
                    for j in 0..3 {
                        let (p, q) = (6 * a + i, 6 * b + 3 + j);
                        let v = k.ud[a][b] * self.dd[b][j][i];
                        out.ke[24 * p + q] += v;
                        out.ke[24 * q + p] += v;
                        let mut v = k.dd[a][b] * dot(self.dd[a][i], self.dd[b][j]);
                        if a == b {
                            v += hessian[i][j];
                        }
                        out.ke[24 * (p + 3) + q] += v;
                    }
                }
            }
        }
    }
}

/// Integration points in the surface with their weights: 2x2, or 3 in a triangle.
fn in_surface(nen: usize) -> Vec<([f64; 2], f64)> {
    if nen == 3 {
        let (a, b) = (1.0 / 6.0, 2.0 / 3.0);
        return [[a, a], [b, a], [a, b]].map(|x| (x, a)).into();
    }
    (0..4)
        .map(|q| [1, 2].map(|bit| if q & bit != 0 { 1.0 } else { -1.0 } / 3f64.sqrt()))
        .map(|x| (x, 1.0))
        .collect()
}

/// Displacement gradient for the law, upper triangular. Its symmetric part has the local
/// strains, or for a law for finite strain its `F^T F` is `I + 2 E`.
fn gradient(m: &[[f64; 5]; 5], cov: &[f64; 5], finite: bool) -> Mat3 {
    let e = m.map(|m| m.iter().zip(cov).map(|(m, e)| m * e).sum::<f64>());
    if finite {
        let root_change = |x: f64| x / (1.0 + (1.0 + x).sqrt()); // sqrt(1 + x) - 1
        let h11 = root_change(2.0 * e[0]);
        let (f12, f13) = (e[2] / (1.0 + h11), e[3] / (1.0 + h11));
        let h22 = root_change(2.0 * e[1] - f12 * f12);
        let f23 = (e[4] - f12 * f13) / (1.0 + h22);
        let area = h11 + h22 + h11 * h22;
        // the first guess for the thickness keeps the volume
        return [
            [h11, f12, f13],
            [0.0, h22, f23],
            [0.0, 0.0, -area / (1.0 + area)],
        ];
    }
    [[e[0], e[2], e[3]], [0.0, e[1], e[4]], [0.0; 3]]
}

/// Large rotation, and the stress in the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lagrangian {
    Total,
    Updated,
}

/// The element with a constitutive law; see the [module docs](self).
pub struct Shell {
    name: String,
    /// 3 or 4 nodes.
    nen: usize,
    form: Formulation,
    finite: Option<Lagrangian>,
    /// Points through the thickness, with weights.
    thickness: Vec<(f64, f64)>,
}

impl Shell {
    /// Element `shell4_<law>` for small displacements and rotations. Panics if the law
    /// does not accept [`StrainMeasure::Small`].
    pub fn new(law: impl ConstitutiveLaw + 'static) -> Self {
        let form = Formulation::new(Arc::new(SmallStrain), Arc::new(law));
        Self::with_formulation(form.unwrap_or_else(|e| panic!("{e}")), None)
    }
    /// Element `shell4_tl_<law>` for large displacements, rotations and strains, with the
    /// second Piola-Kirchhoff stress in the output;
    /// [`updated_lagrangian`](Self::updated_lagrangian) changes that to the Cauchy stress.
    /// The law may be one for the total or for the updated Lagrangian formulation, and must
    /// be isotropic. Fails for a law for small strain.
    pub fn finite_strain(law: impl ConstitutiveLaw + 'static) -> Result<Self> {
        let spatial = law.accepts(StrainMeasure::Almansi);
        let law: Arc<dyn ConstitutiveLaw> = match law.accepts(StrainMeasure::GreenLagrange) {
            false if spatial => Arc::new(PullBack(law)),
            _ => Arc::new(law),
        };
        let form = Formulation::new(Arc::new(TotalLagrangian), law)?;
        Ok(Self::with_formulation(form, Some(Lagrangian::Total)))
    }
    fn with_formulation(mut form: Formulation, finite: Option<Lagrangian>) -> Self {
        form.plane_stress = true;
        let points = if form.num_state() > 0 { 5 } else { 2 };
        let mut shell = Self {
            name: String::new(),
            nen: 4,
            form,
            finite,
            thickness: gauss(points),
        };
        shell.rename();
        shell
    }
    /// Whether the law is one for finite strain.
    fn finite_law(&self) -> bool {
        self.form.kin.strain_measure() == StrainMeasure::GreenLagrange
    }
    fn rename(&mut self) {
        let kinematics = match self.finite {
            None => "",
            Some(Lagrangian::Total) => "tl_",
            Some(Lagrangian::Updated) => "ul_",
        };
        // the same material has the same name for small and for finite strain
        let law = match self.finite.is_some() && !self.finite_law() {
            true => "small_",
            false => "",
        };
        self.name = format!(
            "shell{}_{kinematics}{law}{}",
            self.nen,
            self.form.law.name()
        );
    }
    /// The triangle with three nodes instead, `shell3_...`.
    pub fn triangle(mut self) -> Self {
        self.nen = 3;
        self.rename();
        self
    }
    /// The same element for large displacements and rotations, with the second
    /// Piola-Kirchhoff stress in the output. The law does not change: with one for small
    /// strain, the element is `shell4_tl_small_<law>`, for strains of about 1 %.
    pub fn total_lagrangian(mut self) -> Self {
        self.finite = Some(Lagrangian::Total);
        self.rename();
        self
    }
    /// Like [`total_lagrangian`](Self::total_lagrangian), with the Cauchy stress in the
    /// output: `shell4_ul_<law>`, or `shell4_ul_small_<law>`.
    pub fn updated_lagrangian(mut self) -> Self {
        self.finite = Some(Lagrangian::Updated);
        self.rename();
        self
    }
    /// Use `n` Gauss points through the thickness, 2 to 20. The default is 2, or 5 for a
    /// law with history. The memory for the history and the time for the assembly grow
    /// with it.
    pub fn thickness_points(mut self, n: usize) -> Result<Self> {
        if !(2..=20).contains(&n) {
            return Err(Error::Mesh(format!(
                "{}: {n} points through the thickness, not 2 to 20",
                self.name
            )));
        }
        self.thickness = gauss(n);
        Ok(self)
    }
    /// The kernel that commits the history, if there is any.
    fn commit_kernel(&self) -> Option<CommitState> {
        let points = self.nen * self.thickness.len() + 2; // as many in the surface as nodes
        self.form.commit_kernel(&self.name, 3, self.nen, points)
    }
}

impl ElementKernel for Shell {
    fn name(&self) -> &str {
        &self.name
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some(self.nen)
    }
    fn dim(&self) -> Option<usize> {
        Some(3)
    }
    fn fields(&self) -> Vec<FieldSpec> {
        let mut f = self.form.fields();
        f.extend([
            // a conflict if the model does not have six dofs per node
            FieldSpec::node(names::DISPLACEMENT, 6),
            FieldSpec::element("thickness", 1).with_default(1.0),
            FieldSpec::element("drilling_stiffness", 1).with_default(1e-3),
            FieldSpec::element("director", 3 * self.nen),
            FieldSpec::element("stress_top", 6),
            FieldSpec::element("stress_bottom", 6),
        ]);
        if let Some(c) = self.commit_kernel() {
            f.extend(c.fields());
        }
        f
    }
    fn required_kernels(&self) -> Vec<String> {
        self.commit_kernel().map(|c| c.name).into_iter().collect()
    }
    fn init_fields(&self, data: &mut GlobalData) -> Result<()> {
        let nen = self.nen;
        let blocks = data.blocks.iter();
        let elems: Vec<usize> = blocks
            .filter(|b| b.nodes_per_element == nen && b.kernels.contains(&self.name))
            .flat_map(|b| b.elems.clone())
            .collect();
        // normals at the corners, and the corners at each node
        let mut normals = vec![[[0.0; 3]; 4]; elems.len()];
        let mut at_node = vec![Vec::new(); data.num_nodes()];
        for (i, &e) in elems.iter().enumerate() {
            let nodes = data.element_nodes(e);
            let x = |a: usize| data.coords().entity(nodes[a % nen] as usize);
            let edge = |a: usize, b: usize| [0, 1, 2].map(|c| x(b)[c] - x(a)[c]);
            for a in 0..nen {
                let n = unit(cross(edge(a, a + 1), edge(a, a + nen - 1)));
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
                (0..nen).map(average).collect::<Vec<_>>()
            })
            .flatten()
            .collect();
        let field = data.field_mut("director")?;
        for (&e, d) in elems.iter().zip(directors.chunks(3 * nen)) {
            field.entity_mut(e).copy_from_slice(d);
        }
        Ok(())
    }
    fn wgsl(&self) -> String {
        let averages = self.form.law.averages();
        let (mut add, mut store) = (String::new(), String::new());
        for (i, (name, var)) in averages.iter().enumerate() {
            add += &format!("        avg[{i}] += w * mp.state[{var}];\n");
            store += &format!("    {name}_set(e, 0u, avg[{i}] / volume);\n");
        }
        let list = |f: fn(&(f64, f64)) -> f64| {
            let values = self.thickness.iter().map(|p| format!("{:?}", f(p)));
            values.collect::<Vec<_>>().join(", ")
        };
        format!(
            "const NEN: u32 = {}u;\nconst ND: u32 = {}u;\nconst FINITE_LAW: bool = {};\nconst FINITE: bool = {};\nconst CAUCHY: bool = {};\nconst NT: u32 = {}u;\n\
             const NAVG1: u32 = {}u;\nconst SHEAR: real = {SHEAR:?};\n{}\n{}{}{}",
            self.nen,
            6 * self.nen,
            self.finite_law(),
            self.finite.is_some(),
            self.finite == Some(Lagrangian::Updated),
            self.thickness.len(),
            averages.len().max(1),
            self.form.wgsl(&self.name, "shell"),
            rotation::WGSL,
            if self.nen == 3 {
                TRIANGLE_WGSL
            } else {
                QUAD_WGSL
            },
            WGSL.replace("T_POINTS", &list(|p| p.0))
                .replace("T_WEIGHTS", &list(|p| p.1))
                .replace("SHELL_ADD_AVERAGES", &add)
                .replace("SHELL_STORE_AVERAGES", &store),
        )
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        self.form.has_cpu().then_some(self as &dyn CpuElementKernel)
    }
}

impl CpuElementKernel for Shell {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let ns = self.form.num_state();
        let state_old = match ns {
            0 => &[][..],
            _ => {
                let name = format!("{}_state_old", self.name);
                data.field(&name).unwrap().entity(e)
            }
        };
        let mut state = Vec::with_capacity(state_old.len());
        let mut evaluate = |q: usize, h: Mat3| {
            let old = &state_old[q * ns..(q + 1) * ns];
            let (kp, mp) = self.form.evaluate(&self.name, data, (e, q), h, old);
            state.extend_from_slice(&mp.state);
            assert_eq!(state.len(), (q + 1) * ns, "{}: state resized", self.name);
            (mp, kp.strain[2])
        };
        let averages = self.form.law.averages();
        let mut avg = vec![0.0; averages.len()];
        let mut volume = 0.0;

        let geometry = Geometry::new(data, e, self.finite.is_some());
        let mut geometric = Geometric::default();
        out.ke = vec![0.0; 24 * 24];
        out.re = vec![0.0; 24];
        let points = in_surface(self.nen);
        for q in 0..self.nen * self.thickness.len() {
            let ([r, s], in_plane) = points[q % self.nen];
            let (t, weight) = self.thickness[q / self.nen];
            let f = basis(self.nen, r, s);
            let frame = geometry.frame(&f, t);
            let axes = Axes::new(&frame.g);
            let w = axes.det * in_plane * weight;
            let m = axes.transformation();
            let strain = geometry.strain(&f, &frame, [r, s, t]);
            let (mp, _) = evaluate(q, gradient(&m, &strain.e, self.finite_law()));
            let b: [Row; 5] = m.map(|m| {
                std::array::from_fn(|j| (0..5).map(|k| m[k] * strain.b[k][j]).sum::<f64>())
            });
            for i in 0..5 {
                let (p, stress) = (VOIGT[i], w * mp.stress[VOIGT[i]]);
                // row i of D B, times the volume
                let mut db = [0.0; 24];
                for k in 0..5 {
                    let c = w * mp.tangent[p][VOIGT[k]];
                    db.iter_mut().zip(&b[k]).for_each(|(d, b)| *d += c * b);
                }
                for j in 0..24 {
                    out.re[j] += b[i][j] * stress;
                    let row = &mut out.ke[24 * j..24 * (j + 1)];
                    row.iter_mut().zip(&db).for_each(|(k, d)| *k += b[i][j] * d);
                }
            }
            if self.finite.is_some() {
                let sig = [0, 1, 2, 3, 4].map(|i| {
                    (0..5)
                        .map(|k| w * m[k][i] * mp.stress[VOIGT[k]])
                        .sum::<f64>()
                });
                geometry.add_geometric(&f, &frame, [r, s, t], sig, &mut geometric);
            }
            for (a, (_, var)) in avg.iter_mut().zip(&averages) {
                *a += w * mp.state[*var];
            }
            volume += w;
        }
        let drilling = data.field("drilling_stiffness").unwrap().get(e, 0);
        let stiffness = drilling * self.form.shear_modulus(data, e);
        geometry.add_drilling(stiffness, &mut geometric, out);
        if self.finite.is_some() {
            geometry.finish(&geometric, out);
        }
        if self.nen == 3 {
            // without the fourth node
            out.re.truncate(18);
            out.ke = (out.ke.chunks(24).take(18))
                .flat_map(|row| row[..18].to_vec())
                .collect();
        }

        // stress at the centre of both faces, where there is no transverse shear
        let middle = if self.nen == 3 { 1.0 / 3.0 } else { 0.0 };
        let centre = basis(self.nen, middle, middle);
        for (face, (name, t)) in [("stress_top", 1.0), ("stress_bottom", -1.0)]
            .into_iter()
            .enumerate()
        {
            let frame = geometry.frame(&centre, t);
            let axes = Axes::new(&frame.g);
            let mut m = axes.transformation();
            (m[3], m[4]) = ([0.0; 5], [0.0; 5]);
            let [rr, ss, rs] = geometry.in_plane(&frame);
            let h = gradient(&m, &[rr, ss, rs, 0.0, 0.0], self.finite_law());
            let (mp, normal_strain) = evaluate(self.nen * self.thickness.len() + face, h);
            let [mut f1, mut f2, _] = axes.e;
            let mut j = 1.0;
            if self.finite == Some(Lagrangian::Updated) {
                // F S F^T / J
                for (i, f) in [&mut f1, &mut f2].into_iter().enumerate() {
                    add(f, axes.cr[i], frame.u[0]);
                    add(f, axes.cs[i], frame.u[1]);
                }
                let area = cross(f1, f2);
                j = (dot(area, area) * (1.0 + 2.0 * normal_strain)).sqrt();
            }
            let [s1, s2, s12] = [0, 1, 3].map(|i| mp.stress[i] / j);
            let stress = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)].map(|(i, j)| {
                s1 * f1[i] * f1[j] + s2 * f2[i] * f2[j] + s12 * (f1[i] * f2[j] + f2[i] * f1[j])
            });
            out.field_writes.push((name.into(), stress.to_vec()));
        }
        for ((name, _), a) in averages.iter().zip(avg) {
            out.field_writes.push((name.to_string(), vec![a / volume]));
        }
        if ns > 0 {
            out.field_writes
                .push((format!("{}_state", self.name), state));
        }
    }
}

/// Add a load per area of the middle surface, such as self-weight or snow, on the
/// shell elements `elems` to `external_force`, consistently integrated.
pub fn add_area_load(data: &mut GlobalData, elems: Range<usize>, load: [f64; 3]) -> Result<()> {
    let mut forces = Vec::with_capacity(4 * elems.len());
    for e in elems {
        let nodes = data.element_nodes(e);
        let nen = nodes.len();
        if !(3..=4).contains(&nen) {
            return Err(Error::Mesh(format!("element {e} is not a shell")));
        }
        for ([r, s], weight) in in_surface(nen) {
            let f = basis(nen, r, s);
            let mut g = [[0.0; 3]; 2];
            for (f, &n) in f.iter().zip(nodes) {
                let x = data.coords().entity(n as usize);
                add(&mut g[0], f[1], [x[0], x[1], x[2]]);
                add(&mut g[1], f[2], [x[0], x[1], x[2]]);
            }
            let normal = cross(g[0], g[1]);
            let area = weight * dot(normal, normal).sqrt();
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

/// Plugin providing one [`Shell`]: its kernel and, if the law has history, the kernel
/// `<name>_commit`.
///
/// ```no_run
/// # use prisma::{*, elements::*, materials::*};
/// # fn f(plugins: &mut PluginManager) -> Result<()> {
/// plugins.add(ShellPlugin::new(LinearElastic))?;                                  // "shell4_elastic"
/// let law = MetalPlasticity::finite_strain(IsotropicHardening::linear());
/// plugins.add(ShellPlugin::from(Shell::finite_strain(law)?))?;                    // "shell4_tl_mises"
/// # Ok(()) }
/// ```
pub struct ShellPlugin(Arc<Shell>);

impl ShellPlugin {
    /// See [`Shell::new`].
    pub fn new(law: impl ConstitutiveLaw + 'static) -> Self {
        Shell::new(law).into()
    }
}

impl From<Shell> for ShellPlugin {
    fn from(e: Shell) -> Self {
        Self(Arc::new(e))
    }
}

impl Plugin for ShellPlugin {
    fn name(&self) -> &str {
        &self.0.name
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        let mut k: Vec<Arc<dyn ElementKernel>> = vec![self.0.clone()];
        if let Some(c) = self.0.commit_kernel() {
            k.push(Arc::new(c));
        }
        k
    }
}
