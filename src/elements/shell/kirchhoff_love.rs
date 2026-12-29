//! Kirchhoff-Love shell for thin shells and plates, on NURBS.
//!
//! Material lines normal to the surface stay straight, normal and as long as they
//! are. So there is no transverse shear, and the displacement `u` of the middle
//! surface describes everything. With the tangents `A_1`, `A_2`, the unit normal
//! `A_3` and commas for derivatives by the parameters of the surface, and lower case
//! letters for the deformed surface,
//!
//! ```text
//! strain        e_ab = (a_a . a_b - A_a . A_b) / 2
//! curvature     k_ab = A_a,b . A_3 - a_a,b . a_3
//! at height z   E_ab = e_ab + z k_ab                 -h/2 <= z <= h/2
//! ```
//!
//! For small strain, `e` and `k` are linearized in `u`.
//!
//! * **Dofs.** Each node has only the displacement: `GlobalData::new(3, 3, coords)`.
//! * **Shape functions.** The second derivatives need shape functions with continuous
//!   first derivatives. This is the isogeometric element of Kiendl et al. (2009): the
//!   nodes are the control points of a [`NurbsMesh`], degree 2 or higher. The surface
//!   is exact on any mesh.
//! * **Degree.** Use 3. Degree 2 locks on coarse meshes of thin, curved shells.
//! * **Clamped edges and symmetry** need no rotation of the edge. The tangent across
//!   the edge goes to the next row of control points, so fix that row, too, or let it
//!   move with the first; see [`solver::tie_dofs`](crate::solver::tie_dofs) and
//!   [`Statics::ties`](crate::statics::Statics::ties). This holds for large
//!   displacements too.
//!
//! In input files these elements are `*NURBS SURFACE, TYPE=KIRCHHOFF-LOVE`, see
//! [`io::abaqus::shell`](crate::io::abaqus::shell).
//!
//! # Formulations and materials
//!
//! | | kernel | strain | `stress_top`, `stress_bottom` |
//! |---|---|---|---|
//! | [`KirchhoffLove::new`] | `kl<p>_elastic` | small, linear elastic | stress of the linear theory |
//! | [`KirchhoffLove::with_law`] | `kl<p>_<law>` | small | the same |
//! | [`KirchhoffLove::finite_strain`] | `kl<p>_tl_<law>` | large | second Piola-Kirchhoff |
//! | [`KirchhoffLove::updated_lagrangian`] of that | `kl<p>_ul_<law>` | large | Cauchy |
//!
//! They work as those of the Reissner-Mindlin shell, with the same laws, see
//! [`super::reissner_mindlin`]: the law is evaluated in plane stress at points through the
//! thickness, in axes fixed to the undeformed shell, it must be isotropic, plasticity is
//! multiplicative in finite strain, the last two rows differ in the output only, and `K`
//! is the exact derivative of `R`.
//!
//! * **Thin shells only.** Terms with the square of `z` are left out, and so is the
//!   difference between the area at height `z` and that of the middle surface. The error
//!   is of the order of thickness / radius of curvature. A face whose curvature alone
//!   compresses it to nothing makes `R` not finite, at a radius of about the thickness.
//! * **Thinning.** The sheet gets thinner as the law says, which the forces in it follow.
//!   The lever arm in bending stays that of the undeformed shell.
//!
//! | field | | |
//! |---|---|---|
//! | those of the law | | `youngs_modulus`, `poisson_ratio`, ... |
//! | `thickness` | element | `h`, default 1 |
//! | `nurbs_weight` | node | weights of the control points |
//! | `kl<p>_extraction` | element | Bézier extraction in both directions |
//! | `stress_top`, `stress_bottom` | element, 6 | output: stress at the centre on both faces, global axes, order xx yy zz xy yz xz |
//! | averages of the law | element | output: such as `equivalent_plastic_strain`, over the volume |
//!
//! [`KirchhoffLove::add_block`] and [`KirchhoffLove::init_block`] fill those of the
//! mesh. The top face is on the side of `A_1 x A_2`.
//!
//! **Precision.** Assemble in f64, like all thin shells: see [`super::reissner_mindlin`].

use super::section::{Lagrangian, Section, upper_triangular};
use crate::constitutive::ConstitutiveLaw;
use crate::data::{GlobalData, names};
use crate::elements::common::{cross, dot};
use crate::elements::solid::CommitState;
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput};
use crate::materials::LinearElastic;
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
var<private> u: array<Vec3, NEN>;             // relative to the first node, against round-off
var<private> weight: array<real, NEN>;
var<private> n: array<array<real, 6>, NEN>;   // shape functions: value, derivatives 1, 2, 11, 22, 12
var<private> b: array<array<real, ND>, 6>;    // strain 11, 22, 2 12, curvature 11, 22, 2 12
var<private> ke: array<array<real, ND>, ND>;
var<private> dn: array<Vec3, ND>;             // derivatives of a_1 x a_2 by the dofs

struct Local {
    e1: Vec3, e2: Vec3, area: real,           // undeformed shell
    c1: vec2<real>, c2: vec2<real>,           // contravariant base vectors along e1, e2
    eps: array<real, 6>,                      // local strain and curvature, as in `b`
    d: array<Vec3, 6>,                        // derivatives of the position, as in `n`
    a3: Vec3, j: real,                        // normal and area where `b` is linearized
};

// shape function i of direction `dir` with its derivatives at table row q
fn along(e: u32, dir: u32, i: u32, q: u32) -> Vec3 {
    var f = Vec3(0.0);
    for (var m = 0u; m < NP; m++) {
        let c = KL_extraction_get(e, (dir * NP + i) * NP + m);
        for (var k = 0u; k < 3u; k++) { f[k] += c * KL_bernstein_get(0u, (q * NP + m) * 3u + k); }
    }
    return f;
}

fn shape(e: u32, q1: u32, q2: u32) {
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
    for (var a = 0u; a < NEN; a++) {
        let r = n[a][0] / w[0];
        let r1 = (n[a][1] - r * w[1]) / w[0];
        let r2 = (n[a][2] - r * w[2]) / w[0];
        n[a] = array<real, 6>(r, r1, r2,
            (n[a][3] - 2.0 * r1 * w[1] - r * w[3]) / w[0],
            (n[a][4] - 2.0 * r2 * w[2] - r * w[4]) / w[0],
            (n[a][5] - r1 * w[2] - r2 * w[1] - r * w[5]) / w[0]);
    }
}

// local components 11, 22, 2 12 of a tensor with the covariant ones 11, 22, 2 12
fn to_local(l: ptr<function, Local>, t: Vec3) -> Vec3 {
    let r = (*l).c1;
    let s = (*l).c2;
    return Vec3(r.x * r.x * t.x + s.x * s.x * t.y + r.x * s.x * t.z,
                r.y * r.y * t.x + s.y * s.y * t.y + r.y * s.y * t.z,
                2.0 * (r.x * r.y * t.x + s.x * s.y * t.y) + (r.x * s.y + s.x * r.y) * t.z);
}

// shape functions, strains and `b` at table rows q1, q2
fn strain(e: u32, q1: u32, q2: u32) -> Local {
    shape(e, q1, q2);
    var l: Local;
    var g: array<Vec3, 6>;    // derivatives of u
    for (var a = 0u; a < NEN; a++) {
        for (var k = 1u; k < 6u; k++) {
            l.d[k] += n[a][k] * x[a];
            g[k] += n[a][k] * u[a];
        }
    }
    var a1 = l.d[1];
    var a2 = l.d[2];
    let normal = cross(a1, a2);
    l.area = length(normal);
    l.a3 = normal / l.area;
    l.j = l.area;
    l.e1 = normalize(a1);
    l.e2 = cross(l.a3, l.e1);
    let c1 = cross(a2, l.a3) / l.area;
    let c2 = cross(l.a3, a1) / l.area;
    l.c1 = vec2<real>(dot(c1, l.e1), dot(c1, l.e2));
    l.c2 = vec2<real>(dot(c2, l.e1), dot(c2, l.e2));
    if (FINITE) {
        // differences to the undeformed shell, without cancellation
        let m = to_local(&l, Vec3(dot(a1, g[1]) + 0.5 * dot(g[1], g[1]), dot(a2, g[2]) + 0.5 * dot(g[2], g[2]),
                                  dot(a1, g[2]) + dot(a2, g[1]) + dot(g[1], g[2])));
        let change = cross(a1, g[2]) + cross(g[1], a2) + cross(g[1], g[2]);
        let now = normal + change;
        l.j = length(now);
        let old = l.a3;
        l.a3 = now / l.j;
        let turn = (change - dot(change, normal + now) / (l.area + l.j) * old) / l.j;
        let k = to_local(&l, -Vec3(dot(g[3], l.a3) + dot(l.d[3], turn), dot(g[4], l.a3) + dot(l.d[4], turn),
                                   2.0 * (dot(g[5], l.a3) + dot(l.d[5], turn))));
        for (var i = 0u; i < 3u; i++) { l.eps[i] = m[i];  l.eps[3u + i] = k[i]; }
        for (var i = 1u; i < 6u; i++) { l.d[i] += g[i]; }
        a1 = l.d[1];
        a2 = l.d[2];
    }
    // change of the normal in a_a,b . da_3
    var p1: array<Vec3, 3>;
    var p2: array<Vec3, 3>;
    for (var k = 0u; k < 3u; k++) {
        let q = (l.d[3u + k] - dot(l.a3, l.d[3u + k]) * l.a3) / l.j;
        p1[k] = cross(a2, q);
        p2[k] = cross(q, a1);
    }
    for (var a = 0u; a < NEN; a++) {
        let n1 = n[a][1];
        let n2 = n[a][2];
        let k11 = -(n[a][3] * l.a3 + n1 * p1[0] + n2 * p2[0]);
        let k22 = -(n[a][4] * l.a3 + n1 * p1[1] + n2 * p2[1]);
        let k12 = -2.0 * (n[a][5] * l.a3 + n1 * p1[2] + n2 * p2[2]);
        let m11 = n1 * a1;
        let m22 = n2 * a2;
        let m12 = n1 * a2 + n2 * a1;
        for (var i = 0u; i < 3u; i++) {
            let m = to_local(&l, Vec3(m11[i], m22[i], m12[i]));
            let k = to_local(&l, Vec3(k11[i], k22[i], k12[i]));
            for (var c = 0u; c < 3u; c++) { b[c][3u * a + i] = m[c];  b[3u + c][3u * a + i] = k[c]; }
        }
        if (!FINITE) {
            for (var c = 0u; c < 6u; c++) {
                for (var i = 0u; i < 3u; i++) { l.eps[c] += b[c][3u * a + i] * u[a][i]; }
            }
        }
    }
    return l;
}

// Second derivatives of strain and curvature, times the local stress resultants `sig`.
fn add_geometric(l: ptr<function, Local>, sig: array<real, 6>) {
    // resultants for the covariant components 11, 22, 2 12
    let r = (*l).c1;
    let s = (*l).c2;
    var c: array<Vec3, 2>;
    for (var i = 0u; i < 2u; i++) {
        let t = Vec3(sig[3u * i], sig[3u * i + 1u], sig[3u * i + 2u]);
        c[i] = Vec3(r.x * r.x * t.x + r.y * r.y * t.y + 2.0 * r.x * r.y * t.z,
                    s.x * s.x * t.x + s.y * s.y * t.y + 2.0 * s.x * s.y * t.z,
                    r.x * s.x * t.x + r.y * s.y * t.y + (r.x * s.y + s.x * r.y) * t.z);
    }
    let m = Vec3(c[1].x, c[1].y, 2.0 * c[1].z);
    let a1 = (*l).d[1];
    let a2 = (*l).d[2];
    let a3 = (*l).a3;
    let j = (*l).j;
    let v = m.x * (*l).d[3] + m.y * (*l).d[4] + m.z * (*l).d[5];
    let va = dot(v, a3);
    let q = (v - va * a3) / j;    // derivative of v . a3 by the normal a1 x a2
    for (var a = 0u; a < NEN; a++) {
        for (var i = 0u; i < 3u; i++) {
            var e = Vec3(0.0);
            e[i] = 1.0;
            dn[3u * a + i] = n[a][1] * cross(e, a2) + n[a][2] * cross(a1, e);
        }
    }
    for (var f = 0u; f < NEN; f++) {
        let mf = m.x * n[f][3] + m.y * n[f][4] + m.z * n[f][5];
        for (var k = 0u; k < 3u; k++) {
            let w = dn[3u * f + k];
            let along = dot(a3, w);
            let turn = (w - along * a3) / j;    // of a3
            let h = -(a3 * dot(v, w) + v * along + va * (w - 3.0 * along * a3)) / (j * j);
            for (var a = 0u; a < NEN; a++) {
                let ma = m.x * n[a][3] + m.y * n[a][4] + m.z * n[a][5];
                let mixed = n[a][1] * n[f][2] - n[f][1] * n[a][2];
                for (var i = 0u; i < 3u; i++) {
                    let o = dn[3u * a + i];
                    var g = ma * turn[i] + mf * (o[k] - dot(a3, o) * a3[k]) / j + dot(o, h);
                    if (i == k) {
                        g -= c[0].x * n[a][1] * n[f][1] + c[0].y * n[a][2] * n[f][2]
                           + c[0].z * (n[a][1] * n[f][2] + n[a][2] * n[f][1]);
                    } else if ((i + 1u) % 3u == k) {
                        g += mixed * q[3u - i - k];
                    } else {
                        g -= mixed * q[3u - i - k];
                    }
                    ke[3u * a + i][3u * f + k] -= g;
                }
            }
        }
    }
}

fn element_kernel(e: u32) {
    for (var a = 0u; a < NEN; a++) {
        let node = node_of(e, a);
        weight[a] = nurbs_weight_get(node, 0u);
        for (var i = 0u; i < 3u; i++) {
            x[a][i] = coords_get(node, i);
            u[a][i] = displacement_get(node, i) - displacement_get(node_of(e, 0u), i);
        }
    }
    let half = 0.5 * thickness_get(e, 0u);
    var tp = array<real, NT>(T_POINTS);
    var tw = array<real, NT>(T_WEIGHTS);
    var voigt = array<u32, 3>(0u, 1u, 3u);
    var avg: array<real, NAVG1>;   // integrals of history variables
    var volume = real(0.0);

    var re: array<real, ND>;
    for (var i = 0u; i < ND; i++) { for (var j = 0u; j < ND; j++) { ke[i][j] = 0.0; } }
    for (var p = 0u; p < NP * NP; p++) {
        var l = strain(e, p % NP, p / NP);
        let area = l.area * KL_gauss_get(0u, p % NP) * KL_gauss_get(0u, p / NP);
        // stress resultants and their derivatives by strain and curvature
        var sig: array<real, 6>;
        var c: array<array<real, 6>, 6>;
        for (var t = 0u; t < NT; t++) {
            let z = half * tp[t];
            let w = area * half * tw[t];
            let q = NT * p + t;
            var kp = KinematicPoint();
            var mp = MaterialPoint();
            shell_point(e, q, law_gradient(array<real, 5>(l.eps[0] + z * l.eps[3], l.eps[1] + z * l.eps[4],
                                                          l.eps[2] + z * l.eps[5], 0.0, 0.0)), &kp, &mp);
            shell_store_state(e, q, &kp, &mp);
SHELL_ADD_AVERAGES            volume += w;
            for (var i = 0u; i < 3u; i++) {
                let s = w * mp.stress[voigt[i]];
                sig[i] += s;
                sig[3u + i] += z * s;
                for (var j = 0u; j < 3u; j++) {
                    let d = w * mp.tangent[6u * voigt[i] + voigt[j]];
                    c[i][j] += d;
                    c[i][3u + j] += z * d;
                    c[3u + i][j] += z * d;
                    c[3u + i][3u + j] += z * z * d;
                }
            }
        }
        for (var j = 0u; j < ND; j++) {
            var cb: array<real, 6>;
            for (var i = 0u; i < 6u; i++) {
                re[j] += b[i][j] * sig[i];
                for (var k = 0u; k < 6u; k++) { cb[i] += c[i][k] * b[k][j]; }
            }
            for (var i = 0u; i < ND; i++) {
                ke[i][j] += b[0][i] * cb[0] + b[1][i] * cb[1] + b[2][i] * cb[2]
                          + b[3][i] * cb[3] + b[4][i] * cb[4] + b[5][i] * cb[5];
            }
        }
        if (FINITE) { add_geometric(&l, sig); }
    }
    for (var i = 0u; i < ND; i++) {
        add_r(e, i, re[i]);
        for (var j = 0u; j < ND; j++) { add_k(e, i, j, ke[i][j]); }
    }
SHELL_STORE_AVERAGES
    // stress at the centre of both faces
    var l = strain(e, NP, NP);
    for (var face = 0u; face < 2u; face++) {
        let z = select(-half, half, face == 0u);
        let q = NT * NP * NP + face;
        let eps = array<real, 5>(l.eps[0] + z * l.eps[3], l.eps[1] + z * l.eps[4], l.eps[2] + z * l.eps[5], 0.0, 0.0);
        var kp = KinematicPoint();
        var mp = MaterialPoint();
        shell_point(e, q, law_gradient(eps), &kp, &mp);
        shell_store_state(e, q, &kp, &mp);
        var e1 = l.e1;
        var e2 = l.e2;
        var s1 = mp.stress[0];
        var s2 = mp.stress[1];
        var s12 = mp.stress[3];
        if (CAUCHY) {
            // F S F^T / J with the upper triangular F, whose axis 1 is the material line e1
            let h = upper_triangular(eps);
            let f11 = 1.0 + h[0][0];
            let f12 = h[1][0];
            let f22 = 1.0 + h[1][1];
            let j = f11 * f22 * sqrt(1.0 + 2.0 * kp.strain[2]);
            s1 = (f11 * f11 * mp.stress[0] + 2.0 * f11 * f12 * mp.stress[3] + f12 * f12 * mp.stress[1]) / j;
            s12 = f22 * (f11 * mp.stress[3] + f12 * mp.stress[1]) / j;
            s2 = f22 * f22 * mp.stress[1] / j;
            let n1 = cross(l.d[3], l.d[2]) + cross(l.d[1], l.d[5]);    // derivatives of a1 x a2
            let n2 = cross(l.d[5], l.d[2]) + cross(l.d[1], l.d[4]);
            let g1 = l.d[1] + z / l.j * (n1 - dot(l.a3, n1) * l.a3);
            let g2 = l.d[2] + z / l.j * (n2 - dot(l.a3, n2) * l.a3);
            e1 = normalize(l.c1.x * g1 + l.c2.x * g2);
            e2 = cross(l.a3, e1);
        }
        for (var v = 0u; v < 6u; v++) {
            let i = select(v, select(0u, 1u, v == 4u), v > 2u);
            let j = select(v, select(1u, 2u, v > 3u), v > 2u);
            let sig = s1 * e1[i] * e1[j] + s2 * e2[i] * e2[j] + s12 * (e1[i] * e2[j] + e2[i] * e1[j]);
            if (face == 0u) { stress_top_set(e, v, sig); } else { stress_bottom_set(e, v, sig); }
        }
    }
}
"#;

/// Voigt index of the strains 11, 22, 12.
const VOIGT: [usize; 3] = [0, 1, 3];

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

/// Kirchhoff-Love shell of degree `p` with a constitutive law; see the
/// [module docs](self).
#[derive(Clone)]
pub struct KirchhoffLove {
    name: String,
    degree: usize,
    section: Section,
}

/// Strain and curvature, local components 11, 22, 2 12 of both, with their derivatives by
/// the displacements of the nodes.
struct Strain {
    e: [f64; 6],
    b: [Vec<f64>; 6],
    /// Shape functions, see [`KirchhoffLove::shape`].
    n: Vec<[f64; 6]>,
    /// Axes 1 and 2, components in them of the contravariant base vectors, and the area at
    /// the point, all of the undeformed shell.
    e1: [f64; 3],
    e2: [f64; 3],
    c1: [f64; 2],
    c2: [f64; 2],
    area: f64,
    /// Derivatives of the position, in the order of the shape functions, the normal and the
    /// area, where `b` is linearized: in the current shell, or in small strain in the
    /// undeformed one.
    d: [[f64; 3]; 6],
    a3: [f64; 3],
    j: f64,
}

impl KirchhoffLove {
    /// Degree 2 to 4, small strain, [`LinearElastic`]: `kl<p>_elastic`.
    pub fn new(degree: usize) -> Result<Self> {
        Self::with_law(degree, LinearElastic)
    }
    /// The same with another law for small strain: `kl<p>_<law>`. Fails for one for finite
    /// strain.
    pub fn with_law(degree: usize, law: impl ConstitutiveLaw + 'static) -> Result<Self> {
        Self::with_section(degree, Section::small_strain(law)?)
    }
    /// Element `kl<p>_tl_<law>` for large displacements, rotations and strains, with the
    /// second Piola-Kirchhoff stress in the output;
    /// [`updated_lagrangian`](Self::updated_lagrangian) changes that to the Cauchy stress.
    /// The law may be one for the total or for the updated Lagrangian formulation, and must
    /// be isotropic. Fails for a law for small strain.
    pub fn finite_strain(degree: usize, law: impl ConstitutiveLaw + 'static) -> Result<Self> {
        Self::with_section(degree, Section::finite_strain(law)?)
    }
    fn with_section(degree: usize, section: Section) -> Result<Self> {
        if !(2..=4).contains(&degree) {
            return Err(Error::Mesh(format!(
                "Kirchhoff-Love shells need a degree from 2 to 4, not {degree}"
            )));
        }
        Ok(Self {
            name: section.kernel_name(&format!("kl{degree}")),
            degree,
            section,
        })
    }
    fn output(mut self, stress: Lagrangian) -> Self {
        self.section = self.section.output(stress);
        self.name = self.section.kernel_name(&format!("kl{}", self.degree));
        self
    }
    /// The same element for large displacements and rotations, with the second
    /// Piola-Kirchhoff stress in the output. The law does not change: with one for small
    /// strain, the element is `kl<p>_tl_small_<law>`, for strains of about 1 %.
    pub fn total_lagrangian(self) -> Self {
        self.output(Lagrangian::Total)
    }
    /// Like [`total_lagrangian`](Self::total_lagrangian), with the Cauchy stress in the
    /// output: `kl<p>_ul_<law>`, or `kl<p>_ul_small_<law>`.
    pub fn updated_lagrangian(self) -> Self {
        self.output(Lagrangian::Updated)
    }
    /// Use `n` Gauss points through the thickness, 2 to 20. The default is 2, or 5 for a
    /// law with history.
    pub fn thickness_points(mut self, n: usize) -> Result<Self> {
        self.section.set_points(n)?;
        Ok(self)
    }
    /// The kernel that commits the history, if there is any.
    fn commit_kernel(&self) -> Option<CommitState> {
        let points = (self.degree + 1).pow(2);
        self.section.commit_kernel(&self.name, points, points)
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
        let mut kernels = vec![self.name.clone()];
        kernels.extend(self.required_kernels());
        let kernels: Vec<&str> = kernels.iter().map(String::as_str).collect();
        data.add_block(name, mesh.nodes_per_element(), &mesh.conn, &kernels)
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
        for (i, e) in elems.enumerate() {
            self.init_element(data, e, mesh, i)?;
        }
        Ok(())
    }
    /// Store the shape functions of element `i` of `mesh` for element `e`, without the
    /// weights.
    pub(crate) fn init_element(
        &self,
        data: &mut GlobalData,
        e: usize,
        mesh: &NurbsMesh,
        i: usize,
    ) -> Result<()> {
        self.check(mesh)?;
        let field = data.field_mut(&self.field("extraction"))?;
        let (first, second) = field.entity_mut(e).split_at_mut((self.degree + 1).pow(2));
        first.copy_from_slice(&mesh.extraction[0][i % mesh.n[0]]);
        second.copy_from_slice(&mesh.extraction[1][i / mesh.n[0]]);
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

    /// `u` are the displacements of the nodes relative to the first.
    fn strain(&self, data: &GlobalData, e: usize, r: f64, s: f64, u: &[[f64; 3]]) -> Strain {
        let n = self.shape(data, e, r, s);
        let mut d = [[0.0; 3]; 6]; // derivatives of x and of u
        let mut g = [[0.0; 3]; 6];
        for ((n, &node), u) in n.iter().zip(data.element_nodes(e)).zip(u) {
            let x = data.coords().entity(node as usize);
            for k in 0..6 {
                for i in 0..3 {
                    d[k][i] += n[k] * x[i];
                    g[k][i] += n[k] * u[i];
                }
            }
        }
        let (mut a1, mut a2) = (d[1], d[2]);
        let normal = cross(a1, a2);
        let area = dot(normal, normal).sqrt();
        let mut a3 = normal.map(|v| v / area);
        let length = dot(a1, a1).sqrt();
        let e1 = a1.map(|v| v / length);
        let e2 = cross(a3, e1);
        // components of the contravariant base vectors
        let c1 = [e1, e2].map(|e| dot(cross(a2, a3), e) / area);
        let c2 = [e1, e2].map(|e| dot(cross(a3, a1), e) / area);
        // local components 11, 22, 2 12 from the covariant ones 11, 22, 2 12
        let local = |t: [f64; 3]| {
            [
                c1[0] * c1[0] * t[0] + c2[0] * c2[0] * t[1] + c1[0] * c2[0] * t[2],
                c1[1] * c1[1] * t[0] + c2[1] * c2[1] * t[1] + c1[1] * c2[1] * t[2],
                2.0 * (c1[0] * c1[1] * t[0] + c2[0] * c2[1] * t[1])
                    + (c1[0] * c2[1] + c2[0] * c1[1]) * t[2],
            ]
        };
        let (mut eps, mut j) = ([0.0; 6], area);
        let finite = self.section.finite();
        if finite {
            // differences to the undeformed shell, without cancellation
            let membrane = [
                dot(a1, g[1]) + 0.5 * dot(g[1], g[1]),
                dot(a2, g[2]) + 0.5 * dot(g[2], g[2]),
                dot(a1, g[2]) + dot(a2, g[1]) + dot(g[1], g[2]),
            ];
            let one = 1.0;
            let change = sum([
                (one, cross(a1, g[2])),
                (one, cross(g[1], a2)),
                (one, cross(g[1], g[2])),
            ]);
            let now = sum([(one, normal), (one, change)]);
            j = dot(now, now).sqrt();
            let stretch = dot(change, sum([(one, normal), (one, now)])) / (area + j);
            let turn = sum([(1.0 / j, change), (-stretch / j, a3)]);
            a3 = now.map(|v| v / j);
            let k = |i: usize| -(dot(g[i], a3) + dot(d[i], turn));
            let bending = [k(3), k(4), 2.0 * k(5)];
            eps[..3].copy_from_slice(&local(membrane));
            eps[3..].copy_from_slice(&local(bending));
            for (d, g) in d.iter_mut().zip(&g) {
                (0..3).for_each(|i| d[i] += g[i]);
            }
            (a1, a2) = (d[1], d[2]);
        }
        // change of the normal in a_a,b . da_3
        let turn = [d[3], d[4], d[5]].map(|d| {
            let q = sum([(1.0 / j, d), (-dot(a3, d) / j, a3)]);
            (cross(a2, q), cross(q, a1))
        });
        let mut b: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(3 * n.len()));
        for (n, u) in n.iter().zip(u) {
            let k = |i: usize| {
                let (p1, p2) = turn[i];
                sum([(-n[3 + i], a3), (-n[1], p1), (-n[2], p2)])
            };
            let k = [k(0), k(1), k(2).map(|v| 2.0 * v)];
            let m12 = sum([(n[1], a2), (n[2], a1)]);
            for i in 0..3 {
                let membrane = local([n[1] * a1[i], n[2] * a2[i], m12[i]]);
                let bending = local([k[0][i], k[1][i], k[2][i]]);
                for c in 0..3 {
                    b[c].push(membrane[c]);
                    b[3 + c].push(bending[c]);
                    if !finite {
                        eps[c] += membrane[c] * u[i];
                        eps[3 + c] += bending[c] * u[i];
                    }
                }
            }
        }
        Strain {
            e: eps,
            b,
            n,
            e1,
            e2,
            c1,
            c2,
            area,
            d,
            a3,
            j,
        }
    }

    /// Integrals of the shape functions over the middle surface of element `e`.
    pub(crate) fn nodal_areas(&self, data: &GlobalData, e: usize) -> Vec<f64> {
        let points = gauss(self.degree + 1);
        let mut areas = vec![0.0; (self.degree + 1).pow(2)];
        for &(s, ws) in &points {
            for &(r, wr) in &points {
                let n = self.shape(data, e, r, s);
                let mut a = [[0.0; 3]; 2];
                for (n, &node) in n.iter().zip(data.element_nodes(e)) {
                    let x = data.coords().entity(node as usize);
                    (0..3).for_each(|i| (0..2).for_each(|k| a[k][i] += n[1 + k] * x[i]));
                }
                let normal = cross(a[0], a[1]);
                let area = dot(normal, normal).sqrt() * wr * ws;
                (areas.iter_mut().zip(n)).for_each(|(sum, n)| *sum += n[0] * area);
            }
        }
        areas
    }

    /// Add a load per area of the middle surface, such as self-weight or snow, on
    /// `elems` to `external_force`, consistently integrated.
    pub fn add_area_load(
        &self,
        data: &mut GlobalData,
        elems: Range<usize>,
        load: [f64; 3],
    ) -> Result<()> {
        let mut forces = Vec::new();
        for e in elems {
            let nodes = data.element_nodes(e).iter().map(|&a| a as usize);
            forces.extend(nodes.zip(self.nodal_areas(data, e)));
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
        let mut f = self.section.fields();
        f.extend([
            // a conflict if the model does not have three dofs per node
            FieldSpec::node(names::DISPLACEMENT, 3),
            FieldSpec::node("nurbs_weight", 1).with_default(1.0),
            FieldSpec::element(self.field("extraction"), 2 * np * np),
            FieldSpec::global(self.field("bernstein"), (np + 1) * np * 3),
            FieldSpec::global(self.field("gauss"), np),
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
        let points = gauss(self.degree + 1);
        data.field_mut(&self.field("bernstein"))?.data = (points.iter().map(|p| p.0))
            .chain([0.5])
            .flat_map(|r| bernstein(self.degree, r).concat())
            .collect();
        data.field_mut(&self.field("gauss"))?.data = points.iter().map(|p| p.1).collect();
        Ok(())
    }
    fn wgsl(&self) -> String {
        let source = self.section.fill(WGSL).replace("KL_", &self.field(""));
        format!(
            "const NP: u32 = {}u;\n{}{source}",
            self.degree + 1,
            self.section.wgsl(&self.name)
        )
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        (self.section.has_cpu()).then_some(self as &dyn CpuElementKernel)
    }
}

impl Strain {
    /// Local strains 11, 22, 2 12, 2 13, 2 23 at height `z`.
    fn at(&self, z: f64) -> [f64; 5] {
        let e = |k: usize| self.e[k] + z * self.e[3 + k];
        [e(0), e(1), e(2), 0.0, 0.0]
    }

    /// Add the second derivatives of strain and curvature by the displacements, times the
    /// local stress resultants `sig`, to the element matrix `ke`.
    fn add_geometric(&self, sig: [f64; 6], ke: &mut [f64]) {
        let (r, s) = (self.c1, self.c2);
        // resultants for the covariant components 11, 22, 2 12
        let covariant = |t: &[f64]| {
            [
                r[0] * r[0] * t[0] + r[1] * r[1] * t[1] + 2.0 * r[0] * r[1] * t[2],
                s[0] * s[0] * t[0] + s[1] * s[1] * t[1] + 2.0 * s[0] * s[1] * t[2],
                r[0] * s[0] * t[0] + r[1] * s[1] * t[1] + (r[0] * s[1] + s[0] * r[1]) * t[2],
            ]
        };
        let force = covariant(&sig[..3]);
        let mut m = covariant(&sig[3..]);
        m[2] *= 2.0;
        // The curvatures give -v . a3 + const, and v depends on the displacements too.
        let (d, a3, j) = (&self.d, self.a3, self.j);
        let v = sum([(m[0], d[3]), (m[1], d[4]), (m[2], d[5])]);
        let va = dot(v, a3);
        // derivative of v . a3 by the normal a1 x a2, whose derivatives by the dofs are dn
        let q = sum([(1.0 / j, v), (-va / j, a3)]);
        let unit = |i: usize| [0, 1, 2].map(|k| f64::from(u8::from(i == k)));
        let dn: Vec<[f64; 3]> = (self.n.iter())
            .flat_map(|n| {
                [0, 1, 2].map(|i| sum([(n[1], cross(unit(i), d[2])), (n[2], cross(d[1], unit(i)))]))
            })
            .collect();
        let mu: Vec<f64> = (self.n.iter())
            .map(|n| m[0] * n[3] + m[1] * n[4] + m[2] * n[5])
            .collect();
        // derivatives of a3, and of the derivative by the normal
        let turn: Vec<[f64; 3]> = (dn.iter())
            .map(|w| sum([(1.0 / j, *w), (-dot(a3, *w) / j, a3)]))
            .collect();
        let hessian: Vec<[f64; 3]> = (dn.iter())
            .map(|w| {
                let along = dot(a3, *w);
                let f = -1.0 / (j * j);
                sum([
                    (f * (dot(v, *w) - 3.0 * va * along), a3),
                    (f * along, v),
                    (f * va, *w),
                ])
            })
            .collect();
        let nd = dn.len();
        for (a, na) in self.n.iter().enumerate() {
            for (b, nb) in self.n.iter().enumerate() {
                let membrane = force[0] * na[1] * nb[1]
                    + force[1] * na[2] * nb[2]
                    + force[2] * (na[1] * nb[2] + na[2] * nb[1]);
                let mixed = na[1] * nb[2] - nb[1] * na[2];
                for i in 0..3 {
                    for k in 0..3 {
                        let (p, f) = (3 * a + i, 3 * b + k);
                        let g = mu[a] * turn[f][i] + mu[b] * turn[p][k] + dot(dn[p], hessian[f]);
                        let rest = match (3 + k - i) % 3 {
                            0 => -membrane,
                            1 => mixed * q[3 - i - k],
                            _ => -mixed * q[3 - i - k],
                        };
                        ke[nd * p + f] -= g + rest;
                    }
                }
            }
        }
    }

    /// Axes and stress 11, 22, 12 of the Cauchy stress `F S F^T / J` at height `z` for the
    /// second Piola-Kirchhoff stress `s`; `e33` is the normal strain.
    fn cauchy(&self, z: f64, s: [f64; 3], e33: f64) -> ([[f64; 3]; 2], [f64; 3]) {
        // the upper triangular F, whose axis 1 is that of the material line e1
        let h = upper_triangular(self.at(z));
        let (f11, f12, f22) = (1.0 + h[0][0], h[0][1], 1.0 + h[1][1]);
        let j = f11 * f22 * (1.0 + 2.0 * e33).sqrt();
        let stress = [
            f11 * f11 * s[0] + 2.0 * f11 * f12 * s[2] + f12 * f12 * s[1],
            f22 * f22 * s[1],
            f22 * (f11 * s[2] + f12 * s[1]),
        ]
        .map(|s| s / j);
        let d = &self.d;
        let n1 = sum([(1.0, cross(d[3], d[2])), (1.0, cross(d[1], d[5]))]);
        let n2 = sum([(1.0, cross(d[5], d[2])), (1.0, cross(d[1], d[4]))]);
        let f = z / self.j;
        let at_height = |a, n| sum([(1.0, a), (f, n), (-f * dot(self.a3, n), self.a3)]);
        let t = sum([
            (self.c1[0], at_height(d[1], n1)),
            (self.c2[0], at_height(d[2], n2)),
        ]);
        let length = dot(t, t).sqrt();
        let t = t.map(|v| v / length);
        ([t, cross(self.a3, t)], stress)
    }
}

impl CpuElementKernel for KirchhoffLove {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let half = 0.5 * data.field("thickness").unwrap().get(e, 0);
        let displacement = data.field(names::DISPLACEMENT).unwrap();
        let nodes = data.element_nodes(e);
        let first = displacement.entity(nodes[0] as usize);
        let u: Vec<[f64; 3]> = (nodes.iter())
            .map(|&n| {
                let u = displacement.entity(n as usize);
                [0, 1, 2].map(|i| u[i] - first[i])
            })
            .collect();
        let section = &self.section;
        let nt = section.thickness.len();
        let mut points = section.points(&self.name, data, e);
        let nd = 3 * u.len();
        out.ke = vec![0.0; nd * nd];
        out.re = vec![0.0; nd];
        let rule = gauss(self.degree + 1);
        for (p, (&(s, ws), &(r, wr))) in (rule.iter())
            .flat_map(|s| rule.iter().map(move |r| (s, r)))
            .enumerate()
        {
            let strain = self.strain(data, e, r, s, &u);
            // stress resultants and their derivatives by strain and curvature
            let (mut sig, mut c) = ([0.0; 6], [[0.0; 6]; 6]);
            for (t, &(z, wt)) in section.thickness.iter().enumerate() {
                let (z, w) = (half * z, strain.area * wr * ws * half * wt);
                let (mp, _) = points.evaluate(nt * p + t, strain.at(z));
                points.average(w, &mp);
                for i in 0..3 {
                    let s = w * mp.stress[VOIGT[i]];
                    sig[i] += s;
                    sig[3 + i] += z * s;
                    for j in 0..3 {
                        let d = w * mp.tangent[VOIGT[i]][VOIGT[j]];
                        c[i][j] += d;
                        c[i][3 + j] += z * d;
                        c[3 + i][j] += z * d;
                        c[3 + i][3 + j] += z * z * d;
                    }
                }
            }
            let b = &strain.b;
            for i in 0..6 {
                let row: Vec<f64> = (0..nd)
                    .map(|j| (0..6).map(|k| c[i][k] * b[k][j]).sum())
                    .collect();
                for (j, &bj) in b[i].iter().enumerate() {
                    out.re[j] += bj * sig[i];
                    let ke = &mut out.ke[nd * j..nd * (j + 1)];
                    ke.iter_mut().zip(&row).for_each(|(k, c)| *k += bj * c);
                }
            }
            if section.finite() {
                strain.add_geometric(sig, &mut out.ke);
            }
        }

        // stress at the centre of both faces
        let strain = self.strain(data, e, 0.5, 0.5, &u);
        for (face, (name, z)) in [("stress_top", half), ("stress_bottom", -half)]
            .into_iter()
            .enumerate()
        {
            let q = nt * rule.len().pow(2) + face;
            let (mp, e33) = points.evaluate(q, strain.at(z));
            let s = VOIGT.map(|i| mp.stress[i]);
            let ([e1, e2], [s1, s2, s12]) = match section.cauchy() {
                true => strain.cauchy(z, s, e33),
                false => ([strain.e1, strain.e2], s),
            };
            let stress = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)].map(|(i, j)| {
                s1 * e1[i] * e1[j] + s2 * e2[i] * e2[j] + s12 * (e1[i] * e2[j] + e2[i] * e1[j])
            });
            out.field_writes.push((name.into(), stress.to_vec()));
        }
        points.finish(out);
    }
}

/// Plugin providing one [`KirchhoffLove`] element: its kernel and, if the law has history,
/// the kernel `<name>_commit`.
///
/// ```no_run
/// # use prisma::{*, elements::*, materials::*, nurbs::NurbsMesh};
/// # fn f(plugins: &mut PluginManager, data: &mut GlobalData, mesh: &NurbsMesh) -> Result<()> {
/// let law = MetalPlasticity::finite_strain(IsotropicHardening::linear());
/// let shell = KirchhoffLove::finite_strain(3, law)?;                       // "kl3_tl_mises"
/// let elems = shell.add_block(data, "sheet", mesh)?;
/// plugins.add(KirchhoffLovePlugin::from(shell.clone()))?;
/// plugins.setup(data)?;
/// shell.init_block(data, elems, mesh)?;
/// # Ok(()) }
/// ```
pub struct KirchhoffLovePlugin(Arc<KirchhoffLove>);

impl KirchhoffLovePlugin {
    /// See [`KirchhoffLove::new`].
    pub fn new(degree: usize) -> Result<Self> {
        Ok(KirchhoffLove::new(degree)?.into())
    }
}

impl From<KirchhoffLove> for KirchhoffLovePlugin {
    fn from(e: KirchhoffLove) -> Self {
        Self(Arc::new(e))
    }
}

impl Plugin for KirchhoffLovePlugin {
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
