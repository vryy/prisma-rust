//! Elements with an embedded cohesive crack, small strain: T3 and Q4 in plane stress,
//! T4 and H8.
//!
//! The mesh does not change when an element cracks, and no dofs are added. The
//! formulation is SKON, the statically and kinematically optimal nonsymmetric one
//! (Jirasek 2000): the crack opening is an extra unknown of each cracked element,
//! eliminated within the element. The two parts of a Q4 or H8 can also rotate against
//! each other. Without that, elements whose strain is not constant lock when a crack
//! opens like a hinge.
//!
//! ```text
//! opening       w(x) = sum_l alpha_l r_l(x)      r_l: translations and rotations
//! kinematics    eps = B (d - H R alpha)          R: the r_l at the nodes
//! equilibrium   int_S r_l . (t(w) - n . sigma) dS = 0      for every l
//! ```
//!
//! `H` is 1 for the nodes on the positive side of the crack `S`. The two parts are
//! rigid if `d` is a rigid motion of each, whatever the shape functions
//! (kinematically optimal), and the traction balances the stress on the crack itself
//! (statically optimal). With the elastic stiffness `K_el` and the matrix `S` of
//! `S d = int_S r_l . n . sigma dS`, everything follows from
//!
//! ```text
//! S H R alpha + int_S r_l . t(w) dS = S d               solved in the element
//! R = K_el (d - H R alpha)       K = K_el (I - H R (S H R + T)^-1 S)
//! ```
//!
//! where `T` is the stiffness of the cohesive law. `K` is not symmetric.
//!
//! Where the strain is constant, in T3 and T4, this is the usual form of SKON:
//! `eps = B d - sym(grad phi x w)` and `n . sigma = t(w)`, where `phi` is the sum of the
//! shape functions of the nodes on the positive side. The symmetric formulations use
//! the same vector, `grad phi` or `n`, in both equations. One of them locks when the crack
//! opens wide, the other has a traction that does not balance the stress.
//!
//! # Opening modes
//!
//! | | points on the crack | modes |
//! |---|---|---|
//! | T3 | 1 | 2 translations; the stress is constant and cannot balance more |
//! | T4 | 1 | 3 translations, for the same reason |
//! | Q4 | 2 | 2 translations, 1 rotation |
//! | H8 | 4 | 3 translations, 3 rotations |
//!
//! There are fewer if one part has only one or two nodes: the rotation about them
//! does not move them, so the element would not feel it. A corner that is cut off has
//! no rotation, and an edge of an H8 has two.
//!
//! # Cohesive law
//!
//! ```text
//! k = max over time of sqrt(<w_n>^2 + b^2 |w_s|^2)       b = shear_ratio
//! t = f(k) / k (w_n, b^2 w_s)      f(k) = f_t exp(-f_t (k - k0) / G_f),   k >= k0
//! ```
//!
//! This is isotropic damage of the crack with exponential softening. It unloads to the
//! origin. The start is not quite rigid, because with several points on a crack some can
//! be open while others are not. The opening at the strength is `k0 =` [`onset`]
//! `G_f / f_t`. A closed crack has the same high stiffness.
//!
//! # Use
//!
//! The elements do not decide where a crack appears. Each is linear elastic until
//! [`insert`] puts a crack into it. A T4 can also get or turn a crack without a place,
//! with [`orient`]. After each converged step call [`commit`].
//!
//! # Uniqueness
//!
//! The opening is unique only if the crack fits the element. With `theta` between the
//! normal `n` and `grad phi`, the gradient of the sum of the shape functions of the
//! nodes on the positive side, the matrix `Q = S H R` of a T3 or T4 has a positive
//! determinant for
//!
//! ```text
//! cos^2(theta) > nu         nu / (1 + nu) in plane stress
//! ```
//!
//! and softening asks for a little more. Beyond that the result of the element is
//! meaningless. [`alignment`] returns `cos^2(theta)`. Tetrahedra suffer most, those
//! with right angles in particular (as do right triangles): of random cuts, 8 % violate the condition for
//! `nu = 0.18`, but 2 % in the tetrahedra of a body-centred cubic lattice. For Q4 and
//! H8, where `grad phi` is not constant, take it as a guide.
//!
//! # Fields
//!
//! | field | | |
//! |---|---|---|
//! | `youngs_modulus`, `poisson_ratio`, `thickness` (2-D) | element | |
//! | `tensile_strength`, `fracture_energy`, `shear_ratio` | element | `f_t`, `G_f` and `b` |
//! | `crack_normal` | element, dim | towards the positive side; 0 if there is no crack |
//! | `crack_side` | element, nodes | `H` at the nodes, 0 or 1 |
//! | `crack_points` | element, points x dim | natural coordinates of the points on the crack |
//! | `crack_rotation` | element, 1 or 9 | axes of the rotations, 0 for those that are off |
//! | `crack_history` | element, points | `k` at the last converged state |
//! | `crack_modes` | element, modes | output: `alpha`, see [`faces`] |
//! | `crack_opening` | element, 2 | output: normal and sliding part of the mean of `w` |
//! | `crack_traction` | element, 2 | output: the same of `t` |
//! | `crack_max_opening` | element, points | output: `k`, 0 as long as it is below `k0` |
//! | `stress` | element, 6 | output: average |
//!
//! In 3-D the sliding parts are magnitudes. One model can have only one of the shapes,
//! as the fields differ.

use super::common::cross;
use super::shape::{Shape, gradients};
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput};
use crate::plugin::Plugin;
use std::sync::Arc;

/// Opening at the strength, relative to `G_f / f_t`. A crack that has not opened makes its
/// element softer in proportion to it: some percent with 1e-3, which T4, Q4 and H8 use. T3
/// uses 1e-5, which is as good as rigid. With 1e-6 the iteration for the opening is not
/// reliable, and round-off matters in f32.
pub fn onset(shape: Shape) -> f64 {
    match shape {
        Shape::T3 => 1e-5,
        _ => 1e-3,
    }
}
/// Limits of the iteration for the opening.
const MAX_ITER: usize = 60;
const MAX_HALVINGS: usize = 12;

type V3 = [f64; 3];

/// The exponential function of the cohesive law.
const EXP_WGSL: &str = r#"
// WGSL has no exp for f64
fn crack_exp(x: real) -> real {
    if (x < -80.0) { return real(0.0); }
    let n = round(f32(x * 1.4426950408889634));
    let r = x - real(n) * 0.6931471805599453;
    var s = real(1.0);
    for (var i = 14u; i > 0u; i--) { s = 1.0 + s * r / real(i); }
    var scale = real(1.0);
    let factor = select(real(0.5), real(2.0), n > 0.0);
    for (var i = 0u; i < u32(abs(n)); i++) { scale *= factor; }
    return s * scale;
}
"#;

const WGSL: &str = r#"
fn crack_dshape(x: array<real, D>) -> array<array<real, D>, N> {
    var dn: array<array<real, D>, N>;
    if (SIMPLEX) {
        for (var j = 0u; j < D; j++) { dn[0][j] = real(-1.0); dn[j + 1u][j] = real(1.0); }
        return dn;
    }
    for (var a = 0u; a < N; a++) {
        for (var j = 0u; j < D; j++) {
            var v = real(1.0);
            for (var i = 0u; i < D; i++) {
                let c = select(real(-1.0), real(1.0), ((CORNERS[a] >> i) & 1u) == 1u);
                v *= 0.5 * select(1.0 + c * x[i], c, i == j);
            }
            dn[a][j] = v;
        }
    }
    return dn;
}
fn crack_shape(x: array<real, D>) -> array<real, N> {
    var n: array<real, N>;
    if (SIMPLEX) {
        n[0] = real(1.0);
        for (var j = 0u; j < D; j++) { n[0] -= x[j]; n[j + 1u] = x[j]; }
        return n;
    }
    for (var a = 0u; a < N; a++) {
        n[a] = real(1.0);
        for (var i = 0u; i < D; i++) {
            let c = select(real(-1.0), real(1.0), ((CORNERS[a] >> i) & 1u) == 1u);
            n[a] *= 0.5 * (1.0 + c * x[i]);
        }
    }
    return n;
}

var<private> crack_x: array<array<real, D>, N>;
var<private> crack_g: array<array<real, D>, N>;

// physical gradients in crack_g; returns the determinant
fn crack_gradients(xi: array<real, D>) -> real {
    let dn = crack_dshape(xi);
    var j3 = mat3x3<real>(vec3<real>(1.0, 0.0, 0.0), vec3<real>(0.0, 1.0, 0.0), vec3<real>(0.0, 0.0, 1.0));
    for (var i = 0u; i < D; i++) {
        for (var j = 0u; j < D; j++) {
            var v = real(0.0);
            for (var a = 0u; a < N; a++) { v += crack_x[a][i] * dn[a][j]; }
            j3[j][i] = v;                               // column j: d x / d xi_j
        }
    }
    // rows of the inverse
    let r0 = cross(j3[1], j3[2]);
    let r1 = cross(j3[2], j3[0]);
    let r2 = cross(j3[0], j3[1]);
    let det = dot(j3[0], r0);
    for (var a = 0u; a < N; a++) {
        var v = dn[a][0] * r0 + dn[a][1] * r1;
        if (D == 3u) { v += dn[a][D - 1u] * r2; }
        for (var i = 0u; i < D; i++) { crack_g[a][i] = v[i] / det; }
    }
    return det;
}

struct Cohesive { t: array<real, D>, dt: array<array<real, D>, D>, k: real };

var<private> crack_n: array<real, D>;
var<private> crack_ft: real;
var<private> crack_gf: real;
var<private> crack_b2: real;

fn crack_law(w: array<real, D>, old: real) -> Cohesive {
    let k0 = ONSET * crack_gf / crack_ft;
    var wn = real(0.0);
    for (var i = 0u; i < D; i++) { wn += w[i] * crack_n[i]; }
    var slide2 = real(0.0);
    var v: array<real, D>;
    for (var i = 0u; i < D; i++) {
        let s = w[i] - wn * crack_n[i];
        slide2 += s * s;
        v[i] = max(wn, real(0.0)) * crack_n[i] + crack_b2 * s;
    }
    let open = max(wn, real(0.0));
    let now = sqrt(open * open + crack_b2 * slide2);
    let k = max(now, max(old, k0));
    let s = crack_ft * crack_exp(-crack_ft * (k - k0) / crack_gf) / k;
    let sn = select(s, crack_ft / k0, wn < 0.0);
    var o: Cohesive;
    o.k = select(old, now, now > max(old, k0));
    let slope = select(real(0.0), -s * (crack_ft * k / crack_gf + 1.0), now >= max(old, k0));
    for (var i = 0u; i < D; i++) {
        o.t[i] = sn * wn * crack_n[i] + crack_b2 * s * (w[i] - wn * crack_n[i]);
        for (var j = 0u; j < D; j++) {
            let nn = crack_n[i] * crack_n[j];
            o.dt[i][j] = sn * nn + crack_b2 * s * (select(real(0.0), real(1.0), i == j) - nn)
                + slope * (v[i] / k) * (v[j] / k);
        }
    }
    return o;
}

var<private> crack_r: array<array<array<real, D>, M>, NQ>;   // modes at the points
var<private> crack_q: array<array<real, M>, M>;
var<private> crack_b: array<real, M>;
var<private> crack_on: array<bool, M>;
var<private> crack_old: array<real, NQ>;
var<private> crack_j: array<array<real, M>, M>;
var<private> crack_res: array<real, M>;

fn crack_jump(p: u32, alpha: array<real, M>) -> array<real, D> {
    var w: array<real, D>;
    for (var l = 0u; l < M; l++) {
        for (var i = 0u; i < D; i++) { w[i] += alpha[l] * crack_r[p][l][i]; }
    }
    return w;
}
// Residual and, if asked for, its derivative. `secant` keeps k at its present value.
fn crack_residual(alpha: array<real, M>, secant: bool) -> real {
    for (var l = 0u; l < M; l++) {
        crack_res[l] = -crack_b[l];
        for (var m = 0u; m < M; m++) {
            crack_res[l] += crack_q[l][m] * alpha[m];
            crack_j[l][m] = crack_q[l][m];
        }
    }
    for (var p = 0u; p < NQ; p++) {
        let w = crack_jump(p, alpha);
        var o = crack_law(w, crack_old[p]);
        if (secant) {
            o = crack_law(array<real, D>(), max(o.k, crack_old[p]));
            for (var i = 0u; i < D; i++) {
                o.t[i] = real(0.0);
                for (var j = 0u; j < D; j++) { o.t[i] += o.dt[i][j] * w[j]; }
            }
        }
        for (var l = 0u; l < M; l++) {
            for (var i = 0u; i < D; i++) {
                crack_res[l] += crack_r[p][l][i] * o.t[i] / real(NQ);
                for (var j = 0u; j < D; j++) {
                    for (var m = 0u; m < M; m++) {
                        crack_j[l][m] += crack_r[p][l][i] * o.dt[i][j] * crack_r[p][m][j] / real(NQ);
                    }
                }
            }
        }
    }
    var size = real(0.0);
    for (var l = 0u; l < M; l++) {
        if (!crack_on[l]) {
            crack_res[l] = real(0.0);
            for (var m = 0u; m < M; m++) { crack_j[l][m] = real(0.0); }
            crack_j[l][l] = real(1.0);
        }
        size += crack_res[l] * crack_res[l];
    }
    return sqrt(size);
}
// Inverse of crack_j.
fn crack_inverse() -> array<array<real, M>, M> {
    var a = crack_j;
    var v: array<array<real, M>, M>;
    for (var i = 0u; i < M; i++) { v[i][i] = real(1.0); }
    for (var c = 0u; c < M; c++) {
        var p = c;
        for (var i = c + 1u; i < M; i++) { if (abs(a[i][c]) > abs(a[p][c])) { p = i; } }
        let ta = a[c]; a[c] = a[p]; a[p] = ta;
        let tv = v[c]; v[c] = v[p]; v[p] = tv;
        let d = 1.0 / a[c][c];
        for (var j = 0u; j < M; j++) { a[c][j] *= d; v[c][j] *= d; }
        for (var i = 0u; i < M; i++) {
            if (i == c) { continue; }
            let f = a[i][c];
            for (var j = 0u; j < M; j++) { a[i][j] -= f * a[c][j]; v[i][j] -= f * v[c][j]; }
        }
    }
    return v;
}
fn crack_step(alpha: array<real, M>, f: real) -> array<real, M> {
    let v = crack_inverse();
    var x = alpha;
    for (var l = 0u; l < M; l++) {
        for (var m = 0u; m < M; m++) { x[l] -= f * v[l][m] * crack_res[m]; }
    }
    return x;
}
fn crack_solve() -> array<real, M> {
    var alpha: array<real, M>;
    _ = crack_residual(alpha, true);
    alpha = crack_step(alpha, real(1.0));
    var size = real(0.0);
    for (var l = 0u; l < M; l++) { size += crack_b[l] * crack_b[l]; }
    let tol = 32.0 * REAL_EPSILON * (sqrt(size) + crack_ft);
    var r = crack_residual(alpha, false);
    for (var iter = 0u; iter < MAX_ITER && r > tol; iter++) {
        var f = real(1.0);
        var better = false;
        var best = alpha;
        for (var i = 0u; i < MAX_HALVINGS; i++) {
            _ = crack_residual(alpha, false);
            let trial = crack_step(alpha, f);
            let size = crack_residual(trial, false);
            if (size < r) { best = trial; r = size; better = true; break; }
            f *= 0.5;
        }
        if (!better) {
            if (r < 64.0 * tol) { break; }               // round-off
            _ = crack_residual(alpha, true);
            best = crack_step(alpha, real(1.0));
            r = crack_residual(best, false);
        }
        alpha = best;
    }
    return alpha;
}

fn element_kernel(e: u32) {
    var d: array<real, ND>;
    for (var a = 0u; a < N; a++) {
        let node = node_of(e, a);
        for (var i = 0u; i < D; i++) {
            crack_x[a][i] = coords_get(node, i);
            // relative to the first node: the common motion has no effect, but its
            // round-off would
            d[D * a + i] = displacement_get(node, i) - displacement_get(node_of(e, 0u), i);
        }
    }
    let young = youngs_modulus_get(e, 0u);
    let nu = poisson_ratio_get(e, 0u);
    let mu = 0.5 * young / (1.0 + nu);
    let lambda = young * nu / select((1.0 + nu) * (1.0 - 2.0 * nu), 1.0 - nu * nu, D == 2u);
    var ke: array<array<real, ND>, ND>;
    var mean: array<array<real, D>, N>;                  // integral of the gradients
    var volume = real(0.0);
    for (var q = 0u; q < NG; q++) {
        var xi: array<real, D>;
        for (var i = 0u; i < D; i++) {
            xi[i] = select(select(-GAUSS, GAUSS, ((q >> i) & 1u) == 1u), 1.0 / real(D + 1u), SIMPLEX);
        }
        var w = crack_gradients(xi);
        if (SIMPLEX) { w /= select(real(6.0), real(2.0), D == 2u); }
        THICKNESS
        volume += w;
        for (var a = 0u; a < N; a++) {
            for (var i = 0u; i < D; i++) { mean[a][i] += w * crack_g[a][i]; }
            for (var b = 0u; b < N; b++) {
                var gg = real(0.0);
                for (var i = 0u; i < D; i++) { gg += crack_g[a][i] * crack_g[b][i]; }
                for (var i = 0u; i < D; i++) {
                    ke[D * a + i][D * b + i] += w * mu * gg;
                    for (var j = 0u; j < D; j++) {
                        ke[D * a + i][D * b + j] += w * (lambda * crack_g[a][i] * crack_g[b][j]
                            + mu * crack_g[a][j] * crack_g[b][i]);
                    }
                }
            }
        }
    }

    var norm = real(0.0);
    for (var i = 0u; i < D; i++) {
        crack_n[i] = crack_normal_get(e, i);
        norm += crack_n[i] * crack_n[i];
    }
    let cracked = norm > 0.0;
    var alpha: array<real, M>;
    var hr: array<array<real, M>, ND>;
    var s: array<array<real, ND>, M>;
    var opening: array<real, D>;
    var traction: array<real, D>;
    if (cracked) {
        crack_ft = tensile_strength_get(e, 0u);
        crack_gf = fracture_energy_get(e, 0u);
        crack_b2 = shear_ratio_get(e, 0u) * shear_ratio_get(e, 0u);
        var xs: array<array<real, D>, NQ>;
        var centre: array<real, D>;
        for (var p = 0u; p < NQ; p++) {
            crack_old[p] = crack_history_get(e, p);
            var xi: array<real, D>;
            for (var i = 0u; i < D; i++) { xi[i] = crack_points_get(e, D * p + i); }
            let shape = crack_shape(xi);
            for (var i = 0u; i < D; i++) {
                for (var a = 0u; a < N; a++) { xs[p][i] += shape[a] * crack_x[a][i]; }
                centre[i] += xs[p][i] / real(NQ);
            }
        }
        // the modes at the points and nodes
        for (var l = 0u; l < M; l++) {
            var axis = vec3<real>(0.0);
            if (l >= D) {
                if (D == 2u) { axis.z = crack_rotation_get(e, 0u); }
                else { for (var i = 0u; i < 3u; i++) { axis[i] = crack_rotation_get(e, 3u * (l - D) + i); } }
            }
            crack_on[l] = l < D || dot(axis, axis) > 0.0;
            for (var c = 0u; c < NQ + N; c++) {
                var arm = vec3<real>(0.0);
                for (var i = 0u; i < D; i++) {
                    if (c < NQ) { arm[i] = xs[c][i] - centre[i]; } else { arm[i] = crack_x[c - NQ][i] - centre[i]; }
                }
                var r = cross(axis, arm);
                if (l < D) { r[l] = real(1.0); }
                for (var i = 0u; i < D; i++) {
                    if (c < NQ) { crack_r[c][l][i] = r[i]; }
                    else { hr[D * (c - NQ) + i][l] = crack_side_get(e, c - NQ) * r[i]; }
                }
            }
        }
        for (var p = 0u; p < NQ; p++) {
            var xi: array<real, D>;
            for (var i = 0u; i < D; i++) { xi[i] = crack_points_get(e, D * p + i); }
            _ = crack_gradients(xi);
            for (var a = 0u; a < N; a++) {
                var gn = real(0.0);
                for (var i = 0u; i < D; i++) { gn += crack_g[a][i] * crack_n[i]; }
                for (var l = 0u; l < M; l++) {
                    var rn = real(0.0);
                    var rg = real(0.0);
                    for (var i = 0u; i < D; i++) {
                        rn += crack_r[p][l][i] * crack_n[i];
                        rg += crack_r[p][l][i] * crack_g[a][i];
                    }
                    for (var c = 0u; c < D; c++) {
                        s[l][D * a + c] += (lambda * crack_g[a][c] * rn
                            + mu * (gn * crack_r[p][l][c] + rg * crack_n[c])) / real(NQ);
                    }
                }
            }
        }
        for (var l = 0u; l < M; l++) {
            crack_b[l] = real(0.0);
            for (var i = 0u; i < ND; i++) { crack_b[l] += s[l][i] * d[i]; }
            for (var m = 0u; m < M; m++) {
                crack_q[l][m] = real(0.0);
                for (var i = 0u; i < ND; i++) { crack_q[l][m] += s[l][i] * hr[i][m]; }
            }
        }
        alpha = crack_solve();
        _ = crack_residual(alpha, false);
        let inverse = crack_inverse();
        for (var i = 0u; i < ND; i++) {
            for (var l = 0u; l < M; l++) { d[i] -= hr[i][l] * alpha[l]; }
        }
        // K = K_el - (K_el H R) (J^-1 S), row by row
        var js: array<array<real, ND>, M>;
        for (var l = 0u; l < M; l++) {
            for (var m = 0u; m < M; m++) {
                if (!crack_on[m]) { continue; }
                for (var j = 0u; j < ND; j++) { js[l][j] += inverse[l][m] * s[m][j]; }
            }
        }
        for (var i = 0u; i < ND; i++) {
            var row: array<real, M>;
            var f = real(0.0);
            for (var j = 0u; j < ND; j++) {
                f += ke[i][j] * d[j];
                for (var l = 0u; l < M; l++) { row[l] += ke[i][j] * hr[j][l]; }
            }
            add_r(e, i, f);
            for (var j = 0u; j < ND; j++) {
                var v = ke[i][j];
                for (var l = 0u; l < M; l++) { v -= row[l] * js[l][j]; }
                add_k(e, i, j, v);
            }
        }
        for (var p = 0u; p < NQ; p++) {
            let w = crack_jump(p, alpha);
            let o = crack_law(w, crack_old[p]);
            crack_max_opening_set(e, p, o.k);
            for (var i = 0u; i < D; i++) {
                opening[i] += w[i] / real(NQ);
                traction[i] += o.t[i] / real(NQ);
            }
        }
    } else {
        for (var i = 0u; i < ND; i++) {
            var f = real(0.0);
            for (var j = 0u; j < ND; j++) { f += ke[i][j] * d[j]; add_k(e, i, j, ke[i][j]); }
            add_r(e, i, f);
        }
        for (var p = 0u; p < NQ; p++) { crack_max_opening_set(e, p, crack_history_get(e, p)); }
    }

    for (var l = 0u; l < M; l++) { crack_modes_set(e, l, alpha[l]); }
    let wo = crack_parts(opening);
    let to = crack_parts(traction);
    for (var i = 0u; i < 2u; i++) {
        crack_opening_set(e, i, wo[i]);
        crack_traction_set(e, i, to[i]);
    }
    var h = mat3x3<real>();
    for (var a = 0u; a < N; a++) {
        for (var i = 0u; i < D; i++) {
            for (var j = 0u; j < D; j++) { h[i][j] += d[D * a + i] * mean[a][j] / volume; }
        }
    }
    let trace = lambda * (h[0][0] + h[1][1] + h[2][2]);
    stress_set(e, 0u, trace + 2.0 * mu * h[0][0]);
    stress_set(e, 1u, trace + 2.0 * mu * h[1][1]);
    stress_set(e, 2u, select(trace + 2.0 * mu * h[2][2], real(0.0), D == 2u));
    stress_set(e, 3u, mu * (h[0][1] + h[1][0]));
    stress_set(e, 4u, mu * (h[1][2] + h[2][1]));
    stress_set(e, 5u, mu * (h[0][2] + h[2][0]));
}
// normal and sliding part
fn crack_parts(v: array<real, D>) -> vec2<real> {
    var n = real(0.0);
    for (var i = 0u; i < D; i++) { n += v[i] * crack_n[i]; }
    if (D == 2u) { return vec2<real>(n, v[1] * crack_n[0] - v[0] * crack_n[1]); }
    var s = real(0.0);
    for (var i = 0u; i < D; i++) { let t = v[i] - n * crack_n[i]; s += t * t; }
    return vec2<real>(n, sqrt(s));
}
"#;

/// Dense row-major matrix.
#[derive(Clone)]
struct Matrix {
    cols: usize,
    v: Vec<f64>,
}

impl Matrix {
    fn new(rows: usize, cols: usize) -> Self {
        Self {
            cols,
            v: vec![0.0; rows * cols],
        }
    }
    fn at(&mut self, i: usize, j: usize) -> &mut f64 {
        &mut self.v[i * self.cols + j]
    }
    fn row(&self, i: usize) -> &[f64] {
        &self.v[i * self.cols..(i + 1) * self.cols]
    }
    fn rows(&self) -> usize {
        self.v.len() / self.cols
    }
    fn times(&self, b: &Matrix) -> Matrix {
        let mut c = Matrix::new(self.rows(), b.cols);
        for i in 0..self.rows() {
            for (k, a) in self.row(i).iter().enumerate() {
                for j in 0..b.cols {
                    *c.at(i, j) += a * b.row(k)[j];
                }
            }
        }
        c
    }
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        (0..self.rows())
            .map(|i| self.row(i).iter().zip(x).map(|(a, x)| a * x).sum())
            .collect()
    }
    /// Solution of `self X = b`, by elimination with pivoting.
    fn solve(&self, b: &Matrix) -> Matrix {
        let (mut a, mut x, n) = (self.clone(), b.clone(), self.cols);
        for c in 0..n {
            let size = |i: &usize| a.row(*i)[c].abs();
            let p = (c..n)
                .max_by(|i, j| size(i).total_cmp(&size(j)))
                .unwrap_or(c);
            for m in [&mut a, &mut x] {
                (0..m.cols).for_each(|j| m.v.swap(c * m.cols + j, p * m.cols + j));
            }
            for i in 0..n {
                if i != c {
                    let f = a.row(i)[c] / a.row(c)[c];
                    (0..n).for_each(|j| *a.at(i, j) -= f * a.row(c)[j]);
                    (0..x.cols).for_each(|j| *x.at(i, j) -= f * x.row(c)[j]);
                }
            }
        }
        for i in 0..n {
            (0..x.cols).for_each(|j| *x.at(i, j) /= a.row(i)[i]);
        }
        x
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn size(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

/// The cohesive law of a crack with this normal.
struct Law {
    normal: V3,
    strength: f64,
    energy: f64,
    b2: f64,
    /// [`onset`]
    onset: f64,
}

impl Law {
    /// Traction, its derivative, and the updated `k`.
    fn evaluate(&self, w: V3, old: f64) -> (V3, [V3; 3], f64) {
        let (n, ft, gf) = (self.normal, self.strength, self.energy);
        let onset = self.onset * gf / ft;
        let wn = dot(&w, &n);
        let slide = [0, 1, 2].map(|i| w[i] - wn * n[i]);
        let now = (wn.max(0.0).powi(2) + self.b2 * dot(&slide, &slide)).sqrt();
        let k = now.max(old).max(onset);
        let s = ft * (-ft * (k - onset) / gf).exp() / k;
        let sn = if wn < 0.0 { ft / onset } else { s };
        let slope = match now >= old.max(onset) {
            true => -s * (ft * k / gf + 1.0),
            false => 0.0,
        };
        let v = [0, 1, 2].map(|i| (wn.max(0.0) * n[i] + self.b2 * slide[i]) / k);
        let t = [0, 1, 2].map(|i| sn * wn * n[i] + self.b2 * s * slide[i]);
        let dt = [0, 1, 2].map(|i| {
            [0, 1, 2].map(|j| {
                let (nn, one) = (n[i] * n[j], f64::from(u8::from(i == j)));
                sn * nn + self.b2 * s * (one - nn) + slope * v[i] * v[j]
            })
        });
        let k = if now > old.max(onset) { now } else { old };
        (t, dt, k)
    }
}

/// The equations for the opening modes of an element: `Q alpha + int r . t = b`.
struct Local<'a> {
    law: Law,
    /// For each point on the crack the modes there.
    modes: Vec<Vec<V3>>,
    on: Vec<bool>,
    q: Matrix,
    b: Vec<f64>,
    old: &'a [f64],
}

impl Local<'_> {
    fn jump(&self, p: usize, alpha: &[f64]) -> V3 {
        [0, 1, 2].map(|i| {
            (self.modes[p].iter().zip(alpha))
                .map(|(r, a)| a * r[i])
                .sum()
        })
    }
    /// Residual and its derivative. `secant` keeps `k` at its present value.
    fn residual(&self, alpha: &[f64], secant: bool) -> (Vec<f64>, Matrix) {
        let mut j = self.q.clone();
        let mut r = self.q.apply(alpha);
        r.iter_mut().zip(&self.b).for_each(|(r, b)| *r -= b);
        let weight = 1.0 / self.modes.len() as f64;
        for (p, modes) in self.modes.iter().enumerate() {
            let w = self.jump(p, alpha);
            let (mut t, mut dt, k) = self.law.evaluate(w, self.old[p]);
            if secant {
                dt = self.law.evaluate([0.0; 3], k).1;
                t = [0, 1, 2].map(|i| dot(&dt[i], &w));
            }
            for (l, rl) in modes.iter().enumerate() {
                r[l] += weight * dot(rl, &t);
                for (m, rm) in modes.iter().enumerate() {
                    let tm = [0, 1, 2].map(|i| dot(&dt[i], rm));
                    *j.at(l, m) += weight * dot(rl, &tm);
                }
            }
        }
        for l in (0..r.len()).filter(|&l| !self.on[l]) {
            r[l] = 0.0;
            (0..j.cols).for_each(|m| *j.at(l, m) = f64::from(u8::from(l == m)));
        }
        (r, j)
    }
    /// Newton's method. It starts from the opening for the stiffness that the crack
    /// had in the last converged state. From there the softening is approached from
    /// the side on which the method converges. If a step is no improvement at all,
    /// the secant stiffness gives the next one.
    fn solve(&self) -> Vec<f64> {
        let step = |x: &[f64], (r, j): &(Vec<f64>, Matrix), f: f64| -> Vec<f64> {
            let r = Matrix {
                cols: 1,
                v: r.clone(),
            };
            let dx = j.solve(&r);
            x.iter().zip(&dx.v).map(|(x, d)| x - f * d).collect()
        };
        let zero = vec![0.0; self.b.len()];
        let mut alpha = step(&zero, &self.residual(&zero, true), 1.0);
        let tol = 32.0 * f64::EPSILON * (size(&self.b) + self.law.strength);
        let mut now = self.residual(&alpha, false);
        for _ in 0..MAX_ITER {
            let r = size(&now.0);
            if r <= tol {
                break;
            }
            let better = (0..MAX_HALVINGS).find_map(|i| {
                let trial = step(&alpha, &now, 0.5f64.powi(i as i32));
                let new = self.residual(&trial, false);
                (size(&new.0) < r).then_some((trial, new))
            });
            (alpha, now) = match better {
                Some(b) => b,
                None if r < 64.0 * tol => break, // round-off
                None => {
                    let trial = step(&alpha, &self.residual(&alpha, true), 1.0);
                    let new = self.residual(&trial, false);
                    (trial, new)
                }
            };
        }
        alpha
    }
}

/// Element with an embedded crack, `t3_embedded_crack`, `q4_embedded_crack`,
/// `t4_embedded_crack` or `h8_embedded_crack`; see the [module docs](self).
pub struct EmbeddedCrack {
    shape: Shape,
    name: String,
}

fn is_simplex(shape: Shape) -> bool {
    matches!(shape, Shape::T3 | Shape::T4)
}
/// Points on the crack.
fn num_points(shape: Shape) -> usize {
    match shape {
        Shape::T3 | Shape::T4 => 1,
        Shape::Q4 => 2,
        _ => 4,
    }
}
/// Opening modes: translations and rotations.
fn num_modes(shape: Shape) -> usize {
    match shape {
        Shape::T3 => 2,
        Shape::H8 => 6,
        _ => 3,
    }
}

impl EmbeddedCrack {
    /// For [`Shape::T3`], [`Shape::Q4`], [`Shape::T4`] and [`Shape::H8`].
    pub fn new(shape: Shape) -> Result<Self> {
        match shape {
            Shape::T3 | Shape::Q4 | Shape::T4 | Shape::H8 => Ok(Self {
                shape,
                name: format!("{}_embedded_crack", shape.name()),
            }),
            _ => Err(Error::Input(format!(
                "there is no {} with an embedded crack, only t3, q4, t4 and h8",
                shape.name()
            ))),
        }
    }
}

impl ElementKernel for EmbeddedCrack {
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
        let (dim, points) = (self.shape.dim(), num_points(self.shape));
        let mut fields = vec![
            FieldSpec::node(names::DISPLACEMENT, dim),
            FieldSpec::element("youngs_modulus", 1).with_default(1.0),
            FieldSpec::element("poisson_ratio", 1).with_default(0.3),
            FieldSpec::element("tensile_strength", 1).with_default(1.0),
            FieldSpec::element("fracture_energy", 1).with_default(1.0),
            FieldSpec::element("shear_ratio", 1).with_default(1.0),
            FieldSpec::element("crack_normal", dim),
            FieldSpec::element("crack_side", self.shape.num_nodes()),
            FieldSpec::element("crack_points", points * dim),
            FieldSpec::element("crack_rotation", if dim == 2 { 1 } else { 9 }),
            FieldSpec::element("crack_history", points),
            FieldSpec::element("crack_modes", num_modes(self.shape)),
            FieldSpec::element("crack_opening", 2),
            FieldSpec::element("crack_traction", 2),
            FieldSpec::element("crack_max_opening", points),
            FieldSpec::element("stress", 6),
        ];
        if dim == 2 {
            fields.push(FieldSpec::element("thickness", 1).with_default(1.0));
        }
        fields
    }
    fn wgsl(&self) -> String {
        let (n, dim) = (self.shape.num_nodes(), self.shape.dim());
        // bit i is set if the natural coordinate i of the corner is 1
        let corners: Vec<String> = (self.shape.node_coords().iter())
            .map(|x| (0..dim).fold(0, |c, i| c | (u32::from(x[i] > 0.0) << i)))
            .map(|c| format!("{c}u"))
            .collect();
        let thickness = match dim {
            2 => "w *= thickness_get(e, 0u);",
            _ => "",
        };
        format!(
            "const N: u32 = {n}u;\nconst D: u32 = {dim}u;\nconst ND: u32 = {}u;\n\
             const M: u32 = {}u;\nconst NQ: u32 = {}u;\nconst NG: u32 = {}u;\n\
             const SIMPLEX: bool = {};\nconst GAUSS: real = {:?};\nconst ONSET: real = {:?};\n\
             const MAX_ITER: u32 = {MAX_ITER}u;\nconst MAX_HALVINGS: u32 = {MAX_HALVINGS}u;\n\
             var<private> CORNERS: array<u32, {n}> = array<u32, {n}>({});\n{EXP_WGSL}{}",
            n * dim,
            num_modes(self.shape),
            num_points(self.shape),
            self.shape.quadrature().len(),
            is_simplex(self.shape),
            (1.0f64 / 3.0).sqrt(),
            onset(self.shape),
            corners.join(", "),
            WGSL.replace("THICKNESS", thickness)
        )
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        Some(self)
    }
}

fn node_positions(data: &GlobalData, e: usize) -> Vec<V3> {
    (data.element_nodes(e).iter())
        .map(|&n| vector(data.coords().entity(n as usize)))
        .collect()
}
fn vector(v: &[f64]) -> V3 {
    std::array::from_fn(|i| v.get(i).copied().unwrap_or(0.0))
}

/// Position, and gradients of the shape functions, for natural coordinates.
fn at(shape: Shape, x: &[V3], xi: V3) -> (V3, Vec<V3>, f64) {
    let (n, dn) = shape.eval(xi);
    let p = [0, 1, 2].map(|i| n.iter().zip(x).map(|(n, x)| n * x[i]).sum());
    let mut g = vec![[0.0; 3]; x.len()];
    let det = gradients(shape.dim(), x, &dn, &mut g);
    (p, g, det)
}

/// The motions `r_l` of the opening modes at `arm` from the centre of the crack.
fn modes_at(dim: usize, rotation: &[f64], count: usize, arm: V3) -> Vec<V3> {
    (0..count)
        .map(|l| match l.checked_sub(dim) {
            None => std::array::from_fn(|i| f64::from(u8::from(i == l))),
            Some(_) if dim == 2 => cross([0.0, 0.0, rotation[0]], arm),
            Some(r) => cross(vector(&rotation[3 * r..3 * r + 3]), arm),
        })
        .collect()
}

/// Positions of the points on the crack, their natural coordinates, and their mean.
fn crack_points(data: &GlobalData, shape: Shape, e: usize, x: &[V3]) -> (Vec<(V3, V3)>, V3) {
    let dim = shape.dim();
    let points: Vec<(V3, V3)> = (data.field("crack_points").unwrap().entity(e))
        .chunks(dim)
        .map(|xi| (at(shape, x, vector(xi)).0, vector(xi)))
        .collect();
    let mean = [0, 1, 2].map(|i| points.iter().map(|p| p.0[i]).sum::<f64>() / points.len() as f64);
    (points, mean)
}

impl CpuElementKernel for EmbeddedCrack {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let shape = self.shape;
        let (dim, nen, count) = (shape.dim(), shape.num_nodes(), num_modes(shape));
        let nd = nen * dim;
        let field = |name: &str| data.field(name).unwrap().entity(e);
        let x = node_positions(data, e);
        let u = data.field(names::DISPLACEMENT).unwrap();
        // relative to the first node: the common motion has no effect, but its round-off
        // would
        let nodes = data.element_nodes(e);
        let first = u.entity(nodes[0] as usize);
        let mut d: Vec<f64> = (nodes.iter())
            .flat_map(|&n| u.entity(n as usize).iter().zip(first).map(|(u, f)| u - f))
            .collect();
        let (young, nu) = (field("youngs_modulus")[0], field("poisson_ratio")[0]);
        let mu = 0.5 * young / (1.0 + nu);
        let (lambda, thickness) = match dim {
            2 => (young * nu / (1.0 - nu * nu), field("thickness")[0]),
            _ => (young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), 1.0),
        };

        let mut ke = Matrix::new(nd, nd);
        let (mut mean, mut volume) = (vec![[0.0; 3]; nen], 0.0);
        for (xi, weight) in shape.quadrature() {
            let (_, g, det) = at(shape, &x, xi);
            let w = weight * det * thickness;
            volume += w;
            for a in 0..nen {
                (0..dim).for_each(|i| mean[a][i] += w * g[a][i]);
                for b in 0..nen {
                    let gg = dot(&g[a], &g[b]);
                    for i in 0..dim {
                        *ke.at(dim * a + i, dim * b + i) += w * mu * gg;
                        for j in 0..dim {
                            *ke.at(dim * a + i, dim * b + j) +=
                                w * (lambda * g[a][i] * g[b][j] + mu * g[a][j] * g[b][i]);
                        }
                    }
                }
            }
        }

        let n = vector(field("crack_normal"));
        let old = field("crack_history");
        let (mut alpha, mut k) = (vec![0.0; count], old.to_vec());
        let (mut opening, mut traction) = ([0.0; 3], [0.0; 3]);
        if n != [0.0; 3] {
            let side = field("crack_side");
            let rotation = field("crack_rotation");
            let (points, centre) = crack_points(data, shape, e, &x);
            let modes = |p: V3| {
                let arm = [0, 1, 2].map(|i| p[i] - centre[i]);
                modes_at(dim, rotation, count, arm)
            };
            // H R
            let mut hr = Matrix::new(nd, count);
            for a in 0..nen {
                for (l, r) in modes(x[a]).iter().enumerate() {
                    (0..dim).for_each(|i| *hr.at(dim * a + i, l) = side[a] * r[i]);
                }
            }
            // work of the stress on the crack for each mode
            let mut s = Matrix::new(count, nd);
            for (p, xi) in &points {
                let (_, g, _) = at(shape, &x, *xi);
                for (l, r) in modes(*p).iter().enumerate() {
                    for a in 0..nen {
                        let (rn, gn, rg) = (dot(r, &n), dot(&g[a], &n), dot(r, &g[a]));
                        for c in 0..dim {
                            let v = lambda * g[a][c] * rn + mu * (gn * r[c] + rg * n[c]);
                            *s.at(l, dim * a + c) += v / points.len() as f64;
                        }
                    }
                }
            }
            let local = Local {
                law: Law {
                    normal: n,
                    strength: field("tensile_strength")[0],
                    energy: field("fracture_energy")[0],
                    b2: field("shear_ratio")[0].powi(2),
                    onset: onset(shape),
                },
                modes: points.iter().map(|p| modes(p.0)).collect(),
                on: (0..count)
                    .map(|l| {
                        let axis = l.checked_sub(dim).map(|r| match dim {
                            2 => size(rotation),
                            _ => size(&rotation[3 * r..3 * r + 3]),
                        });
                        axis != Some(0.0)
                    })
                    .collect(),
                q: s.times(&hr),
                b: s.apply(&d),
                old,
            };
            alpha = local.solve();
            let (_, j) = local.residual(&alpha, false);
            for l in (0..count).filter(|&l| !local.on[l]) {
                (0..nd).for_each(|i| *s.at(l, i) = 0.0);
            }
            let change = ke.times(&hr).times(&j.solve(&s));
            let rigid = hr.apply(&alpha);
            d.iter_mut().zip(&rigid).for_each(|(d, r)| *d -= r);
            out.re = ke.apply(&d);
            ke.v.iter_mut().zip(&change.v).for_each(|(k, c)| *k -= c);
            for p in 0..points.len() {
                let w = local.jump(p, &alpha);
                let (t, _, new) = local.law.evaluate(w, old[p]);
                k[p] = new;
                for i in 0..3 {
                    opening[i] += w[i] / points.len() as f64;
                    traction[i] += t[i] / points.len() as f64;
                }
            }
        } else {
            out.re = ke.apply(&d);
        }
        out.ke = ke.v;

        let h: [V3; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| match i < dim {
                true => (0..nen).map(|a| d[dim * a + i] * mean[a][j]).sum::<f64>() / volume,
                false => 0.0,
            })
        });
        let trace = lambda * (h[0][0] + h[1][1] + h[2][2]);
        let direct = |i: usize| trace + 2.0 * mu * h[i][i];
        let shear = |i: usize, j: usize| mu * (h[i][j] + h[j][i]);
        let zz = if dim == 2 { 0.0 } else { direct(2) };
        let stress = [
            direct(0),
            direct(1),
            zz,
            shear(0, 1),
            shear(1, 2),
            shear(0, 2),
        ];
        let parts = |v: V3| {
            let vn = dot(&v, &n);
            let sliding = match dim {
                2 => v[1] * n[0] - v[0] * n[1],
                _ => size(&[0, 1, 2].map(|i| v[i] - vn * n[i])),
            };
            vec![vn, sliding]
        };
        for (name, v) in [
            ("stress", stress.to_vec()),
            ("crack_modes", alpha),
            ("crack_opening", parts(opening)),
            ("crack_traction", parts(traction)),
            ("crack_max_opening", k),
        ] {
            out.field_writes.push((name.into(), v));
        }
    }
}

/// Edges between the corners.
fn edges(shape: Shape) -> Vec<(usize, usize)> {
    let x = shape.node_coords();
    let n = x.len();
    let pairs = (0..n).flat_map(|a| (a + 1..n).map(move |b| (a, b)));
    pairs
        .filter(|&(a, b)| {
            let differ = (0..3).filter(|&i| x[a][i] != x[b][i]).count();
            is_simplex(shape) || differ == 1
        })
        .collect()
}

/// Natural coordinates of a point in the element.
fn natural(shape: Shape, x: &[V3], p: V3) -> V3 {
    let mut xi = match shape {
        Shape::T3 | Shape::T4 => shape.quadrature()[0].0,
        _ => [0.0; 3],
    };
    for _ in 0..50 {
        let (q, _, _) = at(shape, x, xi);
        let (_, dn) = shape.eval(xi);
        let mut j = Matrix::new(3, 3);
        let mut r = Matrix::new(3, 1);
        for i in 0..3 {
            *j.at(i, i) = 1.0;
            *r.at(i, 0) = p[i] - q[i];
            for k in 0..shape.dim() {
                *j.at(i, k) = dn.iter().zip(x).map(|(dn, x)| dn[k] * x[i]).sum();
            }
        }
        let dx = j.solve(&r).v;
        (0..shape.dim()).for_each(|i| xi[i] += dx[i]);
        if size(&dx) < 1e-14 {
            break;
        }
    }
    xi
}

/// Put a crack into element `e`: the part of the plane (in 2-D, the line) through
/// `point` with this normal, which need not have unit length, that lies in the element.
/// The nodes the normal points to are on the positive side. Returns `false`, and
/// changes nothing, if the plane does not separate nodes of the element.
///
/// The plan that follows from the geometry is stored in fields, so afterwards upload
/// `crack_normal`, `crack_side`, `crack_points`, `crack_rotation` and `crack_history`
/// to a GPU.
pub fn insert(
    data: &mut GlobalData,
    shape: Shape,
    e: usize,
    point: &[f64],
    normal: &[f64],
) -> Result<bool> {
    let kernel = EmbeddedCrack::new(shape)?;
    let dim = shape.dim();
    if point.len() != dim || normal.len() != dim || data.element_nodes(e).len() != shape.num_nodes()
    {
        return Err(Error::Input(format!(
            "{}: element {e}, the point or the normal does not fit",
            kernel.name
        )));
    }
    let length = size(normal);
    if !(length > 0.0 && length.is_finite()) {
        return Err(Error::Input("a crack needs a normal".into()));
    }
    let n = vector(normal).map(|v| v / length);
    let x = node_positions(data, e);
    let sub = |a: V3, b: V3| [0, 1, 2].map(|i| a[i] - b[i]);
    let level: Vec<f64> = x.iter().map(|&x| dot(&sub(x, vector(point)), &n)).collect();
    let positive: Vec<usize> = (0..x.len()).filter(|&a| level[a] > 0.0).collect();
    let negative: Vec<usize> = (0..x.len()).filter(|&a| level[a] <= 0.0).collect();
    if positive.is_empty() || negative.is_empty() {
        return Ok(false);
    }

    // where the plane cuts the edges
    let cuts: Vec<V3> = (edges(shape).into_iter())
        .filter(|&(a, b)| (level[a] > 0.0) != (level[b] > 0.0))
        .map(|(a, b)| {
            let s = level[a] / (level[a] - level[b]);
            [0, 1, 2].map(|i| x[a][i] + s * (x[b][i] - x[a][i]))
        })
        .collect();
    let points = match dim {
        2 => {
            // Gauss points of the line
            let (a, b) = (cuts[0], cuts[1]);
            let r = match num_points(shape) {
                1 => 0.0,
                _ => 0.5 / 3f64.sqrt(),
            };
            let places = [0.5 - r, 0.5 + r].into_iter().take(num_points(shape));
            places
                .map(|s| [0, 1, 2].map(|i| a[i] + s * (b[i] - a[i])))
                .collect()
        }
        _ => polygon_points(cuts, n, num_points(shape)),
    };

    // rotations that move the nodes of both parts
    let few = match positive.len() <= negative.len() {
        true => &positive,
        false => &negative,
    };
    let extent = x.iter().map(|&p| size(&sub(p, x[0]))).fold(0.0, f64::max);
    let axes: Vec<V3> = match (shape, few.len()) {
        (Shape::T3 | Shape::T4, _) | (_, 1) => vec![],
        (Shape::H8, 2) => {
            // not about the edge that is cut off
            let (a, b) = across(sub(x[few[1]], x[few[0]]));
            vec![a, b]
        }
        _ => vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };
    let rotation: Vec<f64> = match dim {
        2 => vec![if axes.is_empty() { 0.0 } else { 1.0 / extent }],
        _ => (0..9)
            .map(|i| axes.get(i / 3).map_or(0.0, |a| a[i % 3] / extent))
            .collect(),
    };

    let points: Vec<f64> = (points.into_iter())
        .flat_map(|p| natural(shape, &x, p)[..dim].to_vec())
        .collect();
    let side = level.iter().map(|&l| f64::from(u8::from(l > 0.0)));
    for (name, values) in [
        ("crack_normal", n[..dim].to_vec()),
        ("crack_side", side.collect()),
        ("crack_points", points),
        ("crack_rotation", rotation),
        ("crack_history", vec![0.0; num_points(shape)]),
    ] {
        (data.field_mut(name)?.entity_mut(e)).copy_from_slice(&values);
    }
    Ok(true)
}

/// `cos^2` of the angle between the normal of the crack in element `e` and `grad phi` at
/// its centre, 0 for more than 90 degrees; see [Uniqueness](self#uniqueness). 1 is best.
/// `None` if there is no crack.
pub fn alignment(data: &GlobalData, shape: Shape, e: usize) -> Result<Option<f64>> {
    let n = vector(data.field("crack_normal")?.entity(e));
    if n == [0.0; 3] {
        return Ok(None);
    }
    let side = data.field("crack_side")?.entity(e);
    let x = node_positions(data, e);
    let (_, centre) = crack_points(data, shape, e, &x);
    let (_, g, _) = at(shape, &x, natural(shape, &x, centre));
    let phi = [0, 1, 2].map(|i| side.iter().zip(&g).map(|(s, g)| s * g[i]).sum::<f64>());
    let cos = dot(&phi, &n) / size(&phi);
    Ok(Some(cos.max(0.0).powi(2)))
}

/// Principal values of a stress in Voigt order and their directions, the largest first.
pub fn principal(stress: &[f64]) -> [(f64, V3); 3] {
    let s = stress;
    let mut a = [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    // Jacobi's method; the columns of v are the directions
    for _ in 0..30 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q] == 0.0 {
                continue;
            }
            let (sin, cos) = (0.5 * (2.0 * a[p][q]).atan2(a[p][p] - a[q][q])).sin_cos();
            for r in &mut a {
                (r[p], r[q]) = (cos * r[p] + sin * r[q], cos * r[q] - sin * r[p]);
            }
            let (ap, aq) = (a[p], a[q]);
            a[p] = [0, 1, 2].map(|i| cos * ap[i] + sin * aq[i]);
            a[q] = [0, 1, 2].map(|i| cos * aq[i] - sin * ap[i]);
            (a[p][q], a[q][p]) = (0.0, 0.0);
            for r in &mut v {
                (r[p], r[q]) = (cos * r[p] + sin * r[q], cos * r[q] - sin * r[p]);
            }
        }
    }
    let mut values = [0, 1, 2].map(|i| (a[i][i], [v[0][i], v[1][i], v[2][i]]));
    values.sort_by(|a, b| b.0.total_cmp(&a.0));
    values
}

/// Give the T4 `e` a crack with this normal, or turn the one it has, without saying
/// where in the element it is. A T4 does not need to know, as its stress is constant.
/// Of the ways to divide the nodes into two parts, this takes the one that fits best,
/// with the largest [`alignment`], and returns that. The history stays.
///
/// `sides` are the nodes whose side is already decided, `true` for the positive one.
/// Neighbouring elements must agree on the sides of their common nodes: otherwise the
/// crack cannot pass from one to the other, and they lock. `None` if no division agrees
/// with `sides` and fits better than `least`; then nothing changes.
pub fn orient(
    data: &mut GlobalData,
    e: usize,
    normal: &[f64],
    sides: [Option<bool>; 4],
    least: f64,
) -> Result<Option<f64>> {
    let length = size(normal);
    if data.element_nodes(e).len() != 4 || data.dim != 3 || normal.len() != 3 {
        return Err(Error::Input(
            "only a T4 can have a crack without a place".into(),
        ));
    }
    if !(length > 0.0 && length.is_finite()) {
        return Err(Error::Input("a crack needs a normal".into()));
    }
    let n = vector(normal).map(|v| v / length);
    let x = node_positions(data, e);
    let (_, g, _) = at(Shape::T4, &x, [0.25; 3]);
    let best = (1..15)
        .map(|part| [0, 1, 2, 3].map(|a| part >> a & 1 == 1))
        .filter(|part| (part.iter().zip(sides)).all(|(p, s)| s.is_none_or(|s| s == *p)))
        .map(|part| {
            let phi = [0, 1, 2].map(|i| (0..4).filter(|&a| part[a]).map(|a| g[a][i]).sum::<f64>());
            (dot(&phi, &n) / size(&phi), part)
        })
        .max_by(|a, b| a.0.total_cmp(&b.0));
    let Some((cos, part)) = best.filter(|b| b.0 > 0.0 && b.0 * b.0 > least) else {
        return Ok(None);
    };
    let side = part.map(|p| f64::from(u8::from(p)));
    for (name, values) in [
        ("crack_normal", &n[..]),
        ("crack_side", &side),
        ("crack_points", &[0.25; 3]),
        ("crack_rotation", &[0.0; 9]),
    ] {
        (data.field_mut(name)?.entity_mut(e)).copy_from_slice(values);
    }
    Ok(Some(cos * cos))
}

/// Two unit vectors perpendicular to `v` and to each other.
fn across(v: V3) -> (V3, V3) {
    let unit = |v: V3| v.map(|c| c / size(&v));
    let mut e = [0.0; 3];
    let least = (0..3).min_by(|&i, &j| v[i].abs().total_cmp(&v[j].abs()));
    e[least.unwrap_or(0)] = 1.0;
    let a = unit(cross(v, e));
    (a, unit(cross(v, a)))
}

/// `count` points, 1 or 4, of equal weight that integrate polynomials over a plane
/// convex polygon exactly, up to order 1 or 2. For a square the 4 are its Gauss points.
fn polygon_points(mut corners: Vec<V3>, n: V3, count: usize) -> Vec<V3> {
    let (a, b) = across(n);
    let m = corners.len() as f64;
    let o = [0, 1, 2].map(|i| corners.iter().map(|c| c[i]).sum::<f64>() / m);
    let flat = |p: &V3| {
        let d = [0, 1, 2].map(|i| p[i] - o[i]);
        [dot(&d, &a), dot(&d, &b)]
    };
    let angle = |p: &V3| flat(p)[1].atan2(flat(p)[0]);
    corners.sort_by(|p, q| angle(p).total_cmp(&angle(q)));
    let c: Vec<[f64; 2]> = corners.iter().map(flat).collect();
    let (mut area, mut first, mut second) = (0.0, [0.0; 2], [0.0; 3]);
    for (i, p) in c.iter().enumerate() {
        let q = c[(i + 1) % c.len()];
        let t = 0.5 * (p[0] * q[1] - p[1] * q[0]);
        area += t;
        (0..2).for_each(|k| first[k] += t * (p[k] + q[k]) / 3.0);
        for (k, (i, j)) in [(0, 0), (1, 1), (0, 1)].into_iter().enumerate() {
            let s = (p[i] + q[i]) * (p[j] + q[j]) + p[i] * p[j] + q[i] * q[j];
            second[k] += t * s / 12.0;
        }
    }
    if area <= 0.0 {
        return vec![o; count]; // the plane only just touches the element
    }
    let g = first.map(|f| f / area);
    let place = |s: f64, t: f64| [0, 1, 2].map(|i| o[i] + s * a[i] + t * b[i]);
    if count == 1 {
        return vec![place(g[0], g[1])];
    }
    // principal axes and radii of gyration
    let xx = second[0] / area - g[0] * g[0];
    let yy = second[1] / area - g[1] * g[1];
    let xy = second[2] / area - g[0] * g[1];
    let (sin, cos) = (0.5 * (2.0 * xy).atan2(xx - yy)).sin_cos();
    let mean = 0.5 * (xx + yy);
    let radius = (0.5 * (xx - yy)).hypot(xy);
    let (r1, r2) = ((mean + radius).sqrt(), (mean - radius).max(0.0).sqrt());
    [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        .map(|(s, t)| {
            let (s, t) = (s * r1, t * r2);
            place(g[0] + s * cos - t * sin, g[1] + s * sin + t * cos)
        })
        .to_vec()
}

/// Displacement of the two faces of the crack in element `e` at `point`, on the
/// negative and on the positive side, for the last assembled state.
pub fn faces(data: &GlobalData, shape: Shape, e: usize, point: &[f64]) -> Result<[V3; 2]> {
    let dim = shape.dim();
    let x = node_positions(data, e);
    let u = data.field(names::DISPLACEMENT)?;
    let side = data.field("crack_side")?.entity(e);
    let rotation = data.field("crack_rotation")?.entity(e);
    let alpha = data.field("crack_modes")?.entity(e);
    let (_, centre) = crack_points(data, shape, e, &x);
    let rigid = |p: V3| -> V3 {
        let modes = modes_at(
            dim,
            rotation,
            alpha.len(),
            [0, 1, 2].map(|i| p[i] - centre[i]),
        );
        [0, 1, 2].map(|i| modes.iter().zip(alpha).map(|(r, a)| a * r[i]).sum())
    };
    let p = vector(point);
    let (n, _) = shape.eval(natural(shape, &x, p));
    let mut below = [0.0; 3];
    for (a, &node) in data.element_nodes(e).iter().enumerate() {
        let (u, r) = (vector(u.entity(node as usize)), rigid(x[a]));
        (0..3).for_each(|i| below[i] += n[a] * (u[i] - side[a] * r[i]));
    }
    let w = rigid(p);
    Ok([below, [0, 1, 2].map(|i| below[i] + w[i])])
}

/// Accept the last assembled state, which must be an equilibrium: from now on
/// cracks remember their opening.
pub fn commit(data: &mut GlobalData) -> Result<()> {
    let k = data.field("crack_max_opening")?.data.clone();
    data.field_mut("crack_history")?.data = k;
    Ok(())
}

/// Plugin providing [`EmbeddedCrack`].
pub struct EmbeddedCrackPlugin(Arc<EmbeddedCrack>);

impl EmbeddedCrackPlugin {
    /// For [`Shape::T3`], [`Shape::Q4`], [`Shape::T4`] and [`Shape::H8`].
    pub fn new(shape: Shape) -> Result<Self> {
        Ok(Self(Arc::new(EmbeddedCrack::new(shape)?)))
    }
}

impl Plugin for EmbeddedCrackPlugin {
    fn name(&self) -> &str {
        &self.0.name
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![self.0.clone()]
    }
}
