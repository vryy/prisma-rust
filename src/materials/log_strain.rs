//! Finite strain for isotropic plasticity that is formulated in principal
//! logarithmic strains, shared by the laws that support it. For
//! [`UpdatedLagrangian`](crate::UpdatedLagrangian), and with
//! [`PullBack`](crate::materials::PullBack) for [`TotalLagrangian`](crate::TotalLagrangian).
//!
//! The deformation gradient splits as `F = F_e F_p` (Simo, CMAME 99, 1992). The
//! elastic law relates the Kirchhoff stress `tau = J sigma` to the logarithmic
//! elastic strain `ln(b_e) / 2`, `b_e = F_e F_e^T`. With the exponential map, the
//! update in the principal axes of the trial `b_e` is that of small strain:
//!
//! 1. [`LogStrain::trial`]: principal elastic trial strains and their axes;
//! 2. the law returns to the yield surface as in small strain;
//! 3. [`LogStrain::flow`] stores the plastic strain, [`LogStrain::output`] turns
//!    the principal `tau` and its derivative into the Cauchy stress and the spatial
//!    tangent.
//!
//! The first six history variables of the law are `C_p^-1 - I` with
//! `C_p = F_p^T F_p`, Voigt, tensor shear.
//!
//! Everything is computed from `b_e - I` instead of `b_e`, so that small strains keep
//! their accuracy in f32.

use crate::constitutive::MaterialPoint;
use crate::tensor::{Mat3, cofactor, det, eigen_descending, mat3, mul, transpose};

/// Matrix indices of the Voigt components.
pub(super) const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)];

/// Elastic trial state of a point.
pub(super) struct LogStrain {
    def_grad: Mat3,
    pub j: f64,
    /// Principal values of the trial `b_e - I`, the largest first, and their axes.
    be: [f64; 3],
    axes: Mat3,
    /// Principal elastic trial strains `ln(b_e) / 2`.
    pub strain: [f64; 3],
}

impl LogStrain {
    /// `None` if the point is inverted; the stress is then not finite.
    pub fn trial(mp: &mut MaterialPoint) -> Option<Self> {
        let f = mp.def_grad;
        let j = det(&f);
        // b - I = 2 (I - 2 e)^-1 e from the Almansi strain e
        let w = mp.strain;
        let e2 = [
            [2.0 * w[0], w[3], w[5]],
            [w[3], 2.0 * w[1], w[4]],
            [w[5], w[4], 2.0 * w[2]],
        ];
        let m = mat3(|i, k| f64::from(i == k) - e2[i][k]);
        let dm = det(&m);
        let b = cofactor(&m).map(|r| r.map(|v| v / dm));
        // trial b_e - I = b - I + F (C_p^-1 - I) F^T
        let z = &mp.state;
        let cp = [[z[0], z[3], z[5]], [z[3], z[1], z[4]], [z[5], z[4], z[2]]];
        let (be2, fcf) = (mul(&b, &e2), mul(&mul(&f, &cp), &transpose(&f)));
        let sum = mat3(|i, k| be2[i][k] + fcf[i][k]);
        let a = mat3(|i, k| 0.5 * (sum[i][k] + sum[k][i]));
        let valid = j > 0.0 && dm > 0.0 && a.as_flattened().iter().all(|a| a.is_finite());
        let (be, axes) = match valid {
            true => eigen_descending(&a),
            false => ([-1.0; 3], a),
        };
        if be.iter().any(|&b| b <= -1.0) {
            mp.stress = [f64::NEG_INFINITY; 6];
            return None;
        }
        Some(Self {
            def_grad: f,
            j,
            be,
            axes,
            strain: be.map(|b| 0.5 * b.ln_1p()),
        })
    }

    /// Voigt components of the tensor with the principal values `v` in the axes of the point.
    pub fn tensor(&self, v: [f64; 3]) -> [f64; 6] {
        PAIRS.map(|(r, t)| {
            (0..3)
                .map(|i| v[i] * self.axes[i][r] * self.axes[i][t])
                .sum()
        })
    }

    /// Update the history for the principal increments `dp` of the plastic strain.
    pub fn flow(&self, state: &mut [f64], dp: [f64; 3]) {
        // C_p^-1 += F^-1 (b_e - trial b_e) F^-T
        let fi = transpose(&cofactor(&self.def_grad)).map(|r| r.map(|v| v / self.j));
        let v: Mat3 = (self.axes).map(|n| [0, 1, 2].map(|i| (0..3).map(|k| fi[i][k] * n[k]).sum()));
        let c = [0, 1, 2].map(|i| (1.0 + self.be[i]) * (-2.0 * dp[i]).exp_m1());
        for (z, (r, t)) in state.iter_mut().zip(PAIRS) {
            *z += (0..3).map(|i| c[i] * v[i][r] * v[i][t]).sum::<f64>();
        }
    }

    /// Stress and tangent from the principal Kirchhoff stresses `tau`, their derivative
    /// `t[i][l]` by the principal strains, and `(tau_i - tau_l) / (eps_i - eps_l) / 2` for
    /// `l = i + 1`, or its limit for equal strains.
    pub fn output(&self, mp: &mut MaterialPoint, tau: [f64; 3], t: &Mat3, shear: [f64; 3]) {
        let (n, be, j) = (&self.axes, &self.be, self.j);
        // back to the axes of the model: n_i n_i, and n_i n_l + n_l n_i
        let next = |i: usize| (i + 1) % 3;
        let md: [[f64; 6]; 3] = n.map(|n| PAIRS.map(|(r, t)| n[r] * n[t]));
        for i in 0..3 {
            let l = next(i);
            let mo = PAIRS.map(|(r, t)| n[i][r] * n[l][t] + n[l][r] * n[i][t]);
            // (tau_i b_l - tau_l b_i) / (b_i - b_l), also for b_i = b_l
            let sum = 2.0 + be[i] + be[l];
            let y = (be[i] - be[l]) / sum;
            let ratio = if y == 0.0 { 1.0 } else { y.atanh() / y };
            let shear = 2.0 * shear[i] * (1.0 + be[l]) * ratio / sum - tau[l];
            let mut row = [0.0; 6];
            for l in 0..3 {
                let c = t[i][l] - if l == i { 2.0 * tau[i] } else { 0.0 };
                (row.iter_mut().zip(&md[l])).for_each(|(r, m)| *r += c * m);
            }
            for r in 0..6 {
                mp.stress[r] += tau[i] * md[i][r] / j;
                for t in 0..6 {
                    mp.tangent[r][t] += (md[i][r] * row[t] + shear * mo[r] * mo[t]) / j;
                }
            }
        }
    }
}

/// `pl_exp`, `pl_log` and `pl_pow`.
pub(super) const MATH_WGSL: &str = r#"
// log, exp and pow for `real`; the built-in functions have no f64 version
fn pl_exp(value: real) -> real {
    if (REAL_EPSILON > 1e-10) { return real(exp(f32(value))); }
    if (value < -700.0) { return real(0.0); }
    let x = min(value, real(710.0));    // infinite from there; the loop below stays short
    let n = round(f32(x * 1.4426950408889634));
    let r = x - real(n) * 0.6931471805599453;
    var s = real(1.0);
    for (var i = 14u; i > 0u; i--) { s = 1.0 + s * r / real(i); }
    var scale = real(1.0);
    let factor = select(real(0.5), real(2.0), n > 0.0);
    for (var i = 0u; i < u32(abs(n)); i++) { scale *= factor; }
    return s * scale;
}
fn pl_log(x: real) -> real {
    let l = real(log(f32(x)));
    if (REAL_EPSILON > 1e-10) { return l; }
    let e = pl_exp(l);          // one Halley step makes the logarithm exact
    return l + 2.0 * (x - e) / (x + e);
}
fn pl_pow(x: real, a: real) -> real {
    if (REAL_EPSILON > 1e-10) { return real(pow(f32(x), f32(a))); }
    return pl_exp(a * pl_log(x));
}
"#;

/// WGSL version of [`LogStrain`]. Needs [`MATH_WGSL`] and
/// [`EIGEN_WGSL`](crate::tensor::EIGEN_WGSL).
pub(super) const LOG_STRAIN_WGSL: &str = r#"
// ln(1 + d) / 2 = atanh(d / (2 + d))
fn ls_half_log1p(d: real) -> real {
    let y = d / (2.0 + d);
    if (abs(y) > 0.2) { return 0.5 * pl_log(1.0 + d); }
    return y * ls_atanh_ratio(y);
}
// atanh(y) / y for |y| <= 0.2
fn ls_atanh_ratio(y: real) -> real {
    var s = real(0.0);
    for (var k = 12u; k > 0u; k--) { s = s * y * y + 1.0 / real(2u * k - 1u); }
    return s;
}
fn ls_expm1(x: real) -> real {
    if (abs(x) > 0.5) { return pl_exp(x) - 1.0; }
    var s = real(1.0);
    for (var i = 15u; i > 1u; i--) { s = 1.0 + s * x / real(i); }
    return x * s;
}
fn ls_outer(v: vec3<real>, w: vec3<real>) -> mat3x3<real> {
    return mat3x3<real>(v * w.x, v * w.y, v * w.z);
}

struct LogStrain {
    valid: bool,            // false if the point is inverted
    f: mat3x3<real>,
    j: real,
    be: vec3<real>,         // principal values of the trial b_e - I, the largest first
    n: mat3x3<real>,        // their axes, in columns
    eps: vec3<real>,        // principal elastic trial strains
}

fn ls_trial(mp: ptr<function, MaterialPoint>) -> LogStrain {
    var t: LogStrain;
    let f = (*mp).def_grad;
    let j = dot(f[0], cross(f[1], f[2]));
    // b - I = 2 (I - 2 e)^-1 e from the Almansi strain e
    let w = (*mp).strain;
    let e2 = mat3x3<real>(vec3<real>(2.0 * w[0], w[3], w[5]), vec3<real>(w[3], 2.0 * w[1], w[4]),
                          vec3<real>(w[5], w[4], 2.0 * w[2]));
    let I3 = mat3x3<real>(vec3<real>(1.0, 0.0, 0.0), vec3<real>(0.0, 1.0, 0.0), vec3<real>(0.0, 0.0, 1.0));
    let m = I3 - e2;
    let dm = dot(m[0], cross(m[1], m[2]));
    let b = mat3x3<real>(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])) * (1.0 / dm);
    // trial b_e - I = b - I + F (C_p^-1 - I) F^T
    let z = (*mp).state;
    let cp = mat3x3<real>(vec3<real>(z[0], z[3], z[5]), vec3<real>(z[3], z[1], z[4]), vec3<real>(z[5], z[4], z[2]));
    var a = b * e2 + f * cp * transpose(f);
    a = 0.5 * (a + transpose(a));
    t.n = eigen_descending(&a);
    t.be = vec3<real>(a[0][0], a[1][1], a[2][2]);
    t.f = f;
    t.j = j;
    t.valid = j > 0.0 && dm > 0.0 && min(t.be.x, min(t.be.y, t.be.z)) > -1.0;
    if (!t.valid) {             // not finite
        for (var i = 0u; i < 6u; i++) { (*mp).stress[i] = -1.0 / max(min(j, real(0.0)), real(0.0)); }
        return t;
    }
    for (var i = 0u; i < 3u; i++) { t.eps[i] = ls_half_log1p(t.be[i]); }
    return t;
}

// Voigt components of the tensor with the principal values v
fn ls_tensor(t: LogStrain, v: vec3<real>) -> array<real, 6> {
    let a = ls_outer(t.n[0], t.n[0]) * v.x + ls_outer(t.n[1], t.n[1]) * v.y + ls_outer(t.n[2], t.n[2]) * v.z;
    return array<real, 6>(a[0][0], a[1][1], a[2][2], a[1][0], a[2][1], a[2][0]);
}

// Update the history for the principal increments dp of the plastic strain
fn ls_flow(mp: ptr<function, MaterialPoint>, t: LogStrain, dp: vec3<real>) {
    // C_p^-1 += F^-1 (b_e - trial b_e) F^-T
    let f = t.f;
    let fi = transpose(mat3x3<real>(cross(f[1], f[2]), cross(f[2], f[0]), cross(f[0], f[1])) * (1.0 / t.j));
    var dcp = mat3x3<real>();
    var n = t.n;
    for (var i = 0u; i < 3u; i++) {
        let v = fi * n[i];
        dcp += ls_outer(v, v) * ((1.0 + t.be[i]) * ls_expm1(-2.0 * dp[i]));
    }
    (*mp).state[0] += dcp[0][0];
    (*mp).state[1] += dcp[1][1];
    (*mp).state[2] += dcp[2][2];
    (*mp).state[3] += dcp[1][0];
    (*mp).state[4] += dcp[2][1];
    (*mp).state[5] += dcp[2][0];
}

// Stress and tangent from the principal Kirchhoff stresses tau, d tau_i / d eps_l at
// d[l][i], and (tau_i - tau_l) / (eps_i - eps_l) / 2 for l = i + 1
fn ls_output(mp: ptr<function, MaterialPoint>, t: LogStrain, tau: vec3<real>, d: mat3x3<real>, shear: vec3<real>) {
    var rows = array<u32, 6>(0u, 1u, 2u, 0u, 1u, 0u);
    var cols = array<u32, 6>(0u, 1u, 2u, 1u, 2u, 2u);
    var n = t.n;
    var dd = d;
    let be = t.be;
    let ji = 1.0 / t.j;
    var md: array<array<real, 6>, 3>;   // n_i n_i
    var mo: array<array<real, 6>, 3>;   // n_i n_k + n_k n_i, k = i + 1
    for (var i = 0u; i < 3u; i++) {
        let k = (i + 1u) % 3u;
        for (var r = 0u; r < 6u; r++) {
            md[i][r] = n[i][rows[r]] * n[i][cols[r]];
            mo[i][r] = n[i][rows[r]] * n[k][cols[r]] + n[k][rows[r]] * n[i][cols[r]];
            (*mp).stress[r] += ji * tau[i] * md[i][r];
        }
    }
    for (var i = 0u; i < 3u; i++) {
        let k = (i + 1u) % 3u;
        // (tau_i b_k - tau_k b_i) / (b_i - b_k), also for b_i = b_k
        let sum = 2.0 + be[i] + be[k];
        let y = (be[i] - be[k]) / sum;
        var ratio: real;
        if (abs(y) > 0.2) { ratio = (t.eps[i] - t.eps[k]) / y; } else { ratio = ls_atanh_ratio(y); }
        let c_shear = 2.0 * shear[i] * (1.0 + be[k]) * ratio / sum - tau[k];
        var row: array<real, 6>;
        for (var l = 0u; l < 3u; l++) {
            var c = dd[l][i];
            if (l == i) { c -= 2.0 * tau[i]; }
            for (var s = 0u; s < 6u; s++) { row[s] += c * md[l][s]; }
        }
        for (var r = 0u; r < 6u; r++) {
            for (var s = 0u; s < 6u; s++) {
                (*mp).tangent[6u * r + s] += ji * (md[i][r] * row[s] + c_shear * mo[i][r] * mo[i][s]);
            }
        }
    }
}
"#;
