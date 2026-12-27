//! Metal plasticity: von Mises yield surface, associated flow, isotropic
//! hardening, in small and in finite strain.
//!
//! [`MetalPlasticity`] does the stress update for any [`FlowStress`], the law
//! for the size `sigma_y` of the yield surface:
//!
//! | flow stress | | kernel |
//! |---|---|---|
//! | [`IsotropicHardening`] | classical von Mises plasticity: linear, or a table `sigma_y(p)` | `hex8_mises`, `hex8_ul_mises` |
//! | [`JohnsonCook`] | `(A + B p^n) (1 + C ln(p' / rate0)) (1 - T*^m)` | `hex8_johnson_cook`, `hex8_ul_johnson_cook` |
//!
//! `p` is the equivalent plastic strain and `p'` its rate.
//!
//! # Stress update
//!
//! Backward Euler from the committed history. The trial stress is elastic; if
//! its von Mises stress `q` exceeds `sigma_y`, the plastic increment `dp` solves
//!
//! ```text
//! q - 3 G dp = sigma_y(p + dp, dp / dt, T)
//! ```
//!
//! and the deviatoric stress is scaled back to the yield surface. The tangent is
//! the exact derivative of this update, so Newton's method converges
//! quadratically, and it is symmetric. If the material softens, `K` can lose
//! positive definiteness, which conjugate gradients need.
//!
//! **Small strain** ([`MetalPlasticity::small_strain`]) splits the strain,
//! `eps = eps_e + eps_p`, with linear elasticity.
//!
//! **Finite strain** ([`MetalPlasticity::finite_strain`], for
//! [`UpdatedLagrangian`](crate::UpdatedLagrangian)) splits the deformation
//! gradient, `F = F_e F_p` (Simo, CMAME 99, 1992). The elastic law is linear
//! between the Kirchhoff stress `tau = J sigma` and the logarithmic elastic
//! strain `ln(b_e) / 2`, `b_e = F_e F_e^T`; the yield condition is in `tau`; and
//! the exponential map keeps `det F_p = 1`. In the principal axes of the trial
//! `b_e` the update is that of small strain. Any rotation and any plastic strain
//! are allowed. At small strain it is the small strain law.
//!
//! # History
//!
//! | | | |
//! |---|---|---|
//! | 0-5 | small strain | plastic strain, Voigt, engineering shear |
//! | | finite strain | `C_p^-1 - I` with `C_p = F_p^T F_p`, Voigt, tensor shear |
//! | 6 | `p` | equivalent plastic strain, element average in the field `equivalent_plastic_strain` |
//! | 7 | | rise of the temperature, [`JohnsonCook`] only; `temperature_rise` |
//!
//! Commit it after every converged increment, see [`crate::constitutive`].
//!
//! # Locking
//!
//! Plastic flow keeps the volume, so fully integrated linear elements lock as they
//! do near incompressibility. Prefer reduced integration (`Hex8::reduced`,
//! `Solid::reduced` for Q8 and H20). Incompatible modes do not lock either, but their
//! local iteration can fail where the strain concentrates.

use crate::constitutive::{ConstitutiveLaw, CpuConstitutiveLaw, MaterialPoint};
use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kinematics::StrainMeasure;
use crate::materials::LinearElastic;
use crate::tensor::{Mat3, cofactor, det, eigen_symmetric, mat3, mul, transpose};
use std::ops::Range;

/// Yield stress as a function of the plastic strain, its rate and the
/// temperature.
pub trait FlowStress: Send + Sync {
    /// End of the kernel name, e.g. `hex8_<name>`.
    fn name(&self) -> &str;
    /// Fields that the law reads; registered with the element.
    fn fields(&self) -> Vec<FieldSpec>;
    /// Whether plastic work heats the material. Adds a history variable, the
    /// rise of the temperature, and the fields `density`, `specific_heat` and
    /// `inelastic_heat_fraction`.
    fn heats(&self) -> bool {
        false
    }
    /// Must define `fn flow_stress(e: u32, p: real, dp: real, rise: real) ->
    /// vec2<real>`: the yield stress for the plastic strain `p + dp` reached by
    /// the increment `dp >= 0`, and its derivative by `dp`. `rise` is that of the
    /// temperature at the start of the increment.
    ///
    /// WGSL has no `log`, `exp` and `pow` in f64; use `pl_log`, `pl_exp` and
    /// `pl_pow`.
    fn wgsl(&self) -> String;
    /// Host version of [`wgsl`](Self::wgsl).
    fn evaluate(&self, data: &GlobalData, e: usize, p: f64, dp: f64, rise: f64) -> [f64; 2];
}

fn value(data: &GlobalData, name: &str, e: usize) -> f64 {
    data.field(name).expect("registered by the law").get(e, 0)
}

// ----------------------------------------------------- isotropic hardening ---

/// Yield stress that depends on the plastic strain only: classical von Mises
/// (J2) plasticity.
///
/// Reads the element fields `yield_stress` and `hardening_strain`, the
/// [`points`](Self::points) of the curve, linear in between, and
/// `hardening_modulus`, the slope beyond the last one. With one point this is
/// linear hardening, `sigma_y = yield_stress + hardening_modulus p`, and with a
/// modulus of zero, the default, perfect plasticity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsotropicHardening {
    points: usize,
}

impl IsotropicHardening {
    /// Linear hardening.
    pub fn linear() -> Self {
        Self { points: 1 }
    }
    /// Curves with up to `points` points, set with [`set_curve`](Self::set_curve).
    /// All elements of a model must use the same number. Panics if it is zero.
    pub fn table(points: usize) -> Self {
        assert!(points > 0, "a hardening curve needs a point");
        Self { points }
    }
    pub fn points(&self) -> usize {
        self.points
    }
    /// Give `elems` the curve through `(yield stress, plastic strain)`. The first
    /// strain must be zero and the others must increase. Beyond the last point the
    /// slope is `hardening_modulus`.
    pub fn set_curve(
        &self,
        data: &mut GlobalData,
        elems: Range<usize>,
        curve: &[(f64, f64)],
    ) -> Result<()> {
        let bad = |m: &str| Err(Error::Mesh(format!("hardening curve: {m}")));
        if curve.is_empty() || curve.len() > self.points {
            return bad(&format!("{} points, not 1 to {}", curve.len(), self.points));
        }
        if !curve.iter().all(|c| c.0 > 0.0 && c.1.is_finite()) {
            return bad("the yield stress must be positive");
        }
        if curve[0].1 != 0.0 || !curve.windows(2).all(|c| c[1].1 > c[0].1) {
            return bad("the plastic strain must start at zero and increase");
        }
        // shorter curves repeat their last point
        let point = |i: usize| curve[i.min(curve.len() - 1)];
        for e in elems {
            for i in 0..self.points {
                data.field_mut("yield_stress")?.set(e, i, point(i).0);
                data.field_mut("hardening_strain")?.set(e, i, point(i).1);
            }
        }
        Ok(())
    }
}

impl FlowStress for IsotropicHardening {
    fn name(&self) -> &str {
        "mises"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            FieldSpec::element("yield_stress", self.points).with_default(1.0),
            FieldSpec::element("hardening_strain", self.points),
            FieldSpec::element("hardening_modulus", 1),
        ]
    }
    fn wgsl(&self) -> String {
        format!(
            r#"
fn flow_stress(e: u32, p: real, dp: real, rise: real) -> vec2<real> {{
    let x = p + dp;
    var s0 = yield_stress_get(e, 0u);
    var p0 = hardening_strain_get(e, 0u);
    for (var i = 1u; i < {}u; i++) {{
        let s1 = yield_stress_get(e, i);
        let p1 = hardening_strain_get(e, i);
        if (x < p1) {{
            let h = (s1 - s0) / (p1 - p0);
            return vec2<real>(s0 + h * (x - p0), h);
        }}
        s0 = s1;
        p0 = p1;
    }}
    let h = hardening_modulus_get(e, 0u);
    return vec2<real>(s0 + h * (x - p0), h);
}}
"#,
            self.points
        )
    }
    fn evaluate(&self, data: &GlobalData, e: usize, p: f64, dp: f64, _: f64) -> [f64; 2] {
        let x = p + dp;
        let stress = data.field("yield_stress").unwrap().entity(e);
        let strain = data.field("hardening_strain").unwrap().entity(e);
        let last = self.points - 1;
        let (i, h) = match (1..=last).find(|&i| x < strain[i]) {
            Some(i) => {
                let h = (stress[i] - stress[i - 1]) / (strain[i] - strain[i - 1]);
                (i - 1, h)
            }
            None => (last, value(data, "hardening_modulus", e)),
        };
        [stress[i] + h * (x - strain[i]), h]
    }
}

// ------------------------------------------------------------ Johnson-Cook ---

/// Flow stress of Johnson and Cook (1983) for large strains, high strain rates
/// and high temperatures:
///
/// ```text
/// sigma_y = (A + B p^n) (1 + C ln(p' / rate0)) (1 - T*^m)
/// T* = (T - T_ref) / (T_melt - T_ref)
/// ```
///
/// The parameters are the element field `johnson_cook`; set them with
/// [`JohnsonCookParameters::apply`].
///
/// * **Rate.** `p' = dp / dt`, with `dt` in the global field `time_increment`. If
///   that is zero, the default, the rate has no effect. Neither has a rate below
///   `rate0`.
/// * **Temperature.** `T` is the element field `temperature` plus the rise by
///   plastic work. `T*` is limited to 0 to 1. Without `T_melt > T_ref` the
///   temperature has no effect. From `T_melt` on there is no strength left, and
///   the shear stiffness of yielding points vanishes.
/// * **Adiabatic heating.** `rho c dT = beta sigma_y dp`, with the element fields
///   `density`, `specific_heat` and `inelastic_heat_fraction` (`beta`, often 0.9).
///   Its default of zero means no heating. There is no heat conduction. The rise
///   within an increment acts from the next one on; this keeps the tangent
///   symmetric, and the error is of first order in the increment, like that of the
///   backward Euler method itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JohnsonCook;

/// Constants of [`JohnsonCook`]. The default for all but `a`, `b` and `n` is no
/// effect of rate and temperature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JohnsonCookParameters {
    /// Yield stress at `rate0` and `reference_temperature`.
    pub a: f64,
    pub b: f64,
    pub n: f64,
    pub c: f64,
    /// Reference strain rate, at which `a`, `b` and `n` were measured.
    pub rate0: f64,
    pub m: f64,
    pub reference_temperature: f64,
    pub melting_temperature: f64,
}

impl Default for JohnsonCookParameters {
    fn default() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            n: 1.0,
            c: 0.0,
            rate0: 1.0,
            m: 1.0,
            reference_temperature: 0.0,
            melting_temperature: 0.0,
        }
    }
}

impl JohnsonCookParameters {
    /// Set the field `johnson_cook` of `elems`. Fails if the constants make no
    /// sense.
    pub fn apply(&self, data: &mut GlobalData, elems: Range<usize>) -> Result<()> {
        let v = self.values();
        if !(v.iter().all(|v| v.is_finite())
            && self.a > 0.0
            && self.b >= 0.0
            && self.n > 0.0
            && self.c >= 0.0
            && self.rate0 > 0.0
            && self.m > 0.0)
        {
            return Err(Error::Mesh(format!(
                "Johnson-Cook: a, n, m and rate0 must be positive, b and c not negative: {self:?}"
            )));
        }
        let f = data.field_mut("johnson_cook")?;
        elems.for_each(|e| f.entity_mut(e).copy_from_slice(&v));
        Ok(())
    }
    fn values(&self) -> [f64; 8] {
        let (t0, t1) = (self.reference_temperature, self.melting_temperature);
        [self.a, self.b, self.n, self.c, self.rate0, self.m, t0, t1]
    }
}

/// Plastic strain below which `p^n` is replaced by a straight line, because its
/// slope at zero is infinite.
const TINY_STRAIN: f64 = 1e-25;

impl FlowStress for JohnsonCook {
    fn name(&self) -> &str {
        "johnson_cook"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            FieldSpec::element("johnson_cook", 8).with_default(1.0),
            FieldSpec::element("temperature", 1),
            FieldSpec::global("time_increment", 1),
        ]
    }
    fn heats(&self) -> bool {
        true
    }
    fn wgsl(&self) -> String {
        format!(
            r#"
fn flow_stress(e: u32, p: real, dp: real, rise: real) -> vec2<real> {{
    var s = johnson_cook_get(e, 0u);
    let n = johnson_cook_get(e, 2u);
    let x = p + dp;
    let x1 = max(x, real({TINY_STRAIN:?}));
    var h = johnson_cook_get(e, 1u) * pl_pow(x1, n) / x1;
    s += h * x;
    if (x == x1) {{ h *= n; }}
    let c = johnson_cook_get(e, 3u);
    let dp0 = johnson_cook_get(e, 4u) * time_increment_get(0u, 0u);
    if (c > 0.0 && dp0 > 0.0 && dp > dp0) {{
        let r = 1.0 + c * pl_log(dp / dp0);
        h = h * r + s * c / dp;
        s *= r;
    }}
    let t0 = johnson_cook_get(e, 6u);
    let t1 = johnson_cook_get(e, 7u);
    if (t1 > t0) {{
        let t = min((temperature_get(e, 0u) + rise - t0) / (t1 - t0), real(1.0));
        if (t > 0.0) {{
            let f = max(1.0 - pl_pow(t, johnson_cook_get(e, 5u)), real(0.0));
            s *= f;
            h *= f;
        }}
    }}
    return vec2<real>(s, h);
}}
"#
        )
    }
    fn evaluate(&self, data: &GlobalData, e: usize, p: f64, dp: f64, rise: f64) -> [f64; 2] {
        let v = data.field("johnson_cook").unwrap().entity(e);
        let &[a, b, n, c, rate0, m, t0, t1] = v else {
            unreachable!("the field has 8 components")
        };
        let x = p + dp;
        let x1 = x.max(TINY_STRAIN);
        let mut h = b * x1.powf(n) / x1;
        let mut s = a + h * x;
        if x == x1 {
            h *= n;
        }
        let dp0 = rate0 * value(data, "time_increment", 0);
        if c > 0.0 && dp0 > 0.0 && dp > dp0 {
            let r = 1.0 + c * (dp / dp0).ln();
            h = h * r + s * c / dp;
            s *= r;
        }
        if t1 > t0 {
            let t = ((value(data, "temperature", e) + rise - t0) / (t1 - t0)).min(1.0);
            if t > 0.0 {
                let f = (1.0 - t.powf(m)).max(0.0);
                s *= f;
                h *= f;
            }
        }
        [s, h]
    }
}

// ----------------------------------------------------------- stress update ---

const HELPERS_WGSL: &str = r#"
// log, exp and pow for `real`; the built-in functions have no f64 version
fn pl_exp(x: real) -> real {
    if (REAL_EPSILON > 1e-10) { return real(exp(f32(x))); }
    if (x < -700.0) { return real(0.0); }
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

// Plastic increment for the trial stress q, and the slope of the flow stress
// there; zero if the point does not yield.
fn pl_return(e: u32, q: real, p: real, rise: real, g3: real) -> vec2<real> {
    let f = q - flow_stress(e, p, real(0.0), rise).x;
    if (!(f > 0.0)) { return vec2<real>(0.0); }
    // Newton's method, kept in the interval that contains the solution
    var lo = real(0.0);
    var hi = q / g3;
    var x = min(f / g3, hi);
    var h = real(0.0);
    for (var i = 0u; i < MAX_RETURN_ITER; i++) {
        let s = flow_stress(e, p, x, rise);
        let r = q - g3 * x - s.x;
        h = s.y;
        if (abs(r) <= 8.0 * REAL_EPSILON * q) { break; }
        if (r > 0.0) { lo = x; } else { hi = x; }
        var next = x + r / (g3 + h);
        if (!(next > lo && next < hi)) {
            // p^n rises steeply from zero, where solutions can be tiny
            next = select(0.5 * (lo + hi), 0.01 * hi, lo == 0.0);
        }
        if (next == x) { break; }
        x = next;
    }
    return vec2<real>(x, h);
}

fn pl_heat(e: u32, work: real) -> real {
PL_HEAT
}
"#;

const HEAT_WGSL: &str = "    let c = density_get(e, 0u) * specific_heat_get(e, 0u);
    if (!(c > 0.0)) { return 0.0; }
    return inelastic_heat_fraction_get(e, 0u) * work / c;";

const SMALL_WGSL: &str = r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let e = (*mp).elem;
    let E = youngs_modulus_get(e, 0u);
    let nu = poisson_ratio_get(e, 0u);
    let G = E / (2.0 * (1.0 + nu));
    let K = E / (3.0 * (1.0 - 2.0 * nu));
    var s: array<real, 6>;      // elastic strain, then the trial deviator
    for (var i = 0u; i < 6u; i++) { s[i] = (*mp).strain[i] - (*mp).state[i]; }
    let tr = s[0] + s[1] + s[2];
    for (var i = 0u; i < 3u; i++) {
        s[i] = 2.0 * G * (s[i] - tr / 3.0);
        s[i + 3u] = G * s[i + 3u];
    }
    let q = sqrt(1.5 * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2])
                 + 3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]));
    let d = pl_return(e, q, (*mp).state[6], PL_RISE, 3.0 * G);

    var theta = real(1.0);      // the stress keeps theta s
    var c_n = real(0.0);        // the tangent loses c_n s s^T
    if (d.x > 0.0) {
        theta = 1.0 - 3.0 * G * d.x / q;
        c_n = 3.0 * G * (3.0 * G / (3.0 * G + d.y) - (1.0 - theta)) / (q * q);
        for (var i = 0u; i < 3u; i++) {
            (*mp).state[i] += 1.5 * d.x * s[i] / q;
            (*mp).state[i + 3u] += 3.0 * d.x * s[i + 3u] / q;
        }
        (*mp).state[6] += d.x;
        PL_STORE_RISE
    }
    for (var i = 0u; i < 6u; i++) {
        (*mp).stress[i] = theta * s[i];
        if (i < 3u) { (*mp).stress[i] += K * tr; }
        for (var j = 0u; j < 6u; j++) {
            var c = -c_n * s[i] * s[j];
            if (i < 3u && j < 3u) { c += K - 2.0 * G * theta / 3.0; }
            if (i == j) { c += select(real(2.0), real(1.0), i >= 3u) * G * theta; }
            (*mp).tangent[6u * i + j] = c;
        }
    }
}
"#;

// Everything is computed from a = b_e - I instead of b_e, so that small strains
// keep their accuracy in f32.
const FINITE_WGSL: &str = r#"
// ln(1 + d) / 2 = atanh(d / (2 + d))
fn pl_half_log1p(d: real) -> real {
    let y = d / (2.0 + d);
    if (abs(y) > 0.2) { return 0.5 * pl_log(1.0 + d); }
    return y * pl_atanh_ratio(y);
}
// atanh(y) / y for |y| <= 0.2
fn pl_atanh_ratio(y: real) -> real {
    var s = real(0.0);
    for (var k = 12u; k > 0u; k--) { s = s * y * y + 1.0 / real(2u * k - 1u); }
    return s;
}
fn pl_expm1(x: real) -> real {
    if (abs(x) > 0.5) { return pl_exp(x) - 1.0; }
    var s = real(1.0);
    for (var i = 15u; i > 1u; i--) { s = 1.0 + s * x / real(i); }
    return x * s;
}
fn pl_outer(v: vec3<real>, w: vec3<real>) -> mat3x3<real> {
    return mat3x3<real>(v * w.x, v * w.y, v * w.z);
}

// Eigenvalues of the symmetric matrix *a on its diagonal, eigenvectors in the
// columns of the result: cyclic Jacobi method.
fn pl_eigen(a: ptr<function, mat3x3<real>>) -> mat3x3<real> {
    var v = mat3x3<real>(vec3<real>(1.0, 0.0, 0.0), vec3<real>(0.0, 1.0, 0.0), vec3<real>(0.0, 0.0, 1.0));
    var size = real(0.0);
    for (var i = 0u; i < 3u; i++) { for (var j = 0u; j < 3u; j++) { size = max(size, abs((*a)[i][j])); } }
    let small = 0.01 * REAL_EPSILON * size;
    for (var sweep = 0u; sweep < 12u; sweep++) {
        var done = true;
        for (var k = 0u; k < 3u; k++) {
            let p = select(0u, 1u, k == 2u);
            let q = select(2u, 1u, k == 0u);
            let g = (*a)[p][q];
            if (!(abs(g) > small)) { continue; }
            done = false;
            let y = 0.5 * ((*a)[q][q] - (*a)[p][p]) / g;
            let t = select(real(-1.0), real(1.0), y >= 0.0) / (abs(y) + sqrt(y * y + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            let r = 3u - p - q;
            let arp = (*a)[r][p];
            let arq = (*a)[r][q];
            (*a)[p][p] -= t * g;
            (*a)[q][q] += t * g;
            (*a)[p][q] = 0.0;
            (*a)[q][p] = 0.0;
            (*a)[r][p] = c * arp - s * arq;
            (*a)[p][r] = (*a)[r][p];
            (*a)[r][q] = s * arp + c * arq;
            (*a)[q][r] = (*a)[r][q];
            let vp = v[p];
            let vq = v[q];
            v[p] = c * vp - s * vq;
            v[q] = s * vp + c * vq;
        }
        if (done) { break; }
    }
    return v;
}

fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let e = (*mp).elem;
    let E = youngs_modulus_get(e, 0u);
    let nu = poisson_ratio_get(e, 0u);
    let G = E / (2.0 * (1.0 + nu));
    let K = E / (3.0 * (1.0 - 2.0 * nu));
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
    let n = pl_eigen(&a);
    let be = vec3<real>(a[0][0], a[1][1], a[2][2]);
    if (!(j > 0.0 && dm > 0.0 && min(be.x, min(be.y, be.z)) > -1.0)) {   // inverted: not finite
        for (var i = 0u; i < 6u; i++) { (*mp).stress[i] = -1.0 / max(min(j, real(0.0)), real(0.0)); }
        return;
    }

    // principal trial stresses
    var eps: vec3<real>;
    for (var i = 0u; i < 3u; i++) { eps[i] = pl_half_log1p(be[i]); }
    let tr = eps.x + eps.y + eps.z;
    let s = 2.0 * G * (eps - vec3<real>(tr / 3.0));
    let q = sqrt(1.5 * dot(s, s));
    let d = pl_return(e, q, z[6], PL_RISE, 3.0 * G);
    var theta = real(1.0);
    var c_n = real(0.0);
    if (d.x > 0.0) {
        theta = 1.0 - 3.0 * G * d.x / q;
        c_n = 3.0 * G * (3.0 * G / (3.0 * G + d.y) - (1.0 - theta)) / (q * q);
        // C_p^-1 += F^-1 (b_e - trial b_e) F^-T
        let fi = transpose(mat3x3<real>(cross(f[1], f[2]), cross(f[2], f[0]), cross(f[0], f[1])) * (1.0 / j));
        var dcp = mat3x3<real>();
        for (var i = 0u; i < 3u; i++) {
            let v = fi * n[i];
            dcp += pl_outer(v, v) * ((1.0 + be[i]) * pl_expm1(-3.0 * d.x * s[i] / q));
        }
        (*mp).state[0] += dcp[0][0];
        (*mp).state[1] += dcp[1][1];
        (*mp).state[2] += dcp[2][2];
        (*mp).state[3] += dcp[1][0];
        (*mp).state[4] += dcp[2][1];
        (*mp).state[5] += dcp[2][0];
        (*mp).state[6] += d.x;
        PL_STORE_RISE
    }
    let tau = theta * s + vec3<real>(K * tr);

    // back to the axes of the model
    var rows = array<u32, 6>(0u, 1u, 2u, 0u, 1u, 0u);
    var cols = array<u32, 6>(0u, 1u, 2u, 1u, 2u, 2u);
    let ji = 1.0 / j;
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
        if (abs(y) > 0.2) { ratio = (eps[i] - eps[k]) / y; } else { ratio = pl_atanh_ratio(y); }
        let shear = 2.0 * G * theta * (1.0 + be[k]) * ratio / sum - tau[k];
        var row: array<real, 6>;
        for (var l = 0u; l < 3u; l++) {
            var c = K - 2.0 * G * theta / 3.0 - c_n * s[i] * s[l];
            if (l == i) { c += 2.0 * G * theta - 2.0 * tau[i]; }
            for (var t = 0u; t < 6u; t++) { row[t] += c * md[l][t]; }
        }
        for (var r = 0u; r < 6u; r++) {
            for (var t = 0u; t < 6u; t++) {
                (*mp).tangent[6u * r + t] += ji * (md[i][r] * row[t] + shear * mo[i][r] * mo[i][t]);
            }
        }
    }
}
"#;

/// Iterations for the plastic increment. Newton's method needs about five;
/// more only if the increment is many orders of magnitude below the strain.
const MAX_RETURN_ITER: usize = 100;

/// Von Mises plasticity with the given [`FlowStress`]; see the
/// [module docs](self).
///
/// Reads `youngs_modulus`, `poisson_ratio` (elem) and the fields of the flow
/// stress. Writes `equivalent_plastic_strain` and, if the flow stress
/// [heats](FlowStress::heats), `temperature_rise` (elem, averages).
///
/// ```no_run
/// # use prisma::{*, elements::*, materials::*};
/// # fn f(plugins: &mut PluginManager) -> Result<()> {
/// let law = MetalPlasticity::small_strain(IsotropicHardening::linear());
/// plugins.add(Hex8Plugin::from(Hex8::new(law).reduced()))?;                  // "hex8r_mises"
/// let law = MetalPlasticity::finite_strain(JohnsonCook);
/// plugins.add(Hex8Plugin::with_kinematics(UpdatedLagrangian, law)?)?;        // "hex8_ul_johnson_cook"
/// # Ok(()) }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalPlasticity<F> {
    flow: F,
    finite: bool,
}

impl<F: FlowStress> MetalPlasticity<F> {
    /// For [`SmallStrain`](crate::SmallStrain).
    pub fn small_strain(flow: F) -> Self {
        Self {
            flow,
            finite: false,
        }
    }
    /// For [`UpdatedLagrangian`](crate::UpdatedLagrangian). The stress is the
    /// Cauchy stress.
    pub fn finite_strain(flow: F) -> Self {
        Self { flow, finite: true }
    }
    pub fn flow_stress(&self) -> &F {
        &self.flow
    }

    /// Plastic increment for the trial stress `q`, and the slope of the flow
    /// stress there.
    fn return_map(&self, data: &GlobalData, e: usize, q: f64, state: &[f64], g3: f64) -> [f64; 2] {
        let rise = state.get(RISE).copied().unwrap_or(0.0);
        let flow = |dp: f64| self.flow.evaluate(data, e, state[P], dp, rise);
        let f = q - flow(0.0)[0];
        if f.is_nan() || f <= 0.0 {
            return [0.0; 2];
        }
        // Newton's method, kept in the interval that contains the solution
        let (mut lo, mut hi) = (0.0, q / g3);
        let mut x = (f / g3).min(hi);
        let mut h = 0.0;
        for _ in 0..MAX_RETURN_ITER {
            let s = flow(x);
            let r = q - g3 * x - s[0];
            h = s[1];
            if r.abs() <= 8.0 * f64::EPSILON * q {
                break;
            }
            if r > 0.0 {
                lo = x;
            } else {
                hi = x;
            }
            let mut next = x + r / (g3 + h);
            if !(next > lo && next < hi) {
                // p^n rises steeply from zero, where solutions can be tiny
                next = if lo == 0.0 {
                    0.01 * hi
                } else {
                    0.5 * (lo + hi)
                };
            }
            if next == x {
                break;
            }
            x = next;
        }
        [x, h]
    }

    /// Advance `p` and the temperature by the increment `dp` under the stress
    /// `sigma`.
    fn store(&self, data: &GlobalData, e: usize, state: &mut [f64], dp: f64, sigma: f64) {
        state[P] += dp;
        if self.flow.heats() {
            let c = value(data, "density", e) * value(data, "specific_heat", e);
            if c > 0.0 {
                state[RISE] += value(data, "inelastic_heat_fraction", e) * sigma * dp / c;
            }
        }
    }

    fn small(&self, data: &GlobalData, mp: &mut MaterialPoint, g: f64, k: f64) {
        let ee: [f64; 6] = std::array::from_fn(|i| mp.strain[i] - mp.state[i]);
        let tr = ee[0] + ee[1] + ee[2];
        let s: [f64; 6] = std::array::from_fn(|i| match i {
            0..3 => 2.0 * g * (ee[i] - tr / 3.0),
            _ => g * ee[i],
        });
        let square = |r: Range<usize>| s[r].iter().map(|s| s * s).sum::<f64>();
        let q = (1.5 * square(0..3) + 3.0 * square(3..6)).sqrt();
        let [dp, h] = self.return_map(data, mp.elem, q, &mp.state, 3.0 * g);
        let (theta, c_n) = scaling(q, dp, h, 3.0 * g);
        if dp > 0.0 {
            for i in 0..3 {
                mp.state[i] += 1.5 * dp * s[i] / q;
                mp.state[i + 3] += 3.0 * dp * s[i + 3] / q;
            }
            self.store(data, mp.elem, &mut mp.state, dp, theta * q);
        }
        for i in 0..6 {
            mp.stress[i] = theta * s[i] + if i < 3 { k * tr } else { 0.0 };
            for j in 0..6 {
                let mut c = -c_n * s[i] * s[j];
                if i < 3 && j < 3 {
                    c += k - 2.0 * g * theta / 3.0;
                }
                if i == j {
                    c += if i < 3 { 2.0 } else { 1.0 } * g * theta;
                }
                mp.tangent[i][j] = c;
            }
        }
    }

    fn finite(&self, data: &GlobalData, mp: &mut MaterialPoint, g: f64, k: f64) {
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
        let (be, n) = match valid {
            true => eigen_symmetric(&a),
            false => ([-1.0; 3], a),
        };
        if be.iter().any(|&b| b <= -1.0) {
            mp.stress = [f64::NEG_INFINITY; 6]; // inverted
            return;
        }

        // principal trial stresses
        let eps = be.map(|b| 0.5 * b.ln_1p());
        let tr: f64 = eps.iter().sum();
        let s = eps.map(|e| 2.0 * g * (e - tr / 3.0));
        let q = (1.5 * s.iter().map(|s| s * s).sum::<f64>()).sqrt();
        let [dp, h] = self.return_map(data, mp.elem, q, &mp.state, 3.0 * g);
        let (theta, c_n) = scaling(q, dp, h, 3.0 * g);
        if dp > 0.0 {
            // C_p^-1 += F^-1 (b_e - trial b_e) F^-T
            let fi = transpose(&cofactor(&f)).map(|r| r.map(|v| v / j));
            let v: Mat3 = n.map(|n| [0, 1, 2].map(|i| (0..3).map(|k| fi[i][k] * n[k]).sum()));
            let c: [f64; 3] =
                std::array::from_fn(|i| (1.0 + be[i]) * (-3.0 * dp * s[i] / q).exp_m1());
            for (z, (r, t)) in mp.state.iter_mut().zip(PAIRS) {
                *z += (0..3).map(|i| c[i] * v[i][r] * v[i][t]).sum::<f64>();
            }
            self.store(data, mp.elem, &mut mp.state, dp, theta * q);
        }
        let tau = s.map(|s| theta * s + k * tr);

        // back to the axes of the model: n_i n_i, and n_i n_l + n_l n_i for l = i + 1
        let next = |i: usize| (i + 1) % 3;
        let md: [[f64; 6]; 3] = n.map(|n| PAIRS.map(|(r, t)| n[r] * n[t]));
        let mo: [[f64; 6]; 3] = std::array::from_fn(|i| {
            PAIRS.map(|(r, t)| n[i][r] * n[next(i)][t] + n[next(i)][r] * n[i][t])
        });
        for i in 0..3 {
            let l = next(i);
            // (tau_i b_l - tau_l b_i) / (b_i - b_l), also for b_i = b_l
            let sum = 2.0 + be[i] + be[l];
            let y = (be[i] - be[l]) / sum;
            let ratio = if y == 0.0 { 1.0 } else { y.atanh() / y };
            let shear = 2.0 * g * theta * (1.0 + be[l]) * ratio / sum - tau[l];
            let mut row = [0.0; 6];
            for l in 0..3 {
                let mut c = k - 2.0 * g * theta / 3.0 - c_n * s[i] * s[l];
                if l == i {
                    c += 2.0 * g * theta - 2.0 * tau[i];
                }
                (row.iter_mut().zip(&md[l])).for_each(|(r, m)| *r += c * m);
            }
            for r in 0..6 {
                mp.stress[r] += tau[i] * md[i][r] / j;
                for t in 0..6 {
                    mp.tangent[r][t] += (md[i][r] * row[t] + shear * mo[i][r] * mo[i][t]) / j;
                }
            }
        }
    }
}

/// History variables of all flow stresses, and the one of those that heat.
const P: usize = 6;
const RISE: usize = 7;

/// Matrix indices of the Voigt components.
const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)];

/// Factor of the trial deviator `s` in the stress, and of `s s^T` in the tangent.
fn scaling(q: f64, dp: f64, h: f64, g3: f64) -> (f64, f64) {
    if dp > 0.0 {
        let theta = 1.0 - g3 * dp / q;
        (theta, g3 * (g3 / (g3 + h) - (1.0 - theta)) / (q * q))
    } else {
        (1.0, 0.0)
    }
}

impl<F: FlowStress> ConstitutiveLaw for MetalPlasticity<F> {
    fn name(&self) -> &str {
        self.flow.name()
    }
    fn accepts(&self, measure: StrainMeasure) -> bool {
        measure
            == match self.finite {
                false => StrainMeasure::Small,
                true => StrainMeasure::Almansi,
            }
    }
    fn fields(&self) -> Vec<FieldSpec> {
        let mut f = LinearElastic.fields();
        f.extend(self.flow.fields());
        if self.flow.heats() {
            f.extend(
                ["density", "specific_heat", "inelastic_heat_fraction"]
                    .map(|n| FieldSpec::element(n, 1)),
            );
        }
        f
    }
    fn num_state(&self) -> usize {
        if self.flow.heats() { RISE + 1 } else { P + 1 }
    }
    fn averages(&self) -> Vec<(&str, usize)> {
        let mut v = vec![("equivalent_plastic_strain", P)];
        if self.flow.heats() {
            v.push(("temperature_rise", RISE));
        }
        v
    }
    fn wgsl(&self) -> String {
        let law = if self.finite { FINITE_WGSL } else { SMALL_WGSL };
        let (rise, store, heat) = match self.flow.heats() {
            true => (
                "(*mp).state[7]",
                "(*mp).state[7] += pl_heat(e, theta * q * d.x);",
                HEAT_WGSL,
            ),
            false => ("real(0.0)", "", "    return 0.0;"),
        };
        format!(
            "const MAX_RETURN_ITER: u32 = {MAX_RETURN_ITER}u;\n{}{}{}",
            self.flow.wgsl(),
            HELPERS_WGSL.replace("PL_HEAT", heat),
            law.replace("PL_STORE_RISE", store).replace("PL_RISE", rise),
        )
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl<F: FlowStress> CpuConstitutiveLaw for MetalPlasticity<F> {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let em = value(data, "youngs_modulus", mp.elem);
        let nu = value(data, "poisson_ratio", mp.elem);
        let (g, k) = (em / (2.0 * (1.0 + nu)), em / (3.0 * (1.0 - 2.0 * nu)));
        match self.finite {
            false => self.small(data, mp, g, k),
            true => self.finite(data, mp, g, k),
        }
    }
}
