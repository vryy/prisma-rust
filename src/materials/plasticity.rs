//! Metal plasticity: von Mises yield surface, associated flow, isotropic
//! hardening, in small and in finite strain.
//!
//! [`MetalPlasticity`] does the stress update for any [`FlowStress`], the law
//! for the size `sigma_y` of the yield surface:
//!
//! | flow stress | | kernel |
//! |---|---|---|
//! | [`IsotropicHardening`] | classical von Mises plasticity: linear, or a table `sigma_y(p)` | `h8_mises`, `h8_ul_mises` |
//! | [`JohnsonCook`] | `(A + B p^n) (1 + C ln(p' / rate0)) (1 - T*^m)` | `h8_johnson_cook`, `h8_ul_johnson_cook` |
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
//! # Heat
//!
//! Here the elastic constants do not depend on the temperature, and heat stays where it
//! arises. [`ThermalPlasticity`](super::ThermalPlasticity) adds a stiffness that depends on
//! the temperature, thermal expansion and, with [`crate::heat`], conduction.
//!
//! # Locking
//!
//! Plastic flow keeps the volume, so fully integrated linear elements lock as they
//! do near incompressibility. Prefer reduced integration (`Hex8::reduced`,
//! `Solid::reduced` for Q8 and H20), or `Solid::mean_dilatation` for Q4 and H8. Incompatible modes do not lock either, but their
//! local iteration can fail where the strain concentrates.

use crate::constitutive::{ConstitutiveLaw, CpuConstitutiveLaw, MaterialPoint};
use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kinematics::StrainMeasure;
use crate::materials::LinearElastic;
use crate::materials::log_strain::{LOG_STRAIN_WGSL, LogStrain, MATH_WGSL};
use crate::tensor::{EIGEN_WGSL, mat3};
use std::ops::Range;

/// Yield stress as a function of the plastic strain, its rate and the
/// temperature.
pub trait FlowStress: Send + Sync {
    /// End of the kernel name, e.g. `h8_<name>`.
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

pub(super) fn value(data: &GlobalData, name: &str, e: usize) -> f64 {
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
    pub const fn linear() -> Self {
        Self { points: 1 }
    }
    /// Curves with up to `points` points, set with [`set_curve`](Self::set_curve).
    /// All elements of a model must use the same number. Panics if it is zero.
    pub const fn table(points: usize) -> Self {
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
    let E = PL_YOUNG;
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
        if (i < 3u) { (*mp).stress[i] += K * PL_VOLUME; }
        for (var j = 0u; j < 6u; j++) {
            var c = -c_n * s[i] * s[j];
            if (i < 3u && j < 3u) { c += K - 2.0 * G * theta / 3.0; }
            if (i == j) { c += select(real(2.0), real(1.0), i >= 3u) * G * theta; }
            (*mp).tangent[6u * i + j] = c;
        }
    }
}
"#;

const FINITE_WGSL: &str = r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let e = (*mp).elem;
    let E = PL_YOUNG;
    let nu = poisson_ratio_get(e, 0u);
    let G = E / (2.0 * (1.0 + nu));
    let K = E / (3.0 * (1.0 - 2.0 * nu));
    let t = ls_trial(mp);
    if (!t.valid) { return; }

    // principal trial stresses
    let tr = t.eps.x + t.eps.y + t.eps.z;
    let s = 2.0 * G * (t.eps - vec3<real>(tr / 3.0));
    let q = sqrt(1.5 * dot(s, s));
    let d = pl_return(e, q, (*mp).state[6], PL_RISE, 3.0 * G);
    var theta = real(1.0);
    var c_n = real(0.0);
    if (d.x > 0.0) {
        theta = 1.0 - 3.0 * G * d.x / q;
        c_n = 3.0 * G * (3.0 * G / (3.0 * G + d.y) - (1.0 - theta)) / (q * q);
        ls_flow(mp, t, s * (1.5 * d.x / q));
        (*mp).state[6] += d.x;
        PL_STORE_RISE
    }
    var c: mat3x3<real>;
    for (var l = 0u; l < 3u; l++) {
        c[l] = vec3<real>(K - 2.0 * G * theta / 3.0) - s * (c_n * s[l]);
        c[l][l] += 2.0 * G * theta;
    }
    ls_output(mp, t, theta * s + vec3<real>(K * PL_VOLUME), c, vec3<real>(G * theta));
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
/// plugins.add(Hex8Plugin::from(Hex8::new(law).reduced()))?;                  // "h8r_mises"
/// let law = MetalPlasticity::finite_strain(JohnsonCook);
/// plugins.add(Hex8Plugin::with_kinematics(UpdatedLagrangian, law)?)?;        // "h8_ul_johnson_cook"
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
    fn return_map(
        &self,
        data: &GlobalData,
        e: usize,
        q: f64,
        (state, work): (&[f64], bool),
        g3: f64,
    ) -> [f64; 2] {
        let rise = match work {
            true => 0.0,
            false => state.get(RISE).copied().unwrap_or(0.0),
        };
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

    /// Advance `p` and the temperature, or the plastic work, by the increment `dp` under the
    /// stress `sigma`.
    fn store(
        &self,
        data: &GlobalData,
        e: usize,
        (state, work): (&mut [f64], bool),
        dp: f64,
        sigma: f64,
    ) {
        state[P] += dp;
        if work {
            state[RISE] += sigma * dp;
        } else if self.flow.heats() {
            let c = value(data, "density", e) * value(data, "specific_heat", e);
            if c > 0.0 {
                state[RISE] += value(data, "inelastic_heat_fraction", e) * sigma * dp / c;
            }
        }
    }

    /// Stress, tangent and history of a point with these elastic constants.
    pub(super) fn update(&self, data: &GlobalData, mp: &mut MaterialPoint, elastic: Elastic) {
        match self.finite {
            false => self.small(data, mp, elastic),
            true => self.finite(data, mp, elastic),
        }
    }

    /// The shader, with these expressions for Young's modulus, the elastic volume strain `tr`,
    /// the rise of the temperature, and the statement that stores the heat.
    pub(super) fn shader(&self, young: &str, volume: &str, rise: &str, store: &str) -> String {
        let law = if self.finite { FINITE_WGSL } else { SMALL_WGSL };
        let heat = match self.flow.heats() {
            true => HEAT_WGSL,
            false => "    return 0.0;",
        };
        format!(
            "const MAX_RETURN_ITER: u32 = {MAX_RETURN_ITER}u;\n{MATH_WGSL}{}{}{}{}",
            self.flow.wgsl(),
            HELPERS_WGSL.replace("PL_HEAT", heat),
            if self.finite {
                format!("{EIGEN_WGSL}{LOG_STRAIN_WGSL}")
            } else {
                String::new()
            },
            (law.replace("PL_STORE_RISE", store).replace("PL_RISE", rise))
                .replace("PL_YOUNG", young)
                .replace("PL_VOLUME", volume),
        )
    }

    fn small(&self, data: &GlobalData, mp: &mut MaterialPoint, elastic: Elastic) {
        let Elastic {
            g,
            k,
            swelling,
            work,
        } = elastic;
        let ee: [f64; 6] = std::array::from_fn(|i| mp.strain[i] - mp.state[i]);
        let tr = ee[0] + ee[1] + ee[2];
        let s: [f64; 6] = std::array::from_fn(|i| match i {
            0..3 => 2.0 * g * (ee[i] - tr / 3.0),
            _ => g * ee[i],
        });
        let square = |r: Range<usize>| s[r].iter().map(|s| s * s).sum::<f64>();
        let q = (1.5 * square(0..3) + 3.0 * square(3..6)).sqrt();
        let [dp, h] = self.return_map(data, mp.elem, q, (&mp.state, work), 3.0 * g);
        let (theta, c_n) = scaling(q, dp, h, 3.0 * g);
        if dp > 0.0 {
            for i in 0..3 {
                mp.state[i] += 1.5 * dp * s[i] / q;
                mp.state[i + 3] += 3.0 * dp * s[i + 3] / q;
            }
            self.store(data, mp.elem, (&mut mp.state, work), dp, theta * q);
        }
        for i in 0..6 {
            mp.stress[i] = theta * s[i] + if i < 3 { k * (tr - swelling) } else { 0.0 };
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

    fn finite(&self, data: &GlobalData, mp: &mut MaterialPoint, elastic: Elastic) {
        let Elastic {
            g,
            k,
            swelling,
            work,
        } = elastic;
        let Some(trial) = LogStrain::trial(mp) else {
            return;
        };
        // principal trial stresses
        let eps = trial.strain;
        let tr: f64 = eps.iter().sum();
        let s = eps.map(|e| 2.0 * g * (e - tr / 3.0));
        let q = (1.5 * s.iter().map(|s| s * s).sum::<f64>()).sqrt();
        let [dp, h] = self.return_map(data, mp.elem, q, (&mp.state, work), 3.0 * g);
        let (theta, c_n) = scaling(q, dp, h, 3.0 * g);
        if dp > 0.0 {
            trial.flow(&mut mp.state, s.map(|s| 1.5 * dp * s / q));
            self.store(data, mp.elem, (&mut mp.state, work), dp, theta * q);
        }
        let tau = s.map(|s| theta * s + k * (tr - swelling));

        let c = mat3(|i, l| {
            let c = k - 2.0 * g * theta / 3.0 - c_n * s[i] * s[l];
            c + if i == l { 2.0 * g * theta } else { 0.0 }
        });
        trial.output(mp, tau, &c, [g * theta; 3]);
    }
}

/// History variables of all flow stresses, and the one of those that heat, or the plastic work
/// in [`ThermalPlasticity`](super::ThermalPlasticity).
pub(super) const P: usize = 6;
pub(super) const RISE: usize = 7;

/// Elastic constants of a point.
pub(super) struct Elastic {
    g: f64,
    k: f64,
    /// Volume strain by thermal expansion, which causes no stress.
    pub swelling: f64,
    /// Store the plastic work in place of the adiabatic rise of the temperature.
    pub work: bool,
}

impl Elastic {
    pub fn new(young: f64, poisson: f64) -> Self {
        Self {
            g: young / (2.0 * (1.0 + poisson)),
            k: young / (3.0 * (1.0 - 2.0 * poisson)),
            swelling: 0.0,
            work: false,
        }
    }
}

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
        let (rise, store) = match self.flow.heats() {
            true => (
                "(*mp).state[7]",
                "(*mp).state[7] += pl_heat(e, theta * q * d.x);",
            ),
            false => ("real(0.0)", ""),
        };
        self.shader("youngs_modulus_get(e, 0u)", "tr", rise, store)
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl<F: FlowStress> CpuConstitutiveLaw for MetalPlasticity<F> {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let em = value(data, "youngs_modulus", mp.elem);
        let nu = value(data, "poisson_ratio", mp.elem);
        self.update(data, mp, Elastic::new(em, nu));
    }
}
