//! Modified Cam Clay, the critical state model of Roscoe and Burland (1968): [`ModifiedCamClay`],
//! for small strain.
//!
//! For normally and lightly overconsolidated clay. Unlike
//! [Mohr-Coulomb](crate::materials::mohr_coulomb) and
//! [hardening soil](crate::materials::hardening_soil) it knows the **critical state**: sheared
//! long enough, soil flows at the friction `q = M p` without changing its volume any more, however
//! dense or loose it was. So it gives a finite undrained strength, contraction of loose and
//! dilation and softening of dense clay, without a dilation angle.
//!
//! # Equations
//!
//! With the mean effective pressure `p`, positive in compression, and the von Mises stress `q`:
//!
//! ```text
//! yield, flow   f = q^2 / M^2 + p (p - pc) = 0,     associated
//! hardening     d pc / pc = d eps_v^p / (lambda* - kappa*)
//! elasticity    d p  / p  = d eps_v^e / kappa*,     G = 3 (1 - 2 nu) / (2 (1 + nu)) K,  K = p / kappa*
//! ```
//!
//! * **Yield surface:** an ellipse through `p = 0` and `p = pc`, the preconsolidation pressure,
//!   which is the only history variable besides the stress. Its top is at the critical state, `p = pc / 2`.
//! * **`lambda* = lambda / (1 + e0)`, `kappa* = kappa / (1 + e0)`** with the slopes `lambda` and
//!   `kappa` of the void ratio over `ln p`, for first loading and for unloading. As strains
//!   are small, the void ratio is `e = e0 - (1 + e0) eps_v`, with the volume lost `eps_v`, and falls on
//!   straight lines over `ln p`.
//! * **The third invariant** plays no part: `M` is the same in compression and extension. That
//!   overestimates the friction angle in extension and in plane strain.
//!
//! # Stress update
//!
//! Backward Euler for the flow rule. The volumetric laws are integrated exactly, and the shear modulus is that
//! of the secant bulk modulus of the increment (Borja and Lee, 1990). As a consequence two results do
//! not depend on the size of the increments: the stress path in undrained shear, and compression
//! at a constant ratio of the stresses, as in the oedometer.
//!
//! The unknown is the plastic multiplier, kept in a bracket. For a given one the plastic
//! volume follows from another scalar equation, which is monotonic. The multiplier stays regular at
//! the critical state, where the plastic volume is zero. On the dry side, `p < pc / 2`, soil
//! softens; for very large increments there the solution may not be unique.
//!
//! The tangent is the exact derivative of the update. It is not symmetric, because the shear
//! modulus depends on the pressure: use GMRES and
//! [`Criterion::Residual`](crate::newton::Criterion::Residual).
//!
//! # Initial stress
//!
//! **Required.** Without pressure this soil has neither stiffness nor strength, so until
//! [`ModifiedCamClayParameters::set_initial_stress`] is called the stress is not finite.
//! Displacements count from that state, and `e0` is its void ratio. The stress has to be in
//! equilibrium with the loads, for example with the residual at zero displacement as
//! `external_force`. The pressure can become small, but never zero or tension.
//!
//! # History variables
//!
//! | | |
//! |---|---|
//! | 0-5 | stress at the end of the last increment |
//! | 6-11 | strain at the end of the last increment |
//! | 12 | `pc`, element average in the field `preconsolidation_pressure` |

use crate::constitutive::{ConstitutiveLaw, CpuConstitutiveLaw, MaterialPoint};
use crate::data::GlobalData;
use crate::elements::Solid;
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::ElementKernel;
use crate::materials::log_strain::MATH_WGSL;
use std::ops::Range;

/// The law; see the [module docs](self).
///
/// Reads the element field `modified_cam_clay`, set by [`ModifiedCamClayParameters::apply`].
/// Writes `preconsolidation_pressure` (elem, average).
///
/// ```no_run
/// # use prisma::{*, elements::*, materials::*};
/// # fn f(data: &mut GlobalData, plugins: &mut PluginManager) -> Result<()> {
/// let soil = Solid::new(Shape::Q8, ModifiedCamClay).reduced()?;
/// plugins.add(SolidPlugin::from(soil.clone()))?;              // "q8r_modified_cam_clay"
/// plugins.setup(data)?;
/// let clay = ModifiedCamClayParameters::new(1.0, 0.2, 0.04, 1.0);
/// let elems = 0..data.num_elements();
/// clay.apply(data, elems.clone())?;
/// // normally consolidated under 100 kPa in all directions
/// clay.set_initial_stress(data, &soil, elems, 1.0, |_| [-100.0, -100.0, -100.0, 0.0, 0.0, 0.0])?;
/// # Ok(()) }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModifiedCamClay;

/// Parameters of [`ModifiedCamClay`]. None has a unit; that of the stress is the one of the
/// initial stress.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModifiedCamClayParameters {
    /// `M`, the ratio `q / p` at the critical state; see [`critical_state_ratio`].
    pub m: f64,
    /// Slope of the void ratio over `ln p` in first loading.
    pub lambda: f64,
    /// The same for unloading and reloading, less than `lambda`.
    pub kappa: f64,
    /// Void ratio `e0` of the initial state.
    pub void_ratio: f64,
    /// Poisson's ratio for unloading and reloading.
    pub poisson: f64,
}

/// `M` for the friction angle at the critical state in triaxial compression, in degrees.
pub fn critical_state_ratio(friction_angle: f64) -> f64 {
    let s = friction_angle.to_radians().sin();
    6.0 * s / (3.0 - s)
}

/// Number of components of the field `modified_cam_clay`.
const NUM_PARAMETERS: usize = 4;
/// History variable of the preconsolidation pressure.
const PC: usize = 12;
/// Beyond this, exponents are cut off. Only wild iterates of Newton's method get there.
const MAX_EXPONENT: f64 = 80.0;

impl ModifiedCamClayParameters {
    /// With a Poisson's ratio of 0.3.
    pub fn new(m: f64, lambda: f64, kappa: f64, void_ratio: f64) -> Self {
        Self {
            m,
            lambda,
            kappa,
            void_ratio,
            poisson: 0.3,
        }
    }

    /// Set the field `modified_cam_clay` of `elems`. Fails if the parameters make no sense.
    pub fn apply(&self, data: &mut GlobalData, elems: Range<usize>) -> Result<()> {
        let p = self.point()?;
        let f = data.field_mut("modified_cam_clay")?;
        elems.for_each(|e| {
            f.entity_mut(e)
                .copy_from_slice(&[p.m2, p.hardening, p.kappa, p.ratio])
        });
        Ok(())
    }

    /// The preconsolidation pressure for which the pressure `p` and the von Mises stress `q` are
    /// on the yield surface.
    pub fn yield_size(&self, p: f64, q: f64) -> f64 {
        p + q * q / (self.m * self.m * p)
    }

    /// Start `elems`, made of `element`, from a stress. `stress` returns it for a position,
    /// Voigt, tension positive; its mean must be a pressure. `ocr >= 1` is the size of the
    /// yield surface, `pc`, relative to that of the one through the present stress
    /// ([`yield_size`](Self::yield_size)); 1 is normally consolidated soil. For equal stresses in all
    /// directions it is the overconsolidation ratio.
    ///
    /// Call this after [`PluginManager::setup`](crate::PluginManager::setup) and before the
    /// GPU assembler is created.
    pub fn set_initial_stress(
        &self,
        data: &mut GlobalData,
        element: &Solid,
        elems: Range<usize>,
        ocr: f64,
        stress: impl Fn([f64; 3]) -> [f64; 6],
    ) -> Result<()> {
        self.point()?;
        if !(ocr >= 1.0 && ocr.is_finite()) {
            return Err(Error::Mesh(format!("modified cam clay: ocr = {ocr} < 1")));
        }
        let name = ElementKernel::name(element).to_string();
        for e in elems {
            let mut states = Vec::new();
            for x in element.integration_points(data, e) {
                let s = stress(x);
                let (p, dev) = split(&s);
                if !(p > 0.0 && s.iter().all(|s| s.is_finite())) {
                    return Err(Error::Mesh(format!(
                        "modified cam clay: the initial stress {s:?} at {x:?} is not a pressure"
                    )));
                }
                states.extend(s);
                states.extend([0.0; 6]);
                states.push(ocr * self.yield_size(p, (1.5 * dot(&dev, &dev)).sqrt()));
            }
            for suffix in ["_state", "_state_old"] {
                let f = data.field_mut(&format!("{name}{suffix}"))?;
                f.entity_mut(e).copy_from_slice(&states);
            }
        }
        Ok(())
    }

    /// Checked constants.
    fn point(&self) -> Result<Point> {
        let nu = self.poisson;
        let valid = self.m > 0.0
            && self.kappa > 0.0
            && self.lambda > self.kappa
            && self.void_ratio > 0.0
            && [self.m, self.lambda, self.void_ratio]
                .iter()
                .all(|v| v.is_finite())
            && (0.0..0.5).contains(&nu);
        if !valid {
            return Err(Error::Mesh(format!(
                "modified cam clay needs m > 0, lambda > kappa > 0, void_ratio > 0 and \
                 0 <= poisson < 0.5: {self:?}"
            )));
        }
        let volume = 1.0 + self.void_ratio;
        Ok(Point {
            m2: self.m * self.m,
            hardening: (self.lambda - self.kappa) / volume,
            kappa: self.kappa / volume,
            ratio: 1.5 * (1.0 - 2.0 * nu) / (1.0 + nu),
        })
    }
}

/// Also for [`casm`](crate::materials::casm). Needs [`MATH_WGSL`].
pub(super) const CLAY_WGSL: &str = r#"
fn cc_exp(x: real) -> real { return pl_exp(min(x, real(80.0))); }
// h = (exp(x) - 1) / x and its derivative
fn cc_secant(x: real) -> vec2<real> {
    if (abs(x) > 1.0) {
        let e = cc_exp(x);
        let h = (e - 1.0) / x;
        return vec2<real>(h, (e - h) / x);
    }
    var h = real(1.0);
    var d = real(0.0);
    for (var i = 20u; i > 1u; i--) {
        d = (h + x * d) / real(i);
        h = 1.0 + x * h / real(i);
    }
    return vec2<real>(h, d);
}
// Double contraction of tensors in Voigt notation with tensor shear
fn cc_dot(a: ptr<function, array<real, 6>>, b: ptr<function, array<real, 6>>) -> real {
    var s = real(0.0);
    for (var i = 0u; i < 3u; i++) { s += (*a)[i] * (*b)[i] + 2.0 * (*a)[3u + i] * (*b)[3u + i]; }
    return s;
}
"#;

const WGSL: &str = r#"
struct CcPoint { m2: real, hardening: real, kappa: real, ratio: real, }

// Plastic volume for the plastic multiplier phi: theta = phi (2 p - pc)
fn cc_volume(c: CcPoint, p0: real, pc0: real, a: real, phi: real) -> real {
    let start = phi * (2.0 * p0 * cc_exp(a / c.kappa) - pc0);
    var lo = min(start, real(0.0));
    var hi = max(start, real(0.0));
    var t = real(0.0);
    for (var i = 0u; i < 60u; i++) {
        let p = p0 * cc_exp((a - t) / c.kappa);
        let pc = pc0 * cc_exp(t / c.hardening);
        let g = t - phi * (2.0 * p - pc);
        if (g < 0.0) { lo = t; } else { hi = t; }
        var next = t - g / (1.0 + phi * (2.0 * p / c.kappa + pc / c.hardening));
        if (!(next >= lo && next <= hi) || i % 16u == 15u) { next = 0.5 * (lo + hi); }
        let done = abs(next - t) <= 2.0 * REAL_EPSILON * abs(next);
        t = next;
        if (done) { break; }
    }
    return t;
}

fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let el = (*mp).elem;
    let c = CcPoint(modified_cam_clay_get(el, 0u), modified_cam_clay_get(el, 1u),
                    modified_cam_clay_get(el, 2u), modified_cam_clay_get(el, 3u));
    // state at the start, volume lost and deviatoric strain of the increment
    var s0: array<real, 6>;
    var d: array<real, 6>;
    for (var i = 0u; i < 6u; i++) {
        s0[i] = (*mp).state[i];
        d[i] = (*mp).strain[i] - (*mp).state[6u + i];
        if (i > 2u) { d[i] *= 0.5; }
    }
    let p0 = -(s0[0] + s0[1] + s0[2]) / 3.0;
    let a = -(d[0] + d[1] + d[2]);
    for (var i = 0u; i < 3u; i++) { s0[i] += p0; d[i] += a / 3.0; }
    let pc0 = (*mp).state[12];
    if (!(p0 > 0.0 && pc0 > 0.0 && c.m2 > 0.0)) {
        for (var i = 0u; i < 6u; i++) { (*mp).stress[i] = -1.0 / max(min(p0, real(0.0)), real(0.0)); }
        return;
    }

    var phi = real(0.0);
    var lo = real(0.0);
    var hi = real(-1.0);
    var theta = real(0.0);
    var p: real; var pc: real; var G: real; var beta: real; var sd: real; var det: real;
    var Kt: real; var Gx: real; var H: real; var D: real; var W: real; var Q: real; var c11: real;
    var s: array<real, 6>;
    var A: array<real, 6>;
    var B: array<real, 6>;
    var last = false;
    // The first pass, with phi = 0, decides whether the soil yields.
    for (var i = 0u; i < 80u; i++) {
        if (i > 0u) { theta = cc_volume(c, p0, pc0, a, phi); }
        let x = (a - theta) / c.kappa;
        let h = cc_secant(x);
        p = p0 * cc_exp(x);
        pc = pc0 * cc_exp(theta / c.hardening);
        G = c.ratio * p0 / c.kappa * h.x;
        beta = 1.0 / (1.0 + 6.0 * G * phi / c.m2);
        for (var j = 0u; j < 6u; j++) {
            s[j] = beta * (s0[j] + 2.0 * G * d[j]);
            A[j] = beta * (2.0 * d[j] - 6.0 * phi / c.m2 * s[j]);
            B[j] = beta * 6.0 * G / c.m2 * s[j];
        }
        let f = 1.5 * cc_dot(&s, &s) / c.m2 + p * (p - pc);
        Kt = p / c.kappa;
        Gx = c.ratio * p0 / (c.kappa * c.kappa) * h.y;
        H = pc / c.hardening;
        D = 2.0 * p - pc;
        W = 3.0 / c.m2 * cc_dot(&s, &A) * Gx + D * Kt;
        Q = 3.0 / c.m2 * cc_dot(&s, &B);
        c11 = 1.0 + phi * (2.0 * Kt + H);
        det = c11 * Q + D * (W + p * H);
        if (last || (i == 0u && !(f > 0.0))) { break; }
        if (f > 0.0) { lo = phi; } else { hi = phi; }
        var next = phi + f * c11 / det;
        if (hi < 0.0) {
            if (!(next > lo && next < 1e3 * (lo + c.m2 / G))) { next = 2.0 * lo + c.m2 / (6.0 * G); }
        } else if (!(next >= lo && next <= hi) || i % 8u == 7u) { next = 0.5 * (lo + hi); }
        last = abs(next - phi) <= 4.0 * REAL_EPSILON * next || i == 78u;
        phi = next;
    }

    // derivatives of theta and phi by the volume lost, and by the strain along s
    var ta = real(0.0); var ts = real(0.0); var fa = real(0.0); var fs = real(0.0);
    if (phi > 0.0) {
        let e = 6.0 * G * beta / c.m2;
        let b = 2.0 * phi * Kt;
        ta = (b * Q + D * W) / det;
        ts = D * e / det;
        fa = (c11 * W - (W + p * H) * b) / det;
        fs = c11 * e / det;
    }
    for (var i = 0u; i < 6u; i++) {
        let mi = select(real(0.0), real(1.0), i < 3u);
        (*mp).stress[i] = s[i] - p * mi;
        for (var j = 0u; j < 6u; j++) {
            let mj = select(real(0.0), real(1.0), j < 3u);
            let volume = -(1.0 - ta) * mj - ts * s[j];      // d (a - theta)
            let flow = -fa * mj + fs * s[j];                // d phi
            var t = (A[i] * Gx - mi * Kt) * volume - B[i] * flow - 2.0 * G * beta * mi * mj / 3.0;
            if (i == j) { t += select(G * beta, 2.0 * G * beta, i < 3u); }
            (*mp).tangent[6u * i + j] = t;
        }
    }
    for (var i = 0u; i < 6u; i++) {
        (*mp).state[i] = (*mp).stress[i];
        (*mp).state[6u + i] = (*mp).strain[i];
    }
    (*mp).state[12] = pc;
}
"#;

pub(super) type Voigt = [f64; 6];

/// Double contraction of two tensors with tensor shear.
pub(super) fn dot(a: &Voigt, b: &Voigt) -> f64 {
    (0..3)
        .map(|i| a[i] * b[i] + 2.0 * a[3 + i] * b[3 + i])
        .sum()
}
/// Minus the mean, and the deviator.
pub(super) fn split(s: &Voigt) -> (f64, Voigt) {
    let p = -(s[0] + s[1] + s[2]) / 3.0;
    (p, [s[0] + p, s[1] + p, s[2] + p, s[3], s[4], s[5]])
}
pub(super) fn exp(x: f64) -> f64 {
    x.min(MAX_EXPONENT).exp()
}
/// `(exp(x) - 1) / x` and its derivative.
pub(super) fn secant(x: f64) -> (f64, f64) {
    if x.abs() > 1.0 {
        let e = exp(x);
        let h = (e - 1.0) / x;
        return (h, (e - h) / x);
    }
    (2..=20).rev().fold((1.0, 0.0), |(h, d), i| {
        let i = f64::from(i);
        (1.0 + x * h / i, (h + x * d) / i)
    })
}

/// Constants of the law.
#[derive(Clone, Copy, Debug)]
struct Point {
    /// `M^2`
    m2: f64,
    /// `lambda* - kappa*`
    hardening: f64,
    /// `kappa*`
    kappa: f64,
    /// Shear over bulk modulus.
    ratio: f64,
}

/// The state for a plastic multiplier `phi`, with what its derivatives need.
struct Trial {
    /// Yield function.
    f: f64,
    p: f64,
    pc: f64,
    s: Voigt,
    /// `G` and its derivative by the elastic volume; `1 / (1 + 6 G phi / M^2)`.
    g: f64,
    g_x: f64,
    beta: f64,
    /// Bulk modulus, `d pc / d theta` and `2 p - pc`.
    k: f64,
    h: f64,
    d: f64,
    /// Derivatives of `s` by the elastic volume, over `g_x`, and by `-phi`.
    a: Voigt,
    b: Voigt,
    /// Coefficients of the linear system for `theta` and `phi`, and its determinant.
    w: f64,
    q: f64,
    c11: f64,
    det: f64,
}

impl Point {
    /// Plastic volume `theta` for the multiplier `phi`: `theta = phi (2 p - pc)`, where the right
    /// side falls with `theta`.
    fn volume(&self, p0: f64, pc0: f64, a: f64, phi: f64) -> f64 {
        let start = phi * (2.0 * p0 * exp(a / self.kappa) - pc0);
        let (mut lo, mut hi, mut t) = (start.min(0.0), start.max(0.0), 0.0f64);
        for i in 0..60 {
            let p = p0 * exp((a - t) / self.kappa);
            let pc = pc0 * exp(t / self.hardening);
            let g = t - phi * (2.0 * p - pc);
            if g < 0.0 {
                lo = t
            } else {
                hi = t
            }
            let mut next = t - g / (1.0 + phi * (2.0 * p / self.kappa + pc / self.hardening));
            if !(next >= lo && next <= hi) || i % 16 == 15 {
                next = 0.5 * (lo + hi);
            }
            let done = (next - t).abs() <= 2.0 * f64::EPSILON * next.abs();
            t = next;
            if done {
                break;
            }
        }
        t
    }

    /// For the pressures `p0`, `pc0` and the deviator `s0` at the start, the volume lost `a` and the
    /// deviatoric strain `d` of the increment.
    fn trial(&self, (p0, pc0): (f64, f64), s0: &Voigt, a: f64, d: &Voigt, phi: f64) -> Trial {
        let theta = match phi > 0.0 {
            true => self.volume(p0, pc0, a, phi),
            false => 0.0,
        };
        let x = (a - theta) / self.kappa;
        let (hx, dhx) = secant(x);
        let (p, pc) = (p0 * exp(x), pc0 * exp(theta / self.hardening));
        let g = self.ratio * p0 / self.kappa * hx;
        let g_x = self.ratio * p0 / (self.kappa * self.kappa) * dhx;
        let beta = 1.0 / (1.0 + 6.0 * g * phi / self.m2);
        let all = |f: &dyn Fn(usize) -> f64| -> Voigt { std::array::from_fn(f) };
        let s = all(&|i| beta * (s0[i] + 2.0 * g * d[i]));
        let by_volume = all(&|i| beta * (2.0 * d[i] - 6.0 * phi / self.m2 * s[i]));
        let by_phi = all(&|i| beta * 6.0 * g / self.m2 * s[i]);
        let (k, h, dp) = (p / self.kappa, pc / self.hardening, 2.0 * p - pc);
        let w = 3.0 / self.m2 * dot(&s, &by_volume) * g_x + dp * k;
        let q = 3.0 / self.m2 * dot(&s, &by_phi);
        let c11 = 1.0 + phi * (2.0 * k + h);
        Trial {
            f: 1.5 * dot(&s, &s) / self.m2 + p * (p - pc),
            p,
            pc,
            s,
            g,
            g_x,
            beta,
            k,
            h,
            d: dp,
            a: by_volume,
            b: by_phi,
            w,
            q,
            c11,
            det: c11 * q + dp * (w + p * h),
        }
    }
}

impl ConstitutiveLaw for ModifiedCamClay {
    fn name(&self) -> &str {
        "modified_cam_clay"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![FieldSpec::element("modified_cam_clay", NUM_PARAMETERS)]
    }
    fn num_state(&self) -> usize {
        PC + 1
    }
    fn averages(&self) -> Vec<(&str, usize)> {
        vec![("preconsolidation_pressure", PC)]
    }
    fn wgsl(&self) -> String {
        format!("{MATH_WGSL}{CLAY_WGSL}{WGSL}")
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl CpuConstitutiveLaw for ModifiedCamClay {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let field = (data.field("modified_cam_clay")).expect("registered by the law");
        let &[m2, hardening, kappa, ratio] = field.entity(mp.elem) else {
            unreachable!("the field has {NUM_PARAMETERS} components")
        };
        let point = Point {
            m2,
            hardening,
            kappa,
            ratio,
        };
        let old: Voigt = std::array::from_fn(|i| mp.state[i]);
        let (p0, s0) = split(&old);
        let pc0 = mp.state[PC];
        // strain of the increment with tensor shear: the volume lost, and the deviator
        let de: Voigt = std::array::from_fn(|i| {
            (mp.strain[i] - mp.state[6 + i]) * if i < 3 { 1.0 } else { 0.5 }
        });
        let (third, d) = split(&de);
        let a = 3.0 * third;
        if !(p0 > 0.0 && pc0 > 0.0 && m2 > 0.0 && de.iter().all(|e| e.is_finite())) {
            mp.stress = [f64::NEG_INFINITY; 6];
            return;
        }

        let (mut phi, mut lo, mut hi) = (0.0, 0.0, f64::INFINITY);
        // The first pass, with phi = 0, decides whether the soil yields.
        let mut t = point.trial((p0, pc0), &s0, a, &d, phi);
        for i in 0..79 {
            if i == 0 && (t.f <= 0.0 || t.f.is_nan()) {
                break;
            }
            if t.f > 0.0 {
                lo = phi
            } else {
                hi = phi
            }
            let mut next = phi + t.f * t.c11 / t.det;
            if hi.is_infinite() {
                if !(next > lo && next < 1e3 * (lo + m2 / t.g)) {
                    next = 2.0 * lo + m2 / (6.0 * t.g);
                }
            } else if !(next >= lo && next <= hi) || i % 8 == 7 {
                next = 0.5 * (lo + hi);
            }
            let done = (next - phi).abs() <= 4.0 * f64::EPSILON * next;
            phi = next;
            t = point.trial((p0, pc0), &s0, a, &d, phi);
            if done {
                break;
            }
        }

        // derivatives of theta and phi by the volume lost, and by the strain along s
        let (ta, ts, fa, fs) = match phi > 0.0 {
            true => {
                let (e, b) = (6.0 * t.g * t.beta / m2, 2.0 * phi * t.k);
                (
                    (b * t.q + t.d * t.w) / t.det,
                    t.d * e / t.det,
                    (t.c11 * t.w - (t.w + t.p * t.h) * b) / t.det,
                    t.c11 * e / t.det,
                )
            }
            false => (0.0, 0.0, 0.0, 0.0),
        };
        let shear = 2.0 * t.g * t.beta;
        let unit = |i: usize| f64::from(i < 3);
        for i in 0..6 {
            mp.stress[i] = t.s[i] - t.p * unit(i);
            for j in 0..6 {
                let volume = -(1.0 - ta) * unit(j) - ts * t.s[j]; // d (a - theta)
                let flow = -fa * unit(j) + fs * t.s[j]; // d phi
                mp.tangent[i][j] = (t.a[i] * t.g_x - unit(i) * t.k) * volume
                    - t.b[i] * flow
                    - shear * unit(i) * unit(j) / 3.0;
            }
            mp.tangent[i][i] += if i < 3 { shear } else { 0.5 * shear };
        }
        mp.state[..6].copy_from_slice(&mp.stress);
        mp.state[6..12].copy_from_slice(&mp.strain);
        mp.state[PC] = t.pc;
    }
}
