//! CASM, the unified Clay And Sand Model of Yu (1998): [`Casm`], for small strain.
//!
//! A critical state model as [Modified Cam Clay](crate::materials::modified_cam_clay), with two more
//! parameters that give the yield surface its shape. One set of equations then describes clay and sand,
//! normally consolidated or dense. Modified Cam Clay overestimates the strength of strongly overconsolidated clay,
//! and cannot make loose sand lose its strength in undrained shear; this model can do both.
//!
//! # Equations
//!
//! With the mean effective pressure `p`, positive in compression, the von Mises stress `q`, and `eta = q / p`:
//!
//! ```text
//! yield         f = (eta / M)^n + ln(p / pc) / ln(r) = 0
//! flow          d eps_v^p / d eps_q^p = 9 (M - eta) / (9 + 3 M - 2 M eta)          Rowe (1962), or
//!                                     = M (1 - (eta / M)^n) / (m (eta / M)^(n-1))   general
//! hardening     d pc / pc = d eps_v^p / (lambda* - kappa*)
//! elasticity    d p  / p  = d eps_v^e / kappa*,     G = 3 (1 - 2 nu) / (2 (1 + nu)) K,  K = p / kappa*
//! ```
//!
//! * **`n >= 1`, the stress state coefficient,** bends the yield surface: a straight line in the plane of
//!   `eta` and `ln p` for 1, ever closer to a box for large values. Clay has about 1 to 5.
//! * **`r > 1`, the spacing ratio,** is `pc / p` at the critical state. Modified Cam Clay has 2 there and the
//!   original one 2.718. Clay has about 1.5 to 3, sand far more.
//! * **Special cases:** `n = 1`, `r = e` is the yield surface of the original Cam Clay, and with
//!   [`CasmFlow::General`] and `m = 1` also its flow rule. `r = 2` with `n` of about 1.5 to 2 is close to
//!   Modified Cam Clay.
//! * **`lambda*`, `kappa*`** as in [Modified Cam Clay](crate::materials::modified_cam_clay): the slopes over `1 + e0`.
//! * **State parameter:** the void ratio less that at the critical state for the same pressure. It is
//!   `xi_R = (lambda - kappa) ln(r)` for normally consolidated soil, and
//!   `xi = xi_R - (lambda - kappa) ln(pc / p)` for others without shear stress; negative is dense. Sand is described by
//!   it rather than by an overconsolidation ratio: [`CasmParameters::ocr_for_state`].
//! * **The third invariant** plays no part: `M` and the flow are those of triaxial compression everywhere. That
//!   overestimates the friction angle in extension and in plane strain.
//!
//! # Flow rule and K0
//!
//! The two flow rules share the yield surface, the critical state and the undrained stress path; the strains
//! differ, and so does what a finite element model can do with them.
//!
//! * **The general one** (Yu 2006), the default. Its `m` follows from the ratio `K0` of the horizontal to the vertical
//!   pressure in normally consolidated soil that is loaded without strain sideways, as in the ground or in
//!   the oedometer: [`CasmFlow::K0`]. [`CasmParameters::new`] takes `1 - sin(phi)`.
//! * **That of Rowe,** of the original model. It lets soil shear even without shear stress: for `eta = 0` the ratio is
//!   `3 M / (3 + M)`, not infinite. The yield surface has a tip there, where any smaller shear strain goes
//!   with the plastic volume, and the shear stress is zero. For usual parameters this gives **`K0 = 1`** in the oedometer.
//!   Far below the critical state, `eta < M / 2` or so, the equations also lose their ellipticity: a uniform deformation
//!   is then one of many solutions, and a mesh finds others or none. **Use it for overconsolidated or dense soil**,
//!   which yields closer to the critical state. For `eta > 3`, where a pressure in triaxial compression would be
//!   negative, its ratio is kept at the limit, -3.
//!
//! # Stress update
//!
//! Backward Euler for the flow rule. The volumetric laws are integrated exactly, and the shear modulus is that
//! of the secant bulk modulus of the increment (Borja and Lee, 1990). So the stress path in undrained
//! shear and compression at a constant ratio of the stresses do not depend on the size of the increments.
//!
//! The unknown is `z = eta / M`. The yield condition and the volumetric laws give the plastic volume, all pressures and
//! the plastic shear strain in closed form for it, and what is left is the flow rule, one scalar equation. The
//! solution is always between the critical state, `z = 1`, and the elastic stress or the tip of the yield surface.
//! On the dry side, `z > 1`, soil softens; for very large increments there the solution may not be unique.
//!
//! The tangent is the exact derivative of the update, and not symmetric: use GMRES and
//! [`Criterion::Residual`](crate::newton::Criterion::Residual). At the tip soil has no
//! resistance to small shear strains. The tangent, not the stress, then has 0.1 % of the elastic shear stiffness, so
//! that `K` stays regular.
//!
//! **Loose soil in undrained shear** softens after a peak of `q`. Like every local law that softens it then
//! has no unique solution in a mesh: the deformation concentrates, and runs with very loose sand stop soon after the peak.
//!
//! # Initial stress
//!
//! **Required**, with [`CasmParameters::set_initial_stress`], as for
//! [Modified Cam Clay](crate::materials::modified_cam_clay). The pressure can become small, but never zero or tension.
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
use crate::materials::modified_cam_clay::{CLAY_WGSL, Voigt, dot, exp, secant, split};
use std::ops::Range;

/// The law; see the [module docs](self).
///
/// Reads the element field `casm`, set by [`CasmParameters::apply`]. Writes
/// `preconsolidation_pressure` (elem, average).
///
/// ```no_run
/// # use prisma::{*, elements::*, materials::*};
/// # fn f(data: &mut GlobalData, plugins: &mut PluginManager) -> Result<()> {
/// let soil = Solid::new(Shape::Q8, Casm).reduced()?;
/// plugins.add(SolidPlugin::from(soil.clone()))?;              // "q8r_casm"
/// plugins.setup(data)?;
/// // M, lambda, kappa, e0, n, r
/// let clay = CasmParameters::new(0.9, 0.093, 0.025, 0.6, 4.5, 2.718);
/// let elems = 0..data.num_elements();
/// clay.apply(data, elems.clone())?;
/// // normally consolidated under 100 kPa in all directions
/// clay.set_initial_stress(data, &soil, elems, 1.0, |_| [-100.0, -100.0, -100.0, 0.0, 0.0, 0.0])?;
/// # Ok(()) }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Casm;

/// Flow rule of [`Casm`]; see [Flow rule and K0](self#flow-rule-and-k0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CasmFlow {
    /// The general one with the `m` for which normally consolidated soil keeps this ratio of the
    /// horizontal to the vertical pressure when it is loaded without strain sideways. The elastic strain is
    /// included. Less than 1, and more than the ratio at the critical state.
    K0(f64),
    /// The general one with its coefficient `m > 0`.
    General(f64),
    /// The stress-dilatancy relation of Rowe, as in Yu (1998). Needs `M < 3`.
    Rowe,
}

/// Parameters of [`Casm`]. None has a unit; that of the stress is the one of the initial stress.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CasmParameters {
    /// `M`, the ratio `q / p` at the critical state; see
    /// [`critical_state_ratio`](crate::materials::modified_cam_clay::critical_state_ratio).
    pub m: f64,
    /// Slope of the void ratio over `ln p` in first loading.
    pub lambda: f64,
    /// The same for unloading and reloading, less than `lambda`.
    pub kappa: f64,
    /// Void ratio `e0` of the initial state.
    pub void_ratio: f64,
    /// Poisson's ratio for unloading and reloading.
    pub poisson: f64,
    /// Stress state coefficient, from 1.
    pub n: f64,
    /// Spacing ratio, more than 1.
    pub r: f64,
    /// [`new`](Self::new) sets [`CasmFlow::K0`] with `1 - sin(phi)`.
    pub flow: CasmFlow,
}

/// Number of components of the field `casm`.
const NUM_PARAMETERS: usize = 7;
/// History variable of the preconsolidation pressure.
const PC: usize = 12;
/// Shear stiffness of the tangent at the tip, relative to the elastic one.
const TIP_STIFFNESS: f64 = 1e-3;

impl CasmParameters {
    /// With a Poisson's ratio of 0.3, and the general flow rule for `K0 = 1 - sin(phi)` (Jaky), where `phi` is
    /// the friction angle at the critical state.
    pub fn new(m: f64, lambda: f64, kappa: f64, void_ratio: f64, n: f64, r: f64) -> Self {
        Self {
            m,
            lambda,
            kappa,
            void_ratio,
            poisson: 0.3,
            n,
            r,
            flow: CasmFlow::K0(1.0 - 3.0 * m / (6.0 + m)),
        }
    }

    /// Coefficient `m` of the general flow rule, also of that for a `K0`. `None` for that of Rowe.
    pub fn flow_coefficient(&self) -> Result<Option<f64>> {
        Ok(match self.flow {
            CasmFlow::Rowe => None,
            _ => Some(self.point()?.flow),
        })
    }

    /// `m` for a `K0`, from the constants of the law.
    fn fit(&self, k0: f64, c: &Point) -> Result<f64> {
        let eta = 3.0 * (1.0 - k0) / (1.0 + 2.0 * k0);
        let z = eta / self.m;
        // shear strain of the flow for the plastic volume lambda* - kappa*, for d ln(p) = 1
        let shear = 2.0 / 3.0 * (c.hardening + c.kappa) - eta * c.kappa / (3.0 * c.ratio);
        if !(k0 > 0.0 && z > 0.0 && z < 1.0 && shear > 0.0) {
            return Err(Error::Mesh(format!(
                "CASM: no flow rule gives K0 = {k0}; it has to be less than 1 and more than {:.4}, \
                 that of the critical state",
                ((3.0 - self.m) / (3.0 + 2.0 * self.m)).max(0.0)
            )));
        }
        Ok(self.m * (1.0 - z.powf(self.n)) / z.powf(self.n - 1.0) * shear / c.hardening)
    }

    /// Set the field `casm` of `elems`. Fails if the parameters make no sense.
    pub fn apply(&self, data: &mut GlobalData, elems: Range<usize>) -> Result<()> {
        let p = self.point()?;
        let f = data.field_mut("casm")?;
        elems.for_each(|e| {
            f.entity_mut(e).copy_from_slice(&[
                p.m,
                p.hardening,
                p.kappa,
                p.ratio,
                p.n,
                p.ln_r,
                p.flow,
            ])
        });
        Ok(())
    }

    /// The preconsolidation pressure for which the pressure `p` and the von Mises stress `q` are
    /// on the yield surface.
    pub fn yield_size(&self, p: f64, q: f64) -> f64 {
        p * self.r.powf((q / (self.m * p)).powf(self.n))
    }

    /// State parameter of normally consolidated soil, `(lambda - kappa) ln(r)`, the largest one.
    pub fn reference_state(&self) -> f64 {
        (self.lambda - self.kappa) * self.r.ln()
    }

    /// The `ocr` for [`set_initial_stress`](Self::set_initial_stress) that gives soil under the pressure
    /// `p` and the von Mises stress `q` the state parameter `xi`, the void ratio less that at the critical state
    /// for the same `p`. Less than 1 if there is no such state: `xi` is at most
    /// [`reference_state`](Self::reference_state), and less with shear stress.
    pub fn ocr_for_state(&self, xi: f64, p: f64, q: f64) -> f64 {
        self.r * p * (-xi / (self.lambda - self.kappa)).exp() / self.yield_size(p, q)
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
            return Err(Error::Mesh(format!("CASM: ocr = {ocr} < 1")));
        }
        let name = ElementKernel::name(element).to_string();
        for e in elems {
            let mut states = Vec::new();
            for x in element.integration_points(data, e) {
                let s = stress(x);
                let (p, dev) = split(&s);
                if !(p > 0.0 && s.iter().all(|s| s.is_finite())) {
                    return Err(Error::Mesh(format!(
                        "CASM: the initial stress {s:?} at {x:?} is not a pressure"
                    )));
                }
                let pc = ocr * self.yield_size(p, (1.5 * dot(&dev, &dev)).sqrt());
                if !pc.is_finite() {
                    return Err(Error::Mesh(format!(
                        "CASM: the initial stress {s:?} at {x:?} is too far above the critical state"
                    )));
                }
                states.extend(s);
                states.extend([0.0; 6]);
                states.push(pc);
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
        let flow = match self.flow {
            CasmFlow::Rowe => 0.0,
            CasmFlow::General(m) | CasmFlow::K0(m) => m,
        };
        let valid = self.m > 0.0
            && self.kappa > 0.0
            && self.lambda > self.kappa
            && self.void_ratio > 0.0
            && self.n >= 1.0
            && self.r > 1.0
            && [self.m, self.lambda, self.void_ratio, self.n, self.r, flow]
                .iter()
                .all(|v| v.is_finite())
            && (0.0..0.5).contains(&nu)
            && match self.flow {
                CasmFlow::Rowe => self.m < 3.0,
                CasmFlow::General(m) | CasmFlow::K0(m) => m > 0.0,
            };
        if !valid {
            return Err(Error::Mesh(format!(
                "CASM needs m > 0, lambda > kappa > 0, void_ratio > 0, 0 <= poisson < 0.5, n >= 1, r > 1, \
                 m < 3 for the flow rule of Rowe, and a positive number for the others: {self:?}"
            )));
        }
        let volume = 1.0 + self.void_ratio;
        let mut point = Point {
            m: self.m,
            hardening: (self.lambda - self.kappa) / volume,
            kappa: self.kappa / volume,
            ratio: 1.5 * (1.0 - 2.0 * nu) / (1.0 + nu),
            n: self.n,
            ln_r: self.r.ln(),
            flow,
        };
        if let CasmFlow::K0(k0) = self.flow {
            point.flow = self.fit(k0, &point)?;
        }
        Ok(point)
    }
}

const WGSL: &str = r#"
struct CsPoint { m: real, hardening: real, kappa: real, ratio: real, n: real, ln_r: real, flow: real, }
struct CsFlow { v: real, v_z: real, q: real, q_z: real, }

fn cs_pow(x: real, a: real) -> real {
    if (a == 0.0) { return real(1.0); }
    if (!(x > 0.0)) { return real(0.0); }
    return pl_pow(x, a);
}
// Plastic volume and shear strain, up to a common factor, and their derivatives by z = eta / M
fn cs_flow(c: CsPoint, z: real) -> CsFlow {
    if (c.flow > 0.0) {
        let zn = cs_pow(z, c.n - 1.0);
        var q_z = real(0.0);
        if (c.n > 1.0) { q_z = c.flow * (c.n - 1.0) * zn / z; }
        return CsFlow(c.m * (1.0 - z * zn), -c.m * c.n * zn, c.flow * zn, q_z);
    }
    if (c.m * z < 3.0) {
        return CsFlow(9.0 * c.m * (1.0 - z), -9.0 * c.m, 9.0 + 3.0 * c.m - 2.0 * c.m * c.m * z,
                      -2.0 * c.m * c.m);
    }
    return CsFlow(9.0 * (c.m - 3.0), real(0.0), 9.0 - 3.0 * c.m, real(0.0));
}

fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let el = (*mp).elem;
    let c = CsPoint(casm_get(el, 0u), casm_get(el, 1u), casm_get(el, 2u), casm_get(el, 3u),
                    casm_get(el, 4u), casm_get(el, 5u), casm_get(el, 6u));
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
    if (!(p0 > 0.0 && pc0 > 0.0 && c.m > 0.0)) {
        for (var i = 0u; i < 6u; i++) { (*mp).stress[i] = -1.0 / max(min(p0, real(0.0)), real(0.0)); }
        return;
    }

    // plastic volume theta = tip + span z^n on the yield surface
    let share = c.hardening / (c.hardening + c.kappa);
    let l0 = pl_log(pc0 / p0);
    let tip = share * (a - c.kappa * l0);
    let span = share * c.kappa * c.ln_r;
    let y0 = (l0 - a / c.kappa) / c.ln_r;           // (eta / M)^n on it without flow
    let z0 = cs_pow(y0, 1.0 / c.n);

    var z = real(0.0); var lo = real(0.0); var hi = real(1.0);
    var theta = real(0.0);
    var p: real; var G: real; var Gx: real; var qt: real; var W: real; var q: real;
    var T = real(0.0); var ev = real(0.0); var fz = real(1.0);
    var w: CsFlow;
    var s: array<real, 6>;                          // elastic deviator
    // 0: elastic, 1: on the yield surface, 2: at its tip
    var part = 0u;
    var last = false;
    for (var i = 0u; i < 82u; i++) {
        // pass 0 without flow, pass 1 at the tip, then the iteration for z
        if (i == 1u) { theta = tip; }
        if (i > 1u) { theta = tip + span * cs_pow(z, c.n); }
        let x = (a - theta) / c.kappa;
        let h = cc_secant(x);
        p = p0 * cc_exp(x);
        G = c.ratio * p0 / c.kappa * h.x;
        Gx = c.ratio * p0 / (c.kappa * c.kappa) * h.y;
        for (var j = 0u; j < 6u; j++) { s[j] = s0[j] + 2.0 * G * d[j]; }
        qt = sqrt(1.5 * cc_dot(&s, &s));
        if (i == 0u) {
            if (y0 >= 0.0 && qt <= c.m * p * z0) { break; }
            if (y0 > 0.0) {                         // the tip is out of reach
                part = 1u;
                lo = min(z0, real(1.0));
                hi = max(z0, real(1.0));
                z = 0.5 * (lo + hi);
                i = 1u;
            }
            continue;
        }
        if (i == 1u) {
            var v = 9.0 * c.m; var g = 9.0 + 3.0 * c.m;
            if (c.flow > 0.0) { v = c.m; g = select(real(0.0), c.flow, c.n == 1.0); }
            if (qt / (3.0 * G) * v <= theta * g) { part = 2u; break; }
            part = 1u;
            z = real(0.5);
            continue;
        }
        q = c.m * z * p;
        w = cs_flow(c, z);
        let eq = (qt - q) / (3.0 * G);
        let f = eq * w.v - theta * w.q;
        T = span * c.n * cs_pow(z, c.n - 1.0);
        W = 3.0 * cc_dot(&s, &d) / qt;
        ev = (W * Gx - q / c.kappa - 3.0 * eq * Gx) / (3.0 * G);
        fz = -w.v * (ev * T + c.m * p / (3.0 * G)) + eq * w.v_z - w.q * T - theta * w.q_z;
        if (last) { break; }
        if (f > 0.0) { lo = z; } else { hi = z; }
        var next = z - f / fz;
        if (!(next >= lo && next <= hi) || i % 8u == 7u) { next = 0.5 * (lo + hi); }
        last = abs(next - z) <= 4.0 * REAL_EPSILON * next || i == 80u;
        z = next;
    }

    // derivatives of theta and z by the volume lost, and by b = 3 G (s : d eps) / qt
    var ta = real(0.0); var tb = real(0.0); var za = real(0.0); var zb = real(0.0);
    var scale = real(1.0);                          // q / qt
    var shear = real(1.0);                          // tangent shear stiffness over G
    if (part == 1u) {
        za = -(w.v * ev * (1.0 - share) - w.q * share) / fz;
        zb = -w.v / (3.0 * G) / fz;
        ta = share + T * za;
        tb = T * zb;
        scale = q / qt;
        shear = scale;
    }
    if (part == 2u) { ta = share; scale = real(0.0); shear = real(1e-3); }
    for (var i = 0u; i < 6u; i++) {
        let mi = select(real(0.0), real(1.0), i < 3u);
        (*mp).stress[i] = scale * s[i] - p * mi;
        for (var j = 0u; j < 6u; j++) {
            let mj = select(real(0.0), real(1.0), j < 3u);
            var b = real(0.0);
            if (part == 1u) { b = 3.0 * G * s[j] / qt; }
            let volume = -(1.0 - ta) * mj - tb * b; // d (a - theta)
            var t = (2.0 * scale * Gx * d[i] - mi * p / c.kappa) * volume
                    - 2.0 * G * shear * mi * mj / 3.0;
            if (part == 1u) {
                let dz = -za * mj + zb * b;
                let dq = c.m * p * dz + q / c.kappa * volume;
                t += s[i] / qt * (dq - scale * (W * Gx * volume + b));
            }
            if (i == j) { t += select(G * shear, 2.0 * G * shear, i < 3u); }
            (*mp).tangent[6u * i + j] = t;
        }
    }
    for (var i = 0u; i < 6u; i++) {
        (*mp).state[i] = (*mp).stress[i];
        (*mp).state[6u + i] = (*mp).strain[i];
    }
    (*mp).state[12] = pc0 * cc_exp(theta / c.hardening);
}
"#;

/// Constants of the law.
#[derive(Clone, Copy, Debug)]
struct Point {
    m: f64,
    /// `lambda* - kappa*`
    hardening: f64,
    /// `kappa*`
    kappa: f64,
    /// Shear over bulk modulus.
    ratio: f64,
    n: f64,
    ln_r: f64,
    /// Coefficient of the general flow rule, 0 for that of Rowe.
    flow: f64,
}

/// Plastic volume and shear strain, up to a common factor, and their derivatives by `z`.
struct Flow {
    v: f64,
    v_z: f64,
    q: f64,
    q_z: f64,
}

/// The increment without its flow.
struct Start {
    p0: f64,
    /// Deviator at the start.
    s0: Voigt,
    /// Volume lost and deviatoric strain.
    a: f64,
    d: Voigt,
}

/// The state for a plastic volume, elastic but for that.
struct Trial {
    p: f64,
    /// Shear modulus and its derivative by the elastic volume.
    g: f64,
    g_x: f64,
    /// Deviator and von Mises stress without plastic shear.
    s: Voigt,
    q: f64,
}

/// How the increment ends.
enum End {
    Elastic,
    /// On the yield surface at `z`: derivatives of the plastic volume and of `z` by the volume lost and by the
    /// elastic change of `q`, and `d q / d g` of the trial.
    Surface {
        z: f64,
        theta_a: f64,
        theta_b: f64,
        z_a: f64,
        z_b: f64,
        w: f64,
    },
    /// Without shear stress, at `p = pc`.
    Tip,
}

impl Point {
    /// For `z = eta / M`.
    fn flow(&self, z: f64) -> Flow {
        let Self { m, n, flow, .. } = *self;
        if flow > 0.0 {
            let zn = z.powf(n - 1.0);
            return Flow {
                v: m * (1.0 - z * zn),
                v_z: -m * n * zn,
                q: flow * zn,
                q_z: if n > 1.0 {
                    flow * (n - 1.0) * zn / z
                } else {
                    0.0
                },
            };
        }
        if m * z < 3.0 {
            return Flow {
                v: 9.0 * m * (1.0 - z),
                v_z: -9.0 * m,
                q: 9.0 + 3.0 * m - 2.0 * m * m * z,
                q_z: -2.0 * m * m,
            };
        }
        Flow {
            v: 9.0 * (m - 3.0),
            v_z: 0.0,
            q: 9.0 - 3.0 * m,
            q_z: 0.0,
        }
    }

    fn trial(&self, i: &Start, theta: f64) -> Trial {
        let x = (i.a - theta) / self.kappa;
        let (h, dh) = secant(x);
        let g = self.ratio * i.p0 / self.kappa * h;
        let s = std::array::from_fn(|c| i.s0[c] + 2.0 * g * i.d[c]);
        Trial {
            p: i.p0 * exp(x),
            g,
            g_x: self.ratio * i.p0 / (self.kappa * self.kappa) * dh,
            s,
            q: (1.5 * dot(&s, &s)).sqrt(),
        }
    }

    /// The plastic volume, the state for it, and how the increment ends.
    fn update(&self, i: &Start, pc0: f64) -> (f64, Trial, End) {
        let Self { m, n, kappa, .. } = *self;
        // On the yield surface the plastic volume is tip + span z^n
        let share = self.hardening / (self.hardening + kappa);
        let l0 = (pc0 / i.p0).ln();
        let tip = share * (i.a - kappa * l0);
        let span = share * kappa * self.ln_r;
        let y0 = (l0 - i.a / kappa) / self.ln_r; // (eta / M)^n on it without flow
        let z0 = y0.max(0.0).powf(1.0 / n);

        let t = self.trial(i, 0.0);
        if y0 >= 0.0 && t.q <= m * t.p * z0 {
            return (0.0, t, End::Elastic);
        }
        let (mut lo, mut hi) = (z0.min(1.0), z0.max(1.0));
        if y0 <= 0.0 {
            let t = self.trial(i, tip);
            let (v, q) = match self.flow > 0.0 {
                true => (m, if n == 1.0 { self.flow } else { 0.0 }),
                false => (9.0 * m, 9.0 + 3.0 * m),
            };
            if t.q / (3.0 * t.g) * v <= tip * q {
                return (tip, t, End::Tip);
            }
        }
        // The flow rule is positive at lo and negative at hi.
        let mut z = 0.5 * (lo + hi);
        let mut last = false;
        for k in 2.. {
            let theta = tip + span * z.powf(n);
            let t = self.trial(i, theta);
            let (q, w) = (m * z * t.p, self.flow(z));
            let g3 = 3.0 * t.g;
            let eq = (t.q - q) / g3; // plastic shear strain
            let f = eq * w.v - theta * w.q;
            let by_z = span * n * z.powf(n - 1.0);
            let by_g = 3.0 * dot(&t.s, &i.d) / t.q;
            // d eq by the elastic volume
            let ev = (by_g * t.g_x - q / kappa - 3.0 * eq * t.g_x) / g3;
            let fz = -w.v * (ev * by_z + m * t.p / g3) + eq * w.v_z - w.q * by_z - theta * w.q_z;
            if last {
                let z_a = -(w.v * ev * (1.0 - share) - w.q * share) / fz;
                let z_b = -w.v / g3 / fz;
                let end = End::Surface {
                    z,
                    theta_a: share + by_z * z_a,
                    theta_b: by_z * z_b,
                    z_a,
                    z_b,
                    w: by_g,
                };
                return (theta, t, end);
            }
            if f > 0.0 {
                lo = z
            } else {
                hi = z
            }
            let mut next = z - f / fz;
            if !(next >= lo && next <= hi) || k % 8 == 7 {
                next = 0.5 * (lo + hi);
            }
            last = (next - z).abs() <= 4.0 * f64::EPSILON * next || k >= 80;
            z = next;
        }
        unreachable!("the loop ends after 80 passes")
    }
}

impl ConstitutiveLaw for Casm {
    fn name(&self) -> &str {
        "casm"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![FieldSpec::element("casm", NUM_PARAMETERS)]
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

impl CpuConstitutiveLaw for Casm {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let field = data.field("casm").expect("registered by the law");
        let &[m, hardening, kappa, ratio, n, ln_r, flow] = field.entity(mp.elem) else {
            unreachable!("the field has {NUM_PARAMETERS} components")
        };
        let point = Point {
            m,
            hardening,
            kappa,
            ratio,
            n,
            ln_r,
            flow,
        };
        let old: Voigt = std::array::from_fn(|i| mp.state[i]);
        let (p0, s0) = split(&old);
        let pc0 = mp.state[PC];
        // strain of the increment with tensor shear: the volume lost, and the deviator
        let de: Voigt = std::array::from_fn(|i| {
            (mp.strain[i] - mp.state[6 + i]) * if i < 3 { 1.0 } else { 0.5 }
        });
        let (third, d) = split(&de);
        if !(p0 > 0.0 && pc0 > 0.0 && m > 0.0 && de.iter().all(|e| e.is_finite())) {
            mp.stress = [f64::NEG_INFINITY; 6];
            return;
        }
        let a = 3.0 * third;
        let (theta, t, end) = point.update(&Start { p0, s0, a, d }, pc0);

        // q over that of the trial, tangent shear stiffness over G, and d theta by the volume lost
        let (scale, shear, theta_a) = match end {
            End::Elastic => (1.0, 1.0, 0.0),
            End::Surface { z, theta_a, .. } => {
                let scale = m * z * t.p / t.q;
                (scale, scale, theta_a)
            }
            End::Tip => (0.0, TIP_STIFFNESS, hardening / (hardening + kappa)),
        };
        let shear = 2.0 * t.g * shear;
        let unit = |i: usize| f64::from(i < 3);
        for i in 0..6 {
            mp.stress[i] = scale * t.s[i] - t.p * unit(i);
            for j in 0..6 {
                let mut volume = -(1.0 - theta_a) * unit(j); // d (a - theta)
                let mut radial = 0.0;
                if let End::Surface {
                    theta_b,
                    z_a,
                    z_b,
                    w,
                    ..
                } = end
                {
                    let b = 3.0 * t.g * t.s[j] / t.q;
                    volume -= theta_b * b;
                    let dz = -z_a * unit(j) + z_b * b;
                    let dq = m * t.p * dz + scale * t.q / kappa * volume;
                    radial = t.s[i] / t.q * (dq - scale * (w * t.g_x * volume + b));
                }
                mp.tangent[i][j] = (2.0 * scale * t.g_x * d[i] - unit(i) * t.p / kappa) * volume
                    + radial
                    - shear * unit(i) * unit(j) / 3.0;
            }
            mp.tangent[i][i] += if i < 3 { shear } else { 0.5 * shear };
        }
        mp.state[..6].copy_from_slice(&mp.stress);
        mp.state[6..12].copy_from_slice(&mp.strain);
        mp.state[PC] = pc0 * exp(theta / hardening);
    }
}
