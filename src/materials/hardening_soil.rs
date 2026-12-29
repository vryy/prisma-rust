//! Hardening soil: plasticity with a stiffness that depends on the stress, after Schanz,
//! Vermeer and Bonnier (1999): [`HardeningSoil`] for small strain, [`FiniteHardeningSoil`]
//! for [finite strain](#finite-strain).
//!
//! [Mohr-Coulomb](crate::materials::mohr_coulomb) soil is linear elastic until it fails.
//! Real soil yields from the start of loading, is stiffer the deeper it lies, and is
//! several times stiffer when it is unloaded. This law has the same strength (cohesion
//! `c`, friction angle `phi`, dilation angle `psi`) and adds:
//!
//! * **Shear hardening:** in a drained triaxial test the strain follows a hyperbola up to
//!   failure at `qf`, with the secant stiffness `E50` at `qf / 2`.
//! * **Compression hardening:** a cap, which gives the stiffness `Eoed` in the oedometer.
//! * **Unloading and reloading** are elastic, with `Eur` and the Poisson's ratio `nu_ur`.
//! * All three moduli grow with the stress, `E = Eref ((s + a) / (pref + a))^m` with
//!   `a = c cot(phi)`. `s` is the smallest pressure for `E50` and `Eur`, and the largest
//!   for `Eoed`.
//!
//! # Equations
//!
//! With the principal effective pressures shifted by `a`, `x0 <= x1 <= x2`, their mean
//! `x`, the deviatoric (von Mises) stress `qv`, `q = x2 - x0` and
//! `qf = 2 sin(phi) / (1 - sin(phi)) x0`, which is the criterion of Mohr and Coulomb:
//!
//! ```text
//! cone  gamma = 2 q / Ei / (1 - Rf q / qf) - 2 q / Eur,  q <= qf,   Ei = 2 E50 / (2 - Rf)
//! cap   (qv / alpha)^2 + x^2 = (pp + a)^2
//! ```
//!
//! * **History:** `gamma`, the plastic shear strain `eps1 - eps2 - eps3` of the cone, and the
//!   preconsolidation pressure `pp`. Failure is the cone at `q = qf`, where it no longer
//!   grows.
//! * **Flow of the cone** is not associated: plastic volume / `gamma` = `sin(psi_m)`, by
//!   Rowe's relation between the mobilised friction and `psi_m`, which reaches `psi` at
//!   failure. Where Rowe gives contraction, `psi_m = 0`.
//! * **Flow of the cap** is associated, and `pp` grows with its plastic volume,
//!   `d pp = H ((pp + a) / (pref + a))^m d eps_v`.
//! * **`alpha` and `H`** are not entered. [`HardeningSoilParameters::apply`] finds them in
//!   closed form such that at the vertical pressure `pref` a normally consolidated soil has
//!   the tangent stiffness `Eoed` and the ratio `K0` of the pressures in the oedometer.
//!   That is impossible for some combinations, which are rejected.
//!
//! Three things differ from the paper or from other codes. The cap has the von Mises stress,
//! not one that depends on the third invariant; both are the same in triaxial compression.
//! It is shifted by `a`, so that soil without stress has a stiffness. And `psi_m` is Rowe's
//! wherever that is positive, without a further threshold for the mobilised friction.
//!
//! # Stress update
//!
//! Backward Euler in principal stresses, but `Eur` and `psi_m` are those of the start of the
//! increment, so results depend on the increments to first order. The yield
//! conditions hold exactly at the end of each.
//!
//! For a given flow of the cap, the rest is a return to the cone with reduced elastic
//! moduli: to a face, one of two edges or the apex as for Mohr-Coulomb, each with one unknown
//! and a monotonic equation. The flow of the cap is the one unknown of an outer iteration.
//! Both unknowns are kept in brackets, so the update works for increments of any size.
//!
//! The tangent is the exact derivative of the update. It is unsymmetric; for the choice of
//! solver, trouble near failure, locking and points in tension see
//! [Mohr-Coulomb](crate::materials::mohr_coulomb#tangent).
//!
//! Where the two smaller or the two larger principal stresses are equal and the soil yields, as
//! in normally consolidated ground, there is no shear stiffness between these two directions.
//! That is a property of the edges of the cone. In 3-D it can free the modes without
//! strain of the reduced H20.
//!
//! # Finite strain
//!
//! [`FiniteHardeningSoil`] splits the deformation gradient, `F = F_e F_p`, and relates the
//! Kirchhoff stress to the logarithmic elastic strain, as
//! [Mohr-Coulomb](crate::materials::mohr_coulomb#finite-strain) does. The update above is made
//! in the principal axes of the trial state.
//!
//! * **Cauchy stress** is what the yield conditions, `pp` and the stiffness refer to.
//! * **Stiffness.** That of an increment is constant. At its end the elastic strain is
//!   replaced by the one that gives the same stress with the stiffness of the next, so the
//!   stress does not jump. As in small strain the elastic law therefore has no potential
//!   energy.
//! * **Any rotation** is allowed, also within an increment.
//! * **Dilation never ends**, which becomes unrealistic at large strain unless `psi` is small.
//!
//! # Initial stress
//!
//! The stiffness depends on the stress, so soil should start with that of its own weight:
//! [`HardeningSoilParameters::set_initial_stress`], before the first increment. Displacements
//! count from that state. The stress has to be in equilibrium with the loads, for example
//! with the residual at zero displacement as `external_force`. Without it, soil starts
//! without stress, which needs some cohesion.
//!
//! # History variables
//!
//! | | |
//! |---|---|
//! | 0-5 | stress at the end of the last increment |
//! | 6-11 | strain at the end of the last increment |
//! | 12 | `gamma`, element average in the field `plastic_shear_strain` |
//! | 13 | `pp`, element average in the field `preconsolidation_pressure` |
//!
//! In finite strain:
//!
//! | | |
//! |---|---|
//! | 0-5 | `C_p^-1 - I` with `C_p = F_p^T F_p`, for the stiffness of the next increment |
//! | 6 | smallest pressure at the end of the last increment |
//! | 7, 8 | `gamma` and `pp` |

use crate::constitutive::{ConstitutiveLaw, CpuConstitutiveLaw, MaterialPoint};
use crate::data::GlobalData;
use crate::elements::Solid;
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::ElementKernel;
use crate::kinematics::StrainMeasure;
use crate::materials::log_strain::{LOG_STRAIN_WGSL, LogStrain, MATH_WGSL, PAIRS};
use crate::tensor::{EIGEN_WGSL, Mat3, eigen_descending, mat3};
use std::ops::Range;

/// The law; see the [module docs](self).
///
/// Reads the element field `hardening_soil`, set by [`HardeningSoilParameters::apply`].
/// Until that is done the stress is not finite. Writes `plastic_shear_strain` and
/// `preconsolidation_pressure` (elem, average).
///
/// ```no_run
/// # use prisma::{*, elements::*, materials::*};
/// # fn f(data: &mut GlobalData, plugins: &mut PluginManager) -> Result<()> {
/// let soil = Solid::new(Shape::Q8, HardeningSoil).reduced()?;
/// plugins.add(SolidPlugin::from(soil.clone()))?;              // "q8r_hardening_soil"
/// plugins.setup(data)?;
/// let sand = HardeningSoilParameters::new(1.0, 32.0, 2.0, 30e3);      // kPa, degrees
/// let elems = 0..data.num_elements();
/// sand.apply(data, elems.clone())?;
/// // 18 kN/m3, y upwards from the surface, normally consolidated
/// let k0 = sand.k0_nc;
/// sand.set_initial_stress(data, &soil, elems, 1.0, |x| {
///     let v = 18.0 * x[1];
///     [k0 * v, v, k0 * v, 0.0, 0.0, 0.0]
/// })?;
/// # Ok(()) }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HardeningSoil;

/// The law for large deformation, with [`UpdatedLagrangian`](crate::UpdatedLagrangian); see
/// [finite strain](self#finite-strain). For [`TotalLagrangian`](crate::TotalLagrangian) use
/// [`PullBack`](crate::materials::PullBack). Parameters, initial stress and output are those
/// of [`HardeningSoil`].
///
/// ```no_run
/// # use prisma::{*, elements::*, materials::*};
/// # fn f(plugins: &mut PluginManager) -> Result<()> {
/// let soil = Solid::with_kinematics(Shape::Q8, UpdatedLagrangian, FiniteHardeningSoil)?;
/// plugins.add(SolidPlugin::from(soil.reduced()?))?;            // "q8r_ul_hardening_soil"
/// # Ok(()) }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FiniteHardeningSoil;

/// Parameters of [`HardeningSoil`]. Pressures and stiffnesses in the same unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HardeningSoilParameters {
    pub cohesion: f64,
    /// Degrees, above 0 and below 90.
    pub friction_angle: f64,
    /// Degrees at failure, from 0 to the friction angle.
    pub dilation_angle: f64,
    /// Secant stiffness at half the strength in a triaxial test with the cell pressure
    /// `reference_pressure`.
    pub e50: f64,
    /// Tangent stiffness in the oedometer at the vertical pressure `reference_pressure`.
    pub eoed: f64,
    /// Young's modulus for unloading and reloading at the smallest pressure
    /// `reference_pressure`.
    pub eur: f64,
    /// Poisson's ratio for unloading and reloading.
    pub poisson_ur: f64,
    /// Exponent `m` of the dependence on the stress, from 0 to 1.
    pub power: f64,
    pub reference_pressure: f64,
    /// Horizontal over vertical pressure of normally consolidated soil.
    pub k0_nc: f64,
    /// `Rf`, strength over the asymptote of the hyperbola, from 0 to below 1.
    pub failure_ratio: f64,
}

/// Number of components of the field `hardening_soil`.
const NUM_PARAMETERS: usize = 11;
/// History variables of the plastic shear strain and the preconsolidation pressure.
const GAMMA: usize = 12;
const PP: usize = 13;
/// The same in finite strain, after the smallest pressure.
const PRESSURE: usize = 6;
const FINITE_GAMMA: usize = 7;
const FINITE_PP: usize = 8;
/// The elastic stiffness is not reduced further below this fraction of the pressure
/// `pref + a`, so that soil in tension keeps some.
const MIN_PRESSURE: f64 = 0.01;

impl HardeningSoilParameters {
    /// Customary values for the rest: `Eoed = E50`, `Eur = 3 E50`, `nu_ur = 0.2`, `m = 0.5`,
    /// `pref = 100` (so stresses in kPa), `K0 = 1 - sin(phi)` and `Rf = 0.9`.
    pub fn new(cohesion: f64, friction_angle: f64, dilation_angle: f64, e50: f64) -> Self {
        Self {
            cohesion,
            friction_angle,
            dilation_angle,
            e50,
            eoed: e50,
            eur: 3.0 * e50,
            poisson_ur: 0.2,
            power: 0.5,
            reference_pressure: 100.0,
            k0_nc: 1.0 - friction_angle.to_radians().sin(),
            failure_ratio: 0.9,
        }
    }

    /// Shape `alpha` and hardening modulus `H` of the cap that follow from `eoed` and
    /// `k0_nc`.
    pub fn cap(&self) -> Result<(f64, f64)> {
        self.point().map(|p| (p.alpha2.sqrt(), p.h))
    }

    /// Set the field `hardening_soil` of `elems`. Fails if the parameters make no sense or
    /// contradict each other.
    pub fn apply(&self, data: &mut GlobalData, elems: Range<usize>) -> Result<()> {
        let values = self.point()?.values();
        let f = data.field_mut("hardening_soil")?;
        elems.for_each(|e| f.entity_mut(e).copy_from_slice(&values));
        Ok(())
    }

    /// Start `elems`, made of `element`, from a stress, in place of none. `stress` returns
    /// it for a position, Voigt, tension positive. `ocr >= 1` is the largest pressure that the soil
    /// has carried so far relative to the present one: the soil was once normally
    /// consolidated under that pressure. Fails if a point is outside the yield surface.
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
        let point = self.point()?;
        if !(ocr >= 1.0 && ocr.is_finite()) {
            return Err(Error::Mesh(format!("hardening soil: ocr = {ocr} < 1")));
        }
        let name = ElementKernel::name(element).to_string();
        for e in elems {
            let mut states = Vec::new();
            let points = element.integration_points(data, e);
            let components = data.field(&format!("{name}_state"))?.spec.ncomp;
            let finite = components == points.len() * (FINITE_PP + 1);
            for x in points {
                let s = stress(x);
                let (p, n) = eigen_descending(&matrix(&s));
                // now, and under the largest pressure so far
                let now = p.map(|p| point.a - p);
                let largest = -p[2].min(0.0) * ocr;
                let side = point.a + self.k0_nc * largest;
                let past = [side, side, point.a + largest];
                let (Some(g1), Some(g2)) = (point.gamma(now), point.gamma(past)) else {
                    return Err(Error::Mesh(format!(
                        "hardening soil: the initial stress {s:?} at {x:?} exceeds the strength"
                    )));
                };
                let pp = point.cap_size(now).max(point.cap_size(past)) - point.a;
                if finite {
                    // b_e - I of the elastic strain that belongs to the stress
                    let b = (point.elastic_strain(p, now[0])).map(|e| (2.0 * e).exp_m1());
                    let sum = |(r, c): (usize, usize)| {
                        (0..3).map(|i| b[i] * n[i][r] * n[i][c]).sum::<f64>()
                    };
                    states.extend(PAIRS.map(sum));
                    states.push(-p[0]);
                } else {
                    states.extend(s);
                    states.extend([0.0; 6]);
                }
                states.extend([g1.max(g2), pp.max(0.0)]);
            }
            for suffix in ["_state", "_state_old"] {
                let f = data.field_mut(&format!("{name}{suffix}"))?;
                f.entity_mut(e).copy_from_slice(&states);
            }
        }
        Ok(())
    }

    /// Place `elems`, made of `element`, on ground that has already moved: the soil has no stress, and
    /// strains count from the present `displacement`. For fill that is built in layers. Small
    /// strain, in plane strain or 3-D, and without hourglass control, whose forces would count
    /// from zero displacement.
    ///
    /// Call this as [`set_initial_stress`](Self::set_initial_stress), and after the
    /// displacement is set.
    pub fn place(&self, data: &mut GlobalData, element: &Solid, elems: Range<usize>) -> Result<()> {
        self.set_initial_stress(data, element, elems.clone(), 1.0, |_| [0.0; 6])?;
        let name = ElementKernel::name(element).to_string();
        if name.contains("_ax_") || name.contains("_ul_") || name.contains("_tl_") {
            let e = format!("hardening soil: {name} cannot be placed on ground that has moved");
            return Err(Error::Mesh(e));
        }
        for e in elems {
            let strains = element.small_strains(data, e)?;
            for suffix in ["_state", "_state_old"] {
                let f = data.field_mut(&format!("{name}{suffix}"))?;
                for (state, strain) in f.entity_mut(e).chunks_mut(PP + 1).zip(&strains) {
                    state[6..12].copy_from_slice(strain);
                }
            }
        }
        Ok(())
    }

    /// Checked constants, with the parameters of the cap.
    fn point(&self) -> Result<Point> {
        let fail = |why: &str| Err(Error::Mesh(format!("hardening soil: {why}: {self:?}")));
        let (phi, psi, k0) = (self.friction_angle, self.dilation_angle, self.k0_nc);
        let valid = self.cohesion >= 0.0
            && self.cohesion.is_finite()
            && phi > 0.0
            && phi < 90.0
            && (0.0..=phi).contains(&psi)
            && [self.e50, self.eoed, self.eur, self.reference_pressure]
                .iter()
                .all(|v| *v > 0.0 && v.is_finite())
            && (0.0..0.5).contains(&self.poisson_ur)
            && (0.0..=1.0).contains(&self.power)
            && k0 > 0.0
            && k0 < 1.0
            && (0.0..1.0).contains(&self.failure_ratio);
        if !valid {
            return fail(
                "needs cohesion >= 0, 0 <= dilation_angle <= friction_angle, friction_angle \
                 above 0 and below 90, positive stiffnesses and reference pressure, 0 <= \
                 poisson_ur < 0.5, 0 <= power <= 1, 0 < k0_nc < 1 and 0 <= failure_ratio < 1",
            );
        }
        let (sf, sg) = (phi.to_radians().sin(), psi.to_radians().sin());
        let a = self.cohesion / phi.to_radians().tan();
        let ei = 2.0 * self.e50 / (2.0 - self.failure_ratio);
        if self.eur <= ei {
            return fail("eur must be larger than 2 e50 / (2 - failure_ratio)");
        }
        let mut p = Point {
            a,
            n: 2.0 * sf / (1.0 - sf),
            sin_cv: (sf - sg) / (1.0 - sf * sg),
            m: self.power,
            rf: self.failure_ratio,
            pref: self.reference_pressure + a,
            ei,
            eur: self.eur,
            nu: self.poisson_ur,
            alpha2: 1.0,
            h: 1.0,
        };
        // Oedometer test at the vertical pressure pref, normally consolidated. All rates are
        // relative to that of the vertical pressure. The cone and the elastic strain are
        // known, and what is missing to the wanted strain is left to the cap.
        let (x0, x2) = (k0 * self.reference_pressure + a, p.pref);
        let Some(gamma) = p.gamma([x0, x0, x2]) else {
            return fail("normally consolidated soil exceeds the strength, increase k0_nc");
        };
        let cone = p.cone(gamma, x0);
        let flow = (1.0 - cone.dl * k0) / cone.dgamma;
        let s = p.dilatancy(cone.rho);
        let e = p.eur * (x0 / p.pref).powf(p.m);
        let axial = 1.0 / self.eoed - (1.0 - 2.0 * p.nu * k0) / e - 0.5 * (1.0 - s) * flow;
        let side = -(k0 - p.nu * (1.0 + k0)) / e + 0.25 * (1.0 + s) * flow;
        let (volume, shear) = (axial + 2.0 * side, axial - side);
        if !(flow >= 0.0 && volume > 0.0 && shear > 0.0) {
            return fail(
                "no cap gives this combination of eoed, k0_nc, e50 and eur; usual are eoed \
                 near e50, eur of 3 e50 or more and k0_nc near 1 - sin(friction_angle)",
            );
        }
        let (q, x) = (x2 - x0, (x2 + 2.0 * x0) / 3.0);
        p.alpha2 = 1.5 * q * volume / (x * shear);
        let size = (q * q / p.alpha2 + x * x).sqrt();
        let growth = (q * (1.0 - k0) / p.alpha2 + x * (1.0 + 2.0 * k0) / 3.0) / size;
        p.h = growth / volume * (size / p.pref).powf(-p.m);
        Ok(p)
    }
}

fn matrix(s: &[f64]) -> Mat3 {
    [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]]
}

const WGSL: &str = r#"
// c cot(phi), 2 sin(phi) / (1 - sin(phi)), sine of the critical state friction angle, m, Rf,
// pref + a, Ei, Eur, nu, alpha^2, H
alias HsPar = array<real, 11>;

// x^a for x >= 0, 0 <= a
fn hs_pow(x: real, a: real) -> real {
    if (a == 0.0) { return real(1.0); }
    if (!(x > 0.0)) { return real(0.0); }
    return pl_pow(x, a);
}

struct HsCone {
    x2: real,           // largest pressure on the cone
    rho: real,          // q / qf
    dgamma: real,       // derivatives of x2
    dl: real,
}
// The cone for the plastic shear strain gamma at the smallest pressure l
fn hs_cone(p: ptr<function, HsPar>, gamma: real, l: real) -> HsCone {
    if (!(l > 0.0)) { return HsCone(0.0, 1.0, 0.0, 1.0 + (*p)[1]); }
    let dy = 0.5 * (*p)[6] / ((*p)[1] * l) * hs_pow(l / (*p)[5], (*p)[3]);
    let y = gamma * dy;
    let r = (*p)[6] / (*p)[7];
    let a = (*p)[4] * r;
    let b = 1.0 - r + y * (*p)[4];
    let root = sqrt(b * b + 4.0 * a * y);
    var rho = 2.0 * y / (b + root);
    var drho = (1.0 - (*p)[4] * rho) / root;
    if (!(rho < 1.0)) { rho = 1.0; drho = 0.0; }
    let n = (*p)[1];
    return HsCone(l * (1.0 + n * rho), rho, l * n * drho * dy, 1.0 + n * (rho + ((*p)[3] - 1.0) * drho * y));
}

struct HsReturn {
    x: vec3<real>,
    t: mat3x3<real>,        // d x_i / d trial_j at [j][i]
    flow: real,
}
// Return to the cone from the trial pressures, the smallest first, with the bulk modulus K
// and the shear modulus G
fn hs_shear(p: ptr<function, HsPar>, trial: vec3<real>, K: real, G: real, s: real, gamma: real) -> HsReturn {
    let one = mat3x3<real>(vec3<real>(1.0, 0.0, 0.0), vec3<real>(0.0, 1.0, 0.0), vec3<real>(0.0, 0.0, 1.0));
    if (trial.x > 0.0) {
        if (trial.z <= hs_cone(p, gamma, trial.x).x2) { return HsReturn(trial, one, 0.0); }
    }
    let v = (K - 2.0 * G / 3.0) * s;
    var part = 0u;              // face, edge x0 = x1, edge x1 = x2
    var last = real(0.0);
    for (var tries = 0u; tries < 3u; tries++) {
        // smallest and largest pressure l + t dl, h + t dh; their weights of the trial pressures
        var wl = vec3<real>(1.0, 0.0, 0.0);
        var wh = vec3<real>(0.0, 0.0, 1.0);
        var dl = v + G * (1.0 + s);
        var dh = v - G * (1.0 - s);
        if (part == 1u) { wl = vec3<real>(0.5, 0.5, 0.0); dl = v + 0.5 * G * (1.0 + s); }
        if (part == 2u) { wh = vec3<real>(0.0, 0.5, 0.5); dh = v - 0.5 * G * (1.0 - s); }
        let l0 = dot(wl, trial);
        let h0 = dot(wh, trial);
        var lo = max(-l0 / dl, real(0.0));
        var hi = (h0 - l0) / (dl - dh);
        last = lo;
        var found = l0 > 0.0 || h0 + lo * dh > 0.0;
        var t = lo;
        if (found) {
            hi = max(hi, lo);
            t = 0.5 * (lo + hi);
            for (var i = 0u; i < 60u; i++) {
                let l = l0 + t * dl;
                let c = hs_cone(p, gamma + t, l);
                let f = h0 + t * dh - c.x2;
                if (f > 0.0) { lo = t; } else { hi = t; }
                var next = t - f / (dh - c.dl * dl - c.dgamma);
                if (!(next >= lo && next <= hi) || i % 8u == 7u) { next = 0.5 * (lo + hi); }
                let done = abs(next - t) <= 2.0 * REAL_EPSILON * hi;
                t = next;
                if (done) { break; }
            }
            last = t;
        }
        let l = l0 + t * dl;
        let c = hs_cone(p, gamma + t, l);
        if (part == 0u) {
            let mid = trial.y + t * v;
            let left = mid < l;
            let right = mid > select(h0 + t * dh, c.x2, found);
            if (left) { part = 1u; continue; }
            if (right) { part = 2u; continue; }
        }
        if (!found) { break; }
        // derivative of t, then of the pressures
        let w = (wh - c.dl * wl) / (c.dl * dl + c.dgamma - dh);
        var r: HsReturn;
        r.flow = t;
        var rows: array<vec3<real>, 3>;
        r.x = vec3<real>(l, trial.y + t * v, c.x2);
        rows[0] = wl + dl * w;
        rows[1] = vec3<real>(0.0, 1.0, 0.0) + v * w;
        rows[2] = wh + dh * w;
        if (part == 1u) { r.x.y = l; rows[1] = rows[0]; }
        if (part == 2u) { r.x.y = c.x2; rows[1] = rows[2]; }
        for (var i = 0u; i < 3u; i++) { for (var j = 0u; j < 3u; j++) { r.t[j][i] = rows[i][j]; } }
        return r;
    }
    return HsReturn(vec3<real>(), mat3x3<real>(), last);      // apex
}

// `vol` times the mean plus `dev` times the deviator
fn hs_split(x: vec3<real>, vol: real, dev: real) -> vec3<real> {
    let mean = (x.x + x.y + x.z) / 3.0;
    return dev * (x - vec3<real>(mean)) + vec3<real>(vol * mean);
}

struct HsUpdate {
    x: vec3<real>,
    t: mat3x3<real>,        // d x_i / d trial_j at [j][i]
    by_j: vec3<real>,       // d x / d ln J, if K and G are divided by J
    flow: real,
    size: real,
}
// The stress update for the trial pressures, the smallest first
fn hs_update(p: ptr<function, HsPar>, trial: vec3<real>, K: real, G: real, s: real, gamma: real, size0: real) -> HsUpdate {
    var r = hs_shear(p, trial, K, G, s, gamma);
    var size = size0;
    var x = r.x;
    var t = r.t;
    var by_j = vec3<real>();
    let ratio = 3.0 * G / (K * (*p)[9]);
    var mu = real(0.0);
    var lo = real(0.0);
    var hi = real(-1.0);
    // mu: flow of the cap. The first pass, with mu = 0, decides whether there is any.
    for (var i = 0u; i < 80u; i++) {
        let cv = 1.0 / (1.0 + mu);
        let cd = 1.0 / (1.0 + ratio * mu);
        if (i > 0u) { r = hs_shear(p, hs_split(trial, cv, cd), K * cv, G * cd, s, gamma); }
        x = r.x;
        let m = (x.x + x.y + x.z) / 3.0;
        let dev = x - vec3<real>(m);
        // size of the cap for its plastic volume
        size = size0;
        let volume = mu * m / K;
        if (volume > 0.0) {
            let z0 = size0 / (*p)[5];
            let b = (*p)[10] / (*p)[5] * volume;
            let k = 1.0 - (*p)[3];
            if (k < 1e-3) { size = size0 * pl_exp(b); } else { size = (*p)[5] * hs_pow(hs_pow(z0, k) + k * b, 1.0 / k); }
        }
        let hard = (*p)[10] * hs_pow(max(size, real(0.0)) / (*p)[5], (*p)[3]);
        let f = 1.5 * dot(dev, dev) / (*p)[9] + (m - size) * (m + size);
        // derivative of the pressures by the trial pressures and by mu
        t = mat3x3<real>();
        for (var j = 0u; j < 3u; j++) {
            var e = vec3<real>();
            e[j] = 1.0;
            t[j] = r.t * hs_split(e, cv, cd);
        }
        let dx = -(t * hs_split(x, real(1.0), ratio));
        let c = 3.0 / (*p)[9] * dev + vec3<real>((2.0 * m - 2.0 * size * hard * mu / K) / 3.0);
        let df = dot(c, dx) - 2.0 * size * hard * m / K;
        if (i == 0u && !(f > 0.0 && m > 0.0)) { by_j = -(t * (x - trial)); break; }
        if (f > 0.0) { lo = mu; } else { hi = mu; }
        var next = mu - f / df;
        if (hi < 0.0) {
            if (!(next > lo && next < 1e6)) { next = 2.0 * lo + 1.0; }
        } else if (!(next >= lo && next <= hi) || i % 8u == 7u) { next = 0.5 * (lo + hi); }
        if (abs(next - mu) <= 4.0 * REAL_EPSILON * (REAL_EPSILON + mu) || i == 79u) {
            let q = (transpose(t) * c) / df;
            for (var j = 0u; j < 3u; j++) { t[j] -= dx * q[j]; }
            by_j = dx * (2.0 * size * hard * volume / df) - t * (hs_split(x, 1.0 + mu, 1.0 + ratio * mu) - trial);
            break;
        }
        mu = next;
    }
    return HsUpdate(x, t, by_j, r.flow, size);
}

fn hs_young(p: ptr<function, HsPar>, x0: real) -> real {
    return (*p)[7] * pl_pow(max(x0 / (*p)[5], real(0.01)), (*p)[3]);
}
// Sine of the dilation angle for the state at the start of the increment
fn hs_dilatancy(p: ptr<function, HsPar>, gamma: real, x0: real) -> real {
    let n = (*p)[1] * hs_cone(p, gamma, x0).rho;
    let sm = n / (2.0 + n);
    return max((sm - (*p)[2]) / (1.0 - sm * (*p)[2]), real(0.0));
}
// (stress_i - stress_k) / (trial_i - trial_k) for k = i + 1, or the limit
fn hs_secant(u: HsUpdate, trial: vec3<real>, i: u32) -> real {
    let k = (i + 1u) % 3u;
    let gap = abs(trial[i] - trial[k]);
    if (gap > 8.0 * REAL_EPSILON * (abs(trial[i]) + abs(trial[k]))) { return min(abs(u.x[i] - u.x[k]) / gap, real(1.0)); }
    return max(u.t[i][i] - u.t[k][i], real(0.0));
}
fn hs_parameters(mp: ptr<function, MaterialPoint>, p: ptr<function, HsPar>) -> bool {
    for (var i = 0u; i < 11u; i++) { (*p)[i] = hardening_soil_get((*mp).elem, i); }
    if ((*p)[5] > 0.0) { return true; }
    for (var i = 0u; i < 6u; i++) { (*mp).stress[i] = -1.0 / max(min((*p)[5], real(0.0)), real(0.0)); }
    return false;
}
"#;

const SMALL_WGSL: &str = r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    var p: HsPar;
    if (!hs_parameters(mp, &p)) { return; }
    // elastic stiffness and dilatancy from the start of the increment
    let z = &(*mp).state;
    var a = mat3x3<real>(vec3<real>((*z)[0], (*z)[3], (*z)[5]), vec3<real>((*z)[3], (*z)[1], (*z)[4]),
                         vec3<real>((*z)[5], (*z)[4], (*z)[2]));
    let old = a;
    eigen_descending(&a);
    let start = p[0] - a[0][0];
    let gamma = (*z)[12];
    let E = hs_young(&p, start);
    let G = 0.5 * E / (1.0 + p[8]);
    let K = E / (3.0 * (1.0 - 2.0 * p[8]));
    let L = K - 2.0 * G / 3.0;
    let s = hs_dilatancy(&p, gamma, start);

    // trial pressures
    var d: array<real, 6>;
    for (var i = 0u; i < 6u; i++) { d[i] = (*mp).strain[i] - (*z)[6u + i]; }
    let mean = L * (d[0] + d[1] + d[2]);
    a = old + mat3x3<real>(vec3<real>(mean + 2.0 * G * d[0], G * d[3], G * d[5]), vec3<real>(G * d[3], mean + 2.0 * G * d[1], G * d[4]),
                           vec3<real>(G * d[5], G * d[4], mean + 2.0 * G * d[2]));
    var n = eigen_descending(&a);
    let trial = vec3<real>(p[0]) - vec3<real>(a[0][0], a[1][1], a[2][2]);

    var u = hs_update(&p, trial, K, G, s, gamma, (*z)[13] + p[0]);
    let x = u.x;
    let t = u.t;

    // derivative of the principal stresses by the strains, and back to the axes of the model
    var rows = array<u32, 6>(0u, 1u, 2u, 0u, 1u, 0u);
    var cols = array<u32, 6>(0u, 1u, 2u, 1u, 2u, 2u);
    let sum = t[0] + t[1] + t[2];
    var md: array<array<real, 6>, 3>;
    for (var i = 0u; i < 3u; i++) { for (var c = 0u; c < 6u; c++) { md[i][c] = n[i][rows[c]] * n[i][cols[c]]; } }
    for (var i = 0u; i < 3u; i++) {
        let l = (i + 1u) % 3u;
        let shear = G * hs_secant(u, trial, i);
        for (var q = 0u; q < 6u; q++) {
            let mo = n[i][rows[q]] * n[l][cols[q]] + n[l][rows[q]] * n[i][cols[q]];
            (*mp).stress[q] += (p[0] - x[i]) * md[i][q];
            for (var c = 0u; c < 6u; c++) {
                var normal = real(0.0);
                for (var j = 0u; j < 3u; j++) { normal += (2.0 * G * t[j][i] + L * sum[i]) * md[j][c]; }
                let mc = n[i][rows[c]] * n[l][cols[c]] + n[l][rows[c]] * n[i][cols[c]];
                (*mp).tangent[6u * q + c] += md[i][q] * normal + shear * mo * mc;
            }
        }
    }
    for (var i = 0u; i < 6u; i++) {
        (*mp).state[i] = (*mp).stress[i];
        (*mp).state[6u + i] = (*mp).strain[i];
    }
    (*mp).state[12] = gamma + u.flow;
    (*mp).state[13] = u.size - p[0];
}
"#;

const FINITE_WGSL: &str = r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    var p: HsPar;
    if (!hs_parameters(mp, &p)) { return; }
    let e = ls_trial(mp);
    if (!e.valid) { return; }
    // elastic stiffness and dilatancy from the start of the increment
    let start = (*mp).state[6] + p[0];
    let gamma = (*mp).state[7];
    let nu = p[8];
    let E = hs_young(&p, start);
    let G = 0.5 * E / (1.0 + nu);
    let K = E / (3.0 * (1.0 - 2.0 * nu));
    let L = K - 2.0 * G / 3.0;
    let s = hs_dilatancy(&p, gamma, start);

    // Cauchy stress
    let ji = 1.0 / e.j;
    let old = (2.0 * G * e.eps + vec3<real>(L * (e.eps.x + e.eps.y + e.eps.z))) * ji;
    let trial = vec3<real>(p[0]) - old;
    var u = hs_update(&p, trial, K * ji, G * ji, s, gamma, (*mp).state[8] + p[0]);
    let tau = (vec3<real>(p[0]) - u.x) * e.j;
    // derivative of tau by the elastic trial strains, which also change J
    let sum = u.t[0] + u.t[1] + u.t[2];
    let all = L * sum + tau - e.j * (u.t * old + u.by_j);
    var d: mat3x3<real>;
    var shear: vec3<real>;
    for (var i = 0u; i < 3u; i++) {
        d[i] = 2.0 * G * u.t[i] + all;
        shear[i] = G * hs_secant(u, trial, i);
    }
    ls_output(mp, e, tau, d, shear);

    // the elastic strain that gives this stress with the stiffness of the next increment
    let En = hs_young(&p, u.x.x);
    let next = ((1.0 + nu) * tau - vec3<real>(nu * (tau.x + tau.y + tau.z))) / En;
    ls_flow(mp, e, e.eps - next);
    (*mp).state[6] = u.x.x - p[0];
    (*mp).state[7] = gamma + u.flow;
    (*mp).state[8] = u.size - p[0];
}
"#;

type Vec3 = [f64; 3];

fn dot(a: Vec3, b: Vec3) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn mean(x: Vec3) -> f64 {
    x.iter().sum::<f64>() / 3.0
}
/// `volume` times the mean plus `deviator` times the deviator.
fn split(x: Vec3, volume: f64, deviator: f64) -> Vec3 {
    let m = mean(x);
    x.map(|x| deviator * (x - m) + volume * m)
}

/// Constants of the law.
#[derive(Clone, Copy, Debug)]
struct Point {
    /// `c cot(phi)`, the shift of all pressures.
    a: f64,
    /// `qf / x0`
    n: f64,
    /// Sine of the friction angle at critical state.
    sin_cv: f64,
    m: f64,
    rf: f64,
    /// Shifted reference pressure.
    pref: f64,
    ei: f64,
    eur: f64,
    nu: f64,
    /// Square of `alpha`.
    alpha2: f64,
    h: f64,
}

/// Largest pressure on the cone, with its derivatives by the plastic shear strain and by the
/// smallest pressure.
struct Cone {
    x2: f64,
    /// `q / qf`
    rho: f64,
    dgamma: f64,
    dl: f64,
}

/// Pressures after the return to the cone, their derivative by the trial ones, and the
/// increment of the plastic shear strain.
struct Return {
    x: Vec3,
    t: Mat3,
    flow: f64,
}

/// Result of the stress update.
struct Update {
    /// Pressures and their derivative by the trial ones.
    x: Vec3,
    t: Mat3,
    /// Derivative of the pressures by `ln J`, if the elastic moduli are divided by `J`.
    by_j: Vec3,
    /// Increment of the plastic shear strain.
    flow: f64,
    /// Size of the cap.
    size: f64,
}

impl Update {
    /// `(s_i - s_l) / (trial_i - trial_l)` of the stresses for `l = i + 1`, or its limit.
    fn secant(&self, trial: Vec3, i: usize) -> f64 {
        let l = (i + 1) % 3;
        let gap = (trial[i] - trial[l]).abs();
        match gap > 8.0 * f64::EPSILON * (trial[i].abs() + trial[l].abs()) {
            true => ((self.x[i] - self.x[l]).abs() / gap).min(1.0),
            false => (self.t[i][i] - self.t[i][l]).max(0.0),
        }
    }
}

impl Point {
    /// Young's modulus for the smallest pressure `x0`.
    fn young(&self, x0: f64) -> f64 {
        self.eur * (x0 / self.pref).max(MIN_PRESSURE).powf(self.m)
    }
    /// Bulk and shear modulus.
    fn moduli(&self, young: f64) -> (f64, f64) {
        let nu = self.nu;
        (young / (3.0 * (1.0 - 2.0 * nu)), 0.5 * young / (1.0 + nu))
    }
    /// Principal elastic strains for the principal stresses, at the smallest pressure `x0`.
    fn elastic_strain(&self, stress: Vec3, x0: f64) -> Vec3 {
        let (young, sum) = (self.young(x0), stress.iter().sum::<f64>());
        stress.map(|s| ((1.0 + self.nu) * s - self.nu * sum) / young)
    }
    fn values(&self) -> [f64; NUM_PARAMETERS] {
        [
            self.a,
            self.n,
            self.sin_cv,
            self.m,
            self.rf,
            self.pref,
            self.ei,
            self.eur,
            self.nu,
            self.alpha2,
            self.h,
        ]
    }
    /// `None` if the parameters of the element are not set.
    fn new(data: &GlobalData, e: usize) -> Option<Self> {
        let field = data.field("hardening_soil").expect("registered by the law");
        let &[a, n, sin_cv, m, rf, pref, ei, eur, nu, alpha2, h] = field.entity(e) else {
            unreachable!("the field has {NUM_PARAMETERS} components")
        };
        (pref > 0.0).then_some(Self {
            a,
            n,
            sin_cv,
            m,
            rf,
            pref,
            ei,
            eur,
            nu,
            alpha2,
            h,
        })
    }

    /// Sine of the mobilised dilation angle.
    fn dilatancy(&self, rho: f64) -> f64 {
        let s = self.n * rho / (2.0 + self.n * rho);
        ((s - self.sin_cv) / (1.0 - s * self.sin_cv)).max(0.0)
    }

    /// The plastic shear strain that puts these pressures on the cone. `None` beyond
    /// failure.
    fn gamma(&self, x: Vec3) -> Option<f64> {
        let q = x[2] - x[0];
        if q <= 0.0 && x[0] >= 0.0 {
            return Some(0.0);
        }
        let rho = q / (self.n * x[0]);
        let scale = (x[0] / self.pref).powf(self.m);
        (x[0] > 0.0 && rho <= 1.0 + 1e-9).then(|| {
            2.0 * q / scale * (1.0 / (self.ei * (1.0 - self.rf * rho.min(1.0))) - 1.0 / self.eur)
        })
    }

    /// Size `pp + a` of the cap through these pressures.
    fn cap_size(&self, x: Vec3) -> f64 {
        let m = mean(x);
        let d = x.map(|x| x - m);
        (1.5 * dot(d, d) / self.alpha2 + m * m).sqrt()
    }

    /// The cone for the plastic shear strain `gamma` at the smallest pressure `l`.
    fn cone(&self, gamma: f64, l: f64) -> Cone {
        if l.is_nan() || l <= 0.0 {
            return Cone {
                x2: 0.0,
                rho: 1.0,
                dgamma: 0.0,
                dl: 1.0 + self.n,
            };
        }
        // the hyperbola solved for q / qf, which is a quadratic equation
        let dy = 0.5 * self.ei / (self.n * l) * (l / self.pref).powf(self.m);
        let y = gamma * dy;
        let r = self.ei / self.eur;
        let b = 1.0 - r + y * self.rf;
        let root = (b * b + 4.0 * self.rf * r * y).sqrt();
        let rho = 2.0 * y / (b + root);
        let (rho, drho) = match rho < 1.0 {
            true => (rho, (1.0 - self.rf * rho) / root),
            false => (1.0, 0.0), // failure
        };
        Cone {
            x2: l * (1.0 + self.n * rho),
            rho,
            dgamma: l * self.n * drho * dy,
            dl: 1.0 + self.n * (rho + (self.m - 1.0) * drho * y),
        }
    }

    /// Return to the cone from the trial pressures, the smallest first, with the bulk
    /// modulus `k`, the shear modulus `g` and the dilatancy `s`.
    fn shear(&self, trial: Vec3, k: f64, g: f64, s: f64, gamma: f64) -> Return {
        if trial[0] > 0.0 && trial[2] <= self.cone(gamma, trial[0]).x2 {
            return Return {
                x: trial,
                t: mat3(|i, j| f64::from(i == j)),
                flow: 0.0,
            };
        }
        let v = (k - 2.0 * g / 3.0) * s;
        let mut part = 0; // face, edge x0 = x1, edge x1 = x2
        let mut last = 0.0;
        for _ in 0..3 {
            // smallest and largest pressure l0 + t dl and h0 + t dh, and their weights of the
            // trial pressures
            let (wl, dl) = match part {
                1 => ([0.5, 0.5, 0.0], v + 0.5 * g * (1.0 + s)),
                _ => ([1.0, 0.0, 0.0], v + g * (1.0 + s)),
            };
            let (wh, dh) = match part {
                2 => ([0.0, 0.5, 0.5], v - 0.5 * g * (1.0 - s)),
                _ => ([0.0, 0.0, 1.0], v - g * (1.0 - s)),
            };
            let (l0, h0) = (dot(wl, trial), dot(wh, trial));
            // the solution is between l = 0 and h = l, if there is one
            let mut lo = (-l0 / dl).max(0.0);
            let mut hi = ((h0 - l0) / (dl - dh)).max(lo);
            let found = l0 > 0.0 || h0 + lo * dh > 0.0;
            let mut t = lo;
            if found {
                t = 0.5 * (lo + hi);
                for i in 0..60 {
                    let c = self.cone(gamma + t, l0 + t * dl);
                    let f = h0 + t * dh - c.x2;
                    if f > 0.0 {
                        lo = t
                    } else {
                        hi = t
                    }
                    let mut next = t - f / (dh - c.dl * dl - c.dgamma);
                    if !(next >= lo && next <= hi) || i % 8 == 7 {
                        next = 0.5 * (lo + hi);
                    }
                    let done = (next - t).abs() <= 2.0 * f64::EPSILON * hi;
                    t = next;
                    if done {
                        break;
                    }
                }
            }
            last = t;
            let l = l0 + t * dl;
            let c = self.cone(gamma + t, l);
            let mid = trial[1] + t * v;
            if part == 0 {
                if mid < l {
                    part = 1;
                    continue;
                }
                if mid > if found { c.x2 } else { h0 + t * dh } {
                    part = 2;
                    continue;
                }
            }
            if !found {
                break;
            }
            // derivative of t, then of the pressures
            let w = [0, 1, 2].map(|j| (wh[j] - c.dl * wl[j]) / (c.dl * dl + c.dgamma - dh));
            let low = [0, 1, 2].map(|j| wl[j] + dl * w[j]);
            let high = [0, 1, 2].map(|j| wh[j] + dh * w[j]);
            let (mid, row) = match part {
                0 => (mid, [v * w[0], 1.0 + v * w[1], v * w[2]]),
                1 => (l, low),
                _ => (c.x2, high),
            };
            return Return {
                x: [l, mid, c.x2],
                t: [low, row, high],
                flow: t,
            };
        }
        // apex
        Return {
            x: [0.0; 3],
            t: [[0.0; 3]; 3],
            flow: last,
        }
    }

    /// Size of the cap after the plastic volume `volume`, and its derivative.
    fn harden(&self, size: f64, volume: f64) -> (f64, f64) {
        let (b, k) = (self.h / self.pref * volume, 1.0 - self.m);
        let size = match volume > 0.0 {
            false => size,
            true if k < 1e-3 => size * b.exp(),
            true => self.pref * ((size / self.pref).powf(k) + k * b).powf(1.0 / k),
        };
        (size, self.h * (size / self.pref).powf(self.m))
    }

    /// For the trial pressures, the smallest first, and the old plastic shear strain and size
    /// of the cap.
    fn update(&self, trial: Vec3, k: f64, g: f64, s: f64, old: (f64, f64)) -> Update {
        let (gamma, size0) = old;
        let ratio = 3.0 * g / (k * self.alpha2);
        let (mut mu, mut lo, mut hi) = (0.0, 0.0, f64::INFINITY);
        // mu: flow of the cap. The first pass, with mu = 0, decides whether there is any.
        for i in 0.. {
            let (cv, cd) = (1.0 / (1.0 + mu), 1.0 / (1.0 + ratio * mu));
            let r = self.shear(split(trial, cv, cd), k * cv, g * cd, s, gamma);
            let m = mean(r.x);
            let dev = r.x.map(|x| x - m);
            let (size, hard) = self.harden(size0, mu * m / k);
            let f = 1.5 * dot(dev, dev) / self.alpha2 + (m - size) * (m + size);
            if i == 0 && !(f > 0.0 && m > 0.0) {
                let given = [0, 1, 2].map(|i| trial[i] - r.x[i]);
                return Update {
                    x: r.x,
                    t: r.t,
                    by_j: r.t.map(|row| dot(row, given)),
                    flow: r.flow,
                    size,
                };
            }
            // derivative of the pressures by the trial pressures and by mu
            let t = r.t.map(|row| split(row, cv, cd));
            let by_mu = split(r.x, 1.0, ratio);
            let dx = t.map(|row| -dot(row, by_mu));
            let volume = (2.0 * m - 2.0 * size * hard * mu / k) / 3.0;
            let c = dev.map(|d| 3.0 / self.alpha2 * d + volume);
            let df = dot(c, dx) - 2.0 * size * hard * m / k;
            if f > 0.0 {
                lo = mu
            } else {
                hi = mu
            }
            let mut next = mu - f / df;
            if hi.is_infinite() {
                if !(next > lo && next < 1e6) {
                    next = 2.0 * lo + 1.0;
                }
            } else if !(next >= lo && next <= hi) || i % 8 == 7 {
                next = 0.5 * (lo + hi);
            }
            if (next - mu).abs() <= 4.0 * f64::EPSILON * (f64::EPSILON + mu) || i == 79 {
                let q = [0, 1, 2].map(|j| (0..3).map(|i| c[i] * t[i][j]).sum::<f64>() / df);
                let t = mat3(|i, j| t[i][j] - dx[i] * q[j]);
                let back = split(r.x, 1.0 + mu, 1.0 + ratio * mu);
                let given = [0, 1, 2].map(|i| trial[i] - back[i]);
                let cap = 2.0 * size * hard * (mu * m / k) / df;
                return Update {
                    x: r.x,
                    t,
                    by_j: [0, 1, 2].map(|i| dot(t[i], given) + dx[i] * cap),
                    flow: r.flow,
                    size,
                };
            }
            mu = next;
        }
        unreachable!("the loop returns")
    }
}

impl ConstitutiveLaw for HardeningSoil {
    fn name(&self) -> &str {
        "hardening_soil"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![FieldSpec::element("hardening_soil", NUM_PARAMETERS)]
    }
    fn num_state(&self) -> usize {
        PP + 1
    }
    fn averages(&self) -> Vec<(&str, usize)> {
        vec![
            ("plastic_shear_strain", GAMMA),
            ("preconsolidation_pressure", PP),
        ]
    }
    fn wgsl(&self) -> String {
        format!("{EIGEN_WGSL}{MATH_WGSL}{WGSL}{SMALL_WGSL}")
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl CpuConstitutiveLaw for HardeningSoil {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let finite = mp.strain.iter().all(|e| e.is_finite());
        let Some(point) = Point::new(data, mp.elem).filter(|_| finite) else {
            mp.stress = [f64::NEG_INFINITY; 6];
            return;
        };
        // elastic stiffness and dilatancy from the start of the increment
        let (gamma, pp) = (mp.state[GAMMA], mp.state[PP]);
        let old = matrix(&mp.state[..6]);
        let start = point.a - eigen_descending(&old).0[0];
        let (k, g) = point.moduli(point.young(start));
        let lame = k - 2.0 * g / 3.0;
        let s = point.dilatancy(point.cone(gamma, start).rho);

        // trial pressures
        let d: [f64; 6] = std::array::from_fn(|i| mp.strain[i] - mp.state[6 + i]);
        let volume = lame * (d[0] + d[1] + d[2]);
        let de = matrix(&[d[0], d[1], d[2], 0.5 * d[3], 0.5 * d[4], 0.5 * d[5]]);
        let (p, n) = eigen_descending(&mat3(|i, j| {
            old[i][j] + 2.0 * g * de[i][j] + if i == j { volume } else { 0.0 }
        }));
        let trial = p.map(|p| point.a - p);
        let r = point.update(trial, k, g, s, (gamma, pp + point.a));

        // derivative of the principal stresses by the strains, and back to the axes of the
        // model: n_i n_i, and n_i n_l + n_l n_i for l = i + 1
        let md: [[f64; 6]; 3] = n.map(|n| PAIRS.map(|(r, c)| n[r] * n[c]));
        for i in 0..3 {
            let l = (i + 1) % 3;
            let mo = PAIRS.map(|(r, c)| n[i][r] * n[l][c] + n[l][r] * n[i][c]);
            let sum: f64 = r.t[i].iter().sum();
            let shear = g * r.secant(trial, i);
            for q in 0..6 {
                mp.stress[q] += (point.a - r.x[i]) * md[i][q];
                for c in 0..6 {
                    let normal: f64 = (0..3)
                        .map(|j| (2.0 * g * r.t[i][j] + lame * sum) * md[j][c])
                        .sum();
                    mp.tangent[q][c] += md[i][q] * normal + shear * mo[q] * mo[c];
                }
            }
        }
        mp.state[..6].copy_from_slice(&mp.stress);
        mp.state[6..12].copy_from_slice(&mp.strain);
        mp.state[GAMMA] = gamma + r.flow;
        mp.state[PP] = r.size - point.a;
    }
}

impl ConstitutiveLaw for FiniteHardeningSoil {
    fn name(&self) -> &str {
        "hardening_soil"
    }
    fn accepts(&self, measure: StrainMeasure) -> bool {
        measure == StrainMeasure::Almansi
    }
    fn fields(&self) -> Vec<FieldSpec> {
        HardeningSoil.fields()
    }
    fn num_state(&self) -> usize {
        FINITE_PP + 1
    }
    fn averages(&self) -> Vec<(&str, usize)> {
        vec![
            ("plastic_shear_strain", FINITE_GAMMA),
            ("preconsolidation_pressure", FINITE_PP),
        ]
    }
    fn wgsl(&self) -> String {
        format!("{EIGEN_WGSL}{MATH_WGSL}{LOG_STRAIN_WGSL}{WGSL}{FINITE_WGSL}")
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl CpuConstitutiveLaw for FiniteHardeningSoil {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let Some(point) = Point::new(data, mp.elem) else {
            mp.stress = [f64::NEG_INFINITY; 6];
            return;
        };
        let Some(e) = LogStrain::trial(mp) else {
            return;
        };
        // elastic stiffness and dilatancy from the start of the increment
        let (gamma, pp) = (mp.state[FINITE_GAMMA], mp.state[FINITE_PP]);
        let start = mp.state[PRESSURE] + point.a;
        let (k, g) = point.moduli(point.young(start));
        let lame = k - 2.0 * g / 3.0;
        let s = point.dilatancy(point.cone(gamma, start).rho);

        // Cauchy stress
        let volume = lame * e.strain.iter().sum::<f64>();
        let old = e.strain.map(|e_i| (2.0 * g * e_i + volume) / e.j);
        let trial = old.map(|p| point.a - p);
        let r = point.update(trial, k / e.j, g / e.j, s, (gamma, pp + point.a));
        let tau = r.x.map(|x| e.j * (point.a - x));
        // derivative of tau by the elastic trial strains, which also change J
        let t = mat3(|i, j| {
            let sum: f64 = r.t[i].iter().sum();
            2.0 * g * r.t[i][j] + lame * sum + tau[i] - e.j * (dot(r.t[i], old) + r.by_j[i])
        });
        e.output(mp, tau, &t, [0, 1, 2].map(|i| g * r.secant(trial, i)));

        // the elastic strain that gives this stress with the stiffness of the next increment
        let next = point.elastic_strain(tau, r.x[0]);
        e.flow(&mut mp.state, [0, 1, 2].map(|i| e.strain[i] - next[i]));
        mp.state[PRESSURE] = r.x[0] - point.a;
        mp.state[FINITE_GAMMA] = gamma + r.flow;
        mp.state[FINITE_PP] = r.size - point.a;
    }
}
