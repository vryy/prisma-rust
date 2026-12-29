//! Mohr-Coulomb plasticity for soils, rock and concrete, with a flow rule that is
//! associated or not.
//!
//! With tension positive and the principal stresses `s1 >= s2 >= s3`,
//!
//! ```text
//! yield function     f = (s1 - s3) + (s1 + s3) sin(phi) - 2 c cos(phi)
//! plastic potential  g = (s1 - s3) + (s1 + s3) sin(psi)
//! ```
//!
//! with the cohesion `c`, the friction angle `phi` and the dilation angle `psi`.
//! Plastic flow follows `g`. With `psi = phi` it is associated, but then soil
//! dilates far more than it does in tests; `psi < phi`, often zero, is the
//! nonassociated law. `phi = psi = 0` is Tresca's law. Elasticity is linear and
//! isotropic, and there is no hardening. [`MohrCoulomb`] is the law for small strain,
//! [`FiniteMohrCoulomb`] the one for [finite strain](#finite-strain).
//!
//! # Stress update
//!
//! Backward Euler from the committed plastic strain. In the principal axes of the
//! elastic trial strain, the yield surface is a pyramid with six faces, and the
//! solution has a closed form for each part of it:
//!
//! | part | active yield functions |
//! |---|---|
//! | face | `f(s1, s3)` |
//! | edge `s1 = s2` | also `f(s2, s3)` |
//! | edge `s2 = s3` | also `f(s1, s2)` |
//! | apex `s1 = s2 = s3 = c cot(phi)` | all |
//!
//! The face is tried first. If the order of the principal stresses changes, the
//! solution is on the edge where they became equal, or, if that is beyond the apex, at
//! the apex. So there is no local iteration that can fail, for a step of any size.
//!
//! The apex is reached by any flow, also with `psi = 0`, for which `g` allows no change
//! of volume: this limits the mean tension to `c cot(phi)`.
//!
//! # Finite strain
//!
//! [`FiniteMohrCoulomb`], for [`UpdatedLagrangian`](crate::UpdatedLagrangian), splits the
//! deformation gradient, `F = F_e F_p`, as [metal
//! plasticity](crate::materials::plasticity) does. The elastic law is linear between the
//! Kirchhoff stress `tau = J sigma` and the logarithmic elastic strain, and in the
//! principal axes of the trial state the update is the one above. Any rotation and any
//! plastic strain are allowed; at small strain it is the small strain law.
//!
//! * **Yield is checked for the Cauchy stress**, unlike that of the metals: soil that dilates
//!   changes its volume, and its strength refers to the true area.
//! * **Flow:** `psi` relates the logarithmic plastic strains. Dilation never ends, as there is
//!   no critical state, which becomes unrealistic at large strain unless `psi` is small.
//! * **Tangent:** exact too. It is unsymmetric also for `psi = phi`.
//!
//! # Tangent
//!
//! The exact derivative of the update, so Newton's method converges quadratically.
//!
//! * **Unsymmetric** for `psi != phi`, and so is `K`. Conjugate gradients do not apply;
//!   use [`solve_ilu_gmres`](crate::statics::solve_ilu_gmres) or
//!   [`solve_amg_gmres`](crate::statics::solve_amg_gmres) with
//!   [`Statics`](crate::statics::Statics), and [`Criterion::Residual`] for its line
//!   search, as there is no potential energy to minimise.
//! * **Zero at the apex:** a node whose elements are all there has no stiffness. This
//!   happens in soil under tension with little or no cohesion. Incompatible modes and plane
//!   stress, which solve for some strains locally, fail there (`R` is not finite).
//! * At the limit load `K` becomes singular. Prescribe displacements instead of
//!   forces to reach it.
//!
//! # History
//!
//! | | |
//! |---|---|
//! | 0-5 | small strain: plastic strain, Voigt, engineering shear |
//! | | finite strain: `C_p^-1 - I` with `C_p = F_p^T F_p`, Voigt, tensor shear |
//! | 6 | equivalent plastic strain `p`, element average in the field `equivalent_plastic_strain` |
//!
//! `p` sums up `sqrt(2/3 e:e)` of the deviator `e` of the plastic strain increments, as
//! for metals. Commit the history after every converged increment, see
//! [`crate::constitutive`].
//!
//! # Much less dilation than friction
//!
//! Without associated flow the solution of a boundary value problem need not be unique,
//! and it localises in bands as thin as the mesh allows. With a large difference
//! `phi - psi`, Newton's method then has trouble close to failure, the more so the finer
//! the mesh. Smaller increments help only to a degree.
//!
//! # Locking
//!
//! Plastic flow prescribes the change of volume, whatever `psi` is, so fully integrated
//! linear elements are too stiff and overestimate limit loads. Prefer reduced
//! integration of quadratic elements, as for [metals](crate::materials::plasticity).
//!
//! [`Criterion::Residual`]: crate::newton::Criterion::Residual

use crate::constitutive::{ConstitutiveLaw, CpuConstitutiveLaw, MaterialPoint};
use crate::data::GlobalData;
use crate::elements::Solid;
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::ElementKernel;
use crate::kinematics::StrainMeasure;
use crate::materials::LinearElastic;
use crate::materials::log_strain::{LOG_STRAIN_WGSL, LogStrain, MATH_WGSL, PAIRS};
use crate::tensor::{EIGEN_WGSL, Mat3, eigen_descending, mat3};
use std::ops::Range;

/// The law for small strain; see the [module docs](self).
///
/// Reads the element fields `youngs_modulus`, `poisson_ratio` and `mohr_coulomb`, set by
/// [`MohrCoulombParameters::apply`]. Until that is done the stress is not finite. Writes
/// `equivalent_plastic_strain` (elem, average).
///
/// ```no_run
/// # use prisma::{*, elements::*, materials::*};
/// # fn f(data: &mut GlobalData, plugins: &mut PluginManager) -> Result<()> {
/// let soil = Solid::new(Shape::Q8, MohrCoulomb).reduced()?;
/// plugins.add(SolidPlugin::from(soil))?;                      // "q8r_mohr_coulomb"
/// plugins.setup(data)?;
/// let soil = MohrCoulombParameters { cohesion: 10.0, friction_angle: 25.0, dilation_angle: 5.0 };
/// soil.apply(data, 0..data.num_elements())?;
/// # Ok(()) }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MohrCoulomb;

/// The law for finite strain, with the [`UpdatedLagrangian`](crate::UpdatedLagrangian)
/// kinematics. The same parameters and fields as [`MohrCoulomb`]; `stress` is the Cauchy
/// stress. See the [module docs](self#finite-strain).
///
/// ```no_run
/// # use prisma::{*, elements::*, materials::*};
/// # fn f(plugins: &mut PluginManager) -> Result<()> {
/// let soil = Solid::with_kinematics(Shape::Q8, UpdatedLagrangian, FiniteMohrCoulomb)?;
/// plugins.add(SolidPlugin::from(soil.reduced()?))?;          // "q8r_ul_mohr_coulomb"
/// # Ok(()) }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FiniteMohrCoulomb;

/// Strength parameters of [`MohrCoulomb`] and [`FiniteMohrCoulomb`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MohrCoulombParameters {
    /// Shear strength without normal stress, in units of stress.
    pub cohesion: f64,
    /// Degrees, from 0 to below 90.
    pub friction_angle: f64,
    /// Degrees, from 0 to the friction angle. The same as that for associated flow.
    pub dilation_angle: f64,
}

impl MohrCoulombParameters {
    /// Set the field `mohr_coulomb` of `elems`. Fails if the parameters make no sense.
    pub fn apply(&self, data: &mut GlobalData, elems: Range<usize>) -> Result<()> {
        let (c, phi, psi) = (self.cohesion, self.friction_angle, self.dilation_angle);
        let valid = c.is_finite()
            && c >= 0.0
            && (0.0..90.0).contains(&phi)
            && (0.0..=phi).contains(&psi)
            && c + phi > 0.0;
        if !valid {
            return Err(Error::Mesh(format!(
                "Mohr-Coulomb: needs cohesion >= 0, 0 <= dilation_angle <= friction_angle < 90 \
                 and some strength: {self:?}"
            )));
        }
        let (sin_phi, cos_phi) = phi.to_radians().sin_cos();
        let values = [c, sin_phi, cos_phi, psi.to_radians().sin()];
        let f = data.field_mut("mohr_coulomb")?;
        elems.for_each(|e| f.entity_mut(e).copy_from_slice(&values));
        Ok(())
    }

    /// Start `elems`, made of `element` with [`MohrCoulomb`], from a stress. `stress` returns it for
    /// a position, Voigt, tension positive. Displacements count from that state. The stress has
    /// to be in equilibrium with the loads, for example with the residual at zero displacement as
    /// `external_force`. Fails if it exceeds the strength, and for finite strain.
    ///
    /// It is kept as the plastic strain that gives this stress without deformation, so the history
    /// variables 0-5 are not zero at the start; `equivalent_plastic_strain` is.
    ///
    /// Call this after [`PluginManager::setup`](crate::PluginManager::setup), after the fields
    /// `youngs_modulus` and `poisson_ratio` are set, and before the GPU assembler is created.
    pub fn set_initial_stress(
        &self,
        data: &mut GlobalData,
        element: &Solid,
        elems: Range<usize>,
        stress: impl Fn([f64; 3]) -> [f64; 6],
    ) -> Result<()> {
        let bad = |e: String| Err(Error::Mesh(format!("Mohr-Coulomb: {e}")));
        let name = ElementKernel::name(element).to_string();
        if ["_ul_", "_tl_"].iter().any(|k| name.contains(k)) {
            return bad("an initial stress needs the law for small strain".into());
        }
        let (sin, cos) = self.friction_angle.to_radians().sin_cos();
        for e in elems {
            let young = data.field("youngs_modulus")?.get(e, 0);
            let nu = data.field("poisson_ratio")?.get(e, 0);
            if !(young > 0.0 && young.is_finite()) {
                return bad("an initial stress needs youngs_modulus first".into());
            }
            let mut states = Vec::new();
            for x in element.integration_points(data, e) {
                let s = stress(x);
                let (p, _) =
                    eigen_descending(&[[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]]);
                let f = (p[0] - p[2]) + (p[0] + p[2]) * sin - 2.0 * self.cohesion * cos;
                let size = p[0].abs() + p[2].abs() + self.cohesion;
                if f.is_nan() || f > 1e-9 * size {
                    return bad(format!(
                        "the initial stress {s:?} at {x:?} exceeds the strength"
                    ));
                }
                let sum = s[0] + s[1] + s[2];
                states.extend((0..6).map(|i| match i < 3 {
                    true => -((1.0 + nu) * s[i] - nu * sum) / young,
                    false => -2.0 * (1.0 + nu) * s[i] / young,
                }));
                states.push(0.0);
            }
            for suffix in ["_state", "_state_old"] {
                let f = data.field_mut(&format!("{name}{suffix}"))?;
                f.entity_mut(e).copy_from_slice(&states);
            }
        }
        Ok(())
    }
}

const WGSL: &str = r#"
// Gradient of the yield function (s = sin phi) or the potential (s = sin psi) for the
// principal stresses hi >= lo
fn mc_normal(hi: u32, lo: u32, s: real) -> vec3<real> {
    var n = vec3<real>();
    n[hi] = 1.0 + s;
    n[lo] = s - 1.0;
    return n;
}

struct McUpdate {
    plastic: bool,
    s: vec3<real>,          // principal stresses
    t: mat3x3<real>,        // d s_i / d eps_j at [j][i]
    shear: vec3<real>,      // (s_i - s_l) / (eps_i - eps_l) / 2 for l = i + 1, at most G
    dp: vec3<real>,         // principal increments of the plastic strain
    p: real,                // and of the equivalent plastic strain
}

// Update for the principal elastic trial strains, the largest first. The cohesion is
// multiplied by `scale`.
fn mc_update(e: u32, eps: vec3<real>, scale: real) -> McUpdate {
    let E = youngs_modulus_get(e, 0u);
    let nu = poisson_ratio_get(e, 0u);
    let G2 = E / (1.0 + nu);                    // 2 G
    let L = G2 * nu / (1.0 - 2.0 * nu);         // Lame's first constant
    let sf = mohr_coulomb_get(e, 1u);
    let cf = mohr_coulomb_get(e, 2u);
    let sg = mohr_coulomb_get(e, 3u);
    let k = mohr_coulomb_get(e, 0u) * cf * scale;       // c cos(phi)
    let trial = G2 * eps + vec3<real>(L * (eps.x + eps.y + eps.z));

    var s = trial;
    var t: mat3x3<real>;        // d s_i / d eps_j at [j][i]
    for (var j = 0u; j < 3u; j++) { t[j] = vec3<real>(L); t[j][j] += G2; }
    let f = trial.x - trial.z + (trial.x + trial.z) * sf - 2.0 * k;
    let plastic = f > 0.0;
    if (plastic) {
        let vol = 4.0 * L * sf * sg;
        let aa = vol + 2.0 * G2 * (1.0 + sf * sg);
        let dm = vec3<real>(2.0 * L * sg) + G2 * mc_normal(0u, 2u, sg);     // D dg
        let dn = vec3<real>(2.0 * L * sf) + G2 * mc_normal(0u, 2u, sf);     // D df
        s = trial - dm * (f / aa);
        let left = s.y > s.x;
        let right = s.y < s.z;
        if (!(left || right)) {
            for (var j = 0u; j < 3u; j++) { t[j] -= dm * (dn[j] / aa); }
        } else {
            var found = false;
            for (var side = 0u; side < 2u && !found; side++) {
                if (!select(right, left, side == 0u)) { continue; }
                let hi = select(0u, 1u, side == 0u);        // second plane
                let lo = hi + 1u;
                var bb = vol;
                if (side == 0u) { bb += G2 * (1.0 - sf) * (1.0 - sg); } else { bb += G2 * (1.0 + sf) * (1.0 + sg); }
                let f2 = trial[hi] - trial[lo] + (trial[hi] + trial[lo]) * sf - 2.0 * k;
                let det = (aa - bb) * (aa + bb);
                let g1 = (aa * f - bb * f2) / det;
                let g2 = (aa * f2 - bb * f) / det;
                let dm2 = vec3<real>(2.0 * L * sg) + G2 * mc_normal(hi, lo, sg);
                let dn2 = vec3<real>(2.0 * L * sf) + G2 * mc_normal(hi, lo, sf);
                s = trial - dm * g1 - dm2 * g2;
                if (side == 0u) {
                    s.x = 0.5 * (s.x + s.y);
                    s.y = s.x;
                    s.z = (s.x * (1.0 + sf) - 2.0 * k) / (1.0 - sf);
                } else {
                    s.y = 0.5 * (s.y + s.z);
                    s.z = s.y;
                    s.x = (s.y * (1.0 - sf) + 2.0 * k) / (1.0 + sf);
                }
                found = s.x * sf <= k;      // not beyond the apex
                if (found) {
                    for (var j = 0u; j < 3u; j++) {
                        t[j] -= dm * ((aa * dn[j] - bb * dn2[j]) / det) + dm2 * ((aa * dn2[j] - bb * dn[j]) / det);
                    }
                }
            }
            if (!found) {
                s = vec3<real>(k / sf);
                t = mat3x3<real>();
            }
        }
    }

    var u: McUpdate;
    u.plastic = plastic;
    u.s = s;
    u.t = t;
    for (var i = 0u; i < 3u; i++) {
        let l = (i + 1u) % 3u;
        u.shear[i] = 0.5 * G2;
        if (plastic) {
            let d = abs(trial[i] - trial[l]);
            if (d > 0.0) { u.shear[i] *= min(abs(s[i] - s[l]) / d, real(1.0)); } else { u.shear[i] = 0.0; }
        }
    }
    if (plastic) {
        // plastic strain from the stress that was given up
        let ds = trial - s;
        let mean = (ds.x + ds.y + ds.z) / 3.0;
        let dev = (ds - vec3<real>(mean)) / G2;
        u.dp = dev + vec3<real>(mean / (3.0 * L + G2));
        u.p = sqrt(dot(dev, dev) * 2.0 / 3.0);
    }
    return u;
}

// Whether the parameters are set. If not, the stress is not finite.
fn mc_ready(mp: ptr<function, MaterialPoint>) -> bool {
    let cf = mohr_coulomb_get((*mp).elem, 2u);
    if (cf > 0.0) { return true; }
    for (var i = 0u; i < 6u; i++) { (*mp).stress[i] = -1.0 / max(min(cf, real(0.0)), real(0.0)); }
    return false;
}
"#;

const SMALL_WGSL: &str = r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    if (!mc_ready(mp)) { return; }
    // principal values of the elastic trial strain
    var w: array<real, 6>;
    for (var i = 0u; i < 6u; i++) { w[i] = (*mp).strain[i] - (*mp).state[i]; }
    var a = mat3x3<real>(vec3<real>(w[0], 0.5 * w[3], 0.5 * w[5]), vec3<real>(0.5 * w[3], w[1], 0.5 * w[4]),
                         vec3<real>(0.5 * w[5], 0.5 * w[4], w[2]));
    var n = eigen_descending(&a);
    var u = mc_update((*mp).elem, vec3<real>(a[0][0], a[1][1], a[2][2]), real(1.0));

    // back to the axes of the model
    var rows = array<u32, 6>(0u, 1u, 2u, 0u, 1u, 0u);
    var cols = array<u32, 6>(0u, 1u, 2u, 1u, 2u, 2u);
    var md: array<array<real, 6>, 3>;   // n_i n_i
    var mo: array<array<real, 6>, 3>;   // n_i n_l + n_l n_i, l = i + 1
    for (var i = 0u; i < 3u; i++) {
        let l = (i + 1u) % 3u;
        for (var r = 0u; r < 6u; r++) {
            md[i][r] = n[i][rows[r]] * n[i][cols[r]];
            mo[i][r] = n[i][rows[r]] * n[l][cols[r]] + n[l][rows[r]] * n[i][cols[r]];
            (*mp).stress[r] += u.s[i] * md[i][r];
        }
    }
    for (var i = 0u; i < 3u; i++) {
        var row: array<real, 6>;
        for (var j = 0u; j < 3u; j++) {
            for (var c = 0u; c < 6u; c++) { row[c] += u.t[j][i] * md[j][c]; }
        }
        for (var r = 0u; r < 6u; r++) {
            for (var c = 0u; c < 6u; c++) {
                (*mp).tangent[6u * r + c] += md[i][r] * row[c] + u.shear[i] * mo[i][r] * mo[i][c];
            }
        }
    }

    if (u.plastic) {
        for (var i = 0u; i < 3u; i++) {
            for (var r = 0u; r < 6u; r++) {
                (*mp).state[r] += select(real(2.0), real(1.0), r < 3u) * u.dp[i] * md[i][r];
            }
        }
        (*mp).state[6] += u.p;
    }
}
"#;

const FINITE_WGSL: &str = r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    if (!mc_ready(mp)) { return; }
    let t = ls_trial(mp);
    if (!t.valid) { return; }
    // Kirchhoff stresses, so the cohesion takes the factor J
    var u = mc_update((*mp).elem, t.eps, t.j);
    if (u.plastic) {
        // derivative by ln J through the cohesion
        let dj = u.s - u.t * t.eps;
        for (var j = 0u; j < 3u; j++) { u.t[j] += dj; }
        ls_flow(mp, t, u.dp);
        (*mp).state[6] += u.p;
    }
    ls_output(mp, t, u.s, u.t, u.shear);
}
"#;

type Vec3 = [f64; 3];

/// Gradient of the yield function (`s = sin phi`) or the potential (`s = sin psi`) for
/// the principal stresses `hi >= lo`.
fn normal(hi: usize, lo: usize, s: f64) -> Vec3 {
    let mut n = [0.0; 3];
    n[hi] = 1.0 + s;
    n[lo] = s - 1.0;
    n
}

/// Elastic constants and strength of a point.
struct Point {
    /// Twice the shear modulus.
    g2: f64,
    /// Lame's first constant.
    l: f64,
    sin_phi: f64,
    sin_psi: f64,
    /// `c cos(phi)`
    k: f64,
}

impl Point {
    /// `D v` for the gradient `v` of the yield function or potential, `s` its sine.
    fn elastic(&self, v: Vec3, s: f64) -> Vec3 {
        v.map(|v| 2.0 * self.l * s + self.g2 * v)
    }
    fn yield_function(&self, hi: f64, lo: f64) -> f64 {
        hi - lo + (hi + lo) * self.sin_phi - 2.0 * self.k
    }

    /// Principal stresses, the largest first, for the trial stresses, and their
    /// derivative `[i][j]` by the principal trial strains; `None` if the point does not
    /// yield.
    fn return_map(&self, trial: Vec3) -> Option<(Vec3, [Vec3; 3])> {
        let (sf, sg, k) = (self.sin_phi, self.sin_psi, self.k);
        let f = self.yield_function(trial[0], trial[2]);
        if f.is_nan() || f <= 0.0 {
            return None;
        }
        let d = |i: usize, j: usize| self.l + if i == j { self.g2 } else { 0.0 };
        let matrix =
            |f: &dyn Fn(usize, usize) -> f64| [0, 1, 2].map(|i| [0, 1, 2].map(|j| f(i, j)));
        // products df D dg of a face with itself and with its neighbours
        let volume = 4.0 * self.l * sf * sg;
        let a = volume + 2.0 * self.g2 * (1.0 + sf * sg);
        let dm = self.elastic(normal(0, 2, sg), sg);
        let dn = self.elastic(normal(0, 2, sf), sf);

        let s = [0, 1, 2].map(|i| trial[i] - dm[i] * f / a);
        let (left, right) = (s[1] > s[0], s[1] < s[2]);
        if !left && !right {
            return Some((s, matrix(&|i, j| d(i, j) - dm[i] * dn[j] / a)));
        }
        for (is_left, _) in [(true, left), (false, right)].into_iter().filter(|e| e.1) {
            let (hi, lo) = if is_left { (1, 2) } else { (0, 1) }; // second face
            let sign = if is_left { -1.0 } else { 1.0 };
            let b = volume + self.g2 * (1.0 + sign * sf) * (1.0 + sign * sg);
            let f2 = self.yield_function(trial[hi], trial[lo]);
            let det = (a - b) * (a + b);
            let (g1, g2) = ((a * f - b * f2) / det, (a * f2 - b * f) / det);
            let dm2 = self.elastic(normal(hi, lo, sg), sg);
            let dn2 = self.elastic(normal(hi, lo, sf), sf);
            let s = [0, 1, 2].map(|i| trial[i] - dm[i] * g1 - dm2[i] * g2);
            // exactly on the edge
            let s = if is_left {
                let x = 0.5 * (s[0] + s[1]);
                [x, x, (x * (1.0 + sf) - 2.0 * k) / (1.0 - sf)]
            } else {
                let x = 0.5 * (s[1] + s[2]);
                [(x * (1.0 - sf) + 2.0 * k) / (1.0 + sf), x, x]
            };
            // not beyond the apex
            if s[0] * sf <= k {
                let t = matrix(&|i, j| {
                    let (n1, n2) = (a * dn[j] - b * dn2[j], a * dn2[j] - b * dn[j]);
                    d(i, j) - (dm[i] * n1 + dm2[i] * n2) / det
                });
                return Some((s, t));
            }
        }
        Some(([k / sf; 3], [[0.0; 3]; 3]))
    }
}

/// Result for the principal elastic trial strains of a point.
struct Update {
    plastic: bool,
    /// Principal stresses and their derivative `[i][j]` by the trial strains.
    stress: Vec3,
    tangent: Mat3,
    /// `(s_i - s_l) / (eps_i - eps_l) / 2` for `l = i + 1`, at most G.
    shear: Vec3,
    /// Principal increments of the plastic strain, and of the equivalent one.
    dp: Vec3,
    p: f64,
}

impl Point {
    /// Parameters of an element, with the cohesion multiplied by `scale`. `None` if they
    /// are not set.
    fn new(data: &GlobalData, e: usize, scale: f64) -> Option<Self> {
        let field = |name| (data.field(name).expect("registered by the law")).entity(e);
        let (young, nu) = (field("youngs_modulus")[0], field("poisson_ratio")[0]);
        let &[c, sin_phi, cos_phi, sin_psi] = field("mohr_coulomb") else {
            unreachable!("the field has 4 components")
        };
        let g2 = young / (1.0 + nu);
        (cos_phi > 0.0).then_some(Self {
            g2,
            l: g2 * nu / (1.0 - 2.0 * nu),
            sin_phi,
            sin_psi,
            k: c * cos_phi * scale,
        })
    }

    /// For the principal elastic trial strains, the largest first.
    fn update(&self, eps: Vec3) -> Update {
        let g2 = self.g2;
        let mean = self.l * eps.iter().sum::<f64>();
        let trial = eps.map(|e| g2 * e + mean);
        let Some((stress, tangent)) = self.return_map(trial) else {
            return Update {
                plastic: false,
                stress: trial,
                tangent: mat3(|i, j| self.l + if i == j { g2 } else { 0.0 }),
                shear: [0.5 * g2; 3],
                dp: [0.0; 3],
                p: 0.0,
            };
        };
        let shear = [0, 1, 2].map(|i| {
            let l = (i + 1) % 3;
            let d = (trial[i] - trial[l]).abs();
            match d > 0.0 {
                true => 0.5 * g2 * ((stress[i] - stress[l]).abs() / d).min(1.0),
                false => 0.0, // equal trial stresses return to an edge
            }
        });
        // plastic strain from the stress that was given up
        let ds = [0, 1, 2].map(|i| trial[i] - stress[i]);
        let mean = ds.iter().sum::<f64>() / 3.0;
        let dev = ds.map(|d| (d - mean) / g2);
        Update {
            plastic: true,
            stress,
            tangent,
            shear,
            dp: dev.map(|d| d + mean / (3.0 * self.l + g2)),
            p: (dev.iter().map(|d| d * d).sum::<f64>() * 2.0 / 3.0).sqrt(),
        }
    }
}

/// History variable of the equivalent plastic strain.
const P: usize = 6;

fn fields() -> Vec<FieldSpec> {
    let mut f = LinearElastic.fields();
    // cohesion, sin(phi), cos(phi), sin(psi)
    f.push(FieldSpec::element("mohr_coulomb", 4));
    f
}

impl ConstitutiveLaw for MohrCoulomb {
    fn name(&self) -> &str {
        "mohr_coulomb"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        fields()
    }
    fn num_state(&self) -> usize {
        P + 1
    }
    fn averages(&self) -> Vec<(&str, usize)> {
        vec![("equivalent_plastic_strain", P)]
    }
    fn wgsl(&self) -> String {
        format!("{EIGEN_WGSL}{WGSL}{SMALL_WGSL}")
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl CpuConstitutiveLaw for MohrCoulomb {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let w: [f64; 6] = std::array::from_fn(|i| mp.strain[i] - mp.state[i]);
        let point = Point::new(data, mp.elem, 1.0).filter(|_| w.iter().all(|w| w.is_finite()));
        let Some(point) = point else {
            mp.stress = [f64::NEG_INFINITY; 6];
            return;
        };
        let (eps, n) = eigen_descending(&[
            [w[0], 0.5 * w[3], 0.5 * w[5]],
            [0.5 * w[3], w[1], 0.5 * w[4]],
            [0.5 * w[5], 0.5 * w[4], w[2]],
        ]);
        let u = point.update(eps);

        // back to the axes of the model: n_i n_i, and n_i n_l + n_l n_i for l = i + 1
        let md: [[f64; 6]; 3] = n.map(|n| PAIRS.map(|(r, c)| n[r] * n[c]));
        for i in 0..3 {
            let l = (i + 1) % 3;
            let mo = PAIRS.map(|(r, c)| n[i][r] * n[l][c] + n[l][r] * n[i][c]);
            for r in 0..6 {
                mp.stress[r] += u.stress[i] * md[i][r];
                mp.state[r] += if r < 3 { 1.0 } else { 2.0 } * u.dp[i] * md[i][r];
                for c in 0..6 {
                    let normal: f64 = (0..3).map(|j| u.tangent[i][j] * md[j][c]).sum();
                    mp.tangent[r][c] += md[i][r] * normal + u.shear[i] * mo[r] * mo[c];
                }
            }
        }
        mp.state[P] += u.p;
    }
}

impl ConstitutiveLaw for FiniteMohrCoulomb {
    fn name(&self) -> &str {
        "mohr_coulomb"
    }
    fn accepts(&self, measure: StrainMeasure) -> bool {
        measure == StrainMeasure::Almansi
    }
    fn fields(&self) -> Vec<FieldSpec> {
        fields()
    }
    fn num_state(&self) -> usize {
        P + 1
    }
    fn averages(&self) -> Vec<(&str, usize)> {
        vec![("equivalent_plastic_strain", P)]
    }
    fn wgsl(&self) -> String {
        format!("{EIGEN_WGSL}{MATH_WGSL}{LOG_STRAIN_WGSL}{WGSL}{FINITE_WGSL}")
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl CpuConstitutiveLaw for FiniteMohrCoulomb {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let Some(trial) = LogStrain::trial(mp) else {
            return;
        };
        // Kirchhoff stresses, so the cohesion takes the factor J
        let Some(point) = Point::new(data, mp.elem, trial.j) else {
            mp.stress = [f64::NEG_INFINITY; 6];
            return;
        };
        let mut u = point.update(trial.strain);
        if u.plastic {
            // The return is homogeneous of degree one in the trial strains and the
            // cohesion together, which gives the derivative by ln J through the cohesion.
            for (row, s) in u.tangent.iter_mut().zip(u.stress) {
                let dj = s - row
                    .iter()
                    .zip(trial.strain)
                    .map(|(t, e)| t * e)
                    .sum::<f64>();
                row.iter_mut().for_each(|t| *t += dj);
            }
            trial.flow(&mut mp.state, u.dp);
            mp.state[P] += u.p;
        }
        trial.output(mp, u.stress, &u.tangent, u.shear);
    }
}
