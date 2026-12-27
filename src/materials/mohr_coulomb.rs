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
//! isotropic, strains are small, and there is no hardening.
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
//! | 0-5 | plastic strain, Voigt, engineering shear |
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
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::materials::LinearElastic;
use crate::tensor::{EIGEN_WGSL, eigen_symmetric};
use std::ops::Range;

/// The law; see the [module docs](self).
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

/// Strength parameters of [`MohrCoulomb`].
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

fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let e = (*mp).elem;
    let E = youngs_modulus_get(e, 0u);
    let nu = poisson_ratio_get(e, 0u);
    let G2 = E / (1.0 + nu);                    // 2 G
    let L = G2 * nu / (1.0 - 2.0 * nu);         // Lame's first constant
    let sf = mohr_coulomb_get(e, 1u);
    let cf = mohr_coulomb_get(e, 2u);
    let sg = mohr_coulomb_get(e, 3u);
    let k = mohr_coulomb_get(e, 0u) * cf;       // c cos(phi)
    if (!(cf > 0.0)) {                          // parameters not set: not finite
        for (var i = 0u; i < 6u; i++) { (*mp).stress[i] = -1.0 / max(min(cf, real(0.0)), real(0.0)); }
        return;
    }

    // principal values of the elastic trial strain, the largest first
    var w: array<real, 6>;
    for (var i = 0u; i < 6u; i++) { w[i] = (*mp).strain[i] - (*mp).state[i]; }
    var a = mat3x3<real>(vec3<real>(w[0], 0.5 * w[3], 0.5 * w[5]), vec3<real>(0.5 * w[3], w[1], 0.5 * w[4]),
                         vec3<real>(0.5 * w[5], 0.5 * w[4], w[2]));
    var n = eigen_symmetric(&a);
    var eps = vec3<real>(a[0][0], a[1][1], a[2][2]);
    for (var i = 0u; i < 3u; i++) {
        let p = select(0u, 1u, i == 1u);
        if (eps[p] < eps[p + 1u]) {
            let x = eps[p]; eps[p] = eps[p + 1u]; eps[p + 1u] = x;
            let v = n[p]; n[p] = n[p + 1u]; n[p + 1u] = v;
        }
    }
    let tr = w[0] + w[1] + w[2];
    let trial = G2 * eps + vec3<real>(L * tr);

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

    // back to the axes of the model
    var rows = array<u32, 6>(0u, 1u, 2u, 0u, 1u, 0u);
    var cols = array<u32, 6>(0u, 1u, 2u, 1u, 2u, 2u);
    var md: array<array<real, 6>, 3>;   // n_i n_i
    var mo: array<array<real, 6>, 3>;   // n_i n_l + n_l n_i, l = i + 1
    var shear: vec3<real>;
    for (var i = 0u; i < 3u; i++) {
        let l = (i + 1u) % 3u;
        for (var r = 0u; r < 6u; r++) {
            md[i][r] = n[i][rows[r]] * n[i][cols[r]];
            mo[i][r] = n[i][rows[r]] * n[l][cols[r]] + n[l][rows[r]] * n[i][cols[r]];
            (*mp).stress[r] += s[i] * md[i][r];
        }
        // (s_i - s_l) / (eps_i - eps_l) / 2, at most G
        shear[i] = 0.5 * G2;
        if (plastic) {
            let d = abs(trial[i] - trial[l]);
            if (d > 0.0) { shear[i] *= min(abs(s[i] - s[l]) / d, real(1.0)); } else { shear[i] = 0.0; }
        }
    }
    for (var i = 0u; i < 3u; i++) {
        var row: array<real, 6>;
        for (var j = 0u; j < 3u; j++) {
            for (var c = 0u; c < 6u; c++) { row[c] += t[j][i] * md[j][c]; }
        }
        for (var r = 0u; r < 6u; r++) {
            for (var c = 0u; c < 6u; c++) {
                (*mp).tangent[6u * r + c] += md[i][r] * row[c] + shear[i] * mo[i][r] * mo[i][c];
            }
        }
    }

    if (plastic) {
        // plastic strain from the stress that was given up
        let ds = trial - s;
        let mean = (ds.x + ds.y + ds.z) / 3.0;
        let dev = (ds - vec3<real>(mean)) / G2;
        let dp = dev + vec3<real>(mean / (3.0 * L + G2));
        for (var i = 0u; i < 3u; i++) {
            for (var r = 0u; r < 6u; r++) {
                (*mp).state[r] += select(real(2.0), real(1.0), r < 3u) * dp[i] * md[i][r];
            }
        }
        (*mp).state[6] += sqrt(dot(dev, dev) * 2.0 / 3.0);
    }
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

/// Matrix indices of the Voigt components.
const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)];

/// History variable of the equivalent plastic strain.
const P: usize = 6;

impl ConstitutiveLaw for MohrCoulomb {
    fn name(&self) -> &str {
        "mohr_coulomb"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        let mut f = LinearElastic.fields();
        // cohesion, sin(phi), cos(phi), sin(psi)
        f.push(FieldSpec::element("mohr_coulomb", 4));
        f
    }
    fn num_state(&self) -> usize {
        P + 1
    }
    fn averages(&self) -> Vec<(&str, usize)> {
        vec![("equivalent_plastic_strain", P)]
    }
    fn wgsl(&self) -> String {
        format!("{EIGEN_WGSL}{WGSL}")
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl CpuConstitutiveLaw for MohrCoulomb {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let field = |name| (data.field(name).expect("registered by the law")).entity(mp.elem);
        let (young, nu) = (field("youngs_modulus")[0], field("poisson_ratio")[0]);
        let &[c, sin_phi, cos_phi, sin_psi] = field("mohr_coulomb") else {
            unreachable!("the field has 4 components")
        };
        let g2 = young / (1.0 + nu);
        let point = Point {
            g2,
            l: g2 * nu / (1.0 - 2.0 * nu),
            sin_phi,
            sin_psi,
            k: c * cos_phi,
        };
        let w: [f64; 6] = std::array::from_fn(|i| mp.strain[i] - mp.state[i]);
        if cos_phi <= 0.0 || w.iter().any(|w| !w.is_finite()) {
            mp.stress = [f64::NEG_INFINITY; 6]; // parameters not set
            return;
        }

        // principal values of the elastic trial strain, the largest first
        let (eps, axes) = eigen_symmetric(&[
            [w[0], 0.5 * w[3], 0.5 * w[5]],
            [0.5 * w[3], w[1], 0.5 * w[4]],
            [0.5 * w[5], 0.5 * w[4], w[2]],
        ]);
        let mut order = [0, 1, 2];
        order.sort_by(|&i, &j| eps[j].total_cmp(&eps[i]));
        let n = order.map(|i| axes[i]);
        let mean = point.l * (w[0] + w[1] + w[2]);
        let trial = order.map(|i| g2 * eps[i] + mean);

        let result = point.return_map(trial);
        let plastic = result.is_some();
        let (s, t) = result.unwrap_or_else(|| {
            let t = |i, j| point.l + if i == j { g2 } else { 0.0 };
            (trial, [0, 1, 2].map(|i| [0, 1, 2].map(|j| t(i, j))))
        });

        // back to the axes of the model: n_i n_i, and n_i n_l + n_l n_i for l = i + 1
        let next = |i: usize| (i + 1) % 3;
        let md: [[f64; 6]; 3] = n.map(|n| PAIRS.map(|(r, c)| n[r] * n[c]));
        for i in 0..3 {
            let l = next(i);
            let mo = PAIRS.map(|(r, c)| n[i][r] * n[l][c] + n[l][r] * n[i][c]);
            // (s_i - s_l) / (eps_i - eps_l) / 2, at most G
            let d = (trial[i] - trial[l]).abs();
            let shear = 0.5
                * g2
                * match plastic {
                    false => 1.0,
                    true if d > 0.0 => ((s[i] - s[l]).abs() / d).min(1.0),
                    true => 0.0, // equal trial stresses return to an edge
                };
            for r in 0..6 {
                mp.stress[r] += s[i] * md[i][r];
                for c in 0..6 {
                    let normal: f64 = (0..3).map(|j| t[i][j] * md[j][c]).sum();
                    mp.tangent[r][c] += md[i][r] * normal + shear * mo[r] * mo[c];
                }
            }
        }

        if plastic {
            // plastic strain from the stress that was given up
            let ds = [0, 1, 2].map(|i| trial[i] - s[i]);
            let mean = ds.iter().sum::<f64>() / 3.0;
            let dev = ds.map(|d| (d - mean) / g2);
            for i in 0..3 {
                let dp = dev[i] + mean / (3.0 * point.l + g2);
                for r in 0..6 {
                    mp.state[r] += if r < 3 { 1.0 } else { 2.0 } * dp * md[i][r];
                }
            }
            mp.state[P] += (dev.iter().map(|d| d * d).sum::<f64>() * 2.0 / 3.0).sqrt();
        }
    }
}
