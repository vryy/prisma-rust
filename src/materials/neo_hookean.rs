//! Compressible neo-Hookean material for finite strain.
//!
//! ```text
//! W = mu/2 (tr C - 3) - mu ln J + lam/2 (ln J)^2
//! S     = mu (I - C^-1) + lam ln J C^-1
//! sigma = (mu (b - I) + lam ln J I) / J
//! ```
//!
//! Reads `youngs_modulus` and `poisson_ratio` (elem), the same fields as
//! [`LinearElastic`], which is its small-strain limit.
//! No history.

use crate::constitutive::{ConstitutiveLaw, CpuConstitutiveLaw, MaterialPoint};
use crate::data::GlobalData;
use crate::field::FieldSpec;
use crate::kinematics::StrainMeasure;
use crate::materials::LinearElastic;
use crate::tensor::{cofactor, det, mat3, mul};

// Everything is computed from a = C - I = 2E (material) or a = b^-1 - I = -2e
// (spatial) instead of from F, so small strains keep their accuracy in f32:
//   I - C^-1 = C^-1 a,   b - I = -b a,   J^2 = det(I + a) or 1 / det(I + a).
const WGSL: &str = r#"
// ln(1 + d) for `real`; the built-in log has no f64 version
fn nh_log1p(d: real) -> real {
    var m = 1.0 + d;
    var y = d / (2.0 + d);
    var n = real(0.0);
    for (var i = 0u; i < 1100u && m > 1.5; i++)  { m *= 0.5; n += 1.0; }
    for (var i = 0u; i < 1100u && m < 0.75; i++) { m *= 2.0; n -= 1.0; }
    if (n != 0.0) { y = (m - 1.0) / (m + 1.0); }
    // 2 atanh(y), |y| <= 0.2
    var t = y;
    var s = y;
    for (var k = 3u; k < 27u; k += 2u) { t *= y * y; s += t / real(k); }
    return 2.0 * s + n * NH_LN2;
}

fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let E  = youngs_modulus_get((*mp).elem, 0u);
    let nu = poisson_ratio_get((*mp).elem, 0u);
    let lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu  = E / (2.0 * (1.0 + nu));

    let e = (*mp).strain;
    let a = mat3x3<real>(
        vec3<real>(2.0 * e[0], e[3], e[5]),
        vec3<real>(e[3], 2.0 * e[1], e[4]),
        vec3<real>(e[5], e[4], 2.0 * e[2])) * NH_SIGN;
    // d = det(I + a) - 1
    let d = a[0][0] + a[1][1] + a[2][2]
        + a[0][0] * a[1][1] - a[0][1] * a[0][1]
        + a[1][1] * a[2][2] - a[1][2] * a[1][2]
        + a[0][0] * a[2][2] - a[0][2] * a[0][2]
        + dot(a[0], cross(a[1], a[2]));
    let I3 = mat3x3<real>(vec3<real>(1.0, 0.0, 0.0), vec3<real>(0.0, 1.0, 0.0), vec3<real>(0.0, 0.0, 1.0));
    let m = I3 + a;
    let mi = mat3x3<real>(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])) * (1.0 / (1.0 + d));

    let f = (*mp).def_grad;
    let jf = dot(f[0], cross(f[1], f[2]));
    var p = lam * 0.5 * NH_SIGN * nh_log1p(d);  // lam ln J
    if (!(jf > 0.0 && 1.0 + d > 0.0)) { p = -1.0 / max(jf, real(0.0)); }  // inverted: -inf

    var rows = array<u32, 6>(0u, 1u, 2u, 0u, 1u, 0u);
    var cols = array<u32, 6>(0u, 1u, 2u, 1u, 2u, 2u);
    let ma = mi * a * (mu * NH_SIGN);
    if (NH_SPATIAL) {
        let ji = sqrt(1.0 + d);     // 1 / J
        for (var i = 0u; i < 6u; i++) { (*mp).stress[i] = ji * ma[cols[i]][rows[i]]; }
        for (var i = 0u; i < 3u; i++) {
            (*mp).stress[i] += ji * p;
            for (var j = 0u; j < 3u; j++) { (*mp).tangent[6u * i + j] = ji * lam; }
            (*mp).tangent[7u * i] += 2.0 * ji * (mu - p);
            (*mp).tangent[7u * (i + 3u)] = ji * (mu - p);
        }
    } else {
        for (var s = 0u; s < 6u; s++) {
            let i = rows[s]; let j = cols[s];
            (*mp).stress[s] = ma[j][i] + p * mi[j][i];
            for (var t = 0u; t < 6u; t++) {
                let k = rows[t]; let l = cols[t];
                (*mp).tangent[6u * s + t] = lam * mi[j][i] * mi[l][k]
                    + (mu - p) * (mi[k][i] * mi[l][j] + mi[l][i] * mi[k][j]);
            }
        }
    }
}
"#;

/// Compressible neo-Hookean material, in the form the kinematics asks for.
/// Both forms are the same material and give the same residual and stiffness.
///
/// Where an element is inverted (`det F <= 0`) stress and tangent are not
/// finite, and so neither are the assembled `R` and `K`: a Newton loop should
/// check for this and retry with a smaller step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeoHookean {
    /// Second Piola-Kirchhoff stress from the Green-Lagrange strain, for
    /// [`TotalLagrangian`](crate::kinematics::TotalLagrangian).
    Material,
    /// Cauchy stress from the Almansi strain, for
    /// [`UpdatedLagrangian`](crate::kinematics::UpdatedLagrangian).
    Spatial,
}

impl NeoHookean {
    /// `+1` if the strain gives `C`, `-1` if it gives `b^-1`.
    fn sign(self) -> f64 {
        match self {
            Self::Material => 1.0,
            Self::Spatial => -1.0,
        }
    }
}

impl ConstitutiveLaw for NeoHookean {
    fn name(&self) -> &str {
        "neo_hooke"
    }
    fn accepts(&self, measure: StrainMeasure) -> bool {
        measure
            == match self {
                Self::Material => StrainMeasure::GreenLagrange,
                Self::Spatial => StrainMeasure::Almansi,
            }
    }
    fn fields(&self) -> Vec<FieldSpec> {
        LinearElastic.fields()
    }
    fn wgsl(&self) -> String {
        format!(
            "const NH_SPATIAL: bool = {};\nconst NH_SIGN: real = {:?};\n\
             const NH_LN2: real = {:?};\n{WGSL}",
            *self == Self::Spatial,
            self.sign(),
            std::f64::consts::LN_2,
        )
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

/// Matrix indices of the Voigt components.
const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)];

impl CpuConstitutiveLaw for NeoHookean {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let em = data.field("youngs_modulus").unwrap().get(mp.elem, 0);
        let nu = data.field("poisson_ratio").unwrap().get(mp.elem, 0);
        let lam = em * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let mu = em / (2.0 * (1.0 + nu));

        let sign = self.sign();
        let e = mp.strain;
        let a = [
            [2.0 * e[0], e[3], e[5]],
            [e[3], 2.0 * e[1], e[4]],
            [e[5], e[4], 2.0 * e[2]],
        ]
        .map(|r| r.map(|v| sign * v));
        let ca = cofactor(&a);
        // d = det(I + a) - 1
        let d = (0..3).map(|i| a[i][i] + ca[i][i]).sum::<f64>() + det(&a);
        let m = mat3(|i, j| a[i][j] + if i == j { 1.0 } else { 0.0 });
        let mi = cofactor(&m).map(|r| r.map(|v| v / (1.0 + d)));
        // lam ln J
        let p = if det(&mp.def_grad) > 0.0 && 1.0 + d > 0.0 {
            0.5 * lam * sign * d.ln_1p()
        } else {
            f64::NEG_INFINITY
        };

        let ma = mul(&mi, &a).map(|r| r.map(|v| mu * sign * v));
        match self {
            Self::Spatial => {
                let ji = (1.0 + d).sqrt(); // 1 / J
                for (s, (i, j)) in PAIRS.into_iter().enumerate() {
                    mp.stress[s] = ji * ma[i][j];
                }
                for i in 0..3 {
                    mp.stress[i] += ji * p;
                    for j in 0..3 {
                        mp.tangent[i][j] = ji * lam;
                    }
                    mp.tangent[i][i] += 2.0 * ji * (mu - p);
                    mp.tangent[i + 3][i + 3] = ji * (mu - p);
                }
            }
            Self::Material => {
                for (s, (i, j)) in PAIRS.into_iter().enumerate() {
                    mp.stress[s] = ma[i][j] + p * mi[i][j];
                    for (t, (k, l)) in PAIRS.into_iter().enumerate() {
                        mp.tangent[s][t] = lam * mi[i][j] * mi[k][l]
                            + (mu - p) * (mi[i][k] * mi[j][l] + mi[i][l] * mi[j][k]);
                    }
                }
            }
        }
    }
}
