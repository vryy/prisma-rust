//! St. Venant-Kirchhoff material: linear elasticity for large rotations.
//!
//! ```text
//! S     = lam tr(E) I + 2 mu E
//! sigma = F S F^T / J = (lam tr(E) b + 2 mu b e b) / J,   b = (I - 2e)^-1,  tr(E) = tr(e b)
//! ```
//!
//! Reads `youngs_modulus` and `poisson_ratio` (elem), the same fields as
//! [`LinearElastic`], which is its small-strain limit. No history.
//!
//! Meant for small strains with any rotation. The material softens under
//! strong compression and offers no resistance to being turned inside out; use
//! [`NeoHookean`](crate::materials::NeoHookean) for large strains.

use crate::constitutive::{ConstitutiveLaw, CpuConstitutiveLaw, MaterialPoint};
use crate::data::GlobalData;
use crate::field::FieldSpec;
use crate::kinematics::StrainMeasure;
use crate::materials::LinearElastic;
use crate::tensor::{cofactor, det, mat3, mul};

const SPATIAL_WGSL: &str = r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let E  = youngs_modulus_get((*mp).elem, 0u);
    let nu = poisson_ratio_get((*mp).elem, 0u);
    let lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu  = E / (2.0 * (1.0 + nu));

    let v = (*mp).strain;
    let e = mat3x3<real>(
        vec3<real>(v[0], 0.5 * v[3], 0.5 * v[5]),
        vec3<real>(0.5 * v[3], v[1], 0.5 * v[4]),
        vec3<real>(0.5 * v[5], 0.5 * v[4], v[2]));
    let I3 = mat3x3<real>(vec3<real>(1.0, 0.0, 0.0), vec3<real>(0.0, 1.0, 0.0), vec3<real>(0.0, 0.0, 1.0));
    let m = I3 - 2.0 * e;
    let dm = dot(m[0], cross(m[1], m[2]));
    let b = mat3x3<real>(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])) * (1.0 / dm);
    let f = (*mp).def_grad;
    var ji = sqrt(dm);          // 1 / J
    if (dot(f[0], cross(f[1], f[2])) < 0.0) { ji = -ji; }

    let eb = e * b;
    let beb = b * eb;
    let p = lam * (eb[0][0] + eb[1][1] + eb[2][2]);
    var rows = array<u32, 6>(0u, 1u, 2u, 0u, 1u, 0u);
    var cols = array<u32, 6>(0u, 1u, 2u, 1u, 2u, 2u);
    for (var s = 0u; s < 6u; s++) {
        let i = rows[s]; let j = cols[s];
        (*mp).stress[s] = ji * (p * b[j][i] + 2.0 * mu * beb[j][i]);
        for (var t = 0u; t < 6u; t++) {
            let k = rows[t]; let l = cols[t];
            (*mp).tangent[6u * s + t] = ji * (lam * b[j][i] * b[l][k]
                + mu * (b[k][i] * b[l][j] + b[l][i] * b[k][j]));
        }
    }
}
"#;

/// St. Venant-Kirchhoff material, in the form the kinematics asks for. Both
/// forms are the same material and give the same residual and stiffness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StVenantKirchhoff {
    /// Second Piola-Kirchhoff stress from the Green-Lagrange strain, for
    /// [`TotalLagrangian`](crate::kinematics::TotalLagrangian).
    Material,
    /// Cauchy stress from the Almansi strain, for
    /// [`UpdatedLagrangian`](crate::kinematics::UpdatedLagrangian).
    Spatial,
}

impl ConstitutiveLaw for StVenantKirchhoff {
    fn name(&self) -> &str {
        "svk"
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
        match self {
            Self::Material => LinearElastic.wgsl(),
            Self::Spatial => SPATIAL_WGSL.to_string(),
        }
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

/// Matrix indices of the Voigt components.
const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)];

impl CpuConstitutiveLaw for StVenantKirchhoff {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        if *self == Self::Material {
            return CpuConstitutiveLaw::evaluate(&LinearElastic, data, mp);
        }
        let em = data.field("youngs_modulus").unwrap().get(mp.elem, 0);
        let nu = data.field("poisson_ratio").unwrap().get(mp.elem, 0);
        let lam = em * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let mu = em / (2.0 * (1.0 + nu));

        let v = mp.strain;
        let e = [
            [v[0], 0.5 * v[3], 0.5 * v[5]],
            [0.5 * v[3], v[1], 0.5 * v[4]],
            [0.5 * v[5], 0.5 * v[4], v[2]],
        ];
        let m = mat3(|i, j| if i == j { 1.0 } else { 0.0 } - 2.0 * e[i][j]);
        let dm = det(&m);
        let b = cofactor(&m).map(|r| r.map(|c| c / dm));
        let ji = dm.sqrt().copysign(det(&mp.def_grad)); // 1 / J
        let eb = mul(&e, &b);
        let beb = mul(&b, &eb);
        let p = lam * (eb[0][0] + eb[1][1] + eb[2][2]);
        for (s, (i, j)) in PAIRS.into_iter().enumerate() {
            mp.stress[s] = ji * (p * b[i][j] + 2.0 * mu * beb[i][j]);
            for (t, (k, l)) in PAIRS.into_iter().enumerate() {
                mp.tangent[s][t] =
                    ji * (lam * b[i][j] * b[k][l] + mu * (b[i][k] * b[j][l] + b[i][l] * b[j][k]));
            }
        }
    }
}
