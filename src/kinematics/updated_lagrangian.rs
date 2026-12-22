//! Finite strain on the current configuration.

use super::{CpuKinematics, KinematicPoint, KinematicTerms, Kinematics, StrainMeasure};
use crate::data::GlobalData;
use crate::tensor::{cofactor, det, mat3, mul, transpose, voigt_strain};

// With l = H F^-1 = I - F^-1 the Almansi strain is sym(l) - l^T l / 2, free of
// the cancellation in I - F^-T F^-1.
const WGSL: &str = r#"
fn kinematics(kp: ptr<function, KinematicPoint>) {
    let f = (*kp).def_grad;
    let j = dot(f[0], cross(f[1], f[2]));
    let fit = mat3x3<real>(cross(f[1], f[2]), cross(f[2], f[0]), cross(f[0], f[1])) * (1.0 / j);
    let l = (*kp).grad_u * transpose(fit);  // du/dx
    let e = l - 0.5 * (transpose(l) * l);   // symmetric part is the Almansi strain
    (*kp).strain = array<real, 6>(e[0][0], e[1][1], e[2][2],
        e[1][0] + e[0][1], e[2][1] + e[1][2], e[2][0] + e[0][2]);
    (*kp).grad_map = fit;
    (*kp).vol = j;
}
"#;

/// Spatial (updated Lagrangian) formulation: Euler-Almansi strain
/// `(I - F^-T F^-1) / 2`, integrated over the deformed mesh. The law returns
/// the Cauchy stress, which is also what the element writes to `stress`.
///
/// `coords` stays the undeformed mesh and `displacement` the total
/// displacement; nothing is moved between steps and no history is kept.
/// Rate-form laws, which need a strain increment
/// ([`StrainMeasure::SpatialIncrement`]), are not covered.
pub struct UpdatedLagrangian;

impl Kinematics for UpdatedLagrangian {
    fn name(&self) -> &str {
        "ul"
    }
    fn strain_measure(&self) -> StrainMeasure {
        StrainMeasure::Almansi
    }
    fn terms(&self) -> KinematicTerms {
        KinematicTerms {
            grad_map: true,
            disp_map: false,
            geometric: true,
        }
    }
    fn wgsl(&self) -> String {
        WGSL.to_string()
    }
    fn cpu(&self) -> Option<&dyn CpuKinematics> {
        Some(self)
    }
}

impl CpuKinematics for UpdatedLagrangian {
    fn evaluate(&self, _data: &GlobalData, kp: &mut KinematicPoint) {
        let j = det(&kp.def_grad);
        let fit = cofactor(&kp.def_grad).map(|r| r.map(|v| v / j));
        let l = mul(&kp.grad_u, &transpose(&fit));
        let ltl = mul(&transpose(&l), &l);
        kp.strain = voigt_strain(&mat3(|i, k| l[i][k] - 0.5 * ltl[i][k]));
        kp.grad_map = fit;
        kp.vol = j;
    }
}
