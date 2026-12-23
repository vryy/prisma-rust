//! Finite strain on the undeformed configuration.

use super::{CpuKinematics, KinematicPoint, KinematicTerms, Kinematics, StrainMeasure};
use crate::data::GlobalData;
use crate::tensor::{mat3, mul, transpose, voigt_strain};

// E from H rather than from F^T F - I, which cancels at small strain in f32.
const WGSL: &str = r#"
fn kinematics(kp: ptr<function, KinematicPoint>) {
    let h = (*kp).grad_u;
    let e = h + 0.5 * (transpose(h) * h);   // symmetric part is E
    (*kp).strain = array<real, 6>(e[0][0], e[1][1], e[2][2],
        e[1][0] + e[0][1], e[2][1] + e[1][2], e[2][0] + e[0][2]);
    (*kp).disp_map = (*kp).def_grad;
}
"#;

/// Total Lagrangian formulation: Green-Lagrange strain `(F^T F - I) / 2`,
/// integrated over the undeformed mesh. The law returns the second
/// Piola-Kirchhoff stress, which is also what the element writes to `stress`.
///
/// Gives the same residual and stiffness as [`UpdatedLagrangian`] with the
/// same material.
///
/// [`UpdatedLagrangian`]: super::UpdatedLagrangian
pub struct TotalLagrangian;

impl Kinematics for TotalLagrangian {
    fn name(&self) -> &str {
        "tl"
    }
    fn strain_measure(&self) -> StrainMeasure {
        StrainMeasure::GreenLagrange
    }
    fn terms(&self) -> KinematicTerms {
        KinematicTerms {
            grad_map: false,
            disp_map: true,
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

impl CpuKinematics for TotalLagrangian {
    fn evaluate(&self, _data: &GlobalData, kp: &mut KinematicPoint) {
        let h = kp.grad_u;
        let hth = mul(&transpose(&h), &h);
        kp.strain = voigt_strain(&mat3(|i, j| h[i][j] + 0.5 * hth[i][j]));
        kp.disp_map = kp.def_grad;
    }
}
