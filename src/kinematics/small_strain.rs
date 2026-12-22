//! Infinitesimal strain on the undeformed configuration.

use super::{CpuKinematics, KinematicPoint, Kinematics, StrainMeasure};
use crate::data::GlobalData;

const WGSL: &str = r#"
fn kinematics(kp: ptr<function, KinematicPoint>) {
    let h = (*kp).grad_u;   // h[j][i] = du_i/dx_j
    (*kp).strain[0] = h[0][0];
    (*kp).strain[1] = h[1][1];
    (*kp).strain[2] = h[2][2];
    (*kp).strain[3] = h[1][0] + h[0][1];
    (*kp).strain[4] = h[2][1] + h[1][2];
    (*kp).strain[5] = h[2][0] + h[0][2];
}
"#;

pub struct SmallStrain;

impl Kinematics for SmallStrain {
    fn name(&self) -> &str {
        "small"
    }
    fn strain_measure(&self) -> StrainMeasure {
        StrainMeasure::Small
    }
    fn wgsl(&self) -> String {
        WGSL.to_string()
    }
    fn cpu(&self) -> Option<&dyn CpuKinematics> {
        Some(self)
    }
}

impl CpuKinematics for SmallStrain {
    fn evaluate(&self, _data: &GlobalData, kp: &mut KinematicPoint) {
        let h = kp.grad_u;
        kp.strain = [
            h[0][0],
            h[1][1],
            h[2][2],
            h[0][1] + h[1][0],
            h[1][2] + h[2][1],
            h[0][2] + h[2][0],
        ];
    }
}
