//! Post-processing plugin: adds the elemental field `von_mises` and fills it
//! from `stress` on the GPU. Works for any element type that writes `stress`.

use crate::GlobalData;
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput, Stage};
use crate::plugin::Plugin;
use std::sync::Arc;

pub const KERNEL_NAME: &str = "von_mises";

pub struct VonMises;

impl ElementKernel for VonMises {
    fn name(&self) -> &str {
        KERNEL_NAME
    }
    fn nodes_per_element(&self) -> Option<usize> {
        None
    }
    fn dim(&self) -> Option<usize> {
        None
    }
    fn stage(&self) -> Stage {
        Stage::PostProcess
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            FieldSpec::element("stress", 6),
            FieldSpec::element("von_mises", 1),
        ]
    }
    fn wgsl(&self) -> String {
        r#"
fn element_kernel(e: u32) {
    let sxx = stress_get(e, 0u); let syy = stress_get(e, 1u); let szz = stress_get(e, 2u);
    let sxy = stress_get(e, 3u); let syz = stress_get(e, 4u); let sxz = stress_get(e, 5u);
    let j2 = ((sxx - syy) * (sxx - syy) + (syy - szz) * (syy - szz) + (szz - sxx) * (szz - sxx)) / 6.0
           + sxy * sxy + syz * syz + sxz * sxz;
    von_mises_set(e, 0u, sqrt(3.0 * j2));
}
"#
        .into()
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        Some(self)
    }
}

impl CpuElementKernel for VonMises {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let s = data.field("stress").unwrap().entity(e);
        let j2 = ((s[0] - s[1]).powi(2) + (s[1] - s[2]).powi(2) + (s[2] - s[0]).powi(2)) / 6.0
            + s[3] * s[3]
            + s[4] * s[4]
            + s[5] * s[5];
        out.field_writes
            .push(("von_mises".into(), vec![(3.0 * j2).sqrt()]));
    }
}

pub struct VonMisesPlugin;

impl Plugin for VonMisesPlugin {
    fn name(&self) -> &str {
        "von-mises"
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![Arc::new(VonMises)]
    }
}
