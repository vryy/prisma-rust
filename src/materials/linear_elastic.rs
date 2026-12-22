//! Isotropic linear elasticity.
//!
//! Reads `youngs_modulus` and `poisson_ratio` (elem). No history.

use crate::constitutive::{ConstitutiveLaw, CpuConstitutiveLaw, MaterialPoint};
use crate::data::GlobalData;
use crate::field::FieldSpec;

const WGSL: &str = r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let E  = youngs_modulus_get((*mp).elem, 0u);
    let nu = poisson_ratio_get((*mp).elem, 0u);
    let lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu  = E / (2.0 * (1.0 + nu));
    let p = lam * ((*mp).strain[0] + (*mp).strain[1] + (*mp).strain[2]);
    for (var i = 0u; i < 3u; i++) {
        (*mp).stress[i] = p + 2.0 * mu * (*mp).strain[i];
        (*mp).stress[i + 3u] = mu * (*mp).strain[i + 3u];
        for (var j = 0u; j < 3u; j++) { (*mp).tangent[6u * i + j] = lam; }
        (*mp).tangent[7u * i] = lam + 2.0 * mu;
        (*mp).tangent[7u * (i + 3u)] = mu;
    }
}
"#;

pub struct LinearElastic;

impl ConstitutiveLaw for LinearElastic {
    fn name(&self) -> &str {
        "elastic"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            FieldSpec::element("youngs_modulus", 1).with_default(1.0),
            FieldSpec::element("poisson_ratio", 1).with_default(0.3),
        ]
    }
    fn wgsl(&self) -> String {
        WGSL.to_string()
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl CpuConstitutiveLaw for LinearElastic {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let em = data.field("youngs_modulus").unwrap().get(mp.elem, 0);
        let nu = data.field("poisson_ratio").unwrap().get(mp.elem, 0);
        let lam = em * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let mu = em / (2.0 * (1.0 + nu));
        let p = lam * (mp.strain[0] + mp.strain[1] + mp.strain[2]);
        for i in 0..3 {
            mp.stress[i] = p + 2.0 * mu * mp.strain[i];
            mp.stress[i + 3] = mu * mp.strain[i + 3];
            for j in 0..3 {
                mp.tangent[i][j] = lam;
            }
            mp.tangent[i][i] = lam + 2.0 * mu;
            mp.tangent[i + 3][i + 3] = mu;
        }
    }
}
