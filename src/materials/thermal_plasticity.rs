//! Metal plasticity whose stiffness and strength depend on the temperature.
//!
//! [`ThermalPlasticity`] is [`MetalPlasticity`] with
//!
//! * **Young's modulus** `E(T) = youngs_modulus * f(T)`, with `f` linear between the points of
//!   [`set_stiffness`](ThermalPlasticity::set_stiffness) and constant outside. Poisson's ratio
//!   is constant.
//! * **Thermal expansion:** the volume strain `3 alpha (T - T_0)` causes no stress. `alpha`
//!   is the field `thermal_expansion`, `T_0` is `stress_free_temperature`.
//! * **Plastic work** per undeformed volume as history, element average in the field
//!   `plastic_work`, in place of the adiabatic heating of [`JohnsonCook`](super::JohnsonCook).
//!   [`crate::heat`] turns it into heat, which then spreads by conduction.
//!
//! The temperature `T` is the element field `temperature`, one value for all points of an
//! element, and fixed while Newton's method runs. So the tangent is that of [`MetalPlasticity`],
//! exact and symmetric. The yield stress depends on `T` if the [`FlowStress`] does.
//!
//! # Elastic law
//!
//! The stress follows from the total elastic strain with the present `E(T)`, not from an
//! integral of `E(T)` over the strain rate. A stress-free body stays so when it is heated
//! without constraint, and a closed cycle of strain and temperature without plastic flow
//! costs no work and leaves no stress.

use super::plasticity::{Elastic, FlowStress, MetalPlasticity, P, RISE, value};
use crate::constitutive::{ConstitutiveLaw, CpuConstitutiveLaw, MaterialPoint};
use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kinematics::StrainMeasure;
use std::ops::Range;

/// See the [module docs](self).
///
/// ```no_run
/// # use prisma::{*, elements::*, materials::*};
/// # fn f(data: &mut GlobalData, plugins: &mut PluginManager) -> Result<()> {
/// let law = ThermalPlasticity::new(MetalPlasticity::finite_strain(JohnsonCook), 3);
/// let curve = [(20.0, 1.0), (600.0, 0.8), (1200.0, 0.4)];
/// law.set_stiffness(data, 0..100, &curve)?; // after `setup`
/// plugins.add(SolidPlugin::with_kinematics(Shape::Q4, UpdatedLagrangian, law)?)?; // "q4_ul_johnson_cook_thermal"
/// # Ok(()) }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThermalPlasticity<F> {
    law: MetalPlasticity<F>,
    points: usize,
    name: String,
}

impl<F: FlowStress> ThermalPlasticity<F> {
    /// `points` is the largest number of points of the curve of the stiffness, the same for
    /// all elements of a model. Panics if it is zero.
    pub fn new(law: MetalPlasticity<F>, points: usize) -> Self {
        assert!(points > 0, "the curve of the stiffness needs a point");
        let name = format!("{}_thermal", law.flow_stress().name());
        Self { law, points, name }
    }

    /// Give `elems` the curve through `(temperature, factor of youngs_modulus)`, with
    /// increasing temperatures. Without it the factor is 1.
    pub fn set_stiffness(
        &self,
        data: &mut GlobalData,
        elems: Range<usize>,
        curve: &[(f64, f64)],
    ) -> Result<()> {
        let bad = |m: &str| Err(Error::Mesh(format!("stiffness over temperature: {m}")));
        if curve.is_empty() || curve.len() > self.points {
            return bad(&format!("{} points, not 1 to {}", curve.len(), self.points));
        }
        if !(curve.iter()).all(|c| c.0.is_finite() && c.1 > 0.0 && c.1.is_finite()) {
            return bad("the factors must be positive");
        }
        if !curve.windows(2).all(|c| c[1].0 > c[0].0) {
            return bad("the temperatures must increase");
        }
        for e in elems {
            for i in 0..self.points {
                // shorter curves repeat their last point
                let (t, f) = curve[i.min(curve.len() - 1)];
                data.field_mut("stiffness_temperature")?.set(e, i, t);
                data.field_mut("stiffness_factor")?.set(e, i, f);
            }
        }
        Ok(())
    }

    /// Young's modulus of element `e` at its present temperature.
    pub fn youngs_modulus(&self, data: &GlobalData, e: usize) -> f64 {
        let t = value(data, "temperature", e);
        let at = data.field("stiffness_temperature").unwrap().entity(e);
        let f = data.field("stiffness_factor").unwrap().entity(e);
        let factor = match (0..self.points).find(|&i| t < at[i]) {
            Some(0) => f[0],
            Some(i) => f[i - 1] + (f[i] - f[i - 1]) * (t - at[i - 1]) / (at[i] - at[i - 1]),
            None => f[self.points - 1],
        };
        value(data, "youngs_modulus", e) * factor
    }
}

impl<F: FlowStress> ConstitutiveLaw for ThermalPlasticity<F> {
    fn name(&self) -> &str {
        &self.name
    }
    fn accepts(&self, measure: StrainMeasure) -> bool {
        self.law.accepts(measure)
    }
    fn fields(&self) -> Vec<FieldSpec> {
        let mut f = self.law.fields();
        f.extend([
            FieldSpec::element("temperature", 1),
            FieldSpec::element("stiffness_temperature", self.points),
            FieldSpec::element("stiffness_factor", self.points).with_default(1.0),
            FieldSpec::element("thermal_expansion", 1),
            FieldSpec::element("stress_free_temperature", 1),
        ]);
        f
    }
    fn num_state(&self) -> usize {
        RISE + 1
    }
    fn averages(&self) -> Vec<(&str, usize)> {
        vec![("equivalent_plastic_strain", P), ("plastic_work", RISE)]
    }
    fn wgsl(&self) -> String {
        format!(
            r#"{}
fn tp_young(e: u32) -> real {{
    let t = temperature_get(e, 0u);
    var t0 = stiffness_temperature_get(e, 0u);
    var f = stiffness_factor_get(e, 0u);
    if (t >= t0) {{
        for (var i = 1u; i < {}u; i++) {{
            let t1 = stiffness_temperature_get(e, i);
            let f1 = stiffness_factor_get(e, i);
            if (t < t1) {{
                f += (f1 - f) * (t - t0) / (t1 - t0);
                break;
            }}
            t0 = t1;
            f = f1;
        }}
    }}
    return youngs_modulus_get(e, 0u) * f;
}}
fn tp_swelling(e: u32) -> real {{
    return 3.0 * thermal_expansion_get(e, 0u) * (temperature_get(e, 0u) - stress_free_temperature_get(e, 0u));
}}
"#,
            self.law.shader(
                "tp_young(e)",
                "(tr - tp_swelling(e))",
                "real(0.0)",
                "(*mp).state[7] += theta * q * d.x;",
            ),
            self.points
        )
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl<F: FlowStress> CpuConstitutiveLaw for ThermalPlasticity<F> {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let at = |name: &str| value(data, name, mp.elem);
        let mut elastic = Elastic::new(self.youngs_modulus(data, mp.elem), at("poisson_ratio"));
        elastic.swelling =
            3.0 * at("thermal_expansion") * (at("temperature") - at("stress_free_temperature"));
        elastic.work = true;
        self.law.update(data, mp, elastic);
    }
}
