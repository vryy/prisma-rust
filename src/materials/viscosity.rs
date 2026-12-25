//! Viscosity laws of fluids, evaluated by [`elements::Flow`](crate::elements::Flow)
//! at its quadrature points.
//!
//! The stress is `tau = mu s` with `s = grad u + grad u^T - 2/3 div u I`, and the
//! viscosity `mu` may depend on the shear rate `sqrt(s:s / 2)` and on the
//! temperature. These are generalised Newtonian fluids: the stress has no memory,
//! so viscoelastic and thixotropic fluids are not covered.
//!
//! | law | `mu` for the shear rate `g` | element fields |
//! |---|---|---|
//! | [`Newtonian`] | constant | `viscosity` |
//! | [`Sutherland`] | `mu0 (T/T0)^1.5 (T0 + S)/(T + S)`, gases | `viscosity`, `sutherland_reference`, `sutherland_temperature` |
//! | [`CarreauYasuda`] | `mu_inf + (mu0 - mu_inf)(1 + (l g)^a)^((n-1)/a)`, polymers, blood | `viscosity`, `viscosity_infinite`, `relaxation_time`, `flow_index`, `yasuda_exponent` |
//! | [`HerschelBulkley`] | `(tau_y + k r^n) / r`, `r^2 = g^2 + g0^2`: power law, Bingham | `yield_stress`, `consistency`, `flow_index`, `regularization_rate` |
//!
//! The rate `g0` of the last one keeps the viscosity finite where the fluid does
//! not flow. It should be small compared with the shear rates of the problem; an
//! unyielded plug then creeps at a rate of that order.

use crate::data::GlobalData;
use crate::field::FieldSpec;

/// Viscosity and its derivatives.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Viscosity {
    pub mu: f64,
    /// By the square of the shear rate.
    pub d_rate2: f64,
    /// By the temperature.
    pub d_temperature: f64,
}

/// `mu` as a function of shear rate and temperature.
pub trait ViscosityLaw: Send + Sync {
    /// End of the kernel name, `<shape>_flow_<name>`.
    fn name(&self) -> &str;
    /// Fields that the law reads; registered with the element.
    fn fields(&self) -> Vec<FieldSpec>;
    /// Must define
    /// `fn viscosity_law(e: u32, rate2: real, temperature: real) -> vec3<real>`,
    /// the components of [`Viscosity`] for the square of the shear rate.
    fn wgsl(&self) -> String;
    /// Host version of [`wgsl`](Self::wgsl).
    fn evaluate(&self, data: &GlobalData, e: usize, rate2: f64, temperature: f64) -> Viscosity;
}

fn value(data: &GlobalData, name: &str, e: usize) -> f64 {
    data.field(name).expect("registered by the law").get(e, 0)
}
fn spec(name: &str, default: f64) -> FieldSpec {
    FieldSpec::element(name, 1).with_default(default)
}

/// Constant viscosity, field `viscosity`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Newtonian;

impl ViscosityLaw for Newtonian {
    fn name(&self) -> &str {
        "newtonian"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![spec("viscosity", 1.0)]
    }
    fn wgsl(&self) -> String {
        r#"
fn viscosity_law(e: u32, rate2: real, temperature: real) -> vec3<real> {
    return vec3<real>(viscosity_get(e, 0u), real(0.0), real(0.0));
}
"#
        .into()
    }
    fn evaluate(&self, data: &GlobalData, e: usize, _: f64, _: f64) -> Viscosity {
        Viscosity {
            mu: value(data, "viscosity", e),
            ..Default::default()
        }
    }
}

/// Newtonian gas whose viscosity rises with the temperature. `viscosity` is the
/// one at `sutherland_reference`. The defaults of the two temperatures, 273.15
/// and 110.4, are those of air in kelvin.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sutherland;

impl ViscosityLaw for Sutherland {
    fn name(&self) -> &str {
        "sutherland"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            spec("viscosity", 1.0),
            spec("sutherland_reference", 273.15),
            spec("sutherland_temperature", 110.4),
        ]
    }
    fn wgsl(&self) -> String {
        r#"
fn viscosity_law(e: u32, rate2: real, temperature: real) -> vec3<real> {
    let t0 = sutherland_reference_get(e, 0u);
    let s = sutherland_temperature_get(e, 0u);
    let x = temperature / t0;
    let mu = viscosity_get(e, 0u) * x * sqrt(x) * (t0 + s) / (temperature + s);
    return vec3<real>(mu, real(0.0), mu * (1.5 / temperature - 1.0 / (temperature + s)));
}
"#
        .into()
    }
    fn evaluate(&self, data: &GlobalData, e: usize, _: f64, t: f64) -> Viscosity {
        let t0 = value(data, "sutherland_reference", e);
        let s = value(data, "sutherland_temperature", e);
        let mu = value(data, "viscosity", e) * (t / t0).powf(1.5) * (t0 + s) / (t + s);
        Viscosity {
            mu,
            d_rate2: 0.0,
            d_temperature: mu * (1.5 / t - 1.0 / (t + s)),
        }
    }
}

/// Shear thinning (`flow_index < 1`) or thickening between the plateaus
/// `viscosity` at rest and `viscosity_infinite`. With the default
/// `yasuda_exponent = 2` this is the Carreau law.
#[derive(Clone, Copy, Debug, Default)]
pub struct CarreauYasuda;

/// Smallest `(l g)^2`; the derivative is singular at zero for exponents below 2.
const CARREAU_FLOOR: f64 = 1e-12;

impl ViscosityLaw for CarreauYasuda {
    fn name(&self) -> &str {
        "carreau"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            spec("viscosity", 1.0),
            spec("viscosity_infinite", 0.0),
            spec("relaxation_time", 1.0),
            spec("flow_index", 1.0),
            spec("yasuda_exponent", 2.0),
        ]
    }
    // WGSL has no f64 `pow`: `pow_real` is defined by the element
    fn wgsl(&self) -> String {
        format!(
            r#"
fn viscosity_law(e: u32, rate2: real, temperature: real) -> vec3<real> {{
    let low = viscosity_infinite_get(e, 0u);
    let l = relaxation_time_get(e, 0u);
    let n = flow_index_get(e, 0u);
    let a = yasuda_exponent_get(e, 0u);
    let x = max(l * l * rate2, real({CARREAU_FLOOR:?}));
    let y = pow_real(x, 0.5 * a);
    let part = (viscosity_get(e, 0u) - low) * pow_real(1.0 + y, (n - 1.0) / a);
    return vec3<real>(low + part, 0.5 * (n - 1.0) * part * y / ((1.0 + y) * x) * l * l, real(0.0));
}}
"#
        )
    }
    fn evaluate(&self, data: &GlobalData, e: usize, rate2: f64, _: f64) -> Viscosity {
        let low = value(data, "viscosity_infinite", e);
        let l = value(data, "relaxation_time", e);
        let n = value(data, "flow_index", e);
        let a = value(data, "yasuda_exponent", e);
        let x = (l * l * rate2).max(CARREAU_FLOOR);
        let y = x.powf(0.5 * a);
        let part = (value(data, "viscosity", e) - low) * (1.0 + y).powf((n - 1.0) / a);
        Viscosity {
            mu: low + part,
            d_rate2: 0.5 * (n - 1.0) * part * y / ((1.0 + y) * x) * l * l,
            d_temperature: 0.0,
        }
    }
}

/// Fluid with a yield stress that then follows a power law; see the
/// [module docs](self). `yield_stress = 0` is the power law
/// `tau = consistency g^flow_index`, and `flow_index = 1` the Bingham fluid.
#[derive(Clone, Copy, Debug, Default)]
pub struct HerschelBulkley;

impl ViscosityLaw for HerschelBulkley {
    fn name(&self) -> &str {
        "herschel_bulkley"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            spec("yield_stress", 0.0),
            spec("consistency", 1.0),
            spec("flow_index", 1.0),
            spec("regularization_rate", 1e-3),
        ]
    }
    fn wgsl(&self) -> String {
        r#"
fn viscosity_law(e: u32, rate2: real, temperature: real) -> vec3<real> {
    let n = flow_index_get(e, 0u);
    let g0 = regularization_rate_get(e, 0u);
    let r2 = rate2 + g0 * g0;
    let r = sqrt(r2);
    let yielding = yield_stress_get(e, 0u) / r;
    let power = consistency_get(e, 0u) * pow_real(r, n - 1.0);
    return vec3<real>(yielding + power, 0.5 * ((n - 1.0) * power - yielding) / r2, real(0.0));
}
"#
        .into()
    }
    fn evaluate(&self, data: &GlobalData, e: usize, rate2: f64, _: f64) -> Viscosity {
        let n = value(data, "flow_index", e);
        let r2 = rate2 + value(data, "regularization_rate", e).powi(2);
        let r = r2.sqrt();
        let yielding = value(data, "yield_stress", e) / r;
        let power = value(data, "consistency", e) * r.powf(n - 1.0);
        Viscosity {
            mu: yielding + power,
            d_rate2: 0.5 * ((n - 1.0) * power - yielding) / r2,
            d_temperature: 0.0,
        }
    }
}
