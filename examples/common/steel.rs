//! Steel at high temperature for `rolling_contact` and `extrusion`: Johnson-Cook with a Young's
//! modulus that depends on the temperature, and the options `--stiffness` and `--flow`.
//! Units: mm, N, s, MPa, degrees Celsius.
//!
//! The constants are typical values for a medium carbon steel, written from memory and not
//! compared with a source.

use prisma::materials::JohnsonCookParameters;
use prisma::{GlobalData, Result};

pub const POISSON: f64 = 0.3;
/// Young's modulus (MPa) over the temperature (C).
pub const STIFFNESS: [(f64, f64); 6] = [
    (20.0, 210e3),
    (200.0, 200e3),
    (400.0, 180e3),
    (600.0, 150e3),
    (800.0, 120e3),
    (1200.0, 80e3),
];
pub const FLOW: JohnsonCookParameters = JohnsonCookParameters {
    a: 553.0,
    b: 601.0,
    n: 0.234,
    c: 0.0134,
    rate0: 1.0,
    m: 1.0,
    reference_temperature: 20.0,
    melting_temperature: 1460.0,
};
pub const DENSITY: f64 = 7.85e-9; // t / mm^3
pub const SPECIFIC_HEAT: f64 = 600e6; // mJ / (t K)
pub const CONDUCTIVITY: f64 = 30.0; // mW / (mm K) = W / (m K)
pub const EXPANSION: f64 = 1.3e-5; // 1 / K
/// Part of the plastic work that turns into heat.
pub const HEATING: f64 = 0.9;

/// Elastic and thermal constants of all elements.
pub fn set_constants(data: &mut GlobalData, stiffness: &[(f64, f64)]) -> Result<()> {
    for (name, value) in [
        ("youngs_modulus", stiffness[0].1),
        ("poisson_ratio", POISSON),
        ("density", DENSITY),
        ("specific_heat", SPECIFIC_HEAT),
        ("conductivity", CONDUCTIVITY),
        ("inelastic_heat_fraction", HEATING),
        ("thermal_expansion", EXPANSION),
    ] {
        data.field_mut(name)?.fill(value);
    }
    Ok(())
}

/// The curve of the stiffness relative to its first point.
pub fn factors(stiffness: &[(f64, f64)]) -> Vec<(f64, f64)> {
    stiffness
        .iter()
        .map(|&(t, e)| (t, e / stiffness[0].1))
        .collect()
}

pub fn parse_stiffness(text: &str) -> std::result::Result<Vec<(f64, f64)>, String> {
    let wrong = || format!("--stiffness {text}: must be like 20:210000,600:150000,1200:80000");
    let curve = text
        .split(',')
        .map(|p| {
            let (t, e) = p.split_once(':')?;
            Some((t.trim().parse().ok()?, e.trim().parse().ok()?))
        })
        .collect::<Option<Vec<(f64, f64)>>>()
        .ok_or_else(wrong)?;
    let finite = |c: &(f64, f64)| c.0.is_finite() && c.1.is_finite() && c.1 > 0.0;
    match curve.iter().all(finite) && curve.windows(2).all(|c| c[1].0 > c[0].0) {
        true => Ok(curve),
        false => Err(wrong() + ", with increasing temperatures and positive moduli"),
    }
}

pub fn parse_flow(text: &str) -> std::result::Result<JohnsonCookParameters, String> {
    let mut f = FLOW;
    for item in text.split(',') {
        let wrong = || format!("--flow: '{item}' must be name=number");
        let (key, value) = item.split_once('=').ok_or_else(wrong)?;
        let value: f64 = value.trim().parse().map_err(|_| wrong())?;
        *match key.trim().to_lowercase().as_str() {
            "a" => &mut f.a,
            "b" => &mut f.b,
            "n" => &mut f.n,
            "c" => &mut f.c,
            "rate0" => &mut f.rate0,
            "m" => &mut f.m,
            "tref" => &mut f.reference_temperature,
            "tmelt" => &mut f.melting_temperature,
            _ => {
                return Err(format!(
                    "--flow: '{key}' is not A, B, n, C, rate0, m, Tref or Tmelt"
                ));
            }
        } = value;
    }
    match f.melting_temperature > f.reference_temperature {
        true => Ok(f),
        false => Err("--flow: Tmelt must be above Tref".into()),
    }
}

/// Smallest and largest value.
pub fn extremes(values: impl Iterator<Item = f64>) -> [f64; 2] {
    values.fold([f64::MAX, f64::MIN], |[a, b], x| [a.min(x), b.max(x)])
}
