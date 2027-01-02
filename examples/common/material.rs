//! Materials given on the command line, such as `mises:E=1000,nu=0.3,yield=50,H=100`.

use crate::lagrangian::Strain;
use prisma::elements::{Shape, Solid};
use prisma::materials::{IsotropicHardening, JohnsonCook, JohnsonCookParameters, MetalPlasticity};
use prisma::{GlobalData, Result};
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Law {
    Linear,
    Mises,
    JohnsonCook,
}

/// Name on the command line, meaning, and default. `None` is a share of `E`, see
/// [`Material::parse`].
type Key = (&'static str, Option<f64>);
const ELASTIC: [Key; 2] = [("E", None), ("nu", Some(0.3))];
const MISES: [Key; 2] = [("yield", None), ("H", None)];
const JOHNSON_COOK: [Key; 12] = [
    ("A", None),
    ("B", None),
    ("n", Some(0.3)),
    ("C", Some(0.0)),
    ("rate0", Some(1.0)),
    ("m", Some(1.0)),
    ("T", Some(0.0)),
    ("Tref", Some(0.0)),
    ("Tmelt", Some(0.0)),
    ("rho", Some(1.0)),
    ("cp", Some(1.0)),
    ("beta", Some(0.0)),
];

#[derive(Clone, Debug)]
pub struct Material {
    pub law: Law,
    values: Vec<(&'static str, f64)>,
}

impl Material {
    pub fn linear(youngs: f64) -> Self {
        Self::parse("linear", youngs).expect("the defaults are valid")
    }

    /// `linear`, `mises` or `johnson-cook`, then `:` and a list `name=value,...` of the
    /// constants that are not the default. Upper and lower case are the same. `youngs` is
    /// the default of `E`. Those of `yield` and `H`, `A` and `B` are a tenth of `E`.
    pub fn parse(text: &str, youngs: f64) -> std::result::Result<Self, String> {
        let (name, list) = text.split_once(':').unwrap_or((text, ""));
        let (law, keys) = match name.trim().to_lowercase().as_str() {
            "linear" => (Law::Linear, &[][..]),
            "mises" | "von-mises" => (Law::Mises, &MISES[..]),
            "johnson-cook" => (Law::JohnsonCook, &JOHNSON_COOK[..]),
            _ => {
                return Err(format!(
                    "material '{name}': must be linear, mises or johnson-cook"
                ));
            }
        };
        let keys: Vec<Key> = ELASTIC.iter().chain(keys).copied().collect();
        let mut given: Vec<Option<f64>> = vec![None; keys.len()];
        for item in list.split(',').filter(|s| !s.trim().is_empty()) {
            let (key, value) = (item.split_once('='))
                .ok_or(format!("'{item}' in '{text}': must be name=value"))?;
            let i = (keys.iter())
                .position(|k| k.0.eq_ignore_ascii_case(key.trim()))
                .ok_or_else(|| {
                    let names: Vec<_> = keys.iter().map(|k| k.0).collect();
                    let names = names.join(", ");
                    format!("'{key}' in '{text}': the constants of {name} are {names}")
                })?;
            let value = (value.trim().parse::<f64>().ok()).filter(|v| v.is_finite());
            let value = value.ok_or(format!("'{item}' in '{text}': not a number"))?;
            if given[i].replace(value).is_some() {
                return Err(format!("'{key}' in '{text}' is given twice"));
            }
        }
        let youngs = given[0].unwrap_or(youngs);
        let mut values: Vec<_> = (keys.iter().zip(given))
            .map(|(k, v)| (k.0, v.or(k.1).unwrap_or(0.1 * youngs)))
            .collect();
        values[0].1 = youngs;
        let m = Self { law, values };
        m.check().map_err(|e| format!("'{text}': {e}"))?;
        Ok(m)
    }

    fn check(&self) -> std::result::Result<(), String> {
        let must = |ok: bool, what: &str| if ok { Ok(()) } else { Err(what.to_string()) };
        must(self.get("E") > 0.0, "E must be positive")?;
        let nu = self.get("nu");
        must(nu > -1.0 && nu < 0.5, "nu must be between -1 and 0.5")?;
        match self.law {
            Law::Linear => Ok(()),
            Law::Mises => {
                must(self.get("yield") > 0.0, "yield must be positive")?;
                must(self.get("H") >= 0.0, "H must not be negative")
            }
            Law::JohnsonCook => {
                for k in ["A", "n", "rate0", "m", "rho", "cp"] {
                    must(self.get(k) > 0.0, &format!("{k} must be positive"))?;
                }
                for k in ["B", "C"] {
                    must(self.get(k) >= 0.0, &format!("{k} must not be negative"))?;
                }
                must(
                    (0.0..=1.0).contains(&self.get("beta")),
                    "beta must be from 0 to 1",
                )?;
                must(
                    self.get("beta") == 0.0 || self.has_temperature(),
                    "heating by beta has no effect without Tmelt above Tref",
                )
            }
        }
    }

    /// A constant that the law has.
    pub fn get(&self, key: &str) -> f64 {
        let found = self.values.iter().find(|v| v.0 == key);
        found.expect("a constant of the law").1
    }
    pub fn plastic(&self) -> bool {
        self.law != Law::Linear
    }
    pub fn rate_dependent(&self) -> bool {
        self.law == Law::JohnsonCook && self.get("C") > 0.0
    }
    fn has_temperature(&self) -> bool {
        self.get("Tmelt") > self.get("Tref")
    }

    /// Element with this material. For finite strain the linear one is neo-Hookean, which
    /// is the same as long as the strain is small.
    pub fn element(&self, shape: Shape, strain: Strain) -> Result<Solid> {
        let hardening = IsotropicHardening::linear();
        match (self.law, strain) {
            (Law::Linear, _) => strain.elastic_element(shape),
            (Law::Mises, Strain::Small) => {
                strain.solid(shape, MetalPlasticity::small_strain(hardening))
            }
            (Law::Mises, _) => strain.solid(shape, MetalPlasticity::finite_strain(hardening)),
            (Law::JohnsonCook, Strain::Small) => {
                strain.solid(shape, MetalPlasticity::small_strain(JohnsonCook))
            }
            (Law::JohnsonCook, _) => {
                strain.solid(shape, MetalPlasticity::finite_strain(JohnsonCook))
            }
        }
    }

    /// The same for an input file. `speed` is whether the time means something.
    pub fn for_export(
        &self,
        strain: Strain,
        speed: bool,
    ) -> std::result::Result<prisma::model::Material, String> {
        use prisma::model::{Law as ModelLaw, Plasticity};
        let (young, poisson) = (self.get("E"), self.get("nu"));
        let elastic = ModelLaw::Elastic { young, poisson };
        let (law, plasticity) = match self.law {
            Law::Linear if !strain.is_small() => (ModelLaw::NeoHooke { young, poisson }, None),
            Law::Linear => (elastic, None),
            Law::Mises => {
                // the curve is constant beyond its last point
                let (first, far) = (self.get("yield"), 1000.0);
                let curve = match self.get("H") {
                    0.0 => vec![(first, 0.0)],
                    h => vec![(first, 0.0), (first + h * far, far)],
                };
                (elastic, Some(Plasticity::Mises(curve)))
            }
            Law::JohnsonCook if self.has_temperature() => {
                return Err("input files have no temperature; leave out Tmelt and beta".into());
            }
            Law::JohnsonCook => {
                let law = JohnsonCookParameters {
                    a: self.get("A"),
                    b: self.get("B"),
                    n: self.get("n"),
                    c: if speed { self.get("C") } else { 0.0 },
                    rate0: self.get("rate0"),
                    m: self.get("m"),
                    reference_temperature: 0.0,
                    melting_temperature: 0.0,
                };
                (elastic, Some(Plasticity::JohnsonCook(law)))
            }
        };
        Ok(prisma::model::Material {
            law: Some(law),
            plasticity,
            ..Default::default()
        })
    }

    /// Set the fields of `elems`, after `PluginManager::setup`.
    pub fn apply(&self, data: &mut GlobalData, elems: Range<usize>) -> Result<()> {
        let mut fields = vec![("youngs_modulus", "E"), ("poisson_ratio", "nu")];
        match self.law {
            Law::Linear => {}
            Law::Mises => fields.extend([("yield_stress", "yield"), ("hardening_modulus", "H")]),
            Law::JohnsonCook => {
                JohnsonCookParameters {
                    a: self.get("A"),
                    b: self.get("B"),
                    n: self.get("n"),
                    c: self.get("C"),
                    rate0: self.get("rate0"),
                    m: self.get("m"),
                    reference_temperature: self.get("Tref"),
                    melting_temperature: self.get("Tmelt"),
                }
                .apply(data, elems.clone())?;
                fields.extend([
                    ("temperature", "T"),
                    ("density", "rho"),
                    ("specific_heat", "cp"),
                    ("inelastic_heat_fraction", "beta"),
                ]);
            }
        }
        for (field, key) in fields {
            let (value, field) = (self.get(key), data.field_mut(field)?);
            elems.clone().for_each(|e| field.set(e, 0, value));
        }
        Ok(())
    }
}

impl std::fmt::Display for Material {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let name = match self.law {
            Law::Linear => "linear",
            Law::Mises => "von Mises",
            Law::JohnsonCook => "Johnson-Cook",
        };
        write!(f, "{name}")?;
        for (i, (k, v)) in self.values.iter().enumerate() {
            // binary round-off, as in a tenth of E, is not worth showing
            let v = (v * 1e9).round() / 1e9;
            write!(f, "{} {k} = {v}", if i == 0 { ":" } else { "," })?;
        }
        Ok(())
    }
}
