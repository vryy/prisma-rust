//! The options `--total-lagrangian`, `--updated-lagrangian` and `--small-strain`.
//!
//! The first two are finite strain and give the same displacements and forces. They
//! differ in the output `stress`: second Piola-Kirchhoff stress in the total Lagrangian
//! formulation, Cauchy stress in the updated one. Von Mises stress makes sense only for
//! the latter.
//!
//! `--bbar` with small strain and `--fbar` with finite strain give all points of a linear
//! element (`q4`, `h8`) its average volume change, so that it does not lock near
//! incompressibility and in plastic flow; see `Solid::mean_dilatation`.

#![allow(dead_code)] // no example uses all of it

use prisma::elements::{Shape, Solid};
use prisma::materials::{LinearElastic, NeoHookean, PullBack};
use prisma::*;

/// Strain measure and configuration chosen on the command line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strain {
    Small,
    Total,
    Updated,
}

impl Strain {
    pub const FLAGS: [&'static str; 3] = [
        "--small-strain",
        "--total-lagrangian",
        "--updated-lagrangian",
    ];
    /// Only for examples that call [`Strain::mean_dilatation`], so that the others do not
    /// accept and ignore them.
    pub const MEAN_DILATATION_FLAGS: [&'static str; 2] = ["--bbar", "--fbar"];

    fn flag(self) -> &'static str {
        Self::FLAGS[self as usize]
    }
    /// One of `choices`, the first if there is no option. Fails for more than one, and
    /// for the former names of the options.
    pub fn from_args(choices: &[Self]) -> Result<Self> {
        let given = |name: &str| std::env::args().any(|a| a == name);
        let names = choices.iter().map(|c| c.flag()).collect::<Vec<_>>();
        let names = names.join(", ");
        for old in ["--finite-strain", "--tl"] {
            if given(old) {
                return Err(Error::Input(format!(
                    "{old} no longer exists, use one of {names}"
                )));
            }
        }
        let all = [Self::Small, Self::Total, Self::Updated];
        let chosen: Vec<Self> = all.into_iter().filter(|s| given(s.flag())).collect();
        match chosen[..] {
            [] => Ok(choices[0]),
            [s] if choices.contains(&s) => Ok(s),
            _ => Err(Error::Input(format!("choose one of {names}"))),
        }
    }
    /// Whether `--bbar` or `--fbar` is given. Fails for the one that does not belong to the
    /// strain measure.
    pub fn mean_dilatation(self) -> Result<bool> {
        let given = |name: &str| std::env::args().any(|a| a == name);
        match (self.is_small(), given("--bbar"), given("--fbar")) {
            (true, _, true) => Err(Error::Input(
                "--fbar is for finite strain (--updated-lagrangian, --total-lagrangian); \
                 use --bbar with --small-strain"
                    .into(),
            )),
            (false, true, _) => Err(Error::Input(
                "--bbar is for --small-strain; use --fbar with --updated-lagrangian or \
                 --total-lagrangian"
                    .into(),
            )),
            (_, bbar, fbar) => Ok(bbar || fbar),
        }
    }
    /// The error for a `--shape` that `--bbar` and `--fbar` do not have.
    pub fn no_mean_dilatation<T>(shape: &str, allowed: &str) -> Result<T> {
        Err(Error::Input(format!(
            "--bbar and --fbar are for --shape {allowed}, not {shape}"
        )))
    }
    pub fn is_small(self) -> bool {
        self == Self::Small
    }
    pub fn describe(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Total => "finite (total Lagrangian; stress: 2nd Piola-Kirchhoff)",
            Self::Updated => "finite (updated Lagrangian; stress: Cauchy)",
        }
    }
    /// The element with a law that is written for small strain or for the updated
    /// Lagrangian formulation, whichever `is_small` asks for.
    pub fn solid(self, shape: Shape, law: impl ConstitutiveLaw + 'static) -> Result<Solid> {
        match self {
            Self::Small => Ok(Solid::new(shape, law)),
            Self::Total => Solid::with_kinematics(shape, TotalLagrangian, PullBack(law)),
            Self::Updated => Solid::with_kinematics(shape, UpdatedLagrangian, law),
        }
    }
    /// Linear elasticity at small strain and neo-Hookean elasticity at finite strain.
    pub fn elastic_element(self, shape: Shape) -> Result<Solid> {
        match self {
            Strain::Small => Ok(Solid::new(shape, LinearElastic)),
            Strain::Total => Solid::with_kinematics(shape, TotalLagrangian, NeoHookean::Material),
            Strain::Updated => {
                Solid::with_kinematics(shape, UpdatedLagrangian, NeoHookean::Spatial)
            }
        }
    }
}
