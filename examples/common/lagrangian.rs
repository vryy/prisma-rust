//! The options `--total-lagrangian`, `--updated-lagrangian` and `--small-strain`.
//!
//! The first two are finite strain and give the same displacements and forces. They
//! differ in the output `stress`: second Piola-Kirchhoff stress in the total Lagrangian
//! formulation, Cauchy stress in the updated one. Von Mises stress makes sense only for
//! the latter.

#![allow(dead_code)] // no example uses all of it

use prisma::elements::{Shape, Solid};
use prisma::materials::PullBack;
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
}
