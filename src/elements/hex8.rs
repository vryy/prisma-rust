//! 8-node trilinear hexahedron with any [`Kinematics`] and
//! [`ConstitutiveLaw`]: 2x2x2 Gauss quadrature, or reduced integration with
//! hourglass control ([`Hex8::reduced`]).
//!
//! [`Hex8`] is a short form of [`Solid`] with [`Shape::H8`], which also offers
//! incompatible modes.
//!
//! Node order (natural coordinates):
//! `(-,-,-) (+,-,-) (+,+,-) (-,+,-) (-,-,+) (+,-,+) (+,+,+) (-,+,+)`.
//! Gauss points are numbered with the first coordinate running fastest, as for
//! every [`Shape`].
//!
//! For a law named `foo` the kernel is `hex8_foo` in small strain, and
//! `hex8_<kinematics>_foo` when built with [`Hex8::with_kinematics`].
//!
//! Reduced integration replaces `hex8` by `hex8r` in every name.
//!
//! Reads:  `coords`, `displacement`, the fields of the law and the kinematics,
//!         `hex8_foo_state_old`
//! Writes: `R += f_int`, `K += k_e`, `stress` (elem, Voigt xx yy zz xy yz xz,
//!         volume average; the measure the law returns),
//!         `hex8_foo_state`
//!
//! The two state fields (elem, Gauss point major, the kinematics' history
//! before the law's) exist only if either has history. The block then also
//! needs the kernel `hex8_foo_commit`, which copies `state` to `state_old` in
//! the [`COMMIT_STATE`](crate::COMMIT_STATE) stage.
//!
//! # Reduced integration
//!
//! The uniform strain element of Flanagan and Belytschko (IJNME 17, 1981): one
//! material point per element, which sees the volume average `G_a` of the shape
//! function gradients. It is cheap and does not lock, but 12 deformation modes
//! (hourglassing) produce no strain. They are held by an elastic stiffness
//!
//! ```text
//! K_ab += c mu V (sum_c G_c . G_c) (gamma_a . gamma_b) I
//! gamma_a = h_a - sum_c h_c (x_c . G_a),   h_a = (s2 s3, s3 s1, s1 s2, s1 s2 s3)
//! ```
//!
//! with the corner signs `s` of node `a`, the volume `V` and the law's shear
//! modulus `mu` at zero strain. `gamma` is orthogonal to every linear
//! displacement field, so the term vanishes for homogeneous deformation and is
//! invariant under rigid rotation, also in finite strain, where everything here
//! refers to the undeformed mesh. Use at least four elements through a
//! thickness that bends.

use super::shape::Shape;
use super::solid::{Solid, SolidPlugin};
use crate::constitutive::ConstitutiveLaw;
use crate::error::Result;
use crate::kernel::ElementKernel;
use crate::kinematics::Kinematics;
use crate::materials::LinearElastic;
use crate::plugin::Plugin;
use std::sync::Arc;

/// Default hourglass coefficient `c` of [`Hex8::reduced`].
pub const HOURGLASS: f64 = 0.005;

/// [`Solid`] with [`Shape::H8`].
pub struct Hex8(Solid);

impl Hex8 {
    /// Small-strain element `hex8_<law>`; see [`Solid::new`].
    pub fn new(law: impl ConstitutiveLaw + 'static) -> Self {
        Self(Solid::new(Shape::H8, law))
    }
    /// Element `hex8_<kinematics>_<law>`; see [`Solid::with_kinematics`].
    pub fn with_kinematics(
        kin: impl Kinematics + 'static,
        law: impl ConstitutiveLaw + 'static,
    ) -> Result<Self> {
        Ok(Self(Solid::with_kinematics(Shape::H8, kin, law)?))
    }
    /// The same element with reduced integration and hourglass coefficient
    /// [`HOURGLASS`]; `hex8r_...` instead of `hex8_...`. See the
    /// [module docs](self).
    pub fn reduced(self) -> Self {
        self.reduced_with(HOURGLASS)
    }
    /// [`Hex8::reduced`] with another hourglass coefficient. Zero turns the
    /// control off, which usually makes `K` singular.
    pub fn reduced_with(self, hourglass: f64) -> Self {
        Self(self.0.reduced_with(hourglass).expect("H8 can be reduced"))
    }
    /// Name of the kernel.
    pub fn name(&self) -> &str {
        self.0.name()
    }
}

/// [`SolidPlugin`] with [`Shape::H8`].
pub struct Hex8Plugin(SolidPlugin);

impl Hex8Plugin {
    /// See [`Hex8::new`].
    pub fn new(law: impl ConstitutiveLaw + 'static) -> Self {
        Hex8::new(law).into()
    }
    /// See [`Hex8::with_kinematics`].
    pub fn with_kinematics(
        kin: impl Kinematics + 'static,
        law: impl ConstitutiveLaw + 'static,
    ) -> Result<Self> {
        Ok(Hex8::with_kinematics(kin, law)?.into())
    }
}

impl From<Hex8> for Solid {
    fn from(e: Hex8) -> Self {
        e.0
    }
}

impl From<Hex8> for Hex8Plugin {
    fn from(e: Hex8) -> Self {
        Self(e.0.into())
    }
}

impl Plugin for Hex8Plugin {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        self.0.kernels()
    }
}

/// Plugin providing `hex8_elastic`.
pub struct ElasticityPlugin;

impl Plugin for ElasticityPlugin {
    fn name(&self) -> &str {
        "linear-elasticity"
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![Arc::new(Solid::new(Shape::H8, LinearElastic))]
    }
}
