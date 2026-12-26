//! Constitutive law interface.
//!
//! A [`ConstitutiveLaw`] is what an element evaluates at each quadrature
//! point: strain and history in, stress and tangent out. The element owns the
//! quadrature and the assembly, and a [`Kinematics`](crate::Kinematics)
//! computes the strain, so one element formulation works with any law, and a
//! law can be used by any element.
//!
//! Like an [`ElementKernel`](crate::ElementKernel), a law is a piece of WGSL
//! plus an optional f64 host twin. The WGSL defines
//!
//! ```wgsl
//! fn constitutive_law(mp: ptr<function, MaterialPoint>) { ... }
//! ```
//!
//! where the element supplies
//!
//! ```wgsl
//! struct MaterialPoint {
//!     elem: u32,                  // in:     global element id
//!     qp: u32,                    // in:     quadrature point within the element
//!     strain: array<real, 6>,     // in:     strain, in the measure of the kinematics
//!     def_grad: mat3x3<real>,     // in:     deformation gradient F, WGSL order [column][row]
//!     stress: array<real, 6>,     // out:    zero on entry
//!     tangent: array<real, 36>,   // out:    d stress_i / d strain_j at [6 * i + j], zero on entry
//!     state: array<real, N>,      // in/out: committed history on entry, updated history on exit
//! }
//! ```
//!
//! [`MaterialPoint`] is the same struct on the host. Material parameters are
//! ordinary fields: declare them in [`ConstitutiveLaw::fields`] and read them
//! with the generated accessors, e.g. `youngs_modulus_get((*mp).elem, 0u)`.
//!
//! # Conventions
//!
//! The kinematics' [`StrainMeasure`] fixes which stress and tangent to return.
//! A law lists the measures it is written for in [`ConstitutiveLaw::accepts`];
//! the default is small strain only.
//!
//! Voigt order is xx, yy, zz, xy, yz, xz with **engineering** shear strains
//! (`strain[3] = 2 eps_xy`). The tangent need not be symmetric, but the
//! solvers in this crate are conjugate gradients, which need a symmetric
//! positive definite `K`.
//!
//! For `Precision::F64`, avoid math functions of constants such as
//! `sqrt(real(1.5))`: the shader compiler cannot evaluate them in f64. Write
//! the value out or take the function of a run-time value.
//!
//! # History
//!
//! A law with `num_state() > 0` always starts from the last *committed* state,
//! however often the element is assembled, so Newton iterates do not
//! accumulate history. Once a step has converged, run the [`COMMIT_STATE`]
//! stage to accept the state of the most recent assembly. That assembly must
//! have been made at the converged displacement.

use crate::data::GlobalData;
use crate::field::FieldSpec;
use crate::kernel::Stage;
use crate::kinematics::StrainMeasure;

/// Stage that accepts the history of the last assembly as the start of the next step.
pub const COMMIT_STATE: Stage = Stage::Custom("commit_state");

/// A material model.
pub trait ConstitutiveLaw: Send + Sync {
    /// Identifier; elements derive their kernel name from it (`hex8_<name>`).
    fn name(&self) -> &str;
    /// Whether the law is written for this strain measure, i.e. returns the
    /// stress and tangent that belong to it.
    fn accepts(&self, measure: StrainMeasure) -> bool {
        measure == StrainMeasure::Small
    }
    /// Material parameter fields, registered automatically.
    fn fields(&self) -> Vec<FieldSpec>;
    /// History variables per quadrature point.
    fn num_state(&self) -> usize {
        0
    }
    /// History variables worth looking at, `(field, index)`. Elements write their
    /// volume average to the element field of that name, with one component.
    fn averages(&self) -> Vec<(&str, usize)> {
        Vec::new()
    }
    /// WGSL source defining `fn constitutive_law(mp: ptr<function, MaterialPoint>)`.
    fn wgsl(&self) -> String;
    /// Optional host implementation, used for verification and CPU fallback.
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        None
    }
}

/// Host (f64) implementation of a constitutive law.
pub trait CpuConstitutiveLaw: Send + Sync {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint);
}

/// Input and output of one constitutive evaluation; see the [module docs](self).
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialPoint {
    pub elem: usize,
    pub qp: usize,
    pub strain: [f64; 6],
    /// Deformation gradient, `[row][column]`.
    pub def_grad: [[f64; 3]; 3],
    pub stress: [f64; 6],
    /// `tangent[i][j] = d stress_i / d strain_j`.
    pub tangent: [[f64; 6]; 6],
    pub state: Vec<f64>,
}

/// WGSL declaration of `MaterialPoint` (and `NUM_STATE`) for elements to
/// place ahead of the law's source.
pub fn material_point_wgsl(num_state: usize) -> String {
    format!(
        "const NUM_STATE: u32 = {num_state}u;
struct MaterialPoint {{
    elem: u32,
    qp: u32,
    strain: array<real, 6>,
    def_grad: mat3x3<real>,
    stress: array<real, 6>,
    tangent: array<real, 36>,
    state: array<real, {len}>,
}}
",
        len = num_state.max(1) // WGSL has no zero-length arrays
    )
}
