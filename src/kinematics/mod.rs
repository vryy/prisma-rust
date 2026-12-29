//! Kinematics interface.
//!
//! A [`Kinematics`] decides, at each quadrature point, which strain measure a
//! displacement gradient produces and on which configuration the weak form is
//! integrated. It sits between the element (shape functions, quadrature,
//! assembly) and the [`ConstitutiveLaw`](crate::ConstitutiveLaw) (stress from
//! strain).
//!
//! # What the element assembles
//!
//! With `G_a = dN_a/dX` the shape function gradient in the mesh coordinates
//! `coords`, and `dV` the volume there, the kinematics supplies three things:
//! `grad_map` (P), `disp_map` (A) and `vol`. For `g_a = P G_a` and
//! `w = vol dV` the element assembles
//!
//! ```text
//! R_a  = sum_q w A sigma g_a
//! K_ab = sum_q w [ A B(g_a)^T C B(g_b) A^T  +  (g_a . sigma g_b) I ]
//! ```
//!
//! where `B(g)` is the usual small-strain operator and `sigma`, `C` are the
//! stress and tangent returned by the law. The second term is the geometric
//! stiffness. The formulations differ only in what they supply:
//!
//! | | strain, law's stress | P | A | `vol` | geometric |
//! |---|---|---|---|---|---|
//! | small strain | `sym(grad u)`, Cauchy | I | I | 1 | no |
//! | total Lagrangian | Green-Lagrange, 2nd Piola-Kirchhoff | I | F | 1 | yes |
//! | updated Lagrangian | spatial, Cauchy | F^-T | I | det F | yes |
//!
//! These are [`SmallStrain`], [`TotalLagrangian`] and [`UpdatedLagrangian`].
//! Maps left at the identity are skipped; [`KinematicTerms`] says which ones
//! are used.
//!
//! An incremental formulation keeps the last converged `grad_u` in its own
//! history (`num_state()`), which is committed together with the law's; see
//! [`crate::constitutive`]. Its strain can then be an increment.
//!
//! The interface is local to one quadrature point. B-bar and F-bar average over
//! the element, so they are an option of the element and work with any kinematics: it
//! changes the `grad_u` that the kinematics gets. See
//! [`Solid::mean_dilatation`](crate::elements::Solid::mean_dilatation).
//!
//! # WGSL
//!
//! A kinematics is a piece of WGSL plus an optional f64 host twin:
//!
//! ```wgsl
//! fn kinematics(kp: ptr<function, KinematicPoint>) { ... }
//!
//! struct KinematicPoint {
//!     elem: u32,                  // in:     global element id
//!     qp: u32,                    // in:     quadrature point within the element
//!     grad_u: mat3x3<real>,       // in:     H = du/dX
//!     def_grad: mat3x3<real>,     // in/out: F, I + H on entry, passed on to the law
//!     strain: array<real, 6>,     // out:    strain for the law, zero on entry
//!     grad_map: mat3x3<real>,     // out:    P, identity on entry
//!     disp_map: mat3x3<real>,     // out:    A, identity on entry
//!     vol: real,                  // out:    volume factor, 1 on entry
//!     state: array<real, N>,      // in/out: committed history on entry, updated on exit
//! }
//! ```
//!
//! Matrices act on column vectors (`F * v`). WGSL indexes `m[column][row]`,
//! while the host arrays of [`KinematicPoint`] are `m[row][column]`. Strains
//! use the Voigt order and engineering shear of [`crate::constitutive`].
//! The law's source is compiled into the same module, so give helper
//! functions a distinctive prefix.

mod small_strain;
mod total_lagrangian;
mod updated_lagrangian;
pub use small_strain::SmallStrain;
pub use total_lagrangian::TotalLagrangian;
pub use updated_lagrangian::UpdatedLagrangian;

use crate::data::GlobalData;
use crate::field::FieldSpec;

/// Strain a kinematics passes to the law. It fixes which stress and tangent
/// the law must return.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StrainMeasure {
    /// `sym(grad u)`; Cauchy stress, `d sigma / d eps`.
    Small,
    /// `(F^T F - I) / 2`; second Piola-Kirchhoff stress, `dS / dE`.
    GreenLagrange,
    /// Euler-Almansi strain; Cauchy stress and the spatial moduli of its
    /// Truesdell rate. Hyperelastic laws use `def_grad` instead of the strain.
    Almansi,
    /// Strain increment since the last commit in the current configuration;
    /// stress and tangent as for [`Almansi`](Self::Almansi).
    SpatialIncrement,
    /// Any other pairing, agreed between a kinematics and its laws.
    Custom(&'static str),
}

/// Terms the element has to evaluate; everything is off by default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KinematicTerms {
    /// `grad_map` is not the identity.
    pub grad_map: bool,
    /// `disp_map` is not the identity.
    pub disp_map: bool,
    /// Add the geometric stiffness.
    pub geometric: bool,
}

/// Strain measure and configuration of a formulation; see the [module docs](self).
pub trait Kinematics: Send + Sync {
    /// Identifier; part of the element's kernel name.
    fn name(&self) -> &str;
    /// Strain passed to the law. A law must
    /// [accept](crate::ConstitutiveLaw::accepts) it.
    fn strain_measure(&self) -> StrainMeasure;
    fn terms(&self) -> KinematicTerms {
        KinematicTerms::default()
    }
    /// Extra fields to read, registered automatically.
    fn fields(&self) -> Vec<FieldSpec> {
        Vec::new()
    }
    /// History variables per quadrature point.
    fn num_state(&self) -> usize {
        0
    }
    /// WGSL source defining `fn kinematics(kp: ptr<function, KinematicPoint>)`.
    fn wgsl(&self) -> String;
    /// Optional host implementation, used for verification and CPU fallback.
    fn cpu(&self) -> Option<&dyn CpuKinematics> {
        None
    }
}

/// Host (f64) implementation of a kinematics.
pub trait CpuKinematics: Send + Sync {
    fn evaluate(&self, data: &GlobalData, kp: &mut KinematicPoint);
}

/// Input and output of one kinematics evaluation; see the [module docs](self).
/// Matrices are `[row][column]`.
#[derive(Clone, Debug, PartialEq)]
pub struct KinematicPoint {
    pub elem: usize,
    pub qp: usize,
    pub grad_u: [[f64; 3]; 3],
    pub def_grad: [[f64; 3]; 3],
    pub strain: [f64; 6],
    pub grad_map: [[f64; 3]; 3],
    pub disp_map: [[f64; 3]; 3],
    pub vol: f64,
    pub state: Vec<f64>,
}

pub(crate) const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

impl KinematicPoint {
    /// Point with the entry values described in the [module docs](self).
    pub fn new(elem: usize, qp: usize, grad_u: [[f64; 3]; 3], state: Vec<f64>) -> Self {
        let mut def_grad = grad_u;
        for i in 0..3 {
            def_grad[i][i] += 1.0;
        }
        Self {
            elem,
            qp,
            grad_u,
            def_grad,
            strain: [0.0; 6],
            grad_map: IDENTITY,
            disp_map: IDENTITY,
            vol: 1.0,
            state,
        }
    }
}

/// WGSL declaration of `KinematicPoint`, its constructor
/// `kinematic_point(e, q, grad_u)` and the term switches, for elements to
/// place ahead of the kinematics' source.
pub fn kinematic_point_wgsl(kin: &dyn Kinematics) -> String {
    let t = kin.terms();
    let ns = kin.num_state();
    format!(
        "const NUM_KIN_STATE: u32 = {ns}u;
const USE_GRAD_MAP: bool = {};
const USE_DISP_MAP: bool = {};
const USE_GEOMETRIC: bool = {};
struct KinematicPoint {{
    elem: u32,
    qp: u32,
    grad_u: mat3x3<real>,
    def_grad: mat3x3<real>,
    strain: array<real, 6>,
    grad_map: mat3x3<real>,
    disp_map: mat3x3<real>,
    vol: real,
    state: array<real, {len}>,
}}
fn kinematic_point(e: u32, q: u32, grad_u: mat3x3<real>) -> KinematicPoint {{
    let I3 = mat3x3<real>(vec3<real>(1.0, 0.0, 0.0), vec3<real>(0.0, 1.0, 0.0), vec3<real>(0.0, 0.0, 1.0));
    var kp = KinematicPoint();
    kp.elem = e;
    kp.qp = q;
    kp.grad_u = grad_u;
    kp.def_grad = I3 + grad_u;
    kp.grad_map = I3;
    kp.disp_map = I3;
    kp.vol = 1.0;
    return kp;
}}
",
        t.grad_map,
        t.disp_map,
        t.geometric,
        len = ns.max(1) // WGSL has no zero-length arrays
    )
}
