//! Interface laws: what an [`Interface`](crate::elements::Interface) element evaluates at its
//! integration points. The counterpart of [`crate::constitutive`] for a surface instead of a
//! volume: the *jump* of the displacement across the surface takes the place of the strain, and
//! the *traction* that of the stress.
//!
//! Components are those in the axes of the interface: `[n, s, t]`, normal and two tangential.
//! The normal points from the bottom to the top face, so a positive `n` is opening and tension.
//! In 2-D the third component is zero.
//!
//! The WGSL side defines
//!
//! ```wgsl
//! fn interface_law(ip: ptr<function, InterfacePoint>) { ... }
//!
//! struct InterfacePoint {
//!     elem: u32,
//!     qp: u32,
//!     jump: array<real, 3>,        // in
//!     traction: array<real, 3>,    // out
//!     tangent: array<real, 9>,     // out: d traction_i / d jump_j at [3 * i + j]
//!     state: array<real, N>,       // in: committed history; out: updated history
//!     damage: real,                // out: for output only, 0 intact to 1 broken
//! }
//! ```
//!
//! History works as for materials: every evaluation starts from the last committed state, and
//! the stage [`COMMIT_STATE`](crate::COMMIT_STATE) accepts the present one.

use crate::data::GlobalData;
use crate::field::FieldSpec;

/// Input and output of one evaluation; see the [module docs](self).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InterfacePoint {
    pub elem: usize,
    pub qp: usize,
    pub jump: [f64; 3],
    pub traction: [f64; 3],
    /// `tangent[i][j] = d traction_i / d jump_j`.
    pub tangent: [[f64; 3]; 3],
    pub state: Vec<f64>,
    pub damage: f64,
}

/// A law for the traction across an interface.
pub trait InterfaceLaw: Send + Sync {
    /// Identifier; elements derive their kernel name from it (`line2_<name>`).
    fn name(&self) -> &str;
    /// Parameter fields, registered automatically.
    fn fields(&self) -> Vec<FieldSpec>;
    /// History variables per integration point.
    fn num_state(&self) -> usize {
        0
    }
    /// WGSL source defining `fn interface_law(ip: ptr<function, InterfacePoint>)`.
    fn wgsl(&self) -> String;
    /// Optional host implementation, used for verification and assembly on the CPU.
    fn cpu(&self) -> Option<&dyn CpuInterfaceLaw> {
        None
    }
}

/// Host (f64) implementation of an interface law.
pub trait CpuInterfaceLaw: Send + Sync {
    fn evaluate(&self, data: &GlobalData, ip: &mut InterfacePoint);
}

/// WGSL twin of [`InterfacePoint`].
pub(crate) fn point_wgsl(num_state: usize) -> String {
    format!(
        "const NUM_STATE: u32 = {num_state}u;
struct InterfacePoint {{
    elem: u32,
    qp: u32,
    jump: array<real, 3>,
    traction: array<real, 3>,
    tangent: array<real, 9>,
    state: array<real, {}>,
    damage: real,
}}
",
        num_state.max(1) // WGSL has no zero-length arrays
    )
}
