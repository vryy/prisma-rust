//! Element kernel interface.
//!
//! An element kernel is a small piece of WGSL that defines
//!
//! ```wgsl
//! fn element_kernel(e: u32) { ... }
//! ```
//!
//! The framework prepends a generated prelude that gives it:
//!
//! | WGSL symbol                         | meaning                                          |
//! |-------------------------------------|--------------------------------------------------|
//! | `real`, `REAL_EPSILON`              | scalar type, `f32` or `f64`; its machine epsilon |
//! | `DIM`, `NDOF_PER_NODE`              | spatial dimension, dofs per node                 |
//! | `NUM_NODES`, `NUM_ELEMS`            | mesh sizes                                       |
//! | `nodes_per_elem(e)`, `node_of(e,a)` | element connectivity                             |
//! | `<field>_get(i, c)`                 | read component `c` of entity `i` of any field    |
//! | `<field>_set(i, c, v)`              | write it (e.g. elemental stress)                 |
//! | `add_r(e, i, v)`                    | `R[global dof of local dof i] += v`              |
//! | `add_k(e, i, j, v)`                 | `K[global(i), global(j)] += v`                   |
//!
//! Local dof numbering is `i = a * NDOF_PER_NODE + c` for element node `a`.
//! `add_r` / `add_k` are race-free because the scheduler only runs elements
//! of one color (no shared nodes) per dispatch.

use crate::data::GlobalData;
use crate::error::Result;
use crate::field::FieldSpec;
use rayon::prelude::*;
use std::ops::Range;

/// When a kernel runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Contributes to the global residual / stiffness. Run by
    /// [`GpuAssembler::assemble`](crate::gpu::GpuAssembler::assemble).
    Assemble,
    /// Element-local update after a solve (stress evaluation, state update, ...).
    PostProcess,
    /// Any user-defined stage, run with `run_stage(Stage::Custom("name"))`.
    Custom(&'static str),
}

/// One element formulation, provided by a [`Plugin`](crate::plugin::Plugin).
pub trait ElementKernel: Send + Sync {
    /// Unique name; element blocks refer to kernels by this name.
    fn name(&self) -> &str;
    /// Node count this kernel expects (checked against the block); `None` = any.
    fn nodes_per_element(&self) -> Option<usize>;
    /// Spatial dimension this kernel expects; `None` = any.
    fn dim(&self) -> Option<usize>;
    fn stage(&self) -> Stage {
        Stage::Assemble
    }
    /// Fields the kernel reads or writes. They are registered automatically
    /// (shared with any other plugin that registers the same name).
    fn fields(&self) -> Vec<FieldSpec>;
    /// Fill fields whose values belong to the kernel, such as tables of
    /// constants. Called by [`PluginManager::setup`](crate::plugin::PluginManager::setup)
    /// after the kernel's fields are registered.
    fn init_fields(&self, _data: &mut GlobalData) -> Result<()> {
        Ok(())
    }
    /// Kernels that must run on the same block for this one to work, checked by
    /// [`PluginManager::setup`](crate::plugin::PluginManager::setup).
    fn required_kernels(&self) -> Vec<String> {
        Vec::new()
    }
    /// WGSL source defining `fn element_kernel(e: u32)`.
    fn wgsl(&self) -> String;
    /// WGSL source defining `fn element_kernel(e: u32)` that adds the product of the
    /// element matrix with a vector `v`, without the matrix, for
    /// [`GpuMatrixFree`](crate::gpu::GpuMatrixFree). In addition to the symbols of
    /// [`wgsl`](Self::wgsl) it has `direction(e, j)`, the entry of `v` for local dof `j`,
    /// and `add_product(e, i, v)`, which adds to the result; `add_r` and `add_k` do nothing.
    ///
    /// Without it, every `add_k` of [`wgsl`](Self::wgsl) is multiplied with `v` instead:
    /// always right, but several times slower.
    fn product_wgsl(&self) -> Option<String> {
        None
    }
    /// Whether the kernel has WGSL. [`GpuAssembler`](crate::gpu::GpuAssembler) is an error for
    /// one of [`Stage::Assemble`] without it, and runs others on the host.
    fn on_device(&self) -> bool {
        true
    }
    /// The part that runs on the host before every assembly on the GPU, if there is any.
    fn host_points(&self) -> Option<&dyn HostPoints> {
        None
    }
    /// Optional host implementation, used for verification and CPU fallback.
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        None
    }
}

/// Values that the host computes at the integration points for a kernel on the GPU, such as
/// stress and tangent of a law that has no WGSL. See
/// [`GpuAssembler::assemble_state`](crate::gpu::GpuAssembler::assemble_state).
pub trait HostPoints: Send + Sync {
    /// Element field with the values. It exists on the device only. Kernels on different
    /// blocks may share one.
    fn field(&self) -> FieldSpec;
    /// Whether several elements may be evaluated at the same time.
    fn parallel(&self) -> bool;
    /// Fill the values of element `e`. Returns `(field name, values)` to store on the host.
    fn evaluate(&self, data: &GlobalData, e: usize, values: &mut [f64]) -> HostWrites;
    /// The same for several elements, `values` one after the other.
    fn evaluate_all(
        &self,
        data: &GlobalData,
        elems: Range<usize>,
        values: &mut [f64],
    ) -> Vec<HostWrites> {
        let ncomp = self.field().ncomp;
        let run = |(i, v): (usize, &mut [f64])| self.evaluate(data, elems.start + i, v);
        match self.parallel() {
            true => values.par_chunks_mut(ncomp).enumerate().map(run).collect(),
            false => values.chunks_mut(ncomp).enumerate().map(run).collect(),
        }
    }
}

/// `(field name, values)` of an element to store on the host.
pub type HostWrites = Vec<(String, Vec<f64>)>;

/// Element-local outputs of a host kernel evaluation.
#[derive(Clone, Debug, Default)]
pub struct ElementOutput {
    /// Dense `nd x nd` row-major element matrix (`nd = nen * ndof_per_node`).
    pub ke: Vec<f64>,
    /// Element residual contribution, length `nd`.
    pub re: Vec<f64>,
    /// Writes to elemental fields: `(field name, values for this element)`.
    pub field_writes: Vec<(String, Vec<f64>)>,
}

/// Host (f64) reference implementation of an element kernel.
pub trait CpuElementKernel: Send + Sync {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput);
}
