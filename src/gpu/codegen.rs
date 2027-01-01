//! WGSL generation.
//!
//! Every pipeline shares one bind-group layout:
//!
//! ```text
//! @group(0) @binding(0) uniform          dispatch_info  (dynamic offset)
//! @group(0) @binding(1) storage, read    index_arena    u32: elem_ptr | connectivity | color list | map_ptr
//! @group(0) @binding(2) storage, read    scatter_map    u32: element node pair -> CSR slot
//! @group(0) @binding(3) storage, rw      field_arena    real: every registered field, back to back
//! @group(0) @binding(4) storage, rw      k_values       real: CSR values of global K
//! @group(0) @binding(5) storage, rw      residual       real: global R
//! @group(0) @binding(6..)                further buffers of scatter_map, then of k_values
//! ```
//!
//! `scatter_map` and `k_values` are split into several buffers if they exceed the
//! device's limit for one, so kernels use them through `add_k` or
//! `scatter_map_at(i)`, `k_values_at(i)` and `k_values_add(i, v)`.
//!
//! Because all fields live in one arena, plugins can add any number of fields
//! without hitting per-stage binding limits; each gets generated accessors.

use super::split::Split;
use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use std::fmt::Write;

pub const WORKGROUP_SIZE: u32 = 64;

#[derive(Clone, Debug)]
pub struct FieldSlot {
    pub name: String,
    pub offset: usize,
    pub ncomp: usize,
    pub len: usize,
}

/// Placement of all fields inside the field arena (element type `real`).
#[derive(Clone, Debug)]
pub struct FieldArenaLayout {
    pub slots: Vec<FieldSlot>,
    /// How many of them the host has too. They come first.
    pub shared: usize,
    pub total: usize,
}

impl FieldArenaLayout {
    /// The fields of `data` but those only for the host, then `device`, which are element fields
    /// that the host does not have.
    pub fn new(data: &GlobalData, device: &[FieldSpec]) -> Self {
        let mut slots = Vec::new();
        let mut off = 0;
        for (_, f) in data.fields.iter().filter(|(_, f)| !f.spec.host_only) {
            slots.push(FieldSlot {
                name: f.spec.name.clone(),
                offset: off,
                ncomp: f.spec.ncomp,
                len: f.data.len(),
            });
            off += f.data.len();
        }
        let shared = slots.len();
        for spec in device {
            let len = spec.ncomp * data.num_elements();
            slots.push(FieldSlot {
                name: spec.name.clone(),
                offset: off,
                ncomp: spec.ncomp,
                len,
            });
            off += len;
        }
        Self {
            slots,
            shared,
            total: off,
        }
    }
    pub fn slot(&self, name: &str) -> Result<&FieldSlot> {
        self.slots
            .iter()
            .find(|s| s.name == name)
            .ok_or_else(|| Error::UnknownField(name.into()))
    }
}

/// Placement of the integer tables inside the u32 index arena.
#[derive(Clone, Copy, Debug)]
pub struct IndexArenaLayout {
    pub elem_ptr: usize,
    pub conn: usize,
    pub color: usize,
    pub map_ptr: usize,
    pub total: usize,
}

fn u32_const(name: &str, v: usize) -> Result<String> {
    let v: u32 = v
        .try_into()
        .map_err(|_| Error::Gpu(format!("{name} = {v} exceeds u32 range of the GPU kernel")))?;
    Ok(format!("const {name}: u32 = {v}u;\n"))
}

pub(crate) const MAP_BINDING: u32 = 2;
pub(crate) const K_BINDING: u32 = 4;
/// Bindings from here on are for arrays split into several buffers.
pub(crate) const FURTHER_BINDINGS: u32 = 6;

/// Binding of the second buffer of `K`, after those of the scatter map.
pub(crate) fn further_k(map: &Split) -> u32 {
    FURTHER_BINDINGS + map.parts() as u32 - 1
}

/// What a shader does with the element matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matrices {
    /// Add them to the global `K`.
    Assemble,
    /// Nothing, for the residual only.
    Ignore,
    /// Multiply them with a vector. Bindings 2, 4 and 5 are then
    /// ```text
    /// @group(0) @binding(2) storage, read    fixed_dofs     u32: a bit for each dof
    /// @group(0) @binding(4) storage, rw      vectors        real: the vector and the product
    /// ```
    Multiply,
    /// Write them one after the other, for a range of elements of one block. Binding 4 is
    /// ```text
    /// @group(0) @binding(4) storage, rw      matrices       real: nd x nd for each element
    /// ```
    Write,
}

const ASSEMBLE_WGSL: &str = r#"
// K[global(i), global(j)] += v
fn add_k(e: u32, i: u32, j: u32, v: real) {
    let nen = nodes_per_elem(e);
    let a = i / NDOF_PER_NODE;
    // length of the rows of node a, then the first entry of each node pair
    let map = index_arena[MAP_PTR_OFS + e];
    let first = scatter_map_at(map + nen * (a + 1u) + j / NDOF_PER_NODE);
    let slot = first + i % NDOF_PER_NODE * scatter_map_at(map + a) + j % NDOF_PER_NODE;
    k_values_add(slot, v);
}
"#;
const RESIDUAL_WGSL: &str = r#"
@group(0) @binding(5) var<storage, read_write> residual: array<real>;
// R[global(i)] += v   (i = local dof = a * NDOF_PER_NODE + c)
fn add_r(e: u32, i: u32, v: real) { residual[dof_of(e, i)] += v; }
"#;
const NO_RESIDUAL_WGSL: &str = "fn add_r(e: u32, i: u32, v: real) {}\n";
const IGNORE_WGSL: &str = "fn add_k(e: u32, i: u32, j: u32, v: real) {}\n";
const MULTIPLY_WGSL: &str = r#"
@group(0) @binding(2) var<storage, read> fixed_dofs: array<u32>;
@group(0) @binding(4) var<storage, read_write> vectors: array<real>;
// the entry of the vector for local dof j, zero if it is fixed
fn direction(e: u32, j: u32) -> real {
    let dof = dof_of(e, j);
    if (dispatch_info.only_free != 0u && (fixed_dofs[dof / 32u] >> (dof % 32u) & 1u) != 0u) { return 0.0; }
    return vectors[dispatch_info.x + dof];
}
fn add_product(e: u32, i: u32, v: real) { vectors[dispatch_info.y + dof_of(e, i)] += v; }
"#;
/// For kernels without [`product_wgsl`](crate::kernel::ElementKernel::product_wgsl).
const MULTIPLY_ENTRIES_WGSL: &str =
    "fn add_k(e: u32, i: u32, j: u32, v: real) { add_product(e, i, v * direction(e, j)); }\n";
const WRITE_WGSL: &str = r#"
@group(0) @binding(4) var<storage, read_write> matrices: array<real>;
fn add_k(e: u32, i: u32, j: u32, v: real) {
    let nd = nodes_per_elem(e) * NDOF_PER_NODE;
    matrices[((e - dispatch_info.first) * nd + i) * nd + j] += v;
}
"#;

/// Common prelude: bindings, mesh constants, connectivity helpers, assembly
/// helpers and one accessor pair per field.
pub(crate) fn prelude(
    data: &GlobalData,
    fields: &FieldArenaLayout,
    idx: &IndexArenaLayout,
    map: &Split,
    k: &Split,
    precision: super::Precision,
    matrices: Matrices,
) -> Result<String> {
    let mut s = String::new();
    let real = match precision {
        super::Precision::F32 => "f32",
        super::Precision::F64 => "f64",
    };
    let epsilon = match precision {
        super::Precision::F32 => f64::from(f32::EPSILON),
        super::Precision::F64 => f64::EPSILON,
    };
    if precision == super::Precision::F64 {
        s += "enable wgpu_f64;\n";
    }
    s += "// ---- generated by prisma: do not edit ----\n";
    s += &format!("alias real = {real};\nconst REAL_EPSILON: real = {epsilon:?};\n");
    s.push_str(
        r#"struct DispatchInfo { first: u32, count: u32, threads_x: u32, only_free: u32, x: u32, y: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<uniform> dispatch_info: DispatchInfo;
@group(0) @binding(1) var<storage, read> index_arena: array<u32>;
@group(0) @binding(3) var<storage, read_write> field_arena: array<real>;

"#,
    );
    if matrices == Matrices::Assemble {
        s += &map.wgsl("scatter_map", "u32", MAP_BINDING, FURTHER_BINDINGS, false);
        s += &k.wgsl("k_values", "real", K_BINDING, further_k(map), true);
    }
    s += "\n";
    s += &u32_const("DIM", data.dim)?;
    s += &u32_const("NDOF_PER_NODE", data.ndof_per_node)?;
    s += &u32_const("NUM_NODES", data.num_nodes())?;
    s += &u32_const("NUM_ELEMS", data.num_elements())?;
    s += &u32_const("NUM_DOFS", data.num_dofs())?;
    s += &u32_const("ELEM_PTR_OFS", idx.elem_ptr)?;
    s += &u32_const("CONN_OFS", idx.conn)?;
    s += &u32_const("COLOR_OFS", idx.color)?;
    s += &u32_const("MAP_PTR_OFS", idx.map_ptr)?;
    s.push_str(
        r#"
fn nodes_per_elem(e: u32) -> u32 {
    return index_arena[ELEM_PTR_OFS + e + 1u] - index_arena[ELEM_PTR_OFS + e];
}
fn node_of(e: u32, a: u32) -> u32 {
    return index_arena[CONN_OFS + index_arena[ELEM_PTR_OFS + e] + a];
}
// global dof of local dof i = a * NDOF_PER_NODE + c
fn dof_of(e: u32, i: u32) -> u32 {
    return node_of(e, i / NDOF_PER_NODE) * NDOF_PER_NODE + i % NDOF_PER_NODE;
}
"#,
    );
    s += &match matrices {
        Matrices::Assemble => [RESIDUAL_WGSL, ASSEMBLE_WGSL].concat(),
        Matrices::Ignore => [RESIDUAL_WGSL, IGNORE_WGSL].concat(),
        Matrices::Multiply => [NO_RESIDUAL_WGSL, MULTIPLY_WGSL].concat(),
        Matrices::Write => [NO_RESIDUAL_WGSL, WRITE_WGSL].concat(),
    };
    s.push_str(
        r#"
// ---- field accessors ----
"#,
    );
    for f in &fields.slots {
        let n = &f.name;
        let _ = write!(
            s,
            "const F_{n}_OFS: u32 = {off}u;\nconst F_{n}_NCOMP: u32 = {nc}u;\n\
             fn {n}_get(i: u32, c: u32) -> real {{ return field_arena[F_{n}_OFS + i * F_{n}_NCOMP + c]; }}\n\
             fn {n}_set(i: u32, c: u32, v: real) {{ field_arena[F_{n}_OFS + i * F_{n}_NCOMP + c] = v; }}\n",
            off = u32::try_from(f.offset)
                .map_err(|_| Error::Gpu("field arena exceeds u32".into()))?,
            nc = f.ncomp,
        );
    }
    s.push_str("// ---- end of generated prelude ----\n\n");
    Ok(s)
}

/// Linear thread id supporting 2-D dispatch for > 65535 workgroups.
const THREAD_ID: &str = r#"
fn linear_thread(gid: vec3<u32>) -> u32 { return gid.x + gid.y * dispatch_info.threads_x; }
"#;

/// Shader for an element kernel: prelude + user code + entry point that maps
/// thread -> element of the current color.
pub fn element_shader(prelude: &str, kernel_src: &str) -> String {
    format!(
        "{prelude}// ---- element kernel ----\n{kernel_src}\n{THREAD_ID}\n\
@compute @workgroup_size({WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let t = linear_thread(gid);
    if (t >= dispatch_info.count) {{ return; }}
    element_kernel(index_arena[COLOR_OFS + dispatch_info.first + t]);
}}
"
    )
}

/// Adds the product of the element matrices with a vector, color by color.
pub fn product_shader(prelude: &str, kernel: &dyn crate::kernel::ElementKernel) -> String {
    match kernel.product_wgsl() {
        Some(src) => element_shader(&format!("{prelude}{IGNORE_WGSL}"), &src),
        None => element_shader(&format!("{prelude}{MULTIPLY_ENTRIES_WGSL}"), &kernel.wgsl()),
    }
}

/// Writes the matrices of consecutive elements.
pub fn matrices_shader(prelude: &str, kernel_src: &str) -> String {
    format!(
        "{prelude}// ---- element kernel ----\n{kernel_src}\n{THREAD_ID}\n\
@compute @workgroup_size({WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let t = linear_thread(gid);
    if (t >= dispatch_info.count) {{ return; }}
    element_kernel(dispatch_info.first + t);
}}
"
    )
}

/// Shader that initialises the residual with `-f_ext`.
pub fn init_residual_shader(prelude: &str) -> String {
    format!(
        "{prelude}{THREAD_ID}\n\
@compute @workgroup_size({WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let t = linear_thread(gid);
    if (t >= NUM_DOFS) {{ return; }}
    residual[t] = -external_force_get(t / NDOF_PER_NODE, t % NDOF_PER_NODE);
}}
"
    )
}
