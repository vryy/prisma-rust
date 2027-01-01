//! Preconditioned conjugate gradients ([`GpuPcg`]) and MINRES ([`GpuMinres`]) on
//! the GPU, with point-Jacobi or smoothed-aggregation AMG preconditioning. MINRES is
//! for symmetric matrices that are not positive definite.
//!
//! The AMG hierarchy is built on the host ([`Amg`]) and uploaded once; every
//! iteration then runs on the device: SpMV, the Chebyshev / Jacobi V-cycle,
//! dot products and even the scalars, such as `α` and `β` of CG. Iterations are submitted in
//! batches; the host only reads back a few scalars per batch to test
//! convergence.
//!
//! Device layout (one bind group, every dispatch selects its operands through a
//! dynamic-offset uniform):
//!
//! ```text
//! @binding(0) uniform  Params        offsets/sizes of one dispatch
//! @binding(1) storage  index arena   u32: pointers + column indices of the blocks of every matrix
//! @binding(2) storage  K             real: its values; may be the buffer of the assembler
//! @binding(3) storage  vector arena  real: PCG or MINRES vectors, V-cycle work vectors,
//!                                    dense coarse inverse
//! @binding(4) storage  scalars       real: dot products, coefficients, tolerance, status
//! @binding(5) storage  partial sums  real: per-workgroup dot-product partials
//! @binding(6) storage  value arena   f32: the preconditioner: matrix values and D⁻¹ per
//!                                    level, smoother coefficients
//! @binding(7..)         further buffers of the index arena, of K and of the value arena, if
//!                       they exceed the device's limit for one
//! ```
//!
//! Dot products use a fixed reduction tree (1024 entries per workgroup, then one
//! workgroup over the partials), so results do not depend on scheduling.
//!
//! **Without `K`.** For [`GpuMatrixFree`] a product with `K` is one dispatch per color of
//! the element kernels, between two of this module. Binding 2 then has a bit for each fixed
//! dof, and the prolongator to the finest level is `P = (I − ω D⁻¹K) P_t`, applied as an
//! operator.
//!
//! **Blocks.** The dofs of a node have the same columns, so matrices are stored with
//! one column index per block, e.g. 3×3 for `K` in 3-D and 3×6 for the first
//! prolongator. The values stay in the order of CSR.
//!
//! **Precision.** The preconditioner is only an approximation, so its values are always
//! f32. It stays symmetric and positive definite, because `R` is still the transpose of
//! `P`, and the smoother a positive polynomial. The exception is the inverse of the
//! coarsest matrix, which rounding could make indefinite. It has the precision asked for,
//! like the vectors and `K`, and with them the solution. With [`Precision::F64`] the device solve reaches any tolerance
//! directly. With [`Precision::F32`], [`GpuPcg::solve`] wraps the device solve
//! in f64 iterative refinement on the host (`r = b − K x` in f64, correction
//! solved on the GPU to ~1e-5), so f64 accuracy is still reached on devices
//! without `SHADER_F64` (Metal, WebGPU, most mobile GPUs).

use super::matrix_free::GpuMatrixFree;
use super::split::{Split, SplitBuffer, Uploader, check_buffer_count};
use super::{
    DispatchInfo, GpuContext, MatrixUser, Precision, StiffnessBuffer, alloc::explain, storage_entry,
};
use crate::amg::matrix_free::FinestLevel;
use crate::amg::smoother::chebyshev_coefficients;
use crate::amg::{Amg, COARSE_RELAX, CoarseSolve, CsrRef, Smoother};
use crate::error::{Error, Result};
use crate::memory::{MemSpace, MemoryReport};
use crate::sparsity::CsrMatrix;
use rayon::prelude::*;
use std::time::Instant;

const WG: u32 = 256;
/// Threads per row in the vectorised SpMV (rows with many nonzeros).
const LANES: u32 = 8;
/// Vector entries reduced by one workgroup in the first dot-product pass.
const DOT_CHUNK: u32 = 1024;
/// Rows with at least this many nonzeros on average use the vectorised SpMV.
const VEC_SPMV_MIN_NNZ_PER_ROW: f64 = 12.0;
/// Largest coarse level applied as a dense inverse on the device.
const MAX_DENSE_COARSE: usize = 2048;
/// Bindings from here on are for arrays split into several buffers.
const FURTHER_BINDINGS: u32 = 7;
/// Default relative tolerance of each device solve inside f32 iterative refinement.
/// With `K` rounded to f32 one device solve improves the true f64 residual by
/// only ~30× on stiff elasticity, whatever its own tolerance, so solving each
/// correction more accurately than this just costs iterations.
const F32_INNER_RTOL: f64 = 3e-2;

// Scalar slots.
const S_RZ: u32 = 0;
const S_PAP: u32 = 1;
const S_RR: u32 = 2;
const S_RZ_NEW: u32 = 3;
const S_DONE: usize = 7;
const S_ITER: usize = 8;
const S_BB: u32 = 9;
const S_RTOL2: usize = 10;
// MINRES uses the slots 7, 8 and 10 in the same way, and
const S_GAMMA2: u32 = 0;
const S_DELTA: u32 = 1;
const S_ETA: usize = 14;
const S_ETA0: usize = 25;
const N_SCALARS: usize = 32;

/// Uniform block of one dispatch.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    threads_x: u32,
    a_ptr: u32,
    a_idx: u32,
    a_val: u32,
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    dinv: u32,
    c_off: u32,
    mode: u32,
    s0: u32,
    /// Rows and columns of a block of the matrix.
    br: u32,
    bc: u32,
    _pad: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    SpmvRow,
    SpmvVec,
    DenseMv,
    SmoothFirst,
    SmoothStep,
    Scale,
    Copy,
    DotPartial,
    DotFinal,
    CgInit,
    CgAlpha,
    CgUpdateXr,
    CgBeta,
    CgUpdateP,
    MrInit,
    MrDirection,
    MrCoefficients,
    MrLanczos,
    MrRotate,
    MrUpdate,
    SpmvRowK,
    SpmvVecK,
    ProductBegin,
    ProductEnd,
    SmoothRestriction,
    SmoothProlongation,
}

const KERNELS: [(Kernel, &str); 26] = [
    (Kernel::SpmvRow, "spmv_row"),
    (Kernel::SpmvVec, "spmv_vec"),
    (Kernel::DenseMv, "dense_mv"),
    (Kernel::SmoothFirst, "smooth_first"),
    (Kernel::SmoothStep, "smooth_step"),
    (Kernel::Scale, "scale"),
    (Kernel::Copy, "copy"),
    (Kernel::DotPartial, "dot_partial"),
    (Kernel::DotFinal, "dot_final"),
    (Kernel::CgInit, "cg_init"),
    (Kernel::CgAlpha, "cg_alpha"),
    (Kernel::CgUpdateXr, "cg_update_xr"),
    (Kernel::CgBeta, "cg_beta"),
    (Kernel::CgUpdateP, "cg_update_p"),
    (Kernel::MrInit, "mr_init"),
    (Kernel::MrDirection, "mr_direction"),
    (Kernel::MrCoefficients, "mr_coefficients"),
    (Kernel::MrLanczos, "mr_lanczos"),
    (Kernel::MrRotate, "mr_rotate"),
    (Kernel::MrUpdate, "mr_update"),
    (Kernel::SpmvRowK, "spmv_row_k"),
    (Kernel::SpmvVecK, "spmv_vec_k"),
    (Kernel::ProductBegin, "product_begin"),
    (Kernel::ProductEnd, "product_end"),
    (Kernel::SmoothRestriction, "smooth_restriction"),
    (Kernel::SmoothProlongation, "smooth_prolongation"),
];

const SHADER: &str = r#"
struct Params {
    n: u32, threads_x: u32, a_ptr: u32, a_idx: u32, a_val: u32,
    v0: u32, v1: u32, v2: u32, v3: u32, dinv: u32, c_off: u32, mode: u32, s0: u32,
    br: u32, bc: u32, pad: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(3) var<storage, read_write> vv: array<real>;
@group(0) @binding(4) var<storage, read_write> sc: array<real>;
@group(0) @binding(5) var<storage, read_write> part: array<real>;
fn va_real(i: u32) -> real { return real(va_at(i)); }

var<workgroup> sh: array<real, 256>;

fn tid(gid: vec3<u32>) -> u32 { return gid.x + gid.y * p.threads_x; }
fn group_index(wg: vec3<u32>, nw: vec3<u32>) -> u32 { return wg.x + wg.y * nw.x; }

// mode 0: y = A x   1: y += A x   2: y = b - A x      (x = v0, y = v1, b = v2)
fn write_y(i: u32, acc: real) {
    if (p.mode == 0u) {
        vv[p.v1 + i] = acc;
    } else if (p.mode == 1u) {
        vv[p.v1 + i] = vv[p.v1 + i] + acc;
    } else {
        vv[p.v1 + i] = vv[p.v2 + i] - acc;
    }
}

// y = M x, M dense column-major n×n at vv[a_val] (coalesced reads)   (x = v0, y = v1)
@compute @workgroup_size(256)
fn dense_mv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i >= p.n) { return; }
    var acc = real(0.0);
    for (var j = 0u; j < p.n; j = j + 1u) {
        acc = acc + vv[p.a_val + j * p.n + i] * vv[p.v0 + j];
    }
    vv[p.v1 + i] = acc;
}

// d = c0·D⁻¹·in ; x = d (mode 0) or x += d (mode 1)     (in = v0, d = v1, x = v2)
@compute @workgroup_size(256)
fn smooth_first(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i >= p.n) { return; }
    let d = va_real(p.c_off) * va_real(p.dinv + i) * vv[p.v0 + i];
    vv[p.v1 + i] = d;
    if (p.mode == 0u) {
        vv[p.v2 + i] = d;
    } else {
        vv[p.v2 + i] = vv[p.v2 + i] + d;
    }
}

// d = c1·d + c2·D⁻¹·r ; x += d      (r = v0, d = v1, x = v2)
@compute @workgroup_size(256)
fn smooth_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i >= p.n) { return; }
    let d = va_real(p.c_off) * vv[p.v1 + i] + va_real(p.c_off + 1u) * va_real(p.dinv + i) * vv[p.v0 + i];
    vv[p.v1 + i] = d;
    vv[p.v2 + i] = vv[p.v2 + i] + d;
}

// y = D⁻¹ x     (x = v0, y = v1)
@compute @workgroup_size(256)
fn scale(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i >= p.n) { return; }
    vv[p.v1 + i] = va_real(p.dinv + i) * vv[p.v0 + i];
}

@compute @workgroup_size(256)
fn copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i >= p.n) { return; }
    vv[p.v1 + i] = vv[p.v0 + i];
}

fn tree_reduce(l: u32) {
    for (var s = 128u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (l < s) { sh[l] = sh[l] + sh[l + s]; }
    }
}

@compute @workgroup_size(256)
fn dot_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
               @builtin(local_invocation_index) l: u32) {
    let g = group_index(wg, nw);
    let base = g * 1024u;
    var acc = real(0.0);
    for (var j = 0u; j < 4u; j = j + 1u) {
        let i = base + j * 256u + l;
        if (i < p.n) { acc = acc + vv[p.v0 + i] * vv[p.v1 + i]; }
    }
    sh[l] = acc;
    tree_reduce(l);
    if (l == 0u) { part[g] = sh[0]; }
}

@compute @workgroup_size(256)
fn dot_final(@builtin(local_invocation_index) l: u32) {
    var acc = real(0.0);
    for (var i = l; i < p.n; i = i + 256u) { acc = acc + part[i]; }
    sh[l] = acc;
    tree_reduce(l);
    if (l == 0u) { sc[p.s0] = sh[0]; }
}

// scalars: 0 rz, 1 pAp, 2 rr, 3 rz_new, 4 alpha, 5 beta, 6 tol², 7 status, 8 iterations, 9 bb, 10 rtol²
// status: 0 running, 1 converged, 2 breakdown
@compute @workgroup_size(1)
fn cg_init() {
    sc[6] = sc[10] * sc[9];
    sc[7] = select(real(0.0), real(1.0), sc[2] <= sc[6]);
    sc[8] = real(0.0);
}

@compute @workgroup_size(1)
fn cg_alpha() {
    if (sc[7] != real(0.0)) { sc[4] = real(0.0); return; }
    let pap = sc[1];
    if (!(pap > real(0.0))) { sc[7] = real(2.0); sc[4] = real(0.0); return; }
    sc[4] = sc[0] / pap;
}

// x += α p ; r -= α Ap      (x = v0, r = v1, p = v2, Ap = v3)
@compute @workgroup_size(256)
fn cg_update_xr(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i >= p.n) { return; }
    let a = sc[4];
    vv[p.v0 + i] = vv[p.v0 + i] + a * vv[p.v2 + i];
    vv[p.v1 + i] = vv[p.v1 + i] - a * vv[p.v3 + i];
}

@compute @workgroup_size(1)
fn cg_beta() {
    if (sc[7] != real(0.0)) { sc[5] = real(0.0); return; }
    sc[8] = sc[8] + real(1.0);
    if (sc[2] <= sc[6]) { sc[7] = real(1.0); sc[5] = real(0.0); return; }
    sc[5] = sc[3] / sc[0];
    sc[0] = sc[3];
}

// p = z + β p      (z = v0, p = v1)
@compute @workgroup_size(256)
fn cg_update_p(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i >= p.n) { return; }
    vv[p.v1 + i] = vv[p.v0 + i] + sc[5] * vv[p.v1 + i];
}

// MINRES, as in `solver::minres_with`. Scalars: 0 γ² = z·v from the last dot product,
// 1 δ = u·Au, 7 status and 8 iterations as for CG, 10 tolerance², 11 γ, 12 γ of the
// last iteration, 13 status before this iteration, 14 η, 15 c, 16 c_old, 17 s,
// 18 s_old, 19 δ/γ, 20 γ/γ_old, 21 a1, 22 a2, 23 a3, 24 step of x, 25 η at the start.
// |η| is the residual in the norm of the preconditioner.
@compute @workgroup_size(1)
fn mr_init() {
    let g2 = sc[0];
    sc[7] = real(0.0);
    if (!(g2 > real(0.0))) { sc[7] = real(2.0); }
    let g = sqrt(max(g2, real(0.0)));
    sc[11] = g;
    sc[12] = real(1.0);
    sc[14] = g;
    sc[25] = g;
    sc[15] = real(1.0);
    sc[16] = real(1.0);
    sc[17] = real(0.0);
    sc[18] = real(0.0);
    sc[8] = real(0.0);
}

// u = z / γ      (z = v0, u = v1)
@compute @workgroup_size(256)
fn mr_direction(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i >= p.n || sc[7] != real(0.0)) { return; }
    vv[p.v1 + i] = vv[p.v0 + i] / sc[11];
}

@compute @workgroup_size(1)
fn mr_coefficients() {
    sc[13] = sc[7];
    if (sc[7] != real(0.0)) { return; }
    sc[19] = sc[1] / sc[11];
    sc[20] = sc[11] / sc[12];
}

// v, v_old = Au - δ/γ v - γ/γ_old v_old, v      (Au = v0, v = v1, v_old = v2)
@compute @workgroup_size(256)
fn mr_lanczos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i >= p.n || sc[13] != real(0.0)) { return; }
    let v = vv[p.v1 + i];
    vv[p.v1 + i] = vv[p.v0 + i] - sc[19] * v - sc[20] * vv[p.v2 + i];
    vv[p.v2 + i] = v;
}

@compute @workgroup_size(1)
fn mr_rotate() {
    if (sc[13] != real(0.0)) { return; }
    let delta = sc[1];
    let gamma = sc[11];
    let next = sqrt(max(sc[0], real(0.0)));
    let a0 = sc[15] * delta - sc[16] * sc[17] * gamma;
    let a1 = sqrt(a0 * a0 + next * next);
    if (!(a1 > real(0.0))) { sc[7] = real(2.0); sc[13] = real(2.0); return; }
    sc[21] = a1;
    sc[22] = sc[17] * delta + sc[16] * sc[15] * gamma;
    sc[23] = sc[18] * gamma;
    sc[16] = sc[15];
    sc[15] = a0 / a1;
    sc[18] = sc[17];
    sc[17] = next / a1;
    sc[24] = sc[15] * sc[14];
    sc[14] = -sc[17] * sc[14];
    sc[12] = gamma;
    sc[11] = next;
    sc[8] = sc[8] + real(1.0);
    if (sc[14] * sc[14] <= sc[10] * sc[25] * sc[25] || next == real(0.0)) { sc[7] = real(1.0); }
}

// w, w_old = (u - a3 w_old - a2 w) / a1, w ; x += step w
// (u = v0, w = v1, w_old = v2, x = v3)
@compute @workgroup_size(256)
fn mr_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i >= p.n || sc[13] != real(0.0)) { return; }
    let w = vv[p.v1 + i];
    let next = (vv[p.v0 + i] - sc[23] * vv[p.v2 + i] - sc[22] * w) / sc[21];
    vv[p.v1 + i] = next;
    vv[p.v2 + i] = w;
    vv[p.v3 + i] = vv[p.v3 + i] + sc[24] * next;
}
"#;

/// Products with a matrix whose values are read with `VALUE`: `K`, or one of the
/// hierarchy. All rows of a block row have the same blocks, and their values follow
/// each other as in CSR.
const SPMV: &str = r#"
struct RowSUFFIX { s: u32, e: u32, val: u32 };
// first and last block of row i, and the position of its first value
fn row_SUFFIX(i: u32) -> RowSUFFIX {
    let node = i / p.br;
    let s = ia_at(p.a_ptr + node);
    let e = ia_at(p.a_ptr + node + 1u);
    return RowSUFFIX(s, e, p.a_val + (s * p.br + i % p.br * (e - s)) * p.bc);
}

@compute @workgroup_size(256)
fn spmv_rowSUFFIX(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i >= p.n) { return; }
    let row = row_SUFFIX(i);
    var acc = real(0.0);
    for (var k = row.s; k < row.e; k = k + 1u) {
        let col = p.v0 + ia_at(p.a_idx + k) * p.bc;
        let val = row.val + (k - row.s) * p.bc;
        for (var j = 0u; j < p.bc; j = j + 1u) { acc = acc + VALUE(val + j) * vv[col + j]; }
    }
    write_y(i, acc);
}

// 8 threads per row, each with every 8th block; fixed-order reduction in workgroup memory.
@compute @workgroup_size(256)
fn spmv_vecSUFFIX(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
            @builtin(local_invocation_index) l: u32) {
    let i = group_index(wg, nw) * 32u + l / 8u;
    let lane = l % 8u;
    var acc = real(0.0);
    if (i < p.n) {
        let row = row_SUFFIX(i);
        for (var k = row.s + lane; k < row.e; k = k + 8u) {
            let col = p.v0 + ia_at(p.a_idx + k) * p.bc;
            let val = row.val + (k - row.s) * p.bc;
            for (var j = 0u; j < p.bc; j = j + 1u) { acc = acc + VALUE(val + j) * vv[col + j]; }
        }
    }
    sh[l] = acc;
    workgroupBarrier();
    if (lane < 4u) { sh[l] = sh[l] + sh[l + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { sh[l] = sh[l] + sh[l + 2u]; }
    workgroupBarrier();
    if (lane == 0u && i < p.n) { write_y(i, sh[l] + sh[l + 1u]); }
}
"#;

/// Before and after the element kernels of a product without `K`.
const PRODUCT: &str = r#"
// y = 0      (y = v1)
@compute @workgroup_size(256)
fn product_begin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i < p.n) { vv[p.v1 + i] = real(0.0); }
}

// The rows of fixed dofs are those of the unit matrix. Then as `write_y`.
@compute @workgroup_size(256)
fn product_end(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i >= p.n) { return; }
    var y = vv[p.v1 + i];
    if ((fixed_dofs[i / 32u] >> (i % 32u) & 1u) != 0u) { y = vv[p.v0 + i]; }
    if (p.mode == 2u) { y = vv[p.v2 + i] - y; }
    vv[p.v1 + i] = y;
}

// y = ω D⁻¹ x      (x = v0, y = v1)
@compute @workgroup_size(256)
fn smooth_restriction(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i < p.n) { vv[p.v1 + i] = va_real(p.c_off) * va_real(p.dinv + i) * vv[p.v0 + i]; }
}

// x += t - ω D⁻¹ s      (t = v0, s = K t = v1, x = v2)
@compute @workgroup_size(256)
fn smooth_prolongation(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = tid(gid);
    if (i >= p.n) { return; }
    let s = va_real(p.c_off) * va_real(p.dinv + i) * vv[p.v1 + i];
    vv[p.v2 + i] = vv[p.v2 + i] + vv[p.v0 + i] - s;
}
"#;

/// The complete shader, without the definition of `real`.
fn shader(free: bool, contact: bool) -> String {
    let spmv = |suffix: &str, value: &str| {
        let s = SPMV.replace("RowSUFFIX", &format!("Row{suffix}"));
        let s = s.replace("row_SUFFIX", &format!("block_row{suffix}"));
        s.replace("SUFFIX", suffix).replace("VALUE", value)
    };
    match free {
        false => [SHADER, &spmv("", "va_real"), &spmv("_k", "kv_at")].concat(),
        // The vector arena also holds the contact maps at the solver precision.
        true if contact => [
            SHADER,
            &spmv("", "va_real"),
            PRODUCT,
            "fn contact_at(i: u32) -> real { return vv[i]; }\n",
            &spmv("_k", "contact_at"),
        ]
        .concat(),
        true => [SHADER, &spmv("", "va_real"), PRODUCT].concat(),
    }
}

/// Rows and columns of the largest blocks for which all rows of a block row have the same
/// columns, and these come in aligned groups. `(1, 1)` is plain CSR.
fn block_size(a: &CsrRef<'_>) -> (usize, usize) {
    const SIZES: [usize; 5] = [6, 4, 3, 2, 1];
    let row = |i: usize| &a.idx[a.ptr[i] as usize..a.ptr[i + 1] as usize];
    let rows = |br: usize| {
        a.nrows.is_multiple_of(br)
            && (0..a.nrows / br)
                .into_par_iter()
                .all(|n| (1..br).all(|c| row(br * n) == row(br * n + c)))
    };
    let columns = |bc: usize| {
        let aligned = |g: &[u32]| {
            g.len() == bc
                && g[0].is_multiple_of(bc as u32)
                && g.iter().zip(g[0]..).all(|(&j, k)| j == k)
        };
        a.ncols.is_multiple_of(bc)
            && (0..a.nrows)
                .into_par_iter()
                .all(|i| row(i).chunks(bc).all(aligned))
    };
    let largest = |fits: &dyn Fn(usize) -> bool| SIZES.into_iter().find(|&b| fits(b)).unwrap_or(1);
    (largest(&rows), largest(&columns))
}

/// The iteration recorded for the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Method {
    Cg,
    Minres,
}

impl Method {
    fn name(self) -> &'static str {
        match self {
            Method::Cg => "PCG",
            Method::Minres => "MINRES",
        }
    }
}

/// Preconditioner applied on the device.
pub enum GpuPreconditioner<'h> {
    /// Point Jacobi, `z = D⁻¹ r`.
    Jacobi,
    /// V-cycle of a host-built SA-AMG hierarchy (uploaded once). The smoother
    /// must be Chebyshev or Jacobi; symmetric Gauss–Seidel is sequential.
    Amg(&'h Amg<'h>),
}

/// Result of one device PCG or MINRES run.
#[derive(Clone, Copy, Debug)]
pub struct GpuCgStats {
    pub iterations: usize,
    /// Recursively updated residual ‖r‖/‖b‖ (in device precision). For MINRES,
    /// relative to the initial residual, in the norm of the preconditioner.
    pub rel_residual: f64,
    pub converged: bool,
}

/// Result of [`GpuPcg::solve`] and [`GpuMinres::solve`].
#[derive(Clone, Copy, Debug)]
pub struct GpuSolveStats {
    /// Iterations on the device, summed over all refinement steps.
    pub iterations: usize,
    /// Device solves (1 in f64; usually 2–3 in f32).
    pub refinements: usize,
    /// True residual ‖b − K x‖/‖b‖, computed in f64 on the host.
    pub rel_residual: f64,
    /// `false` if refinement stagnated above `rtol`: the f64 round-off floor
    /// of `b − K x` was reached (stiff problems with a very tight `rtol`).
    pub converged: bool,
}

/// Sparse maps of the contact tangent Tᵀ K T + (G T)ᵀ (G T) + Q.
#[derive(Clone, Copy)]
pub(crate) struct ContactMaps<M> {
    pub t: M,
    pub transpose: M,
    pub friction: Option<(M, M)>,
    pub removed: M,
}

/// The matrix that is solved with.
enum System<'s> {
    Matrix(&'s CsrMatrix, Option<&'s StiffnessBuffer>),
    Free(&'s GpuMatrixFree<'s>, Option<&'s ContactMaps<CsrRef<'s>>>),
}

/// The preconditioner to upload.
enum Pre<'h> {
    /// `D⁻¹`
    Jacobi(Vec<f64>),
    /// With a finest level that has no matrix, `Amg` has the levels below it.
    Amg(Option<&'h FinestLevel>, &'h Amg<'h>),
}

impl<'h> Pre<'h> {
    fn of(pre: &GpuPreconditioner<'h>, k: &CsrMatrix) -> Self {
        match pre {
            GpuPreconditioner::Amg(amg) => Pre::Amg(None, amg),
            GpuPreconditioner::Jacobi => {
                let d = CsrRef::from(k).diagonal();
                let inverse = |&d: &f64| if d != 0.0 { 1.0 / d } else { 1.0 };
                Pre::Jacobi(d.iter().map(inverse).collect())
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Shader {
    Solver(Kernel),
    /// Product with the matrices of the elements of one color, see
    /// [`GpuMatrixFree::dispatches`].
    Elements(usize),
}

#[derive(Clone, Copy)]
struct Cmd {
    shader: Shader,
    offset: u32,
    groups: (u32, u32),
}

#[derive(Clone, Copy)]
struct DevMat {
    n: u32,
    ptr: u32,
    idx: u32,
    val: u32,
    br: u32,
    bc: u32,
    vectorised: bool,
    source: Source,
}

/// Where the values of a matrix are.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    /// `K`, which has its own buffer
    K,
    /// `K`, which does not exist
    Elements,
    Hierarchy,
}

#[derive(Clone, Copy)]
struct DevSmoother {
    /// offset of [c0, (c1, c2)…] in the value arena
    coef: u32,
    steps: u32,
    sweeps: u32,
}

struct DevLevel {
    n: u32,
    a: DevMat,
    dinv: u32,
    x: u32,
    b: u32,
    r: u32,
    d: u32,
}

fn matrix_detail(a: &CsrRef<'_>, br: usize, bc: usize) -> String {
    let (m, n, nnz) = (a.nrows, a.ncols, a.nnz());
    format!("{m}×{n}, nnz {nnz} in blocks of {br}×{bc}")
}

/// Host-side recorder of arenas and dispatches.
struct Builder {
    /// Contact maps and two work vectors for T x and K T x.
    contact: Option<(ContactMaps<DevMat>, u32, u32)>,
    /// Dispatches of a product without `K`: shader, first element of the color list, count.
    elements: Vec<(usize, u32, u32)>,
    idx: Vec<u32>,
    val: Vec<f32>,
    vec_len: usize,
    uniforms: Vec<u8>,
    align: usize,
    max_groups: u32,
    part_len: usize,
    val_items: Vec<(String, usize, String)>,
}

impl Builder {
    /// A matrix of the hierarchy.
    fn matrix(&mut self, a: CsrRef<'_>, name: &str) -> DevMat {
        let (br, bc) = block_size(&a);
        let val = self.values(a.val, name, matrix_detail(&a, br, bc));
        DevMat {
            val,
            source: Source::Hierarchy,
            ..self.pattern(a, br, bc)
        }
    }

    /// Everything but the values, as for `K`.
    fn pattern(&mut self, a: CsrRef<'_>, br: usize, bc: usize) -> DevMat {
        let ptr = self.idx.len() as u32;
        let size = (br * bc) as u32;
        (self.idx).extend(a.ptr.iter().step_by(br).map(|&p| p / size));
        let idx = self.idx.len() as u32;
        for i in (0..a.nrows).step_by(br) {
            let (columns, _) = a.row(i);
            let blocks = columns.iter().step_by(bc).map(|&j| j / bc as u32);
            self.idx.extend(blocks);
        }
        DevMat {
            n: a.nrows as u32,
            ptr,
            idx,
            val: 0,
            br: br as u32,
            bc: bc as u32,
            vectorised: a.nnz() as f64 >= VEC_SPMV_MIN_NNZ_PER_ROW * a.nrows.max(1) as f64,
            source: Source::K,
        }
    }

    fn values(&mut self, v: &[f64], name: &str, detail: String) -> u32 {
        let off = self.val.len();
        self.val.extend(v.iter().map(|&v| v as f32));
        self.val_items.push((name.to_string(), v.len(), detail));
        off as u32
    }

    fn vector(&mut self, n: usize) -> u32 {
        let off = self.vec_len;
        self.vec_len += n;
        off as u32
    }

    fn smoother(
        &mut self,
        kind: Smoother,
        sweeps: usize,
        lmax: f64,
        level: usize,
    ) -> Result<DevSmoother> {
        let coef: Vec<f64> = match kind {
            Smoother::Jacobi => vec![4.0 / (3.0 * lmax)],
            Smoother::Chebyshev { degree, ratio } => {
                let (c0, steps) = chebyshev_coefficients(lmax, ratio, degree);
                std::iter::once(c0)
                    .chain(steps.iter().flat_map(|&(a, b)| [a, b]))
                    .collect()
            }
            Smoother::SymGaussSeidel => {
                return Err(Error::Gpu(
                    "the GPU V-cycle needs a parallel smoother (Chebyshev or Jacobi), not SymGaussSeidel"
                        .into(),
                ));
            }
        };
        let steps = (coef.len() - 1) / 2;
        let n = coef.len();
        let off = self.values(
            &coef,
            &format!("smoother coefficients L{level}"),
            format!("{n} values"),
        );
        Ok(DevSmoother {
            coef: off,
            steps: steps as u32,
            sweeps: sweeps as u32,
        })
    }

    fn push(&mut self, list: &mut Vec<Cmd>, kernel: Kernel, mut p: Params, groups: u32) {
        let groups = groups.max(1);
        let gx = groups.min(self.max_groups);
        let gy = groups.div_ceil(gx);
        p.threads_x = gx * WG;
        let offset = self.uniforms.len() as u32;
        self.uniforms.extend_from_slice(bytemuck::bytes_of(&p));
        self.uniforms
            .resize(self.uniforms.len().next_multiple_of(self.align), 0);
        list.push(Cmd {
            shader: Shader::Solver(kernel),
            offset,
            groups: (gx, gy),
        });
    }

    fn rows(n: u32) -> u32 {
        n.div_ceil(WG)
    }

    /// mode 0: y = A x, 1: y += A x, 2: y = b − A x
    fn spmv(&mut self, list: &mut Vec<Cmd>, a: &DevMat, x: u32, y: u32, b: u32, mode: u32) {
        let p = Params {
            n: a.n,
            a_ptr: a.ptr,
            a_idx: a.idx,
            a_val: a.val,
            v0: x,
            v1: y,
            v2: b,
            mode,
            br: a.br,
            bc: a.bc,
            ..Default::default()
        };
        if a.source == Source::Elements {
            if let Some((maps, tx, ktx)) = self.contact {
                // Krylov directions have zero prescribed components. Apply
                // the fixed rows only after returning to the reduced basis.
                self.spmv(list, &maps.t, x, tx, 0, 0);
                self.push(
                    list,
                    Kernel::ProductBegin,
                    Params { v1: ktx, ..p },
                    Self::rows(a.n),
                );
                self.elements(list, tx, ktx);
                self.spmv(list, &maps.transpose, ktx, y, 0, 0);
                if let Some((g, gt)) = maps.friction {
                    self.spmv(list, &g, x, tx, 0, 0);
                    self.spmv(list, &gt, tx, y, 0, 1);
                }
                self.spmv(list, &maps.removed, x, y, 0, 1);
            } else {
                self.push(list, Kernel::ProductBegin, p, Self::rows(a.n));
                self.elements(list, x, y);
            }
            self.push(list, Kernel::ProductEnd, p, Self::rows(a.n));
            return;
        }
        let (kernel, groups) = match (a.vectorised, a.source == Source::K) {
            (true, true) => (Kernel::SpmvVecK, (a.n * LANES).div_ceil(WG)),
            (true, false) => (Kernel::SpmvVec, (a.n * LANES).div_ceil(WG)),
            (false, true) => (Kernel::SpmvRowK, Self::rows(a.n)),
            (false, false) => (Kernel::SpmvRow, Self::rows(a.n)),
        };
        self.push(list, kernel, p, groups);
    }

    /// `y += K x`, without the columns and with undefined rows of fixed dofs.
    fn elements(&mut self, list: &mut Vec<Cmd>, x: u32, y: u32) {
        for i in 0..self.elements.len() {
            let (shader, first, count) = self.elements[i];
            let groups = count.div_ceil(super::WORKGROUP_SIZE).max(1);
            let gx = groups.min(self.max_groups);
            let info = DispatchInfo {
                first,
                count,
                threads_x: gx * super::WORKGROUP_SIZE,
                only_free: u32::from(self.contact.is_none()),
                x,
                y,
                ..Default::default()
            };
            let offset = self.uniforms.len() as u32;
            self.uniforms.extend_from_slice(bytemuck::bytes_of(&info));
            let size = self.uniforms.len().next_multiple_of(self.align);
            self.uniforms.resize(size, 0);
            list.push(Cmd {
                shader: Shader::Elements(shader),
                offset,
                groups: (gx, groups.div_ceil(gx)),
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn vec_op(
        &mut self,
        list: &mut Vec<Cmd>,
        kernel: Kernel,
        n: u32,
        v: [u32; 4],
        dinv: u32,
        c_off: u32,
        mode: u32,
    ) {
        let p = Params {
            n,
            v0: v[0],
            v1: v[1],
            v2: v[2],
            v3: v[3],
            dinv,
            c_off,
            mode,
            ..Default::default()
        };
        self.push(list, kernel, p, Self::rows(n));
    }

    fn dot(&mut self, list: &mut Vec<Cmd>, n: u32, a: u32, b: u32, slot: u32) {
        let groups = n.div_ceil(DOT_CHUNK).max(1);
        let p = Params {
            n,
            v0: a,
            v1: b,
            ..Default::default()
        };
        self.push(list, Kernel::DotPartial, p, groups);
        let gx = groups.min(self.max_groups);
        self.part_len = self.part_len.max((gx * groups.div_ceil(gx)) as usize);
        let p = Params {
            n: groups,
            s0: slot,
            ..Default::default()
        };
        self.push(list, Kernel::DotFinal, p, 1);
    }

    fn scalar(&mut self, list: &mut Vec<Cmd>, kernel: Kernel) {
        self.push(list, kernel, Params::default(), 1);
    }

    /// `sweeps` smoother sweeps on level `lv`; the first starts from x = 0 if `x_zero`.
    fn smooth(&mut self, list: &mut Vec<Cmd>, lv: &DevLevel, sm: DevSmoother, x_zero: bool) {
        for s in 0..sm.sweeps {
            if x_zero && s == 0 {
                self.vec_op(
                    list,
                    Kernel::SmoothFirst,
                    lv.n,
                    [lv.b, lv.d, lv.x, 0],
                    lv.dinv,
                    sm.coef,
                    0,
                );
            } else {
                self.spmv(list, &lv.a, lv.x, lv.r, lv.b, 2);
                self.vec_op(
                    list,
                    Kernel::SmoothFirst,
                    lv.n,
                    [lv.r, lv.d, lv.x, 0],
                    lv.dinv,
                    sm.coef,
                    1,
                );
            }
            for k in 0..sm.steps {
                self.spmv(list, &lv.a, lv.x, lv.r, lv.b, 2);
                let c = sm.coef + 1 + 2 * k;
                self.vec_op(
                    list,
                    Kernel::SmoothStep,
                    lv.n,
                    [lv.r, lv.d, lv.x, 0],
                    lv.dinv,
                    c,
                    0,
                );
            }
        }
    }
}

struct DevAmgLevel {
    lv: DevLevel,
    p: DevMat,
    r: DevMat,
    pre: DevSmoother,
    post: DevSmoother,
    /// For a prolongator that is smoothed as it is applied: position of ω, work vector.
    omega: Option<(u32, u32)>,
}

/// Everything recorded for the preconditioner.
enum DevPrecond {
    Jacobi {
        dinv: u32,
    },
    Amg {
        levels: Vec<DevAmgLevel>,
        coarse: DevLevel,
        coarse_solve: DevCoarse,
    },
}

enum DevCoarse {
    Dense { inv: u32 },
    Relax(DevSmoother),
}

/// PCG on the GPU. Build once per matrix (and hierarchy), solve many times.
pub struct GpuPcg<'c> {
    ctx: &'c GpuContext,
    method: Method,
    precision: Precision,
    n: usize,
    vec_buf: wgpu::Buffer,
    scal_buf: wgpu::Buffer,
    /// If `K` is in the buffers of an assembler, which then keeps them.
    _k_user: Option<MatrixUser>,
    bind_group: wgpu::BindGroup,
    /// `None` for those that this solver does not use.
    pipelines: Vec<Option<wgpu::ComputePipeline>>,
    /// Of a product without `K`.
    elements: Vec<wgpu::ComputePipeline>,
    element_group: Option<wgpu::BindGroup>,
    init: Vec<Cmd>,
    iter: Vec<Cmd>,
    x_off: u32,
    b_off: u32,
    /// Vectors that are zero at the start.
    zeroed: Vec<u32>,
    batch: usize,
    inner_rtol: f64,
    setup_seconds: f64,
    description: String,
    report: MemoryReport,
    device_bytes: usize,
}

impl<'c> GpuPcg<'c> {
    /// Upload `k` (and the AMG hierarchy) and record the PCG iteration.
    /// `k` must be the matrix the hierarchy was built from.
    pub fn new(
        ctx: &'c GpuContext,
        k: &CsrMatrix,
        pre: GpuPreconditioner<'_>,
        precision: Precision,
    ) -> Result<Self> {
        let system = System::Matrix(k, None);
        Self::with_method(ctx, system, Pre::of(&pre, k), precision, Method::Cg)
    }

    /// As [`new`](Self::new), but the values of `k` go into the buffer that the
    /// assembler has for `K`, which saves the memory of a second one. The precision is
    /// that of the assembler.
    ///
    /// [`GpuAssembler::assemble`](super::GpuAssembler::assemble) overwrites `K`, so
    /// build a new solver after it. Until then
    /// [`download_stiffness`](super::GpuAssembler::download_stiffness) returns `k`,
    /// e.g. with the boundary conditions. For a `k` with more
    /// entries than the mesh gives, or if `K` was freed, the solver uses its own.
    pub fn sharing(
        ctx: &'c GpuContext,
        buffer: &StiffnessBuffer,
        k: &CsrMatrix,
        pre: GpuPreconditioner<'_>,
    ) -> Result<Self> {
        let system = System::Matrix(k, Some(buffer));
        Self::with_method(ctx, system, Pre::of(&pre, k), buffer.precision, Method::Cg)
    }

    /// Without `K`, preconditioned with multigrid, or Jacobi if `levels` has `D⁻¹` only.
    pub(super) fn free(
        ctx: &'c GpuContext,
        operator: &GpuMatrixFree<'_>,
        levels: std::result::Result<(&FinestLevel, &Amg<'_>), Vec<f64>>,
    ) -> Result<Self> {
        let pre = match levels {
            Ok((finest, amg)) => Pre::Amg(Some(finest), amg),
            Err(dinv) => Pre::Jacobi(dinv),
        };
        let precision = operator.precision();
        Self::with_method(
            ctx,
            System::Free(operator, None),
            pre,
            precision,
            Method::Cg,
        )
    }

    pub(crate) fn contact(
        ctx: &'c GpuContext,
        operator: &GpuMatrixFree<'_>,
        maps: ContactMaps<CsrRef<'_>>,
        inverse: Vec<f64>,
    ) -> Result<Self> {
        Self::with_method(
            ctx,
            System::Free(operator, Some(&maps)),
            Pre::Jacobi(inverse),
            operator.precision(),
            Method::Cg,
        )
    }

    fn with_method<'s>(
        ctx: &'c GpuContext,
        system: System<'s>,
        pre: Pre<'_>,
        precision: Precision,
        method: Method,
    ) -> Result<Self> {
        if precision == Precision::F64 && !ctx.supports_f64() {
            return Err(Error::Gpu(format!(
                "{} does not support SHADER_F64",
                ctx.describe()
            )));
        }
        let t0 = Instant::now();
        let dev = &ctx.device;
        let limits = dev.limits();
        let free = matches!(system, System::Free(..));
        let n = match &system {
            System::Matrix(k, _) => k.nrows(),
            System::Free(operator, _) => operator.num_dofs(),
        };
        let mut bld = Builder {
            contact: None,
            elements: match &system {
                System::Matrix(..) => Vec::new(),
                System::Free(operator, _) => operator.dispatches().to_vec(),
            },
            idx: Vec::new(),
            val: Vec::new(),
            vec_len: 0,
            uniforms: Vec::new(),
            align: limits.min_uniform_buffer_offset_alignment.max(16) as usize,
            max_groups: limits.max_compute_workgroups_per_dimension,
            part_len: 1,
            val_items: Vec::new(),
        };
        // The hierarchy arena uses f32 even in f64 solves. Store the maps in
        // the vector arena so that projecting a contact direction retains f64.
        let mut contact_values = Vec::new();
        if let System::Free(_, Some(maps)) = &system {
            let mut store = |a: CsrRef<'s>| {
                let val = bld.vector(a.val.len());
                contact_values.push((val, a.val));
                DevMat {
                    val,
                    ..bld.pattern(a, 1, 1)
                }
            };
            let maps = ContactMaps {
                t: store(maps.t),
                transpose: store(maps.transpose),
                friction: maps.friction.map(|(g, gt)| (store(g), store(gt))),
                removed: store(maps.removed),
            };
            bld.contact = Some((maps, bld.vector(n), bld.vector(n)));
        }
        let (kmat, k_detail) = match &system {
            System::Matrix(k, _) => {
                let k = CsrRef::from(*k);
                let (br, bc) = block_size(&k);
                (bld.pattern(k, br, bc), matrix_detail(&k, br, bc))
            }
            System::Free(..) => {
                let k = DevMat {
                    n: n as u32,
                    ptr: 0,
                    idx: 0,
                    val: 0,
                    br: 1,
                    bc: 1,
                    vectorised: false,
                    source: Source::Elements,
                };
                (k, String::new())
            }
        };
        let [x, b, r, z, pv, ap] = std::array::from_fn(|_| bld.vector(n));
        let nu = n as u32;

        // ---- preconditioner data ----
        let mut dense_inverse: Option<(u32, Vec<f64>)> = None;
        let (prec, description) = match pre {
            Pre::Jacobi(d) => {
                let dinv = bld.values(&d, "D⁻¹ (Jacobi)", format!("{n} values"));
                (DevPrecond::Jacobi { dinv }, "Jacobi".to_string())
            }
            Pre::Amg(finest, amg) => {
                let h = amg.hierarchy();
                let o = h.options;
                let largest = h.levels.first().map_or(h.coarse.nrows, |l| l.a.nrows);
                if largest != finest.map_or(n, |f| f.coarse.nrows) {
                    return Err(Error::Gpu(
                        "AMG hierarchy was built for a different matrix size".into(),
                    ));
                }
                let mut levels = Vec::new();
                if let Some(f) = finest {
                    let p = bld.matrix(f.tentative.view(), "P0, not smoothed");
                    let rm = bld.matrix(f.restriction.view(), "R0, not smoothed");
                    let dinv = bld.values(&f.dinv, "D0⁻¹", format!("{n} values"));
                    let pre = bld.smoother(o.smoother, o.pre_sweeps, f.lmax, 0)?;
                    let omega = (f.omega != 0.0).then(|| {
                        let c = bld.values(&[f.omega], "damping of P0", "1 value".into());
                        (c, bld.vector(n))
                    });
                    levels.push(DevAmgLevel {
                        lv: DevLevel {
                            n: nu,
                            a: kmat,
                            dinv,
                            x: z,
                            b: r,
                            r: bld.vector(n),
                            d: bld.vector(n),
                        },
                        p,
                        r: rm,
                        pre,
                        post: DevSmoother {
                            sweeps: o.post_sweeps as u32,
                            ..pre
                        },
                        omega,
                    });
                }
                let above = levels.len();
                for (l, lev) in h.levels.iter().enumerate() {
                    let l = l + above;
                    let a = if l == 0 {
                        kmat
                    } else {
                        bld.matrix(lev.a, &format!("A{l}"))
                    };
                    let p = bld.matrix(lev.p, &format!("P{l}"));
                    let rm = bld.matrix(lev.r, &format!("R{l}"));
                    let dinv = bld.values(
                        lev.dinv,
                        &format!("D{l}⁻¹"),
                        format!("{} values", lev.dinv.len()),
                    );
                    let pre = bld.smoother(o.smoother, o.pre_sweeps, lev.lmax, l)?;
                    let post = DevSmoother {
                        sweeps: o.post_sweeps as u32,
                        ..pre
                    };
                    let ln = lev.a.nrows;
                    let (lx, lb) = if l == 0 {
                        (z, r)
                    } else {
                        (bld.vector(ln), bld.vector(ln))
                    };
                    let level = DevLevel {
                        n: ln as u32,
                        a,
                        dinv,
                        x: lx,
                        b: lb,
                        r: bld.vector(ln),
                        d: bld.vector(ln),
                    };
                    levels.push(DevAmgLevel {
                        lv: level,
                        p,
                        r: rm,
                        pre,
                        post,
                        omega: None,
                    });
                }
                let nl = levels.len();
                let nc = h.coarse.nrows;
                let cs = amg.coarse_solve();
                let dense = matches!(cs, CoarseSolve::Inverse(_)) && nc <= MAX_DENSE_COARSE;
                let ca = if nl == 0 {
                    kmat
                } else if dense {
                    // applied through its dense inverse only
                    DevMat {
                        n: nc as u32,
                        ptr: 0,
                        idx: 0,
                        val: 0,
                        br: 1,
                        bc: 1,
                        vectorised: false,
                        source: Source::Hierarchy,
                    }
                } else {
                    bld.matrix(h.coarse, &format!("A{nl}"))
                };
                let (cx, cb) = if nl == 0 {
                    (z, r)
                } else {
                    (bld.vector(nc), bld.vector(nc))
                };
                let mut coarse = DevLevel {
                    n: nc as u32,
                    a: ca,
                    dinv: 0,
                    x: cx,
                    b: cb,
                    r: 0,
                    d: 0,
                };
                let coarse_solve = match cs {
                    CoarseSolve::Inverse(inv) if nc <= MAX_DENSE_COARSE => {
                        let mut col_major = vec![0.0; nc * nc];
                        for i in 0..nc {
                            for j in 0..nc {
                                col_major[j * nc + i] = inv[i * nc + j];
                            }
                        }
                        let off = bld.vector(nc * nc);
                        dense_inverse = Some((off, col_major));
                        DevCoarse::Dense { inv: off }
                    }
                    other => {
                        // relax with Chebyshev: needs D⁻¹ and λ_max of the coarse matrix
                        let (d, lmax) = match other {
                            CoarseSolve::Relax { dinv, lmax } => (dinv.to_vec(), lmax),
                            CoarseSolve::Inverse(_) => {
                                let d: Vec<f64> = h
                                    .coarse
                                    .diagonal()
                                    .iter()
                                    .map(|&d| if d > 0.0 { 1.0 / d } else { 0.0 })
                                    .collect();
                                let l = crate::amg::smoother::lambda_max_dinv_a(
                                    h.coarse,
                                    &d,
                                    o.eig_steps,
                                );
                                (d, l)
                            }
                        };
                        coarse.dinv = bld.values(&d, &format!("D{nl}⁻¹"), format!("{nc} values"));
                        coarse.r = bld.vector(nc);
                        coarse.d = bld.vector(nc);
                        DevCoarse::Relax(bld.smoother(COARSE_RELAX.0, COARSE_RELAX.1, lmax, nl)?)
                    }
                };
                let desc = format!(
                    "SA-AMG V-cycle ({} levels, {:?}, coarse {})",
                    nl + 1,
                    o.smoother,
                    match coarse_solve {
                        DevCoarse::Dense { .. } => format!("dense inverse {nc}×{nc}"),
                        DevCoarse::Relax(_) => format!("Chebyshev relaxation, {nc} dofs"),
                    }
                );
                (
                    DevPrecond::Amg {
                        levels,
                        coarse,
                        coarse_solve,
                    },
                    desc,
                )
            }
        };

        // ---- record: initialisation and one iteration ----
        let mut init = Vec::new();
        let mut iter = Vec::new();
        let mut zeroed = Vec::new();
        match method {
            Method::Cg => {
                bld.spmv(&mut init, &kmat, x, r, b, 2);
                Self::record_precond(&mut bld, &mut init, &prec, r, z, nu)?;
                bld.vec_op(&mut init, Kernel::Copy, nu, [z, pv, 0, 0], 0, 0, 0);
                bld.dot(&mut init, nu, r, z, S_RZ);
                bld.dot(&mut init, nu, b, b, S_BB);
                bld.dot(&mut init, nu, r, r, S_RR);
                bld.scalar(&mut init, Kernel::CgInit);

                bld.spmv(&mut iter, &kmat, pv, ap, 0, 0);
                bld.dot(&mut iter, nu, pv, ap, S_PAP);
                bld.scalar(&mut iter, Kernel::CgAlpha);
                bld.vec_op(&mut iter, Kernel::CgUpdateXr, nu, [x, r, pv, ap], 0, 0, 0);
                bld.dot(&mut iter, nu, r, r, S_RR);
                Self::record_precond(&mut bld, &mut iter, &prec, r, z, nu)?;
                bld.dot(&mut iter, nu, r, z, S_RZ_NEW);
                bld.scalar(&mut iter, Kernel::CgBeta);
                bld.vec_op(&mut iter, Kernel::CgUpdateP, nu, [z, pv, 0, 0], 0, 0, 0);
            }
            Method::Minres => {
                // the preconditioner reads v from r
                let (v, u, au) = (r, pv, ap);
                let [v_old, w, w_old] = std::array::from_fn(|_| bld.vector(n));
                zeroed = vec![v_old, w, w_old];
                bld.spmv(&mut init, &kmat, x, v, b, 2);
                Self::record_precond(&mut bld, &mut init, &prec, v, z, nu)?;
                bld.dot(&mut init, nu, z, v, S_GAMMA2);
                bld.scalar(&mut init, Kernel::MrInit);

                let ops = &mut iter;
                bld.vec_op(ops, Kernel::MrDirection, nu, [z, u, 0, 0], 0, 0, 0);
                bld.spmv(ops, &kmat, u, au, 0, 0);
                bld.dot(ops, nu, u, au, S_DELTA);
                bld.scalar(ops, Kernel::MrCoefficients);
                bld.vec_op(ops, Kernel::MrLanczos, nu, [au, v, v_old, 0], 0, 0, 0);
                Self::record_precond(&mut bld, ops, &prec, v, z, nu)?;
                bld.dot(ops, nu, z, v, S_GAMMA2);
                bld.scalar(ops, Kernel::MrRotate);
                bld.vec_op(ops, Kernel::MrUpdate, nu, [u, w, w_old, x], 0, 0, 0);
            }
        }

        // ---- buffers ----
        let pb = precision.bytes();
        let max_binding = limits.max_storage_buffer_binding_size as usize;
        let check = |what: &str, bytes: usize| -> Result<()> {
            if bytes > max_binding {
                Err(Error::Gpu(format!(
                    "GPU solver {what} needs {bytes} bytes, above the device's storage binding limit of {max_binding}"
                )))
            } else {
                Ok(())
            }
        };
        check("vector arena", bld.vec_len * pb)?;
        if bld.idx.len() > u32::MAX as usize || bld.val.len() > u32::MAX as usize {
            return Err(Error::Gpu(
                "GPU solver arenas exceed the storage buffer limit of u32 indices".into(),
            ));
        }
        let idx_split = Split::new(&limits, bld.idx.len(), 4);
        let val_split = Split::new(&limits, bld.val.len(), 4);
        // K, if there is one: its values, how they are split, and the buffers if they are shared
        let matrix = match &system {
            System::Free(..) => None,
            System::Matrix(k, shared) => {
                let shared = shared.and_then(|s| s.take(k.values.len()));
                let split = match &shared {
                    Some((k, _)) => k.split,
                    None => Split::new(&limits, k.values.len(), pb),
                };
                Some((&k.values, split, shared))
            }
        };
        let k_split = matrix.as_ref().map(|m| m.1);
        // without K, the bits of the fixed dofs are in its place
        let k_parts = k_split.map_or(1, |s| s.parts());
        let further_k = FURTHER_BINDINGS + idx_split.parts() as u32 - 1;
        let further_val = further_k + k_parts as u32 - 1;
        let buffers = 3 + idx_split.parts() + k_parts + val_split.parts();
        check_buffer_count(&limits, "the GPU solver", buffers)?;
        let need = [
            ("K", k_split.map_or(0, |s| s.bytes())),
            ("matrix values of the preconditioner", val_split.bytes()),
            ("matrix indices", idx_split.bytes()),
            ("vectors", (bld.vec_len * pb) as u64),
        ];
        let inverse_bytes = dense_inverse.as_ref().map_or(0, |d| d.1.len() * pb);
        let buffers = || -> Result<_> {
            // the large ones first, to find out early if they do not fit
            let (k_buf, user) = match matrix {
                None => (None, None),
                Some((values, _, Some((k, user)))) => (Some((k, values)), Some(user)),
                Some((values, split, None)) => {
                    let k = SplitBuffer::new(ctx, "K of the solver", split)?;
                    (Some((k, values)), None)
                }
            };
            let idx_buf = SplitBuffer::new(ctx, "the matrix indices of the solver", idx_split)?;
            let val_buf = SplitBuffer::new(ctx, "the matrix values of the solver", val_split)?;
            let bytes = |len: usize| (len.max(1) * pb) as u64;
            let vec_buf = ctx.storage("the vectors of the solver", bytes(bld.vec_len))?;
            let scal_buf = ctx.storage("the scalars of the solver", bytes(N_SCALARS))?;
            let part_buf = ctx.storage("the partial sums of the solver", bytes(bld.part_len))?;
            let usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
            let table = &bld.uniforms;
            let uni_buf = ctx.buffer("the dispatch table", table.len() as u64, usage)?;
            ctx.write(&uni_buf, 0, table)?;
            for &(offset, values) in &contact_values {
                if !values.is_empty() {
                    ctx.write(
                        &vec_buf,
                        offset as u64 * pb as u64,
                        &precision.encode(values.iter().copied()),
                    )?;
                }
            }
            if let Some((offset, inverse)) = &dense_inverse {
                let bytes = precision.encode(inverse.iter().copied());
                ctx.write(&vec_buf, *offset as u64 * pb as u64, &bytes)?;
            }
            let mut up = Uploader::new(ctx);
            if let Some((k, values)) = &k_buf {
                k.upload(&mut up, |r| precision.encode(values[r].iter().copied()))?;
            }
            let k_buf = k_buf.map(|k| k.0);
            idx_buf.upload(&mut up, |r| bytemuck::cast_slice(&bld.idx[r]).to_vec())?;
            val_buf.upload(&mut up, |r| bytemuck::cast_slice(&bld.val[r]).to_vec())?;
            Ok((
                k_buf, user, idx_buf, val_buf, vec_buf, scal_buf, part_buf, uni_buf,
            ))
        };
        let (k_buf, k_user, idx_buf, val_buf, vec_buf, scal_buf, part_buf, uni_buf) =
            explain(buffers(), "The linear solver", &need)?;
        // several GB on large meshes
        bld.idx = Vec::new();
        bld.val = Vec::new();

        // ---- pipelines ----
        let psize = std::mem::size_of::<Params>() as u64;
        let mut layout_entries = vec![
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(psize),
                },
                count: None,
            },
            storage_entry(3, false),
            storage_entry(4, false),
            storage_entry(5, false),
        ];
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uni_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(psize),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: vec_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: scal_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: part_buf.as_entire_binding(),
            },
        ];
        idx_split.layout(1, FURTHER_BINDINGS, false, &mut layout_entries);
        match &k_split {
            Some(k) => k.layout(2, further_k, false, &mut layout_entries),
            None => layout_entries.push(storage_entry(2, true)),
        }
        val_split.layout(6, further_val, false, &mut layout_entries);
        idx_buf.bind(1, FURTHER_BINDINGS, &mut entries);
        match (&k_buf, &system) {
            (Some(k), _) => k.bind(2, further_k, &mut entries),
            (None, System::Free(operator, _)) => entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: operator.fixed_dofs().as_entire_binding(),
            }),
            (None, _) => unreachable!("K has buffers"),
        }
        val_buf.bind(6, further_val, &mut entries);
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("solver"),
            entries: &layout_entries,
        });
        let bind_group = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("solver"),
            layout: &bgl,
            entries: &entries,
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("solver"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let real = match precision {
            Precision::F32 => "alias real = f32;\n",
            Precision::F64 => "enable wgpu_f64;\nalias real = f64;\n",
        };
        let ia = idx_split.wgsl("ia", "u32", 1, FURTHER_BINDINGS, false);
        let kv = match &k_split {
            Some(k) => k.wgsl("kv", "real", 2, further_k, false),
            None => "@group(0) @binding(2) var<storage, read> fixed_dofs: array<u32>;\n".into(),
        };
        let va = val_split.wgsl("va", "f32", 6, further_val, false);
        let src = format!("{real}{ia}{kv}{va}{}", shader(free, bld.contact.is_some()));
        let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("solver"),
            source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
        });
        let pipelines: Vec<Option<wgpu::ComputePipeline>> = KERNELS
            .iter()
            .map(|&(kernel, entry)| {
                use Kernel::*;
                let used = match kernel {
                    SpmvRowK | SpmvVecK => !free || bld.contact.is_some(),
                    ProductBegin | ProductEnd | SmoothRestriction | SmoothProlongation => free,
                    _ => true,
                };
                used.then(|| {
                    dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(entry),
                        layout: Some(&layout),
                        module: &module,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        cache: None,
                    })
                })
            })
            .collect();
        if let Some(err) = pollster::block_on(scope.pop()) {
            let info = pollster::block_on(module.get_compilation_info());
            let mut msg = format!("compiling GPU solver: {err}");
            for m in info.messages {
                let line = m.location.map(|l| l.line_number).unwrap_or(0);
                let src_line = src
                    .lines()
                    .nth(line.saturating_sub(1) as usize)
                    .unwrap_or("");
                msg += &format!("\n  line {line}: {}\n    | {}", m.message, src_line.trim());
            }
            return Err(Error::Gpu(msg));
        }

        // ---- memory report ----
        let real = format!("{precision:?}").to_lowercase();
        let mut report = MemoryReport::new(format!(
            "GPU solver memory ({real} device data, {description})"
        ));
        report.add(
            "index arena",
            MemSpace::Device,
            idx_buf.size() as usize,
            "u32: pointers + column indices of the blocks of every matrix",
        );
        if let Some(k) = &k_buf {
            let (own, detail) = match &k_user {
                Some(_) => (0, "in the buffer of the assembler".into()),
                None => (k.size(), format!("{real}: {k_detail}")),
            };
            report.add("values K", MemSpace::Device, own as usize, detail);
        }
        let own = match (&k_buf, &k_user) {
            (Some(k), None) => k.size(),
            _ => 0,
        };
        for (name, len, detail) in &bld.val_items {
            report.add(
                format!("values {name}"),
                MemSpace::Device,
                len * 4,
                format!("f32: {detail}"),
            );
        }
        let contact_entries: usize = contact_values.iter().map(|(_, values)| values.len()).sum();
        if contact_entries != 0 {
            report.add(
                "contact maps",
                MemSpace::Device,
                contact_entries * pb,
                format!("{real}: {contact_entries} entries"),
            );
        }
        report.add(
            "vector arena",
            MemSpace::Device,
            vec_buf.size() as usize - inverse_bytes - contact_entries * pb,
            format!(
                "{real}: {} + V-cycle work vectors ({} entries)",
                match method {
                    Method::Cg => "PCG x, b, r, z, p, Ap",
                    Method::Minres => "MINRES x, b, z, u, Au, v (2), w (2)",
                },
                bld.vec_len - inverse_bytes / pb - contact_entries
            ),
        );
        if inverse_bytes > 0 {
            let entries = inverse_bytes / pb;
            let detail = format!("{real}: dense, {entries} entries");
            report.add(
                "inverse of the coarsest level",
                MemSpace::Device,
                inverse_bytes,
                detail,
            );
        }
        report.add(
            "scalars, partial sums",
            MemSpace::Device,
            (scal_buf.size() + part_buf.size()) as usize,
            format!("{real}: {N_SCALARS} + {}", bld.part_len),
        );
        report.add(
            "dispatch table",
            MemSpace::Device,
            uni_buf.size() as usize,
            format!(
                "uniform: {} init + {} per iteration dispatches",
                init.len(),
                iter.len()
            ),
        );
        let device_bytes = (idx_buf.size()
            + own
            + val_buf.size()
            + vec_buf.size()
            + scal_buf.size()
            + part_buf.size()
            + uni_buf.size()) as usize;

        let (elements, element_group) = match &system {
            System::Matrix(..) => (Vec::new(), None),
            System::Free(operator, _) => (
                operator.pipelines().to_vec(),
                Some(operator.bind_group(&uni_buf, &vec_buf)),
            ),
        };
        Ok(Self {
            ctx,
            _k_user: k_user,
            method,
            elements,
            element_group,
            zeroed,
            precision,
            n,
            vec_buf,
            scal_buf,
            bind_group,
            pipelines,
            init,
            iter,
            x_off: x,
            b_off: b,
            batch: 10,
            inner_rtol: F32_INNER_RTOL,
            setup_seconds: t0.elapsed().as_secs_f64(),
            description,
            report,
            device_bytes,
        })
    }

    /// Record `z = M r` on the fine level.
    fn record_precond(
        bld: &mut Builder,
        list: &mut Vec<Cmd>,
        prec: &DevPrecond,
        r: u32,
        z: u32,
        n: u32,
    ) -> Result<()> {
        match prec {
            DevPrecond::Jacobi { dinv } => {
                bld.vec_op(list, Kernel::Scale, n, [r, z, 0, 0], *dinv, 0, 0)
            }
            DevPrecond::Amg {
                levels,
                coarse,
                coarse_solve,
                ..
            } => {
                // level 0 reads r and writes z directly (its b and x vectors)
                debug_assert!(
                    levels
                        .first()
                        .is_none_or(|f| f.lv.b == r && f.lv.x == z && f.lv.n == n)
                );
                for (l, al) in levels.iter().enumerate() {
                    let lv = &al.lv;
                    bld.smooth(list, lv, al.pre, true);
                    bld.spmv(list, &lv.a, lv.x, lv.r, lv.b, 2);
                    let next_b = levels.get(l + 1).map_or(coarse.b, |n| n.lv.b);
                    let residual = match al.omega {
                        None => lv.r,
                        // P^T r = P_t^T (r - K ω D^-1 r)
                        Some((omega, work)) => {
                            let kernel = Kernel::SmoothRestriction;
                            let v = [lv.r, lv.d, 0, 0];
                            bld.vec_op(list, kernel, lv.n, v, lv.dinv, omega, 0);
                            bld.spmv(list, &lv.a, lv.d, work, lv.r, 2);
                            work
                        }
                    };
                    bld.spmv(list, &al.r, residual, next_b, 0, 0);
                }
                match coarse_solve {
                    DevCoarse::Dense { inv } => {
                        let p = Params {
                            n: coarse.n,
                            a_val: *inv,
                            v0: coarse.b,
                            v1: coarse.x,
                            ..Default::default()
                        };
                        bld.push(list, Kernel::DenseMv, p, Builder::rows(coarse.n));
                    }
                    DevCoarse::Relax(s) => bld.smooth(list, coarse, *s, true),
                }
                for (l, al) in levels.iter().enumerate().rev() {
                    let next_x = levels.get(l + 1).map_or(coarse.x, |n| n.lv.x);
                    match al.omega {
                        None => bld.spmv(list, &al.p, next_x, al.lv.x, 0, 1),
                        Some((omega, work)) => {
                            let lv = &al.lv;
                            bld.spmv(list, &al.p, next_x, lv.d, 0, 0);
                            bld.spmv(list, &lv.a, lv.d, work, 0, 0);
                            let kernel = Kernel::SmoothProlongation;
                            let v = [lv.d, work, lv.x, 0];
                            bld.vec_op(list, kernel, lv.n, v, lv.dinv, omega, 0);
                        }
                    }
                    bld.smooth(list, &al.lv, al.post, false);
                }
            }
        }
        Ok(())
    }

    /// Iterations recorded per GPU submission (default 10). Larger batches
    /// mean fewer host round trips but up to `batch − 1` wasted iterations
    /// after convergence (they leave `x` unchanged).
    pub fn set_batch(&mut self, iterations: usize) {
        self.batch = iterations.max(1);
    }

    /// Relative tolerance of each device solve inside the f32 iterative
    /// refinement of [`solve`](Self::solve) (no effect in f64).
    pub fn set_f32_inner_rtol(&mut self, rtol: f64) {
        self.inner_rtol = rtol.clamp(1e-7, 0.5);
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }
    pub fn setup_seconds(&self) -> f64 {
        self.setup_seconds
    }
    pub fn description(&self) -> &str {
        &self.description
    }
    pub fn memory_report(&self) -> MemoryReport {
        self.report.clone()
    }
    /// Persistent device memory of the solver in bytes.
    pub fn device_bytes(&self) -> usize {
        self.device_bytes
    }

    fn encode_pass(&self, enc: &mut wgpu::CommandEncoder, cmds: &[Cmd], repeat: usize) {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("pcg"),
            timestamp_writes: None,
        });
        for _ in 0..repeat {
            for c in cmds {
                let (pipeline, group) = match c.shader {
                    Shader::Solver(k) => (self.pipelines[k as usize].as_ref(), &self.bind_group),
                    Shader::Elements(i) => (
                        self.elements.get(i),
                        self.element_group.as_ref().expect("a solver without K"),
                    ),
                };
                pass.set_pipeline(pipeline.expect("only shaders that are compiled"));
                pass.set_bind_group(0, group, &[c.offset]);
                pass.dispatch_workgroups(c.groups.0, c.groups.1, 1);
            }
        }
    }

    /// One PCG solve entirely on the device, from the initial guess in `x`,
    /// to `‖r‖ ≤ rtol‖b‖` with the recursively updated residual.
    pub fn solve_device(
        &self,
        b: &[f64],
        x: &mut [f64],
        rtol: f64,
        max_iter: usize,
    ) -> Result<GpuCgStats> {
        if b.len() != self.n || x.len() != self.n {
            return Err(Error::Gpu(format!("vector length must be {}", self.n)));
        }
        let pb = self.precision.bytes() as u64;
        let q = &self.ctx.queue;
        self.ctx.write(
            &self.vec_buf,
            self.b_off as u64 * pb,
            &self.precision.encode(b.iter().copied()),
        )?;
        self.ctx.write(
            &self.vec_buf,
            self.x_off as u64 * pb,
            &self.precision.encode(x.iter().copied()),
        )?;
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        for &v in &self.zeroed {
            enc.clear_buffer(&self.vec_buf, v as u64 * pb, Some(self.n as u64 * pb));
        }
        let mut sc = [0.0; N_SCALARS];
        sc[S_RTOL2] = rtol * rtol;
        self.ctx.write(
            &self.scal_buf,
            0,
            &self.precision.encode(sc.iter().copied()),
        )?;

        self.encode_pass(&mut enc, &self.init, 1);
        q.submit([enc.finish()]);
        let mut status;
        let mut iters;
        let mut sc_now;
        loop {
            sc_now = self.read_scalars()?;
            status = sc_now[S_DONE];
            iters = sc_now[S_ITER] as usize;
            if status != 0.0 || iters >= max_iter {
                break;
            }
            let reps = self.batch.min(max_iter - iters);
            let mut enc = self.ctx.device.create_command_encoder(&Default::default());
            self.encode_pass(&mut enc, &self.iter, reps);
            q.submit([enc.finish()]);
        }
        if status == 2.0 {
            let why = match self.method {
                Method::Cg => "pᵀAp ≤ 0: matrix or preconditioner not SPD",
                Method::Minres => "singular matrix or preconditioner not SPD",
            };
            return Err(Error::Solver(format!(
                "GPU {} breakdown after {iters} iterations ({why})",
                self.method.name()
            )));
        }
        let raw =
            self.ctx
                .read_buffer(&self.vec_buf, self.x_off as u64 * pb, self.n as u64 * pb)?;
        x.copy_from_slice(&self.precision.decode(&raw));
        let ratio = |a: f64, b: f64| a / b.max(f64::MIN_POSITIVE);
        Ok(GpuCgStats {
            iterations: iters,
            rel_residual: match self.method {
                Method::Cg => ratio(sc_now[S_RR as usize], sc_now[S_BB as usize]).sqrt(),
                Method::Minres => ratio(sc_now[S_ETA].abs(), sc_now[S_ETA0]),
            },
            converged: status == 1.0,
        })
    }

    fn read_scalars(&self) -> Result<Vec<f64>> {
        let raw = self.ctx.read_buffer(
            &self.scal_buf,
            0,
            (N_SCALARS * self.precision.bytes()) as u64,
        )?;
        Ok(self.precision.decode(&raw))
    }

    /// Solve `k x = b` to `‖b − k x‖ ≤ rtol‖b‖`, measured in f64 on the host.
    /// The device solves the correction equation `k c = b − k x`; in f32 this
    /// repeats (iterative refinement) until the f64 tolerance is met.
    pub fn solve(
        &self,
        k: &CsrMatrix,
        b: &[f64],
        x: &mut [f64],
        rtol: f64,
        max_iter: usize,
    ) -> Result<GpuSolveStats> {
        let a = CsrRef::from(k);
        let residual = |x: &[f64], r: &mut [f64]| {
            a.residual(b, x, r);
            Ok(())
        };
        self.refine(residual, b, x, rtol, max_iter)
    }

    /// [`solve`](Self::solve) with `residual(x, r)` for `r = b − K x`.
    pub(super) fn refine(
        &self,
        mut residual: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
        b: &[f64],
        x: &mut [f64],
        rtol: f64,
        max_iter: usize,
    ) -> Result<GpuSolveStats> {
        let bnorm = crate::amg::sparse::dot(b, b).sqrt().max(f64::MIN_POSITIVE);
        let mut r = vec![0.0; self.n];
        let mut c = vec![0.0; self.n];
        let mut total = 0;
        let mut solves = 0;
        let (mut best, mut stalled) = (f64::INFINITY, 0);
        loop {
            residual(x, &mut r)?;
            let rel = crate::amg::sparse::dot(&r, &r).sqrt() / bnorm;
            if rel < 0.5 * best {
                stalled = 0;
            } else {
                stalled += 1;
            }
            best = best.min(rel);
            if rel <= rtol || stalled >= 3 {
                return Ok(GpuSolveStats {
                    iterations: total,
                    refinements: solves,
                    rel_residual: rel,
                    converged: rel <= rtol,
                });
            }
            if total >= max_iter || solves >= 100 {
                return Err(Error::Solver(format!(
                    "GPU {} did not converge: ‖r‖/‖b‖ = {rel:.2e} after {total} iterations, {solves} device solves",
                    self.method.name()
                )));
            }
            let inner = match self.precision {
                Precision::F64 => 0.5 * rtol / rel,
                Precision::F32 => (rtol / rel).max(self.inner_rtol),
            };
            c.fill(0.0);
            let st = self.solve_device(&r, &mut c, inner.min(0.5), max_iter - total)?;
            total += st.iterations;
            solves += 1;
            crate::amg::sparse::axpy(1.0, &c, x);
        }
    }
}

/// MINRES on the GPU, for symmetric matrices with eigenvalues of both signs, on which
/// [`GpuPcg`] breaks down. The device counterpart of
/// [`solver::minres_with`](crate::solver::minres_with); everything else is as for
/// [`GpuPcg`].
///
/// The preconditioner must be positive definite: [`GpuPreconditioner::Amg`] with
/// [`AmgOptions::indefinite`](crate::amg::AmgOptions::indefinite), or Jacobi if the
/// diagonal is positive.
pub struct GpuMinres<'c>(GpuPcg<'c>);

impl<'c> GpuMinres<'c> {
    /// Upload `k` (and the AMG hierarchy) and record the iteration. `k` must be the
    /// matrix the hierarchy was built from.
    pub fn new(
        ctx: &'c GpuContext,
        k: &CsrMatrix,
        pre: GpuPreconditioner<'_>,
        precision: Precision,
    ) -> Result<Self> {
        let system = System::Matrix(k, None);
        GpuPcg::with_method(ctx, system, Pre::of(&pre, k), precision, Method::Minres).map(Self)
    }

    /// Solve `k x = b` to `‖b − k x‖ ≤ rtol‖b‖`, measured in f64 on the host, with
    /// iterative refinement as in [`GpuPcg::solve`]. Near a singular matrix, as at a
    /// limit point, round-off can stop it earlier, so check `rel_residual`.
    pub fn solve(
        &self,
        k: &CsrMatrix,
        b: &[f64],
        x: &mut [f64],
        rtol: f64,
        max_iter: usize,
    ) -> Result<GpuSolveStats> {
        self.0.solve(k, b, x, rtol, max_iter)
    }
    /// See [`GpuPcg::set_batch`].
    pub fn set_batch(&mut self, iterations: usize) {
        self.0.set_batch(iterations);
    }
    /// See [`GpuPcg::set_f32_inner_rtol`].
    pub fn set_f32_inner_rtol(&mut self, rtol: f64) {
        self.0.set_f32_inner_rtol(rtol);
    }
    pub fn precision(&self) -> Precision {
        self.0.precision()
    }
    pub fn setup_seconds(&self) -> f64 {
        self.0.setup_seconds()
    }
    pub fn description(&self) -> &str {
        self.0.description()
    }
    pub fn memory_report(&self) -> MemoryReport {
        self.0.memory_report()
    }
    /// Persistent device memory of the solver in bytes.
    pub fn device_bytes(&self) -> usize {
        self.0.device_bytes()
    }
}
