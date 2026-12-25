//! GMRES on the GPU, preconditioned by the multigrid method of
//! [`SchwarzPlan`], for the unsymmetric systems of [`crate::flow`].
//!
//! Everything numerical runs on the device: scaling of the matrix and Dirichlet
//! conditions, coarse matrices, the inverses of the patches, multigrid cycles,
//! orthogonalisation, and the small least-squares problem of GMRES. The matrix can
//! stay in the buffer of the [`GpuAssembler`](super::GpuAssembler). The host makes
//! the plan, once, and reads a few numbers every few iterations.
//!
//! ```text
//! @binding(0) uniform        Params       operands of one dispatch
//! @binding(1) storage, read  index arena  the plan
//! @binding(2) storage, read  matrix       as assembled, CSR
//! @binding(3) storage        values       matrices of all levels, scales, masks
//! @binding(4) storage        inverses     of the patches, and space to compute them
//! @binding(5) storage        vectors      Krylov basis, vectors of the cycle
//! @binding(6) storage        scalars      status, Hessenberg matrix
//! @binding(7) storage        partial sums of dot products
//! ```
//!
//! **Precision.** In f32 a system can be solved to about 1e-5. That is enough inside
//! Newton's method, which needs only an approximate correction.

use super::{GpuContext, Precision, bytes_or_pad, check_storage_binding};
use crate::amg::schwarz::{Coarsening, DAMPING, SchwarzPlan};
use crate::error::{Error, Result};
use crate::memory::{MemSpace, MemoryReport};
use crate::sparsity::CsrPattern;
use wgpu::util::DeviceExt;

const ROWS: u32 = 256;
/// Entries that one workgroup reduces in a dot product.
const CHUNK: u32 = 1024;
/// Basis vectors before a restart.
const RESTART: usize = 40;
/// Bytes for the matrices of the patches that are inverted at the same time.
const SCRATCH: usize = 32 << 20;
/// Sweeps on the coarsest level if it is too large for a direct solution.
const COARSE_SWEEPS: usize = 8;

// Scalars. The status is 0 while running, 1 when converged, 2 after a breakdown.
const S_STATUS: usize = 0;
const S_COLUMNS: usize = 1;
const S_BETA: usize = 2;
const S_TARGET: usize = 3;
const S_BNORM2: usize = 6;
/// Of the arrays, each with `RESTART + 1` entries; the last one is the matrix.
const S_ARRAYS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    threads: u32,
    mode: u32,
    /// Offsets into the index arena.
    i: [u32; 5],
    /// Into the values or inverses.
    a: [u32; 3],
    /// Into the vectors.
    v: [u32; 3],
    s: u32,
    omega: f32,
}

const KERNELS: [&str; 19] = [
    "load",
    "galerkin",
    "coarse_rows",
    "invert_patches",
    "spmv",
    "relax_patches",
    "restriction",
    "prolong",
    "dots_partial",
    "dots_final",
    "subtract",
    "start",
    "normalise",
    "rotate",
    "back_substitute",
    "combine",
    "add",
    "row_sizes",
    "root",
];

const SHADER: &str = r#"
struct Params {
    n: u32, threads: u32, mode: u32,
    i0: u32, i1: u32, i2: u32, i3: u32, i4: u32,
    a0: u32, a1: u32, a2: u32,
    v0: u32, v1: u32, v2: u32,
    s: u32, omega: f32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> ia: array<u32>;
@group(0) @binding(2) var<storage, read> kk: array<real>;
@group(0) @binding(3) var<storage, read_write> va: array<real>;
@group(0) @binding(4) var<storage, read_write> pa: array<real>;
@group(0) @binding(5) var<storage, read_write> vv: array<real>;
@group(0) @binding(6) var<storage, read_write> sc: array<real>;
@group(0) @binding(7) var<storage, read_write> part: array<real>;

const MM: u32 = M * M;
const R1: u32 = RESTART + 1u;
const H1: u32 = S_ARRAYS;
const H2: u32 = H1 + R1;
const CS: u32 = H2 + R1;
const SN: u32 = CS + R1;
const G: u32 = SN + R1;
const Y: u32 = G + R1;
const H: u32 = Y + R1;

fn thread(gid: vec3<u32>) -> u32 { return gid.x + gid.y * p.threads; }
fn group(wg: vec3<u32>, nw: vec3<u32>) -> u32 { return wg.x + wg.y * nw.x; }

// Finest matrix, scaled and with Dirichlet conditions.
// i0, i1: pattern; a0: matrix; a1: scales of equations, then of unknowns; a2: mask
@compute @workgroup_size(256)
fn load(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = thread(gid);
    if (i >= p.n) { return; }
    let first = ia[p.i0 + i];
    let len = ia[p.i0 + i + 1u] - first;
    for (var k = 0u; k < len; k++) {
        let j = ia[p.i1 + first + k];
        for (var r = 0u; r < M; r++) {
            for (var c = 0u; c < M; c++) {
                var v = kk[MM * first + (r * len + k) * M + c] * va[p.a1 + r] * va[p.a1 + M + c]
                    * va[p.a2 + i * M + r] * va[p.a2 + j * M + c];
                if (j == i && r == c && va[p.a2 + i * M + r] == 0.0) { v = 1.0; }
                va[p.a0 + (first + k) * MM + r * M + c] = v;
            }
        }
    }
}

// i0, i1: sources of each block; a0: fine matrix; a1: coarse one; a2: fine mask
@compute @workgroup_size(256)
fn galerkin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = thread(gid);
    if (t >= p.n) { return; }
    for (var r = 0u; r < M; r++) {
        for (var c = 0u; c < M; c++) {
            var sum = real(0.0);
            for (var k = ia[p.i0 + t]; k < ia[p.i0 + t + 1u]; k += 2u) {
                sum += va[p.a2 + ia[p.i1 + k + 1u] * M + r] * va[p.a0 + ia[p.i1 + k] * MM + r * M + c];
            }
            va[p.a1 + t * MM + r * M + c] = sum;
        }
    }
}

// Unknowns that are prescribed in a whole aggregate. i0, i1: pattern; a0: matrix; a2: mask
@compute @workgroup_size(256)
fn coarse_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = thread(gid);
    if (i >= p.n) { return; }
    for (var r = 0u; r < M; r++) {
        var used = false;
        var diagonal = 0u;
        for (var k = ia[p.i0 + i]; k < ia[p.i0 + i + 1u]; k++) {
            if (ia[p.i1 + k] == i) { diagonal = k; }
            for (var c = 0u; c < M; c++) {
                if (va[p.a0 + k * MM + r * M + c] != 0.0) { used = true; }
            }
        }
        va[p.a2 + i * M + r] = select(real(0.0), real(1.0), used);
        if (!used) { va[p.a0 + diagonal * MM + r * M + r] = 1.0; }
    }
}

// The rows of the inverse of each patch matrix A that belong to the nodes it updates:
// Gauss-Jordan elimination of [A^T | I] with pivoting, one patch per workgroup.
// i0, i1: pattern; i2, i3: patches; i4: nodes updated, then position of the inverse
// a0: matrix; a1: workspace; s: first patch; n: end of the patches; mode: size of the workspace of one
var<workgroup> best: array<real, 64>;
var<workgroup> where_best: array<u32, 64>;
var<workgroup> pivot: u32;
var<workgroup> factor: real;
var<workgroup> row: array<real, 512>;
var<workgroup> column: array<real, 512>;

@compute @workgroup_size(64)
fn invert_patches(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
                  @builtin(local_invocation_index) l: u32) {
    let slot = group(wg, nw);
    let q = p.s + slot;
    if (q >= p.n) { return; }
    let base = p.a1 + slot * p.mode;
    let member = p.i3 + ia[p.i2 + q];
    let nodes = ia[p.i2 + q + 1u] - ia[p.i2 + q];
    let n = nodes * M;
    let own = ia[p.i4 + 2u * q] * M;
    let width = n + own;
    for (var k = l; k < n * width; k += 64u) { pa[base + k] = 0.0; }
    storageBarrier();
    for (var a = l; a < nodes; a += 64u) {
        let i = ia[member + a];
        for (var k = ia[p.i0 + i]; k < ia[p.i0 + i + 1u]; k++) {
            let j = ia[p.i1 + k];
            for (var b = 0u; b < nodes; b++) {
                if (ia[member + b] == j) {
                    for (var r = 0u; r < M; r++) {
                        for (var c = 0u; c < M; c++) {
                            pa[base + (b * M + c) * width + a * M + r] = va[p.a0 + k * MM + r * M + c];
                        }
                    }
                }
            }
        }
    }
    for (var k = l; k < own; k += 64u) { pa[base + k * width + n + k] = 1.0; }
    storageBarrier();
    for (var k = 0u; k < n; k++) {
        var most = real(-1.0);
        var at = k;
        for (var i = k + l; i < n; i += 64u) {
            let v = abs(pa[base + i * width + k]);
            if (v > most) { most = v; at = i; }
        }
        best[l] = most;
        where_best[l] = at;
        workgroupBarrier();
        if (l == 0u) {
            for (var t = 1u; t < 64u; t++) {
                if (best[t] > most) { most = best[t]; at = where_best[t]; }
            }
            pivot = at;
            // a singular patch does not contribute in this direction
            let v = pa[base + at * width + k];
            factor = 0.0;
            if (v != 0.0) { factor = 1.0 / v; }
        }
        workgroupBarrier();
        for (var j = k + l; j < width; j += 64u) {
            let v = pa[base + pivot * width + j];
            pa[base + pivot * width + j] = pa[base + k * width + j];
            pa[base + k * width + j] = v * factor;
            row[j] = v * factor;
        }
        storageBarrier();
        workgroupBarrier();
        for (var i = l; i < n; i += 64u) { column[i] = pa[base + i * width + k]; }
        workgroupBarrier();
        for (var i = 0u; i < n; i++) {
            let f = column[i];
            if (i == k || f == 0.0) { continue; }
            for (var j = k + 1u + l; j < width; j += 64u) {
                let at_j = base + i * width + j;
                pa[at_j] = pa[at_j] - f * row[j];
            }
        }
        storageBarrier();
    }
    let out = ia[p.i4 + 2u * q + 1u];
    for (var i = l; i < n; i += 64u) {
        for (var o = 0u; o < own; o++) { pa[out + o * n + i] = pa[base + i * width + n + o]; }
    }
}

// mode 0: y = A x, 2: y = b - A x      v0: x, v1: y, v2: b
@compute @workgroup_size(256)
fn spmv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = thread(gid);
    if (t >= p.n) { return; }
    let i = t / M;
    let r = t % M;
    var sum = real(0.0);
    for (var k = ia[p.i0 + i]; k < ia[p.i0 + i + 1u]; k++) {
        let x = p.v0 + ia[p.i1 + k] * M;
        let a = p.a0 + k * MM + r * M;
        for (var c = 0u; c < M; c++) { sum += va[a + c] * vv[x + c]; }
    }
    if (p.mode == 0u) { vv[p.v1 + t] = sum; } else { vv[p.v1 + t] = vv[p.v2 + t] - sum; }
}

// x = or += omega A_patch^-1 r      v0: r, v1: x; mode 0: =
// i0: patch and position of each node; i2, i3, i4: patches
@compute @workgroup_size(256)
fn relax_patches(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = thread(gid);
    if (t >= p.n) { return; }
    let q = ia[p.i0 + 2u * (t / M)];
    let position = ia[p.i0 + 2u * (t / M) + 1u];
    let first = ia[p.i2 + q];
    let nodes = ia[p.i2 + q + 1u] - first;
    let a = ia[p.i4 + 2u * q + 1u] + (position * M + t % M) * nodes * M;
    var sum = real(0.0);
    for (var b = 0u; b < nodes; b++) {
        let x = p.v0 + ia[p.i3 + first + b] * M;
        for (var c = 0u; c < M; c++) { sum += pa[a + b * M + c] * vv[x + c]; }
    }
    sum *= real(p.omega);
    if (p.mode == 0u) { vv[p.v1 + t] = sum; } else { vv[p.v1 + t] = vv[p.v1 + t] + sum; }
}

// i0, i1: members of the aggregates; a2: fine mask; v0: fine, v1: coarse
@compute @workgroup_size(256)
fn restriction(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = thread(gid);
    if (t >= p.n) { return; }
    var sum = real(0.0);
    for (var k = ia[p.i0 + t / M]; k < ia[p.i0 + t / M + 1u]; k++) {
        let d = ia[p.i1 + k] * M + t % M;
        sum += va[p.a2 + d] * vv[p.v0 + d];
    }
    vv[p.v1 + t] = sum;
}

// i0: aggregate of each node; a2: fine mask; v0: coarse, v1: fine
@compute @workgroup_size(256)
fn prolong(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = thread(gid);
    if (t >= p.n) { return; }
    vv[p.v1 + t] = vv[p.v1 + t] + va[p.a2 + t] * vv[p.v0 + ia[p.i0 + t / M] * M + t % M];
}

// Dot products of w with vectors that follow each other.
// v0: first vector, v1: w, n: length, mode: number of vectors, i0: chunks per vector
var<workgroup> sums: array<real, 256>;
fn reduce(l: u32) {
    for (var s = 128u; s > 0u; s = s >> 1u) {
        workgroupBarrier();
        if (l < s) { sums[l] = sums[l] + sums[l + s]; }
    }
}
@compute @workgroup_size(256)
fn dots_partial(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
                @builtin(local_invocation_index) l: u32) {
    let g = group(wg, nw);
    let j = g / p.i0;
    var sum = real(0.0);
    if (j < p.mode) {
        for (var i = (g % p.i0) * 1024u + l; i < min((g % p.i0 + 1u) * 1024u, p.n); i += 256u) {
            sum += vv[p.v0 + j * p.n + i] * vv[p.v1 + i];
        }
    }
    sums[l] = sum;
    reduce(l);
    if (l == 0u && j < p.mode) { part[g] = sums[0]; }
}
@compute @workgroup_size(256)
fn dots_final(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) l: u32) {
    var sum = real(0.0);
    for (var i = l; i < p.i0; i += 256u) { sum += part[wg.x * p.i0 + i]; }
    sums[l] = sum;
    reduce(l);
    if (l == 0u) { sc[p.s + wg.x] = sums[0]; }
}

// w -= sum of sc[s + j] v_j
@compute @workgroup_size(256)
fn subtract(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = thread(gid);
    if (t >= p.n) { return; }
    var sum = real(0.0);
    for (var j = 0u; j < p.mode; j++) { sum += sc[p.s + j] * vv[p.v0 + j * p.n + t]; }
    vv[p.v1 + t] = vv[p.v1 + t] - sum;
}

// sc[2] holds |r|^2
@compute @workgroup_size(1)
fn start() {
    let beta = sqrt(sc[2]);
    sc[1] = 0.0;
    sc[2] = beta;
    sc[G] = beta;
    sc[4] = 0.0;
    if (!(beta >= 0.0)) { sc[0] = 2.0; return; }
    if (beta <= sc[3]) { sc[0] = 1.0; return; }
    sc[0] = 0.0;
    sc[4] = 1.0 / beta;
}

@compute @workgroup_size(256)
fn normalise(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = thread(gid);
    if (t < p.n) { vv[p.v0 + t] = vv[p.v0 + t] * sc[4]; }
}

// Column s of the Hessenberg matrix; sc[5] holds |w|^2.
@compute @workgroup_size(1)
fn rotate() {
    let k = p.s;
    if (sc[0] != 0.0) { return; }
    let next = sqrt(sc[5]);
    let c0 = H + k * R1;
    var size = next;
    for (var j = 0u; j <= k; j++) {
        sc[c0 + j] = sc[H1 + j] + sc[H2 + j];
        size += abs(sc[c0 + j]);
    }
    for (var j = 0u; j < k; j++) {
        let a = sc[c0 + j];
        let b = sc[c0 + j + 1u];
        sc[c0 + j] = sc[CS + j] * a + sc[SN + j] * b;
        sc[c0 + j + 1u] = sc[CS + j] * b - sc[SN + j] * a;
    }
    let d = sqrt(sc[c0 + k] * sc[c0 + k] + next * next);
    if (!(d > EPSILON * size)) { sc[0] = 2.0; return; }
    let c = sc[c0 + k] / d;
    let s = next / d;
    sc[c0 + k] = d;
    sc[CS + k] = c;
    sc[SN + k] = s;
    sc[G + k + 1u] = -s * sc[G + k];
    sc[G + k] = c * sc[G + k];
    sc[1] = real(k + 1u);
    sc[4] = 0.0;
    if (abs(sc[G + k + 1u]) <= 0.9 * sc[3] || next <= EPSILON * size) { sc[0] = 1.0; return; }
    sc[4] = 1.0 / next;
}

@compute @workgroup_size(1)
fn back_substitute() {
    let k = u32(sc[1]);
    for (var i = k; i > 0u; i--) {
        var y = sc[G + i - 1u];
        for (var j = i; j < k; j++) { y -= sc[H + j * R1 + i - 1u] * sc[Y + j]; }
        sc[Y + i - 1u] = y / sc[H + (i - 1u) * R1 + i - 1u];
    }
}

// v1 = sum of y_j v_j
@compute @workgroup_size(256)
fn combine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = thread(gid);
    if (t >= p.n) { return; }
    var sum = real(0.0);
    for (var j = 0u; j < u32(sc[1]); j++) { sum += sc[Y + j] * vv[p.v0 + j * p.n + t]; }
    vv[p.v1 + t] = sum;
}

// mode 0: v1 = v0, 1: v1 += v0
@compute @workgroup_size(256)
fn add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = thread(gid);
    if (t >= p.n) { return; }
    if (p.mode == 0u) { vv[p.v1 + t] = vv[p.v0 + t]; } else { vv[p.v1 + t] = vv[p.v1 + t] + vv[p.v0 + t]; }
}

// v1 = sum of |K_ij| scale_j, without the scales of the equations; i0, i1: pattern; a1: scales
@compute @workgroup_size(256)
fn row_sizes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = thread(gid);
    if (t >= p.n) { return; }
    let i = t / M;
    let first = ia[p.i0 + i];
    let len = ia[p.i0 + i + 1u] - first;
    var sum = real(0.0);
    for (var k = 0u; k < len * M; k++) {
        sum += abs(kk[MM * first + (t % M) * len * M + k]) * va[p.a1 + M + k % M];
    }
    vv[p.v1 + t] = sum;
}

// Target of the residual from sc[6] = |b|^2 and the tolerance in sc[7].
@compute @workgroup_size(1)
fn root() { sc[3] = sc[7] * sqrt(sc[6]); }
"#;

#[derive(Clone, Copy)]
struct Cmd {
    kernel: usize,
    offset: u32,
    groups: (u32, u32),
}

/// Positions of one level in the arenas.
#[derive(Clone, Copy, Default)]
struct Level {
    /// Dofs.
    n: u32,
    ptr: u32,
    idx: u32,
    a: u32,
    mask: u32,
    x: u32,
    b: u32,
    r: u32,
    patch_ptr: u32,
    patch_idx: u32,
    patch_info: u32,
    patches: u32,
    node_patch: u32,
    aggregate: u32,
    members_ptr: u32,
    members_idx: u32,
    omega: f32,
    sweeps: usize,
}

struct Recorder {
    uniforms: Vec<u8>,
    align: usize,
    max_groups: u32,
    partial: usize,
}

impl Recorder {
    /// `groups` workgroups, spread over two dimensions if necessary.
    fn push(&mut self, list: &mut Vec<Cmd>, kernel: &str, mut p: Params, groups: u32) {
        let groups = groups.max(1);
        let x = groups.min(self.max_groups);
        p.threads = x * ROWS;
        let offset = self.uniforms.len();
        self.uniforms.extend_from_slice(bytemuck::bytes_of(&p));
        let end = self.uniforms.len().next_multiple_of(self.align);
        self.uniforms.resize(end, 0);
        list.push(Cmd {
            kernel: (KERNELS.iter().position(|k| *k == kernel)).expect("kernel exists"),
            offset: offset as u32,
            groups: (x, groups.div_ceil(x)),
        });
    }
    /// One thread for each of the `p.n` items.
    fn each(&mut self, list: &mut Vec<Cmd>, kernel: &str, p: Params) {
        self.push(list, kernel, p, p.n.div_ceil(ROWS));
    }
    /// `sc[s + j] = v_j . w` for `count` vectors from `first`.
    fn dots(&mut self, list: &mut Vec<Cmd>, n: u32, first: u32, count: u32, w: u32, s: usize) {
        let chunks = n.div_ceil(CHUNK).max(1);
        let p = Params {
            n,
            mode: count,
            i: [chunks, 0, 0, 0, 0],
            v: [first, w, 0],
            s: s as u32,
            ..Default::default()
        };
        self.partial = self.partial.max((chunks * count) as usize);
        self.push(list, "dots_partial", p, chunks * count);
        self.push(list, "dots_final", p, count);
    }
    /// `y = b - A x`, or `y = A x` without `b`.
    fn spmv(&mut self, list: &mut Vec<Cmd>, l: &Level, x: u32, y: u32, b: Option<u32>) {
        let p = Params {
            n: l.n,
            mode: if b.is_some() { 2 } else { 0 },
            i: [l.ptr, l.idx, 0, 0, 0],
            a: [l.a, 0, 0],
            v: [x, y, b.unwrap_or(0)],
            ..Default::default()
        };
        self.each(list, "spmv", p);
    }
    fn smooth(&mut self, list: &mut Vec<Cmd>, l: &Level, zero: bool) {
        for sweep in 0..l.sweeps {
            let first = zero && sweep == 0;
            if !first {
                self.spmv(list, l, l.x, l.r, Some(l.b));
            }
            let p = Params {
                n: l.n,
                mode: u32::from(!first),
                i: [l.node_patch, 0, l.patch_ptr, l.patch_idx, l.patch_info],
                v: [if first { l.b } else { l.r }, l.x, 0],
                omega: l.omega,
                ..Default::default()
            };
            self.each(list, "relax_patches", p);
        }
    }
    /// W-cycle for `A x = b` on the first of `levels`, from `x` or from zero.
    fn cycle(&mut self, list: &mut Vec<Cmd>, levels: &[Level], zero: bool) {
        let l = &levels[0];
        self.smooth(list, l, zero);
        let Some(c) = levels.get(1) else {
            return;
        };
        self.spmv(list, l, l.x, l.r, Some(l.b));
        let p = Params {
            n: c.n,
            i: [l.members_ptr, l.members_idx, 0, 0, 0],
            a: [0, 0, l.mask],
            v: [l.r, c.b, 0],
            ..Default::default()
        };
        self.each(list, "restriction", p);
        self.cycle(list, &levels[1..], true);
        if levels.len() > 2 {
            self.cycle(list, &levels[1..], false);
        }
        let p = Params {
            n: l.n,
            i: [l.aggregate, 0, 0, 0, 0],
            a: [0, 0, l.mask],
            v: [c.x, l.x, 0],
            ..Default::default()
        };
        self.each(list, "prolong", p);
        self.smooth(list, l, false);
    }
}

/// Result of [`GpuGmres::solve`].
#[derive(Clone, Copy, Debug)]
pub struct GmresStats {
    pub iterations: usize,
    /// Relative to the right-hand side, computed from the solution on the device.
    pub rel_residual: f64,
    pub converged: bool,
}

/// GMRES with multigrid; see the [module docs](self). It is made for a mesh and
/// takes any number of matrices with the same pattern.
pub struct GpuGmres<'c> {
    ctx: &'c GpuContext,
    precision: Precision,
    n: usize,
    block: usize,
    values: wgpu::Buffer,
    vectors: wgpu::Buffer,
    scalars: wgpu::Buffer,
    /// Own copy of the matrix, if it does not come from an assembler.
    matrix: Option<wgpu::Buffer>,
    bind_group: wgpu::BindGroup,
    pipelines: Vec<wgpu::ComputePipeline>,
    load: Vec<Cmd>,
    /// In groups that are submitted one by one, because they take long.
    setup: Vec<Vec<Cmd>>,
    begin: Vec<Cmd>,
    restart: Vec<Cmd>,
    /// For each basis vector.
    iterate: Vec<Vec<Cmd>>,
    finish: Vec<Cmd>,
    sizes: Vec<Cmd>,
    scales_at: u32,
    mask_at: u32,
    x_at: u32,
    b_at: u32,
    r_at: u32,
    levels: Vec<usize>,
    report: MemoryReport,
}

impl<'c> GpuGmres<'c> {
    /// For matrices with the given pattern, that of
    /// [`CsrPattern::from_mesh`] with `plan.block` dofs per node. `matrix` is the
    /// buffer that holds the values in `precision`, such as the first of
    /// [`GpuAssembler::device_buffers`](super::GpuAssembler::device_buffers);
    /// without it they come from [`upload_matrix`](Self::upload_matrix).
    pub fn new(
        ctx: &'c GpuContext,
        pattern: &CsrPattern,
        plan: &SchwarzPlan,
        matrix: Option<&wgpu::Buffer>,
        precision: Precision,
    ) -> Result<Self> {
        if precision == Precision::F64 && !ctx.supports_f64() {
            return Err(Error::Gpu(format!(
                "{} does not support SHADER_F64",
                ctx.describe()
            )));
        }
        let dev = &ctx.device;
        let limits = dev.limits();
        let (buffers, shared) = (7, 2 * 512 * precision.bytes() as u32 + 1024);
        if limits.max_storage_buffers_per_shader_stage < buffers
            || limits.max_compute_workgroup_storage_size < shared
        {
            return Err(Error::Gpu(format!(
                "the device does not have {buffers} storage buffers and {shared} bytes of workgroup memory for a shader"
            )));
        }
        let m = plan.block;
        let n = pattern.nrows;
        if n != plan.levels[0].nodes() * m
            || pattern.nnz() != plan.levels[0].pattern.idx.len() * m * m
        {
            return Err(Error::Gpu("the plan is for another matrix".into()));
        }
        let pb = precision.bytes();

        // ---- arenas ----
        let mut idx: Vec<u32> = Vec::new();
        let mut put = |v: &[u32]| {
            idx.extend_from_slice(v);
            (idx.len() - v.len()) as u32
        };
        let (mut vals, mut vecs, mut inverses) = (0usize, 0usize, 0usize);
        let take = |len: &mut usize, n: usize| {
            *len += n;
            (*len - n) as u32
        };
        let scales_at = take(&mut vals, 2 * m);
        let [x, b] = std::array::from_fn(|_| take(&mut vecs, n));
        let basis = take(&mut vecs, n * (RESTART + 1));
        let mut levels: Vec<Level> = Vec::new();
        for plan in &plan.levels {
            let nodes = plan.nodes();
            let dofs = nodes * m;
            let mut info = Vec::new();
            let mut node_patch = vec![0; 2 * nodes];
            for q in 0..plan.patches.len() {
                let members = plan.patches.get(q);
                let own = plan.owned[q] as usize;
                info.extend([own as u32, inverses as u32]);
                inverses += own * m * members.len() * m;
                for (k, &i) in members[..own].iter().enumerate() {
                    node_patch[2 * i as usize] = q as u32;
                    node_patch[2 * i as usize + 1] = k as u32;
                }
            }
            let direct = plan.patches.len() == 1;
            let mut l = Level {
                n: dofs as u32,
                ptr: put(&plan.pattern.ptr),
                idx: put(&plan.pattern.idx),
                a: take(&mut vals, plan.pattern.idx.len() * m * m),
                mask: take(&mut vals, dofs),
                x: take(&mut vecs, dofs),
                b: take(&mut vecs, dofs),
                r: take(&mut vecs, dofs),
                patch_ptr: put(&plan.patches.ptr),
                patch_idx: put(&plan.patches.idx),
                patch_info: put(&info),
                patches: plan.patches.len() as u32,
                node_patch: put(&node_patch),
                omega: if direct { 1.0 } else { DAMPING as f32 },
                sweeps: match (&plan.coarser, direct) {
                    (None, false) => COARSE_SWEEPS,
                    _ => 1,
                },
                ..Default::default()
            };
            if let Some(c) = &plan.coarser {
                l.aggregate = put(&c.aggregate);
                l.members_ptr = put(&c.members.ptr);
                l.members_idx = put(&c.members.idx);
            }
            levels.push(l);
        }

        // ---- commands ----
        let mut rec = Recorder {
            uniforms: Vec::new(),
            align: limits.min_uniform_buffer_offset_alignment as usize,
            max_groups: limits.max_compute_workgroups_per_dimension,
            partial: 1,
        };
        let nu = n as u32;
        let fine = levels[0];
        let pattern_at = |l: &Level| [l.ptr, l.idx, 0, 0, 0];
        let mut load = Vec::new();
        let p = Params {
            n: nu / m as u32,
            i: pattern_at(&fine),
            a: [fine.a, scales_at, fine.mask],
            ..Default::default()
        };
        rec.each(&mut load, "load", p);

        let mut setup = vec![Vec::new()];
        for (k, plan) in plan.levels.iter().enumerate() {
            if let Some(Coarsening { blocks, .. }) = &plan.coarser {
                let (f, c) = (levels[k], levels[k + 1]);
                let p = Params {
                    n: blocks.len() as u32,
                    i: [put(&blocks.ptr), put(&blocks.idx), 0, 0, 0],
                    a: [f.a, c.a, f.mask],
                    ..Default::default()
                };
                rec.each(&mut setup[0], "galerkin", p);
                let p = Params {
                    n: c.n / m as u32,
                    i: pattern_at(&c),
                    a: [c.a, 0, c.mask],
                    ..Default::default()
                };
                rec.each(&mut setup[0], "coarse_rows", p);
            }
        }
        let mut scratch = 0;
        for (l, plan) in levels.iter().zip(&plan.levels) {
            let size = |q: usize| {
                let n = plan.patches.get(q).len() * m;
                n * (n + plan.owned[q] as usize * m)
            };
            let most = (0..plan.patches.len()).map(size).max().unwrap_or(0);
            let together = (SCRATCH / (most * pb)).clamp(1, rec.max_groups as usize);
            scratch = scratch.max(most * together.min(plan.patches.len()));
            for first in (0..plan.patches.len()).step_by(together) {
                let end = (first + together).min(plan.patches.len());
                let p = Params {
                    n: l.patches,
                    mode: most as u32,
                    i: [l.ptr, l.idx, l.patch_ptr, l.patch_idx, l.patch_info],
                    a: [l.a, inverses as u32, 0],
                    s: first as u32,
                    ..Default::default()
                };
                let mut list = Vec::new();
                rec.push(&mut list, "invert_patches", p, (end - first) as u32);
                setup.push(list);
            }
        }

        let v = |k: usize| basis + k as u32 * nu;
        let copy = |from: u32, to: u32, mode: u32| Params {
            n: nu,
            mode,
            v: [from, to, 0],
            ..Default::default()
        };
        let scale = |at: u32| Params {
            n: nu,
            v: [at, 0, 0],
            ..Default::default()
        };
        let mut begin = Vec::new();
        rec.dots(&mut begin, nu, b, 1, b, S_BNORM2);
        rec.push(&mut begin, "root", Params::default(), 1);
        let mut restart = Vec::new();
        rec.spmv(&mut restart, &fine, x, v(0), Some(b));
        rec.dots(&mut restart, nu, v(0), 1, v(0), S_BETA);
        rec.push(&mut restart, "start", Params::default(), 1);
        rec.each(&mut restart, "normalise", scale(v(0)));
        // the cycle is the same for every vector
        let mut cycle = Vec::new();
        rec.cycle(&mut cycle, &levels, true);
        let mut iterate = Vec::new();
        for k in 0..RESTART {
            let mut list = Vec::new();
            let count = k as u32 + 1;
            rec.each(&mut list, "add", copy(v(k), fine.b, 0));
            list.extend(&cycle);
            let w = v(k + 1);
            rec.spmv(&mut list, &fine, fine.x, w, None);
            // twice, against loss of orthogonality
            for pass in 0..2 {
                let s = S_ARRAYS + pass * (RESTART + 1);
                rec.dots(&mut list, nu, basis, count, w, s);
                let p = Params {
                    n: nu,
                    mode: count,
                    v: [basis, w, 0],
                    s: s as u32,
                    ..Default::default()
                };
                rec.each(&mut list, "subtract", p);
            }
            rec.dots(&mut list, nu, w, 1, w, 5);
            let p = Params {
                s: k as u32,
                ..Default::default()
            };
            rec.push(&mut list, "rotate", p, 1);
            rec.each(&mut list, "normalise", scale(w));
            iterate.push(list);
        }
        let mut finish = Vec::new();
        rec.push(&mut finish, "back_substitute", Params::default(), 1);
        rec.each(&mut finish, "combine", copy(basis, fine.b, 0));
        finish.extend(&cycle);
        rec.each(&mut finish, "add", copy(fine.x, x, 1));
        let mut sizes = Vec::new();
        let p = Params {
            n: nu,
            i: pattern_at(&fine),
            a: [0, scales_at, 0],
            v: [0, fine.r, 0],
            ..Default::default()
        };
        rec.each(&mut sizes, "row_sizes", p);

        // ---- buffers ----
        let arrays = 6 * (RESTART + 1) + RESTART * (RESTART + 1);
        let sizes_in_bytes = [
            ("solver index arena", idx.len() * 4),
            ("solver matrices", vals * pb),
            ("solver patch inverses", (inverses + scratch) * pb),
            ("solver vectors", vecs * pb),
            ("solver scalars", (S_ARRAYS + arrays) * pb),
            ("solver partial sums", rec.partial * pb),
        ];
        for (name, bytes) in sizes_in_bytes {
            check_storage_binding(&limits, name, bytes)?;
        }
        let index = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("solver index arena"),
            contents: &bytes_or_pad(&idx),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let buffer = |k: usize| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(sizes_in_bytes[k].0),
                size: sizes_in_bytes[k].1.max(16) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let [values, patches, vectors, scalars, partial] = [1, 2, 3, 4, 5].map(buffer);
        let own = match matrix {
            Some(_) => None,
            None => {
                let bytes = pattern.nnz() * pb;
                check_storage_binding(&limits, "matrix", bytes)?;
                Some(dev.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("matrix"),
                    size: bytes as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }))
            }
        };
        let uniform = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("solver dispatch table"),
            contents: &rec.uniforms,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: binding == 0,
                min_binding_size: match binding {
                    0 => std::num::NonZeroU64::new(std::mem::size_of::<Params>() as u64),
                    _ => None,
                },
            },
            count: None,
        };
        let entries: Vec<_> = (0..8)
            .map(|b| {
                let read_only = b < 3;
                let ty = match b {
                    0 => wgpu::BufferBindingType::Uniform,
                    _ => wgpu::BufferBindingType::Storage { read_only },
                };
                entry(b, ty)
            })
            .collect();
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gmres"),
            entries: &entries,
        });
        let source = matrix.or(own.as_ref()).expect("one of them exists");
        let storage = [
            &index, source, &values, &patches, &vectors, &scalars, &partial,
        ];
        let mut resources = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &uniform,
                offset: 0,
                size: std::num::NonZeroU64::new(std::mem::size_of::<Params>() as u64),
            }),
        }];
        resources.extend(
            (storage.iter().enumerate()).map(|(k, b)| wgpu::BindGroupEntry {
                binding: k as u32 + 1,
                resource: b.as_entire_binding(),
            }),
        );
        let bind_group = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gmres"),
            layout: &bgl,
            entries: &resources,
        });

        let mut report = MemoryReport::new(format!("GPU GMRES with multigrid ({precision:?})"));
        for (name, bytes) in sizes_in_bytes {
            report.add(name, MemSpace::Device, bytes, "");
        }
        Ok(Self {
            ctx,
            precision,
            n,
            block: m,
            values,
            vectors,
            scalars,
            matrix: own,
            bind_group,
            pipelines: pipelines(ctx, &bgl, m, precision)?,
            load,
            setup,
            begin,
            restart,
            iterate,
            finish,
            sizes,
            scales_at,
            mask_at: fine.mask,
            x_at: x,
            b_at: b,
            r_at: fine.r,
            levels: plan.levels.iter().map(|l| l.nodes()).collect(),
            report,
        })
    }

    /// Nodes on each level, from the finest.
    pub fn levels(&self) -> &[usize] {
        &self.levels
    }
    /// Device memory, without the matrix itself.
    pub fn memory_report(&self) -> &MemoryReport {
        &self.report
    }

    fn write(&self, buffer: &wgpu::Buffer, at: u32, values: impl Iterator<Item = f64>) {
        let offset = u64::from(at) * self.precision.bytes() as u64;
        let bytes = self.precision.encode(values);
        self.ctx.queue.write_buffer(buffer, offset, &bytes);
    }
    fn read(&self, buffer: &wgpu::Buffer, at: u32, n: usize) -> Result<Vec<f64>> {
        let pb = self.precision.bytes() as u64;
        let raw = self
            .ctx
            .read_buffer(buffer, u64::from(at) * pb, n as u64 * pb)?;
        Ok(self.precision.decode(&raw))
    }
    fn submit<'l>(&self, lists: impl IntoIterator<Item = &'l Vec<Cmd>>) {
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gmres"),
                timestamp_writes: None,
            });
            for c in lists.into_iter().flatten() {
                pass.set_pipeline(&self.pipelines[c.kernel]);
                pass.set_bind_group(0, &self.bind_group, &[c.offset]);
                pass.dispatch_workgroups(c.groups.0, c.groups.1, 1);
            }
        }
        self.ctx.queue.submit([enc.finish()]);
    }

    /// Values of the matrix, if it was not given as a buffer.
    pub fn upload_matrix(&self, values: &[f64]) -> Result<()> {
        let Some(buffer) = &self.matrix else {
            return Err(Error::Gpu(
                "the matrix is in the buffer of another owner".into(),
            ));
        };
        self.write(buffer, 0, values.iter().copied());
        Ok(())
    }

    /// For each equation the sum of `|K_ij| unknowns[j]`, with the typical size of
    /// each unknown of a node: what cancels in the residual.
    pub fn row_sizes(&self, unknowns: &[f64]) -> Result<Vec<f64>> {
        self.write(
            &self.values,
            self.scales_at + self.block as u32,
            unknowns.iter().copied(),
        );
        self.submit([&self.sizes]);
        self.read(&self.vectors, self.r_at, self.n)
    }

    /// Take the present values of the matrix for the next [`solve`](Self::solve),
    /// with factors for the equations and unknowns of each node. The unknowns in
    /// `fixed` are kept at zero.
    pub fn load(&self, equations: &[f64], unknowns: &[f64], fixed: impl Iterator<Item = usize>) {
        assert!(equations.len() == self.block && unknowns.len() == self.block);
        let both = equations.iter().chain(unknowns).copied();
        self.write(&self.values, self.scales_at, both);
        let mut mask = vec![1.0; self.n];
        fixed.for_each(|d| mask[d] = 0.0);
        self.write(&self.values, self.mask_at, mask.into_iter());
        self.submit([&self.load]);
    }

    /// Set up the multigrid method for the [loaded](Self::load) matrix. The previous
    /// one still works while the matrix changes little.
    pub fn factorise(&self) {
        // one by one: a single long submission can exceed the time limit of a driver
        self.setup.iter().for_each(|list| self.submit([list]));
    }

    /// Solve the loaded system, `K x = b` before scaling, from the guess in `x`, until
    /// the scaled residual is below `rtol` times that of `b`. `expected` iterations
    /// are submitted before the first look at the residual. Without convergence `x`
    /// has the best result.
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &self,
        equations: &[f64],
        unknowns: &[f64],
        b: &[f64],
        x: &mut [f64],
        rtol: f64,
        max_iter: usize,
        expected: usize,
    ) -> Result<GmresStats> {
        let m = self.block;
        if b.len() != self.n || x.len() != self.n {
            return Err(Error::Gpu(format!("vector length must be {}", self.n)));
        }
        let scaled_b = b.iter().enumerate().map(|(i, b)| b * equations[i % m]);
        self.write(&self.vectors, self.b_at, scaled_b);
        let scaled_x = x.iter().enumerate().map(|(i, x)| x / unknowns[i % m]);
        self.write(&self.vectors, self.x_at, scaled_x);
        self.write(&self.scalars, 7, std::iter::once(rtol));
        self.submit([&self.begin]);
        let mut iterations = 0;
        // iterations to submit along with the restart, without waiting
        let mut batch = expected.max(1);
        let stats = loop {
            self.submit([&self.restart]);
            let mut done = 0;
            let status = loop {
                let end = (done + batch)
                    .min(RESTART)
                    .min(done + max_iter - iterations.min(max_iter));
                self.submit(&self.iterate[done..end]);
                done = end;
                let s = self.read(&self.scalars, 0, S_ARRAYS)?;
                if s[S_STATUS] != 0.0 || done >= RESTART || iterations + done >= max_iter {
                    break s;
                }
                batch = 2;
            };
            let columns = status[S_COLUMNS] as usize;
            let bnorm = status[S_BNORM2].sqrt().max(f64::MIN_POSITIVE);
            let state = |converged| GmresStats {
                iterations,
                rel_residual: status[S_BETA] / bnorm,
                converged,
            };
            if status[S_STATUS] == 1.0 && columns == 0 {
                break state(true); // the true residual decides, not its estimate
            }
            if !status[S_BETA].is_finite() || (status[S_STATUS] == 2.0 && columns == 0) {
                return Err(Error::Solver("GMRES on the GPU broke down".into()));
            }
            if iterations >= max_iter {
                break state(status[S_BETA] <= status[S_TARGET]);
            }
            iterations += columns;
            self.submit([&self.finish]);
            // after convergence the next restart most likely only confirms it
            batch = if status[S_STATUS] == 1.0 { 0 } else { 5 };
        };
        let result = self.read(&self.vectors, self.x_at, self.n)?;
        if !result.iter().all(|v| v.is_finite()) {
            return Err(Error::Solver("GMRES on the GPU broke down".into()));
        }
        (x.iter_mut().zip(&result).enumerate()).for_each(|(i, (x, r))| *x = r * unknowns[i % m]);
        Ok(stats)
    }
}

fn pipelines(
    ctx: &GpuContext,
    bgl: &wgpu::BindGroupLayout,
    block: usize,
    precision: Precision,
) -> Result<Vec<wgpu::ComputePipeline>> {
    let dev = &ctx.device;
    let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("gmres"),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    let real = match precision {
        Precision::F32 => "alias real = f32;\nconst EPSILON: real = 1.2e-7;\n",
        Precision::F64 => "enable wgpu_f64;\nalias real = f64;\nconst EPSILON: real = 2.3e-16;\n",
    };
    let src = format!(
        "{real}const M: u32 = {block}u;\nconst RESTART: u32 = {RESTART}u;\n\
         const S_ARRAYS: u32 = {S_ARRAYS}u;\n{SHADER}"
    );
    let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("gmres"),
        source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
    });
    let pipelines = KERNELS
        .map(|entry| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        })
        .to_vec();
    if let Some(err) = pollster::block_on(scope.pop()) {
        let info = pollster::block_on(module.get_compilation_info());
        let mut msg = format!("compiling GPU GMRES: {err}");
        for m in info.messages {
            let line = m.location.map_or(0, |l| l.line_number) as usize;
            let text = src.lines().nth(line.saturating_sub(1)).unwrap_or("");
            msg += &format!("\n  line {line}: {}\n    | {}", m.message, text.trim());
        }
        return Err(Error::Gpu(msg));
    }
    Ok(pipelines)
}
