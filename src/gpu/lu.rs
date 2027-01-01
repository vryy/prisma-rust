//! Direct solver on the GPU for 2-D meshes and other systems with a small bandwidth, for any
//! `K` that elimination without pivoting between nodes can solve: unsymmetric, and nearly
//! singular such as soil at failure, where iterative methods get stuck.
//!
//! The nodes are ordered breadth first from one end of the mesh. Each layer then couples only
//! to the one before and the one after, so the matrix is block tridiagonal with diagonal blocks
//! `D`, `L` below and `U` above them, and elimination goes from layer to layer:
//!
//! ```text
//! S_0 = D_0,   S_i = D_i - L_i S_(i-1)^-1 U_(i-1)
//! ```
//!
//! Only the inverses of the `S_i` are stored, as dense matrices; `L` and `U` are taken from
//! `K`. The memory is the sum of the squares of the layers, about `n` times their mean size,
//! and the work `n` times the square of it. In 3-D the layers are large: use multigrid.
//!
//! The host orders the nodes, once for a mesh. Everything else runs on the device, and the
//! matrix, the inverses and the vectors stay there. [`GpuLu::solve`] wraps the solution in
//! GMRES on the host with the residual in f64. In f64 that takes an iteration or two, in f32 a
//! few more.

use super::{
    GpuContext, Precision, alloc::explain, bytes_or_pad, check_storage_binding, split::Uploader,
};
use crate::error::{Error, Result};
use crate::ilu::reverse_cuthill_mckee;
use crate::memory::{MemSpace, MemoryReport};
use crate::solver::{CgStats, Preconditioner, gmres_with};
use crate::sparsity::{CsrMatrix, CsrPattern};

/// Unknowns that are eliminated at a time within a layer.
const PIVOTS: usize = 16;
/// Layers are joined up to this many unknowns.
const SMALL: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    /// Unknowns of the layer, the first one, and the place of its inverse.
    size: u32,
    first: u32,
    at: u32,
    /// The same for the layer that it is coupled to.
    other_size: u32,
    other_first: u32,
    /// Pivots: the first one in the layer, and how many.
    pivot: u32,
    pivots: u32,
    mode: u32,
}

const KERNELS: [&str; 8] = [
    "load", "couple", "pivot", "panels", "update", "forward", "backward", "multiply",
];

const SHADER: &str = r#"
struct Params {
    size: u32, first: u32, at: u32, other_size: u32, other_first: u32,
    pivot: u32, pivots: u32, mode: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
// for each unknown in the order of elimination its first entry in K and the end; for each
// entry of K its column in that order, and the entry on the other side of the diagonal
@group(0) @binding(1) var<storage, read> ia: array<u32>;
@group(0) @binding(2) var<storage, read> kk: array<real>;
@group(0) @binding(3) var<storage, read_write> inv: array<real>;
@group(0) @binding(4) var<storage, read_write> work: array<real>;
// solution, and a second vector
@group(0) @binding(5) var<storage, read_write> vv: array<real>;

const COLUMNS: u32 = 2u * N;
const OTHERS: u32 = COLUMNS + NNZ;
const ROWS_AT: u32 = 0u;
const COLS_AT: u32 = B * WIDEST;
const PIVOT_AT: u32 = 2u * B * WIDEST;
const COUPLED_AT: u32 = PIVOT_AT + B * B;

// S = D - L (S'^-1 U) with the layer before; its product with U is in `work`
@compute @workgroup_size(8, 8)
fn load(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p.size;
    if (g.x >= n || g.y >= n) { return; }
    let row = p.first + g.y;
    var sum = real(0.0);
    for (var t = ia[2u * row]; t < ia[2u * row + 1u]; t++) {
        let c = ia[COLUMNS + t];
        if (c == p.first + g.x) {
            sum += kk[t];
        } else if (c >= p.other_first && c < p.other_first + p.other_size) {
            sum -= kk[t] * work[COUPLED_AT + (c - p.other_first) * n + g.x];
        }
    }
    inv[p.at + g.y * n + g.x] = sum;
}

// S^-1 U with the layer after
@compute @workgroup_size(8, 8)
fn couple(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p.size;
    if (g.x >= p.other_size || g.y >= n) { return; }
    let column = p.other_first + g.x;
    var sum = real(0.0);
    for (var t = ia[2u * column]; t < ia[2u * column + 1u]; t++) {
        let c = ia[COLUMNS + t];
        if (c >= p.first && c < p.first + n) {
            sum += inv[p.at + g.y * n + c - p.first] * kk[ia[OTHERS + t]];
        }
    }
    work[COUPLED_AT + g.y * p.other_size + g.x] = sum;
}

// Inverse of the block on the diagonal, Gauss-Jordan with row pivoting
var<workgroup> m: array<real, 2u * B * B>;
@compute @workgroup_size(1)
fn pivot() {
    let b = p.pivots;
    let w = 2u * B;
    for (var i = 0u; i < b; i++) {
        for (var j = 0u; j < b; j++) {
            m[i * w + j] = inv[p.at + (p.pivot + i) * p.size + p.pivot + j];
            m[i * w + b + j] = real(0.0);
        }
        m[i * w + b + i] = real(1.0);
    }
    for (var c = 0u; c < b; c++) {
        var best = c;
        for (var i = c + 1u; i < b; i++) {
            if (abs(m[i * w + c]) > abs(m[best * w + c])) { best = i; }
        }
        let d = real(1.0) / m[best * w + c];
        for (var j = 0u; j < 2u * b; j++) {
            let v = m[best * w + j];
            m[best * w + j] = m[c * w + j];
            m[c * w + j] = v * d;
        }
        for (var i = 0u; i < b; i++) {
            let f = m[i * w + c];
            if (i == c) { continue; }
            for (var j = c; j < 2u * b; j++) { m[i * w + j] = m[i * w + j] - f * m[c * w + j]; }
        }
    }
    for (var i = 0u; i < b; i++) {
        for (var j = 0u; j < b; j++) { work[PIVOT_AT + i * B + j] = m[i * w + b + j]; }
    }
}

// The rows of the pivots times that inverse, and a copy of their columns
@compute @workgroup_size(64)
fn panels(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p.size;
    if (g.x >= n) { return; }
    for (var i = 0u; i < p.pivots; i++) {
        var sum = real(0.0);
        for (var q = 0u; q < p.pivots; q++) {
            sum += work[PIVOT_AT + i * B + q] * inv[p.at + (p.pivot + q) * n + g.x];
        }
        work[ROWS_AT + i * WIDEST + g.x] = sum;
        work[COLS_AT + g.x * B + i] = inv[p.at + g.x * n + p.pivot + i];
    }
}

@compute @workgroup_size(8, 8)
fn update(@builtin(global_invocation_id) g: vec3<u32>) {
    let n = p.size;
    if (g.x >= n || g.y >= n) { return; }
    let at = p.at + g.y * n + g.x;
    let pivot_row = g.y >= p.pivot && g.y < p.pivot + p.pivots;
    let pivot_column = g.x >= p.pivot && g.x < p.pivot + p.pivots;
    if (pivot_row && pivot_column) {
        inv[at] = work[PIVOT_AT + (g.y - p.pivot) * B + g.x - p.pivot];
        return;
    }
    if (pivot_row) {
        inv[at] = work[ROWS_AT + (g.y - p.pivot) * WIDEST + g.x];
        return;
    }
    var sum = real(0.0);
    if (!pivot_column) { sum = inv[at]; }
    for (var q = 0u; q < p.pivots; q++) {
        let c = work[COLS_AT + g.y * B + q];
        if (pivot_column) {
            sum -= c * work[PIVOT_AT + q * B + g.x - p.pivot];
        } else {
            sum -= c * work[ROWS_AT + q * WIDEST + g.x];
        }
    }
    inv[at] = sum;
}

// b - L x
@compute @workgroup_size(64)
fn forward(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.size) { return; }
    let row = p.first + g.x;
    var sum = vv[row];
    for (var t = ia[2u * row]; t < ia[2u * row + 1u]; t++) {
        let c = ia[COLUMNS + t];
        if (c < p.first) { sum -= kk[t] * vv[c]; }
    }
    vv[N + row] = sum;
}

// U x
@compute @workgroup_size(64)
fn backward(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.size) { return; }
    let row = p.first + g.x;
    var sum = real(0.0);
    for (var t = ia[2u * row]; t < ia[2u * row + 1u]; t++) {
        let c = ia[COLUMNS + t];
        if (c >= p.first + p.size) { sum += kk[t] * vv[c]; }
    }
    vv[N + row] = sum;
}

// x = S^-1 v (mode 0) or x -= S^-1 v (mode 1), where v is the second vector
@compute @workgroup_size(64)
fn multiply(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.size) { return; }
    var sum = real(0.0);
    for (var j = 0u; j < p.size; j++) {
        sum += inv[p.at + g.x * p.size + j] * vv[N + p.first + j];
    }
    let row = p.first + g.x;
    if (p.mode == 0u) { vv[row] = sum; } else { vv[row] = vv[row] - sum; }
}
"#;

#[derive(Clone, Copy)]
struct Cmd {
    kernel: usize,
    offset: u32,
    groups: [u32; 2],
}

/// See the [module docs](self).
pub struct GpuLu<'c> {
    ctx: &'c GpuContext,
    precision: Precision,
    /// Unknown at each position of the elimination.
    order: Vec<u32>,
    nnz: usize,
    layers: usize,
    widest: usize,
    matrix: wgpu::Buffer,
    vectors: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipelines: Vec<wgpu::ComputePipeline>,
    /// For each layer, submitted one by one because they take long.
    factorise: Vec<Vec<Cmd>>,
    substitute: Vec<Cmd>,
    report: MemoryReport,
}

/// Breadth-first order of the nodes, and the end of each layer. A layer couples only to the
/// next one.
fn layers(pattern: &CsrPattern, block: usize) -> (Vec<u32>, Vec<usize>) {
    let n = pattern.nrows / block;
    let neighbours = |i: usize| -> Vec<u32> {
        let (a, b) = (pattern.row_ptr[i * block], pattern.row_ptr[i * block + 1]);
        let row = pattern.col_idx[a as usize..b as usize].iter();
        row.step_by(block).map(|c| c / block as u32).collect()
    };
    let mut order = reverse_cuthill_mckee(n, &neighbours);
    order.reverse();
    let mut position = vec![0; n];
    for (k, &i) in order.iter().enumerate() {
        position[i as usize] = k;
    }
    let mut ends = Vec::new();
    // end of the nodes that are coupled to one before `next`
    let (mut start, mut next, mut reach) = (0, 0, 1);
    while start < n {
        let mut end = reach.max(start + 1);
        loop {
            while next < end {
                let far = neighbours(order[next] as usize).into_iter();
                reach = far.fold(reach, |r, j| r.max(position[j as usize] + 1));
                next += 1;
            }
            let joined = reach.max(end + 1).min(n);
            if joined == end || (joined - start) * block > SMALL {
                break;
            }
            end = joined;
        }
        ends.push(end);
        start = end;
    }
    (order, ends)
}

impl<'c> GpuLu<'c> {
    /// For matrices with the given pattern, which consists of dense blocks of `block` rows and
    /// columns and is symmetric, like that of [`CsrPattern::from_mesh`] with as many dofs per
    /// node. Fails if the inverses do not fit in the memory of the device or in one buffer.
    pub fn new(
        ctx: &'c GpuContext,
        pattern: &CsrPattern,
        block: usize,
        precision: Precision,
    ) -> Result<Self> {
        if precision == Precision::F64 && !ctx.supports_f64() {
            return Err(Error::Gpu(format!(
                "{} does not support SHADER_F64",
                ctx.describe()
            )));
        }
        let (n, nnz) = (pattern.nrows, pattern.nnz());
        let (nodes, ends) = layers(pattern, block);
        let order: Vec<u32> = (nodes.iter())
            .flat_map(|&i| (0..block as u32).map(move |c| i * block as u32 + c))
            .collect();
        let mut position = vec![0u32; n];
        for (k, &d) in order.iter().enumerate() {
            position[d as usize] = k as u32;
        }

        // ---- index arena ----
        let row = |d: usize| pattern.row_ptr[d] as usize..pattern.row_ptr[d + 1] as usize;
        let mut index = Vec::with_capacity(2 * (n + nnz));
        for &d in &order {
            let r = row(d as usize);
            index.extend([r.start as u32, r.end as u32]);
        }
        index.extend(pattern.col_idx.iter().map(|&c| position[c as usize]));
        for i in 0..n {
            for &c in &pattern.col_idx[row(i)] {
                let other = (pattern.find(c as usize, i))
                    .ok_or_else(|| Error::Solver("the pattern of K is not symmetric".into()))?;
                index.push(other as u32);
            }
        }

        // ---- commands ----
        let limits = ctx.device.limits();
        let align = limits.min_uniform_buffer_offset_alignment as usize;
        let stride = std::mem::size_of::<Params>().next_multiple_of(align);
        let mut uniforms: Vec<u8> = Vec::new();
        let mut command = |kernel: &str, p: Params, groups: [usize; 2]| {
            let offset = uniforms.len() as u32;
            uniforms.extend_from_slice(bytemuck::bytes_of(&p));
            uniforms.resize(offset as usize + stride, 0);
            let kernel = KERNELS.iter().position(|k| *k == kernel);
            Cmd {
                kernel: kernel.expect("a kernel"),
                offset,
                groups: groups.map(|g| g as u32),
            }
        };
        // size, first unknown and place of the inverse
        let mut blocks: Vec<[usize; 3]> = Vec::new();
        let mut inverses = 0;
        for (k, end) in ends.iter().enumerate() {
            let first = if k == 0 { 0 } else { ends[k - 1] * block };
            let size = end * block - first;
            blocks.push([size, first, inverses]);
            inverses += size * size;
        }
        let widest = blocks.iter().map(|b| b[0]).max().unwrap_or(0);
        let coupled = blocks.windows(2).map(|w| w[0][0] * w[1][0]).max();
        let params = |k: usize, other: Option<usize>| {
            let [size, first, at] = blocks[k].map(|v| v as u32);
            let [other_size, other_first, _] =
                other.map_or([0; 3], |o| blocks[o].map(|v| v as u32));
            Params {
                size,
                first,
                at,
                other_size,
                other_first,
                ..Default::default()
            }
        };
        let mut factorise = Vec::new();
        for (k, &[size, ..]) in blocks.iter().enumerate() {
            let square = [size.div_ceil(8); 2];
            let mut list = vec![command("load", params(k, k.checked_sub(1)), square)];
            for pivot in (0..size).step_by(PIVOTS) {
                let p = Params {
                    pivot: pivot as u32,
                    pivots: PIVOTS.min(size - pivot) as u32,
                    ..params(k, None)
                };
                list.push(command("pivot", p, [1, 1]));
                list.push(command("panels", p, [size.div_ceil(64), 1]));
                list.push(command("update", p, square));
            }
            if let Some(next) = blocks.get(k + 1) {
                let groups = [next[0].div_ceil(8), size.div_ceil(8)];
                list.push(command("couple", params(k, Some(k + 1)), groups));
            }
            factorise.push(list);
        }
        let mut substitute = Vec::new();
        for k in 0..blocks.len() {
            let groups = [blocks[k][0].div_ceil(64), 1];
            substitute.push(command("forward", params(k, None), groups));
            substitute.push(command("multiply", params(k, None), groups));
        }
        for k in (0..blocks.len().saturating_sub(1)).rev() {
            let groups = [blocks[k][0].div_ceil(64), 1];
            substitute.push(command("backward", params(k, None), groups));
            let p = Params {
                mode: 1,
                ..params(k, None)
            };
            substitute.push(command("multiply", p, groups));
        }

        // ---- buffers ----
        let pb = precision.bytes();
        let work = 2 * PIVOTS * widest + PIVOTS * PIVOTS + coupled.unwrap_or(0);
        let parts = [
            ("LU index arena", index.len() * 4),
            ("K", nnz * pb),
            ("LU inverses of the layers", inverses * pb),
            ("LU work space", work * pb),
            ("LU vectors", 2 * n * pb),
        ];
        for (name, bytes) in parts {
            check_storage_binding(&limits, name, bytes)?;
        }
        let need = parts.map(|(name, bytes)| (name, bytes as u64));
        let usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let buffers = || -> Result<_> {
            let buffer = |k: usize| ctx.storage(need[k].0, need[k].1.max(16));
            let all = [buffer(0)?, buffer(1)?, buffer(2)?, buffer(3)?, buffer(4)?];
            let bytes = bytes_or_pad(&index);
            Uploader::new(ctx).write(&all[0], bytes.len() / 4, 4, |r| {
                bytes[4 * r.start..4 * r.end].to_vec()
            })?;
            let size = uniforms.len().max(stride) as u64;
            let uniform = ctx.buffer("LU dispatch table", size, usage)?;
            ctx.write(&uniform, 0, &uniforms)?;
            Ok((all, uniform))
        };
        let (storage, uniform) = explain(buffers(), "The direct solver", &need)?;

        let constants = [
            ("N", n),
            ("NNZ", nnz),
            ("B", PIVOTS),
            ("WIDEST", widest.max(1)),
        ];
        let (bind_group, pipelines) = pipelines(ctx, &storage, &uniform, &constants, precision)?;
        let mut report = MemoryReport::new(format!("GPU direct solver ({precision:?})"));
        for (name, bytes) in parts {
            report.add(name, MemSpace::Device, bytes, "");
        }
        report.add("LU dispatch table", MemSpace::Device, uniforms.len(), "");
        let [_, matrix, _, _, vectors] = storage;
        Ok(Self {
            ctx,
            precision,
            order,
            nnz,
            layers: blocks.len(),
            widest,
            matrix,
            vectors,
            bind_group,
            pipelines,
            factorise,
            substitute,
            report,
        })
    }

    /// Number of layers, and unknowns in the largest one.
    pub fn layers(&self) -> (usize, usize) {
        (self.layers, self.widest)
    }
    /// Device memory.
    pub fn memory_report(&self) -> &MemoryReport {
        &self.report
    }

    fn submit(&self, list: &[Cmd]) {
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lu"),
                timestamp_writes: None,
            });
            for c in list {
                pass.set_pipeline(&self.pipelines[c.kernel]);
                pass.set_bind_group(0, &self.bind_group, &[c.offset]);
                pass.dispatch_workgroups(c.groups[0], c.groups[1], 1);
            }
        }
        self.ctx.queue.submit([enc.finish()]);
    }

    /// Copies `k` to the device and eliminates. A singular matrix shows only in the solution,
    /// which is then not finite.
    pub fn factorise(&self, k: &CsrMatrix) -> Result<()> {
        if k.nrows() != self.order.len() || k.values.len() != self.nnz {
            return Err(Error::Gpu("the direct solver is for another matrix".into()));
        }
        let pb = self.precision.bytes();
        Uploader::new(self.ctx).write(&self.matrix, self.nnz, pb, |r| {
            self.precision.encode(k.values[r].iter().copied())
        })?;
        self.factorise.iter().for_each(|list| self.submit(list));
        Ok(())
    }

    /// Forward and backward substitution, in the precision of the device, with the last
    /// [factorised](Self::factorise) matrix.
    pub fn substitute(&self, b: &[f64], x: &mut [f64]) -> Result<()> {
        let n = self.order.len();
        if b.len() != n || x.len() != n {
            return Err(Error::Gpu(format!("vector length must be {n}")));
        }
        let bytes = (self.precision).encode(self.order.iter().map(|&d| b[d as usize]));
        self.ctx.write(&self.vectors, 0, &bytes)?;
        self.submit(&self.substitute);
        let size = (n * self.precision.bytes()) as u64;
        let raw = self.ctx.read_buffer(&self.vectors, 0, size)?;
        for (&d, v) in self.order.iter().zip(self.precision.decode(&raw)) {
            x[d as usize] = v;
        }
        Ok(())
    }

    /// Solves `k x = b` from scratch, to the relative residual `rtol` in f64. Fails if that is
    /// not reached in `max_iter` iterations of GMRES.
    pub fn solve(
        &self,
        k: &CsrMatrix,
        b: &[f64],
        x: &mut [f64],
        rtol: f64,
        max_iter: usize,
    ) -> Result<CgStats> {
        self.factorise(k)?;
        let mut factors = Factors {
            lu: self,
            error: None,
        };
        let stats = gmres_with(k, b, x, &mut factors, rtol, max_iter);
        // that of the device says more than what follows from it
        factors.error.map_or(stats, Err)
    }
}

struct Factors<'a, 'c> {
    lu: &'a GpuLu<'c>,
    error: Option<Error>,
}

impl Preconditioner for Factors<'_, '_> {
    fn apply(&mut self, r: &[f64], z: &mut [f64]) {
        if let Err(e) = self.lu.substitute(r, z) {
            z.fill(f64::NAN);
            self.error = Some(e);
        }
    }
}

fn pipelines(
    ctx: &GpuContext,
    storage: &[wgpu::Buffer],
    uniform: &wgpu::Buffer,
    constants: &[(&str, usize)],
    precision: Precision,
) -> Result<(wgpu::BindGroup, Vec<wgpu::ComputePipeline>)> {
    let dev = &ctx.device;
    let size = std::num::NonZeroU64::new(std::mem::size_of::<Params>() as u64);
    let entries: Vec<_> = (0..=storage.len() as u32)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match binding {
                    0 => wgpu::BufferBindingType::Uniform,
                    b => wgpu::BufferBindingType::Storage { read_only: b < 3 },
                },
                has_dynamic_offset: binding == 0,
                min_binding_size: if binding == 0 { size } else { None },
            },
            count: None,
        })
        .collect();
    let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lu"),
        entries: &entries,
    });
    let mut resources = vec![wgpu::BindGroupEntry {
        binding: 0,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: uniform,
            offset: 0,
            size,
        }),
    }];
    resources.extend(
        (storage.iter().enumerate()).map(|(k, b)| wgpu::BindGroupEntry {
            binding: k as u32 + 1,
            resource: b.as_entire_binding(),
        }),
    );
    let bind_group = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lu"),
        layout: &bgl,
        entries: &resources,
    });
    let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("lu"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let mut src = match precision {
        Precision::F32 => "alias real = f32;\n".to_string(),
        Precision::F64 => "enable wgpu_f64;\nalias real = f64;\n".to_string(),
    };
    for (name, value) in constants {
        src += &format!("const {name}: u32 = {value}u;\n");
    }
    src += SHADER;
    let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lu"),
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
        return Err(Error::Gpu(format!(
            "compiling the GPU direct solver: {err}"
        )));
    }
    Ok((bind_group, pipelines))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GlobalData;
    use crate::elements::Shape;
    use crate::mesh_gen::box_mesh;

    /// Every unknown is in one layer, and coupled to no others than its neighbours.
    #[test]
    fn layers_couple_to_their_neighbours_only() {
        for (shape, n) in [
            (Shape::Q8, [9, 4, 0]),
            (Shape::T15, [5, 7, 0]),
            (Shape::Q4, [1, 1, 0]),
        ] {
            let (mut coords, mut conn) = box_mesh(shape, n, [1.0; 3]);
            // and a second body
            let nodes = coords.len() as u32 / 2;
            conn.extend(conn.clone().iter().map(|i| i + nodes));
            coords.extend(coords.clone());
            let mut data = GlobalData::new(2, 2, coords).unwrap();
            data.add_block("b", shape.num_nodes(), &conn, &[]).unwrap();
            let pattern = CsrPattern::from_mesh(&data);
            let (order, ends) = layers(&pattern, 2);
            let mut sorted = order.clone();
            sorted.sort_unstable();
            assert!(sorted.iter().enumerate().all(|(i, &j)| i as u32 == j));
            assert_eq!(*ends.last().unwrap(), data.num_nodes());
            assert!(ends.is_sorted_by(|a, b| a < b));
            let layer = |node: u32| {
                let k = order.iter().position(|&i| i == node).unwrap();
                ends.partition_point(|&e| e <= k)
            };
            let layer: Vec<usize> = (0..data.num_nodes() as u32).map(layer).collect();
            for i in 0..pattern.nrows {
                for t in pattern.row_ptr[i]..pattern.row_ptr[i + 1] {
                    let j = pattern.col_idx[t as usize] as usize;
                    assert!(layer[i / 2].abs_diff(layer[j / 2]) <= 1, "{shape:?}");
                }
            }
        }
    }
}
