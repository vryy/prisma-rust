//! Vendor-neutral GPU assembly on top of `wgpu` (Vulkan, Metal, DX12, GL/ES,
//! WebGPU). Kernels are WGSL compute shaders.
//!
//! Precision: host fields are always `f64`. On the device, kernels are written
//! against the generated scalar alias `real`, which is `f32` by default (runs
//! everywhere) or `f64` with [`Precision::F64`] on adapters exposing
//! `SHADER_F64` (most desktop Vulkan / DX12 GPUs; not Metal or WebGPU).

mod alloc;
pub mod codegen;
pub mod gmres;
pub mod lu;
pub mod matrix_free;
pub mod solver;
mod split;

pub use gmres::{GmresStats, GpuGmres};
pub use lu::GpuLu;
pub use matrix_free::{FreePreconditioner, GpuMatrixFree};
pub use solver::{GpuCgStats, GpuMinres, GpuPcg, GpuPreconditioner, GpuSolveStats};

use crate::coloring::ColorPlan;
use crate::constitutive::COMMIT_STATE;
use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::{ElementOutput, Stage};
use crate::memory::{MemSpace, MemoryReport};
use crate::plugin::PluginManager;
use crate::sparsity::{CsrMatrix, CsrPattern};
use alloc::{Matrices as MatrixRegistry, Matrix, MatrixState, MatrixUser, SharedMatrix, explain};
use codegen::{FieldArenaLayout, IndexArenaLayout, Matrices, WORKGROUP_SIZE};
use split::{Split, SplitBuffer, Uploader, check_buffer_count, max_binding};
use std::sync::atomic::{AtomicU64, Ordering};

/// Elements that the host evaluates before it sends their values to the device.
const HOST_CHUNK: usize = 4096;

/// Fields that hold what the host computes for the kernels, see
/// [`HostPoints`](crate::kernel::HostPoints). Fails if a kernel does not work on the GPU.
fn device_fields(data: &GlobalData, plugins: &PluginManager) -> Result<Vec<FieldSpec>> {
    let mut fields: Vec<FieldSpec> = Vec::new();
    for name in data.blocks.iter().flat_map(|b| &b.kernels) {
        let kernel = plugins.kernel(name)?;
        if !kernel.on_device() && kernel.stage() != COMMIT_STATE {
            return Err(Error::Gpu(format!("kernel '{name}' runs on the CPU only")));
        }
        if let Some(host) = kernel.host_points() {
            let field = host.field();
            if !fields.iter().any(|f| f.name == field.name) {
                fields.push(field);
            }
        }
    }
    Ok(fields)
}

/// Device floating-point type used for fields, `K` and `R`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Precision {
    #[default]
    F32,
    F64,
}

impl Precision {
    fn bytes(self) -> usize {
        match self {
            Precision::F32 => 4,
            Precision::F64 => 8,
        }
    }
    fn encode(self, v: impl Iterator<Item = f64>) -> Vec<u8> {
        let mut out: Vec<u8> = match self {
            Precision::F32 => v.flat_map(|x| (x as f32).to_ne_bytes()).collect(),
            Precision::F64 => v.flat_map(|x| x.to_ne_bytes()).collect(),
        };
        if out.is_empty() {
            out.resize(4, 0);
        }
        out
    }
    fn decode(self, b: &[u8]) -> Vec<f64> {
        match self {
            Precision::F32 => b
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes(c.try_into().unwrap()) as f64)
                .collect(),
            Precision::F64 => b
                .chunks_exact(8)
                .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
                .collect(),
        }
    }
}

/// Adapter, device and queue.
pub struct GpuContext {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Of the assemblers, which can be freed if the memory is full.
    matrices: MatrixRegistry,
    /// Bytes that all buffers together may have.
    memory_limit: u64,
}

impl GpuContext {
    /// Pick the best available adapter on any backend. Honours the `WGPU_BACKEND`
    /// (e.g. `vulkan`, `metal`, `dx12`, `gl`) and `WGPU_ADAPTER_NAME` env vars.
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    /// As [`new`](Self::new), but as if the device could bind at most `bytes` of
    /// a buffer, like one with a lower limit. Larger arrays are split.
    pub fn with_max_binding(bytes: u64) -> Result<Self> {
        pollster::block_on(Self::create(bytes))
    }

    /// As [`new`](Self::new), but as if the device had only `bytes` of memory for
    /// buffers. Without effect on backends that do not tell how much is in use (all but
    /// Vulkan and DirectX 12).
    pub fn with_memory_limit(bytes: u64) -> Result<Self> {
        let mut ctx = Self::new()?;
        ctx.memory_limit = bytes;
        Ok(ctx)
    }

    pub async fn new_async() -> Result<Self> {
        Self::create(u64::MAX).await
    }

    async fn create(max_binding: u64) -> Result<Self> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| Error::Gpu(format!("no GPU adapter: {e}")))?;
        let mut limits = adapter.limits(); // big meshes need large storage buffers
        limits.max_storage_buffer_binding_size =
            limits.max_storage_buffer_binding_size.min(max_binding);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("prisma"),
                required_limits: limits,
                required_features: adapter.features() & wgpu::Features::SHADER_F64,
                ..Default::default()
            })
            .await
            .map_err(|e| Error::Gpu(format!("request_device: {e}")))?;
        Ok(Self {
            adapter,
            device,
            queue,
            matrices: MatrixRegistry::default(),
            memory_limit: u64::MAX,
        })
    }

    /// Whether [`Precision::F64`] kernels can run on this device.
    pub fn supports_f64(&self) -> bool {
        self.device.features().contains(wgpu::Features::SHADER_F64)
    }

    pub fn describe(&self) -> String {
        let i = self.adapter.get_info();
        format!("{} ({:?}, {:?})", i.name, i.backend, i.device_type)
    }

    fn read_buffer(&self, src: &wgpu::Buffer, offset: u64, size: u64) -> Result<Vec<u8>> {
        if size == 0 {
            return Ok(Vec::new());
        }
        let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let staging = self.buffer("the readback buffer", size, usage)?;
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, offset, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Gpu(format!("poll: {e}")))?;
        rx.recv()
            .map_err(|e| Error::Gpu(e.to_string()))?
            .map_err(|e| {
                // wgpu gives up the device if the driver needs memory and there is none
                Error::Gpu(format!("reading a buffer: {e}; the GPU memory may be full"))
            })?;
        let out = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| Error::Gpu(format!("{e:?}")))?;
            view.to_vec()
        };
        staging.unmap();
        Ok(out)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct DispatchInfo {
    first: u32,
    count: u32,
    threads_x: u32,
    /// Of products: ignore the entries of fixed dofs; offsets of the vector and the product.
    only_free: u32,
    x: u32,
    y: u32,
    _pad: [u32; 2],
}

struct DispatchCmd {
    pipeline: usize,
    stage: Stage,
    uniform_offset: u32,
    groups: (u32, u32),
}

/// The device's copy of `K` in a [`GpuAssembler`], for a solver to use in place of a
/// second one, see [`GpuPcg::sharing`].
#[derive(Clone)]
pub struct StiffnessBuffer {
    matrix: SharedMatrix,
    precision: Precision,
}

impl StiffnessBuffer {
    /// The buffers for a matrix with `len` entries. `None` if that is not the size of `K`, or
    /// if `K` was freed. While the user exists, `K` is not freed.
    fn take(&self, len: usize) -> Option<(SplitBuffer, MatrixUser)> {
        let mut state = self.matrix.lock().unwrap();
        let matrix = state.matrix.as_ref()?;
        if matrix.k.split.len() != len {
            return None;
        }
        let taken = (matrix.k.clone(), matrix.user.clone());
        // the scatter map may be
        state.fresh = false;
        Some(taken)
    }
}

/// Owns device copies of the global data and runs element kernels.
pub struct GpuAssembler<'c> {
    ctx: &'c GpuContext,
    precision: Precision,
    pattern: CsrPattern,
    fields: FieldArenaLayout,
    host_micros: AtomicU64,
    num_dofs: usize,
    /// No `K`, no sparsity pattern and no scatter map.
    matrix_free: bool,
    field_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    uniform_buf: wgpu::Buffer,
    r_buf: wgpu::Buffer,
    /// Scatter map and `K`, which are freed if another buffer needs the memory.
    matrix: SharedMatrix,
    map_split: Split,
    k_split: Split,
    layout: wgpu::BindGroupLayout,
    /// For the scatter map, if it has to be built again.
    connectivity: Connectivity,
    pipelines: Vec<wgpu::ComputePipeline>,
    init_r: DispatchCmd,
    cmds: Vec<DispatchCmd>,
    /// Ranges of the color list for each block.
    colors: Vec<Vec<std::ops::Range<usize>>>,
    /// Number of colors used per block (diagnostics).
    pub colors_per_block: Vec<usize>,
    sizes: DeviceSizes,
}

struct Connectivity {
    elem_ptr: Vec<u32>,
    nodes: Vec<u32>,
    ndof_per_node: usize,
}

/// Byte sizes of the device buffers (recorded at construction).
#[derive(Clone, Copy, Debug)]
struct DeviceSizes {
    index: u64,
    index_layout: IndexArenaLayout,
    map: u64,
    field: u64,
    k: u64,
    r: u64,
    uniform: u64,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Error if a storage buffer of `bytes` would exceed the device's binding or
/// buffer-size limit.
pub(crate) fn check_storage_binding(limits: &wgpu::Limits, what: &str, bytes: usize) -> Result<()> {
    let max = max_binding(limits);
    if bytes as u64 > max {
        return Err(Error::Gpu(format!(
            "{what} needs {bytes} bytes, above this device's storage buffer limit of {max} bytes; \
             use a smaller mesh or split it across several assemblers"
        )));
    }
    Ok(())
}

/// Pipeline of an element kernel; an error names the line in the generated source.
fn compile(
    ctx: &GpuContext,
    layout: &wgpu::PipelineLayout,
    name: &str,
    src: &str,
) -> Result<wgpu::ComputePipeline> {
    let dev = &ctx.device;
    let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let pipeline = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: Some(layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(err) = pollster::block_on(scope.pop()) {
        let info = pollster::block_on(module.get_compilation_info());
        let mut msg = format!("compiling kernel '{name}': {err}");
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
    Ok(pipeline)
}

/// Non-empty byte view (zero-sized storage buffers are invalid).
fn bytes_or_pad<T: bytemuck::Pod>(v: &[T]) -> Vec<u8> {
    let mut b = bytemuck::cast_slice(v).to_vec();
    if b.is_empty() {
        b.resize(4, 0);
    }
    b
}

impl<'c> GpuAssembler<'c> {
    /// Build sparsity, coloring and scatter maps, upload all global data and
    /// compile one pipeline per element kernel used by the mesh.
    pub fn new(ctx: &'c GpuContext, data: &GlobalData, plugins: &PluginManager) -> Result<Self> {
        Self::with_precision(ctx, data, plugins, Precision::F32)
    }

    /// As [`new`](Self::new) with an explicit device precision.
    pub fn with_precision(
        ctx: &'c GpuContext,
        data: &GlobalData,
        plugins: &PluginManager,
        precision: Precision,
    ) -> Result<Self> {
        Self::build(ctx, data, plugins, precision, false)
    }

    /// For [`GpuMatrixFree`]: assembles only `R`, and has no memory for `K`, its pattern
    /// and the scatter map. [`download_stiffness`](Self::download_stiffness) is an error.
    pub fn matrix_free(
        ctx: &'c GpuContext,
        data: &GlobalData,
        plugins: &PluginManager,
        precision: Precision,
    ) -> Result<Self> {
        Self::build(ctx, data, plugins, precision, true)
    }

    fn build(
        ctx: &'c GpuContext,
        data: &GlobalData,
        plugins: &PluginManager,
        precision: Precision,
        matrix_free: bool,
    ) -> Result<Self> {
        if precision == Precision::F64 && !ctx.supports_f64() {
            return Err(Error::Gpu(format!(
                "{} does not support SHADER_F64",
                ctx.describe()
            )));
        }
        let dev = &ctx.device;
        let block = |e| data.element_nodes(e).len() * (data.element_nodes(e).len() + 1);
        let entries: usize = (0..data.num_elements()).map(block).sum();
        if !matrix_free && entries > u32::MAX as usize {
            return Err(Error::Gpu(format!(
                "the scatter map has {entries} entries, above the storage buffer limit of u32 \
                 indices; use a smaller mesh or split it across several assemblers"
            )));
        }
        let (pattern, (map_ptr, scatter)) = match matrix_free {
            true => (CsrPattern::default(), Default::default()),
            false => {
                let pattern = CsrPattern::from_mesh(data);
                let map = pattern.scatter_map(data);
                (pattern, map)
            }
        };
        let colors = ColorPlan::build(data);

        // ---- u32 index arena ----
        let mut index: Vec<u32> = Vec::new();
        let elem_ptr = index.len();
        index.extend_from_slice(&data.elem_ptr);
        let conn = index.len();
        index.extend_from_slice(&data.connectivity);
        let color = index.len();
        index.extend_from_slice(&colors.elems);
        let mp = index.len();
        index.extend_from_slice(&map_ptr);
        let idx = IndexArenaLayout {
            elem_ptr,
            conn,
            color,
            map_ptr: mp,
            total: index.len(),
        };

        let fields = FieldArenaLayout::new(data, &device_fields(data, plugins)?);
        let limits = dev.limits();
        let map_split = Split::new(&limits, scatter.len(), 4);
        let k_split = Split::new(&limits, pattern.nnz(), precision.bytes());
        let matrices = match matrix_free {
            true => Matrices::Ignore,
            false => Matrices::Assemble,
        };
        let prelude = codegen::prelude(
            data, &fields, &idx, &map_split, &k_split, precision, matrices,
        )?;

        // Mobile GPUs often allow only ~128 MiB per storage binding; fail with a
        // clear error instead of a wgpu validation panic.
        let field_bytes = Self::pack_fields(data, precision);
        check_storage_binding(&limits, "index arena", index.len() * 4)?;
        let field_size = fields.total * precision.bytes();
        check_storage_binding(&limits, "field arena", field_size)?;
        check_storage_binding(&limits, "residual", data.num_dofs() * precision.bytes())?;
        let buffers = 3 + map_split.parts() + k_split.parts();
        check_buffer_count(&limits, "the assembler", buffers)?;

        let r_bytes = data.num_dofs() * precision.bytes();
        let need = [
            ("scatter map", map_split.bytes()),
            ("K", k_split.bytes()),
            (
                "mesh, fields and R",
                (4 * index.len() + field_size + r_bytes) as u64,
            ),
        ];
        let mk = |label, bytes: usize| ctx.storage(label, bytes.max(precision.bytes()) as u64);
        let small = || -> Result<_> {
            let index_buf = mk("the mesh", index.len() * 4)?;
            let field_buf = mk("the fields", field_size)?;
            let r_buf = mk("the residual", r_bytes)?;
            let mut up = Uploader::new(ctx);
            up.write(&index_buf, index.len(), 4, |r| {
                bytemuck::cast_slice(&index[r]).to_vec()
            })?;
            up.write(&field_buf, field_bytes.len() / 4, 4, |r| {
                field_bytes[4 * r.start..4 * r.end].to_vec()
            })?;
            Ok((index_buf, field_buf, r_buf))
        };
        let (index_buf, field_buf, r_buf) = explain(small(), "The assembly", &need)?;
        drop((index, field_bytes));

        // ---- dispatch table (one uniform slot per dispatch, dynamic offsets) ----
        let align = ctx
            .device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(16);
        let max_groups = ctx.device.limits().max_compute_workgroups_per_dimension;
        let mut uniforms: Vec<u8> = Vec::new();
        let mut push_dispatch = |first: usize, count: usize| -> (u32, (u32, u32)) {
            let groups = (count as u32).div_ceil(WORKGROUP_SIZE).max(1);
            let gx = groups.min(max_groups);
            let gy = groups.div_ceil(gx);
            let info = DispatchInfo {
                first: first as u32,
                count: count as u32,
                threads_x: gx * WORKGROUP_SIZE,
                ..Default::default()
            };
            let off = uniforms.len() as u32;
            uniforms.extend_from_slice(bytemuck::bytes_of(&info));
            uniforms.resize(uniforms.len().next_multiple_of(align as usize), 0);
            (off, (gx, gy))
        };

        let (off, groups) = push_dispatch(0, data.num_dofs());
        let init_r = DispatchCmd {
            pipeline: 0,
            stage: Stage::Assemble,
            uniform_offset: off,
            groups,
        };

        let mut shaders = vec![(
            "init_residual".to_string(),
            codegen::init_residual_shader(&prelude),
        )];
        let mut cmds = Vec::new();
        for (b, block) in data.blocks.iter().enumerate() {
            for kname in &block.kernels {
                let kernel = plugins.kernel(kname)?;
                if !kernel.on_device() {
                    continue; // see `device_fields` and `commit`
                }
                let pipeline = match shaders.iter().position(|(n, _)| n == kname) {
                    Some(p) => p,
                    None => {
                        shaders.push((
                            kname.clone(),
                            codegen::element_shader(&prelude, &kernel.wgsl()),
                        ));
                        shaders.len() - 1
                    }
                };
                for r in &colors.per_block[b] {
                    let (uniform_offset, groups) = push_dispatch(r.start, r.len());
                    cmds.push(DispatchCmd {
                        pipeline,
                        stage: kernel.stage(),
                        uniform_offset,
                        groups,
                    });
                }
            }
        }
        let usage = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let uniform_buf = ctx.buffer("the dispatch table", uniforms.len() as u64, usage)?;
        ctx.write(&uniform_buf, 0, &uniforms)?;

        // ---- layout, pipelines ----
        let mut layout_entries = vec![
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<DispatchInfo>() as u64
                    ),
                },
                count: None,
            },
            storage_entry(1, true),
            storage_entry(3, false),
            storage_entry(5, false),
        ];
        map_split.layout(
            codegen::MAP_BINDING,
            codegen::FURTHER_BINDINGS,
            false,
            &mut layout_entries,
        );
        let further = codegen::further_k(&map_split);
        k_split.layout(codegen::K_BINDING, further, true, &mut layout_entries);
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prisma"),
            entries: &layout_entries,
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prisma"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let mut pipelines = Vec::with_capacity(shaders.len());
        for (name, src) in &shaders {
            pipelines.push(compile(ctx, &layout, name, src)?);
        }

        let sizes = DeviceSizes {
            index: index_buf.size(),
            index_layout: idx,
            map: map_split.bytes(),
            field: field_buf.size(),
            k: k_split.bytes(),
            r: r_buf.size(),
            uniform: uniform_buf.size(),
        };
        let asm = Self {
            ctx,
            precision,
            pattern,
            sizes,
            fields,
            host_micros: AtomicU64::new(0),
            num_dofs: data.num_dofs(),
            matrix_free,
            field_buf,
            index_buf,
            uniform_buf,
            r_buf,
            matrix: SharedMatrix::default(),
            map_split,
            k_split,
            layout: bgl,
            connectivity: Connectivity {
                elem_ptr: data.elem_ptr.clone(),
                nodes: data.connectivity.clone(),
                ndof_per_node: data.ndof_per_node,
            },
            pipelines,
            init_r,
            cmds,
            colors: colors.per_block.clone(),
            colors_per_block: colors.per_block.iter().map(|c| c.len()).collect(),
        };
        let matrix = explain(asm.build_matrix(&scatter), "The assembly", &need)?;
        asm.matrix.lock().unwrap().matrix = Some(matrix);
        if !matrix_free {
            // without K there is nothing to free
            ctx.matrices.register(&asm.matrix);
        }
        Ok(asm)
    }

    /// Scatter map and an empty `K` on the device.
    fn build_matrix(&self, scatter: &[u32]) -> Result<Matrix> {
        let map = SplitBuffer::new(self.ctx, "the scatter map", self.map_split)?;
        let k = SplitBuffer::new(self.ctx, "K", self.k_split)?;
        let mut up = Uploader::new(self.ctx);
        map.upload(&mut up, |r| bytemuck::cast_slice(&scatter[r]).to_vec())?;
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.uniform_buf,
                offset: 0,
                size: wgpu::BufferSize::new(std::mem::size_of::<DispatchInfo>() as u64),
            }),
        }];
        let whole = [(1, &self.index_buf), (3, &self.field_buf), (5, &self.r_buf)];
        entries.extend(whole.map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        }));
        map.bind(
            codegen::MAP_BINDING,
            codegen::FURTHER_BINDINGS,
            &mut entries,
        );
        let further = codegen::further_k(&self.map_split);
        k.bind(codegen::K_BINDING, further, &mut entries);
        let bind_group = (self.ctx.device).create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prisma"),
            layout: &self.layout,
            entries: &entries,
        });
        Ok(Matrix {
            bytes: map.size() + k.size(),
            k,
            user: MatrixUser::default(),
            bind_group,
        })
    }

    /// Build the matrix again if it was freed.
    fn restore_matrix(&self, state: &mut MatrixState) -> Result<()> {
        if state.matrix.is_none() {
            let c = &self.connectivity;
            let map = (self.pattern).scatter_map_of(&c.elem_ptr, &c.nodes, c.ndof_per_node);
            state.matrix = Some(self.build_matrix(&map.1)?);
        }
        Ok(())
    }

    /// Error of an assembly that could not run.
    fn check_failed(&self) -> Result<()> {
        match &self.matrix.lock().unwrap().failed {
            Some(m) => Err(Error::GpuMemory(m.clone())),
            None => Ok(()),
        }
    }

    /// Bytes of the scatter map and `K` (without a `K` that the solver
    /// [shares](GpuPcg::sharing)) if they were freed to make room for another
    /// buffer, usually of the linear solver, and 0 if that was never necessary. The next
    /// assembly builds them again.
    pub fn freed_bytes(&self) -> usize {
        self.matrix.lock().unwrap().freed as usize
    }

    fn pack_fields(data: &GlobalData, p: Precision) -> Vec<u8> {
        let fields = data.fields.iter().filter(|(_, f)| !f.spec.host_only);
        p.encode(fields.flat_map(|(_, f)| f.data.iter().copied()))
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }
    /// Whether it is without `K`, see [`matrix_free`](Self::matrix_free).
    pub fn is_matrix_free(&self) -> bool {
        self.matrix_free
    }

    fn check_layout(&self, data: &GlobalData) -> Result<()> {
        let host = (data.fields.iter())
            .filter(|(_, f)| !f.spec.host_only)
            .map(|(_, f)| (&f.spec.name, f.data.len()));
        let device = self.fields.slots[..self.fields.shared].iter();
        let device = device.map(|s| (&s.name, s.len));
        let same = host.eq(device);
        if same {
            Ok(())
        } else {
            Err(Error::Gpu(
                "fields were added or resized after the assembler was built; rebuild it".into(),
            ))
        }
    }

    /// Upload every host field to the device.
    pub fn upload_fields(&self, data: &GlobalData) -> Result<()> {
        self.check_layout(data)?;
        let bytes = Self::pack_fields(data, self.precision);
        self.ctx.write(&self.field_buf, 0, &bytes)
    }

    /// Upload one field (e.g. the displacement after a solver update).
    pub fn upload_field(&self, data: &GlobalData, name: &str) -> Result<()> {
        self.check_layout(data)?;
        let slot = self.fields.slot(name)?;
        if slot.len > 0 {
            let bytes = self
                .precision
                .encode(data.field(name)?.data.iter().copied());
            let off = (slot.offset * self.precision.bytes()) as u64;
            self.ctx.write(&self.field_buf, off, &bytes)?;
        }
        Ok(())
    }

    /// Copy one device field back into the host [`GlobalData`].
    pub fn download_field(&self, data: &mut GlobalData, name: &str) -> Result<()> {
        self.check_failed()?;
        self.check_layout(data)?;
        let slot = self.fields.slot(name)?.clone();
        let pb = self.precision.bytes();
        let raw = self.ctx.read_buffer(
            &self.field_buf,
            (slot.offset * pb) as u64,
            (slot.len * pb) as u64,
        )?;
        data.field_mut(name)?
            .data
            .copy_from_slice(&self.precision.decode(&raw));
        Ok(())
    }

    fn run(&self, init_residual: bool, stage: Stage) {
        let mut state = self.matrix.lock().unwrap();
        if let Err(e) = self.restore_matrix(&mut state) {
            state.failed = Some(e.to_string());
            return;
        }
        state.failed = None;
        if init_residual {
            (state.fresh, state.lost) = (true, false);
        }
        let matrix = state.matrix.as_ref().expect("restored");
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        if init_residual {
            for part in &matrix.k.parts {
                enc.clear_buffer(part, 0, None);
            }
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("prisma"),
                timestamp_writes: None,
            });
            let init = init_residual.then_some(&self.init_r);
            for cmd in init
                .into_iter()
                .chain(self.cmds.iter().filter(|c| c.stage == stage))
            {
                pass.set_pipeline(&self.pipelines[cmd.pipeline]);
                pass.set_bind_group(0, &matrix.bind_group, &[cmd.uniform_offset]);
                pass.dispatch_workgroups(cmd.groups.0, cmd.groups.1, 1);
            }
        }
        self.ctx.queue.submit([enc.finish()]);
    }

    /// Zero `K`, set `R = -f_ext`, then run every [`Stage::Assemble`] kernel,
    /// color by color. Results stay on the device until downloaded.
    ///
    /// If the memory of the GPU is too small to build a matrix again that was freed (see
    /// [`freed_bytes`](Self::freed_bytes)), the next download or [`sync`](Self::sync)
    /// returns the error.
    pub fn assemble(&self) {
        self.run(true, Stage::Assemble);
    }

    /// Upload `displacement` and [`assemble`](Self::assemble), after the host has computed what
    /// kernels need from it: stress and tangent of laws that exist only there, see
    /// [`ConstitutiveLaw::host`](crate::ConstitutiveLaw::host). With such a law this is the only
    /// way to assemble a new state; without one it is the same as the two calls.
    ///
    /// Returns `false` if a value from the host is not finite. The same then holds for `R` in
    /// exact arithmetic, but not every GPU keeps to it.
    pub fn assemble_state(&self, data: &mut GlobalData, plugins: &PluginManager) -> Result<bool> {
        self.upload_field(data, crate::data::names::DISPLACEMENT)?;
        let start = std::time::Instant::now();
        let finite = self.evaluate_on_host(data, plugins)?;
        let micros = start.elapsed().as_micros() as u64;
        self.host_micros.fetch_add(micros, Ordering::Relaxed);
        self.assemble();
        Ok(finite)
    }

    /// Seconds that all calls of [`assemble_state`](Self::assemble_state) have spent on the
    /// host, with the upload of the results.
    pub fn host_seconds(&self) -> f64 {
        self.host_micros.load(Ordering::Relaxed) as f64 * 1e-6
    }

    fn evaluate_on_host(&self, data: &mut GlobalData, plugins: &PluginManager) -> Result<bool> {
        use rayon::prelude::*;
        let mut finite = true;
        for block in data.blocks.clone() {
            for name in &block.kernels {
                let kernel = plugins.kernel(name)?;
                let Some(host) = kernel.host_points() else {
                    continue;
                };
                let slot = self.fields.slot(&host.field().name)?;
                for first in block.elems.clone().step_by(HOST_CHUNK) {
                    let count = HOST_CHUNK.min(block.elems.end - first);
                    let mut values = vec![0.0; count * slot.ncomp];
                    let model = &*data;
                    let run = |(i, v): (usize, &mut [f64])| host.evaluate(model, first + i, v);
                    let writes: Vec<_> = match host.parallel() {
                        true => (values.par_chunks_mut(slot.ncomp).enumerate().map(run)).collect(),
                        false => (values.chunks_mut(slot.ncomp).enumerate().map(run)).collect(),
                    };
                    for (i, writes) in writes.into_iter().enumerate() {
                        for (name, v) in writes {
                            let field = data.field_mut(&name)?;
                            field.entity_mut(first + i).copy_from_slice(&v);
                        }
                    }
                    finite &= values.iter().all(|v| v.is_finite());
                    let at = (slot.offset + first * slot.ncomp) * self.precision.bytes();
                    let bytes = self.precision.encode(values.into_iter());
                    self.ctx.write(&self.field_buf, at as u64, &bytes)?;
                }
            }
        }
        Ok(finite)
    }

    /// Accept the history of the last assembly, on the device and, for laws that exist only
    /// there, on the host. It is [`COMMIT_STATE`] for all kernels.
    pub fn commit(&self, data: &mut GlobalData, plugins: &PluginManager) -> Result<()> {
        self.run_stage(COMMIT_STATE);
        for block in data.blocks.clone() {
            for name in &block.kernels {
                let kernel = plugins.kernel(name)?;
                if kernel.on_device() || kernel.stage() != COMMIT_STATE {
                    continue;
                }
                let cpu = kernel
                    .cpu()
                    .ok_or_else(|| Error::UnknownKernel(name.clone()))?;
                for e in block.elems.clone() {
                    let mut out = ElementOutput::default();
                    cpu.compute(data, e, &mut out);
                    for (name, v) in out.field_writes {
                        data.field_mut(&name)?.entity_mut(e).copy_from_slice(&v);
                    }
                }
            }
        }
        Ok(())
    }

    /// Run all kernels of a non-assembly stage (e.g. [`Stage::PostProcess`]).
    pub fn run_stage(&self, stage: Stage) {
        self.run(false, stage);
    }

    /// Wait for all submitted GPU work.
    pub fn sync(&self) -> Result<()> {
        self.check_failed()?;
        self.ctx.wait()
    }

    /// Memory owned by this assembler: every GPU buffer (with a per-field
    /// breakdown of the field arena), the host copy of the sparsity pattern,
    /// and the transient staging buffer used by the largest download.
    pub fn memory_report(&self) -> MemoryReport {
        let s = &self.sizes;
        let l = &s.index_layout;
        let pb = self.precision.bytes();
        let real = format!("{:?}", self.precision).to_lowercase();
        let mut m = MemoryReport::new(format!("GPU assembler memory ({real} device data)"));
        m.add(
            "index arena",
            MemSpace::Device,
            s.index as usize,
            format!(
                "u32: elem_ptr {} + connectivity {} + color list {} + map_ptr {}",
                l.conn - l.elem_ptr,
                l.color - l.conn,
                l.map_ptr - l.color,
                l.total - l.map_ptr
            ),
        );
        if !self.matrix_free {
            m.add(
                "scatter map",
                MemSpace::Device,
                s.map as usize,
                "u32: element node pair -> CSR slot",
            );
        }
        let mut in_fields = 0;
        for f in &self.fields.slots {
            let bytes = f.len * pb;
            in_fields += bytes;
            let loc = match f.len / f.ncomp.max(1) {
                1 => "global".to_string(),
                n => format!("{n} entities"),
            };
            m.add(
                format!("field {}", f.name),
                MemSpace::Device,
                bytes,
                format!("{real}: {loc} x {} comp", f.ncomp),
            );
        }
        if (s.field as usize) > in_fields {
            m.add(
                "field arena padding",
                MemSpace::Device,
                s.field as usize - in_fields,
                "",
            );
        }
        let (what, bytes) = match self.matrix_free {
            true => ("placeholders for K".to_string(), s.k + s.map),
            false => (format!("{real}: nnz = {}", self.pattern.nnz()), s.k),
        };
        m.add("K values", MemSpace::Device, bytes as usize, what);
        m.add(
            "residual R",
            MemSpace::Device,
            s.r as usize,
            format!("{real}: {} dofs", self.num_dofs),
        );
        m.add(
            "dispatch table",
            MemSpace::Device,
            s.uniform as usize,
            format!("uniform: {} dispatches", self.cmds.len() + 1),
        );
        let staging = (self.k_split.largest().max(s.r).max(s.field)) as usize;
        m.add(
            "readback staging",
            MemSpace::Device,
            staging,
            "transient, freed after each download (peak)",
        );
        m.add(
            "CSR pattern (host copy)",
            MemSpace::Host,
            crate::memory::vec_bytes(&self.pattern.row_ptr)
                + crate::memory::vec_bytes(&self.pattern.col_idx),
            "u32 row_ptr + col_idx (download_stiffness clones it)",
        );
        m
    }

    /// Persistent device memory in bytes (excludes the transient staging buffer).
    pub fn device_bytes(&self) -> usize {
        let s = &self.sizes;
        (s.index + s.map + s.field + s.k + s.r + s.uniform) as usize
    }

    pub fn pattern(&self) -> &CsrPattern {
        &self.pattern
    }

    /// Download the global stiffness matrix (CSR, f64 on host).
    ///
    /// Afterwards, `K` on the device may be freed if another buffer needs the memory. A
    /// second download then fails until the next [`assemble`](Self::assemble).
    pub fn download_stiffness(&self) -> Result<CsrMatrix> {
        if self.matrix_free {
            return Err(Error::Gpu(
                "there is no K with GpuAssembler::matrix_free".into(),
            ));
        }
        self.check_failed()?;
        let mut state = self.matrix.lock().unwrap();
        let (Some(matrix), false) = (&state.matrix, state.lost) else {
            return Err(Error::Gpu(
                "K was freed to make room for other buffers; assemble it again".into(),
            ));
        };
        let mut values = Vec::with_capacity(self.pattern.nnz());
        matrix.k.download(self.ctx, |raw| {
            values.extend(self.precision.decode(raw));
        })?;
        state.fresh = false;
        drop(state);
        Ok(CsrMatrix {
            pattern: self.pattern.clone(),
            values,
        })
    }

    /// Download the global residual `R = f_int - f_ext`.
    pub fn download_residual(&self) -> Result<Vec<f64>> {
        self.check_failed()?;
        let raw = self.ctx.read_buffer(
            &self.r_buf,
            0,
            (self.num_dofs * self.precision.bytes()) as u64,
        )?;
        Ok(self.precision.decode(&raw))
    }

    /// `K` on the device, for [`GpuPcg::sharing`].
    pub fn stiffness_buffer(&self) -> StiffnessBuffer {
        StiffnessBuffer {
            matrix: self.matrix.clone(),
            precision: self.precision,
        }
    }

    /// Raw device buffers of `K`, `R` and the fields, for chaining a GPU linear
    /// solver without a round trip. Error if `K` is above the device's limit for
    /// one buffer and therefore split into several. `K` stays on the device from now on,
    /// even if the memory is full.
    pub fn device_buffers(&self) -> Result<(wgpu::Buffer, wgpu::Buffer, wgpu::Buffer)> {
        if self.k_split.parts() > 1 {
            return Err(Error::Gpu(format!(
                "K needs {} bytes, above this device's storage buffer limit, and this solver \
                 needs it in one buffer; use a smaller mesh",
                self.k_split.bytes()
            )));
        }
        let mut state = self.matrix.lock().unwrap();
        self.restore_matrix(&mut state)?;
        state.shared = true;
        let k = state.matrix.as_ref().expect("restored").k.parts[0].clone();
        Ok((k, self.r_buf.clone(), self.field_buf.clone()))
    }
}

#[cfg(test)]
mod limit_tests {
    use super::check_storage_binding;

    #[test]
    fn storage_binding_limit() {
        // WebGPU / typical mobile defaults: 128 MiB binding, 256 MiB buffer.
        let limits = wgpu::Limits::downlevel_defaults();
        let max = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size) as usize;
        assert!(check_storage_binding(&limits, "x", max).is_ok());
        let err = check_storage_binding(&limits, "scatter map", max + 1).unwrap_err();
        assert!(err.to_string().contains("scatter map"));
    }
}
