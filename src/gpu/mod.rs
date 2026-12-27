//! Vendor-neutral GPU assembly on top of `wgpu` (Vulkan, Metal, DX12, GL/ES,
//! WebGPU). Kernels are WGSL compute shaders.
//!
//! Precision: host fields are always `f64`. On the device, kernels are written
//! against the generated scalar alias `real`, which is `f32` by default (runs
//! everywhere) or `f64` with [`Precision::F64`] on adapters exposing
//! `SHADER_F64` (most desktop Vulkan / DX12 GPUs; not Metal or WebGPU).

pub mod codegen;
pub mod gmres;
pub mod solver;

pub use gmres::{GmresStats, GpuGmres};
pub use solver::{GpuCgStats, GpuMinres, GpuPcg, GpuPreconditioner, GpuSolveStats};

use crate::coloring::ColorPlan;
use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::kernel::Stage;
use crate::memory::{MemSpace, MemoryReport};
use crate::plugin::PluginManager;
use crate::sparsity::{CsrMatrix, CsrPattern};
use codegen::{FieldArenaLayout, IndexArenaLayout, WORKGROUP_SIZE};
use wgpu::util::DeviceExt;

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
}

impl GpuContext {
    /// Pick the best available adapter on any backend. Honours the `WGPU_BACKEND`
    /// (e.g. `vulkan`, `metal`, `dx12`, `gl`) and `WGPU_ADAPTER_NAME` env vars.
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    pub async fn new_async() -> Result<Self> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
            .map_err(|e| Error::Gpu(format!("no GPU adapter: {e}")))?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("prisma"),
                required_limits: adapter.limits(), // big meshes need large storage buffers
                required_features: adapter.features() & wgpu::Features::SHADER_F64,
                ..Default::default()
            })
            .await
            .map_err(|e| Error::Gpu(format!("request_device: {e}")))?;
        Ok(Self {
            adapter,
            device,
            queue,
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
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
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
            .map_err(|e| Error::Gpu(format!("map: {e}")))?;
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
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DispatchInfo {
    first: u32,
    count: u32,
    threads_x: u32,
    _pad: u32,
}

struct DispatchCmd {
    pipeline: usize,
    stage: Stage,
    uniform_offset: u32,
    groups: (u32, u32),
}

/// Owns device copies of the global data and runs element kernels.
pub struct GpuAssembler<'c> {
    ctx: &'c GpuContext,
    precision: Precision,
    pattern: CsrPattern,
    fields: FieldArenaLayout,
    num_dofs: usize,
    field_buf: wgpu::Buffer,
    k_buf: wgpu::Buffer,
    r_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pipelines: Vec<wgpu::ComputePipeline>,
    init_r: DispatchCmd,
    cmds: Vec<DispatchCmd>,
    /// Number of colors used per block (diagnostics).
    pub colors_per_block: Vec<usize>,
    sizes: DeviceSizes,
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
    let max = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    if bytes as u64 > max {
        return Err(Error::Gpu(format!(
            "{what} needs {bytes} bytes, above this device's storage buffer limit of {max} bytes; \
             use a smaller mesh or split it across several assemblers"
        )));
    }
    Ok(())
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
        if precision == Precision::F64 && !ctx.supports_f64() {
            return Err(Error::Gpu(format!(
                "{} does not support SHADER_F64",
                ctx.describe()
            )));
        }
        let dev = &ctx.device;
        let pattern = CsrPattern::from_mesh(data);
        let (map_ptr, scatter) = pattern.scatter_map(data);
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

        let fields = FieldArenaLayout::new(data);
        let prelude = codegen::prelude(data, &fields, &idx, precision)?;

        // Mobile GPUs often allow only ~128 MiB per storage binding; fail with a
        // clear error instead of a wgpu validation panic.
        let field_bytes = Self::pack_fields(data, precision);
        let limits = dev.limits();
        check_storage_binding(&limits, "index arena", index.len() * 4)?;
        check_storage_binding(&limits, "scatter map", scatter.len() * 4)?;
        check_storage_binding(&limits, "field arena", field_bytes.len())?;
        check_storage_binding(
            &limits,
            "stiffness values",
            pattern.nnz() * precision.bytes(),
        )?;
        check_storage_binding(&limits, "residual", data.num_dofs() * precision.bytes())?;

        let usage_rw = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let index_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("index_arena"),
            contents: &bytes_or_pad(&index),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let map_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scatter_map"),
            contents: &bytes_or_pad(&scatter),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let field_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("field_arena"),
            contents: &field_bytes,
            usage: usage_rw,
        });
        let mk = |label, n: usize| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (n.max(1) * precision.bytes()) as u64,
                usage: usage_rw,
                mapped_at_creation: false,
            })
        };
        let k_buf = mk("k_values", pattern.nnz());
        let r_buf = mk("residual", data.num_dofs());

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
                _pad: 0,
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
        let uniform_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dispatch_info"),
            contents: &uniforms,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        // ---- layout, bind group, pipelines ----
        let bgl = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prisma"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<DispatchInfo>() as u64,
                        ),
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });
        let bind_group = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prisma"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniform_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<DispatchInfo>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: index_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: map_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: field_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: k_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: r_buf.as_entire_binding(),
                },
            ],
        });
        let layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prisma"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let mut pipelines = Vec::with_capacity(shaders.len());
        for (name, src) in &shaders {
            let scope = dev.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
            });
            let pipeline = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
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
            pipelines.push(pipeline);
        }

        let sizes = DeviceSizes {
            index: index_buf.size(),
            index_layout: idx,
            map: map_buf.size(),
            field: field_buf.size(),
            k: k_buf.size(),
            r: r_buf.size(),
            uniform: uniform_buf.size(),
        };
        Ok(Self {
            ctx,
            precision,
            pattern,
            sizes,
            fields,
            num_dofs: data.num_dofs(),
            field_buf,
            k_buf,
            r_buf,
            bind_group,
            pipelines,
            init_r,
            cmds,
            colors_per_block: colors.per_block.iter().map(|c| c.len()).collect(),
        })
    }

    fn pack_fields(data: &GlobalData, p: Precision) -> Vec<u8> {
        p.encode(data.fields.iter().flat_map(|(_, f)| f.data.iter().copied()))
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    fn check_layout(&self, data: &GlobalData) -> Result<()> {
        let same = data.fields.len() == self.fields.slots.len()
            && data
                .fields
                .iter()
                .zip(&self.fields.slots)
                .all(|((_, f), s)| f.spec.name == s.name && f.data.len() == s.len);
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
        self.ctx
            .queue
            .write_buffer(&self.field_buf, 0, &Self::pack_fields(data, self.precision));
        Ok(())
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
            self.ctx.queue.write_buffer(&self.field_buf, off, &bytes);
        }
        Ok(())
    }

    /// Copy one device field back into the host [`GlobalData`].
    pub fn download_field(&self, data: &mut GlobalData, name: &str) -> Result<()> {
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
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        if init_residual {
            enc.clear_buffer(&self.k_buf, 0, None);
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
                pass.set_bind_group(0, &self.bind_group, &[cmd.uniform_offset]);
                pass.dispatch_workgroups(cmd.groups.0, cmd.groups.1, 1);
            }
        }
        self.ctx.queue.submit([enc.finish()]);
    }

    /// Zero `K`, set `R = -f_ext`, then run every [`Stage::Assemble`] kernel,
    /// color by color. Results stay on the device until downloaded.
    pub fn assemble(&self) {
        self.run(true, Stage::Assemble);
    }

    /// Run all kernels of a non-assembly stage (e.g. [`Stage::PostProcess`]).
    pub fn run_stage(&self, stage: Stage) {
        self.run(false, stage);
    }

    /// Wait for all submitted GPU work.
    pub fn sync(&self) -> Result<()> {
        self.ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| Error::Gpu(format!("poll: {e}")))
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
        m.add(
            "scatter map",
            MemSpace::Device,
            s.map as usize,
            "u32: element dof pair -> CSR slot",
        );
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
        m.add(
            "K values",
            MemSpace::Device,
            s.k as usize,
            format!("{real}: nnz = {}", self.pattern.nnz()),
        );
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
        let staging = (s.k.max(s.r).max(s.field)) as usize;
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
    pub fn download_stiffness(&self) -> Result<CsrMatrix> {
        let raw = self.ctx.read_buffer(
            &self.k_buf,
            0,
            (self.pattern.nnz() * self.precision.bytes()) as u64,
        )?;
        Ok(CsrMatrix {
            pattern: self.pattern.clone(),
            values: self.precision.decode(&raw),
        })
    }

    /// Download the global residual `R = f_int - f_ext`.
    pub fn download_residual(&self) -> Result<Vec<f64>> {
        let raw = self.ctx.read_buffer(
            &self.r_buf,
            0,
            (self.num_dofs * self.precision.bytes()) as u64,
        )?;
        Ok(self.precision.decode(&raw))
    }

    /// Raw device buffers, for chaining a GPU linear solver without a round trip.
    pub fn device_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer) {
        (&self.k_buf, &self.r_buf, &self.field_buf)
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
