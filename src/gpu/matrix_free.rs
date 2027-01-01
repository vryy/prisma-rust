//! Newton's linear systems on the GPU without the stiffness matrix.
//!
//! `K` and what belongs to it need by far the most memory of an analysis. Conjugate
//! gradients need only products `K v`, and [`GpuMatrixFree`] computes these element by
//! element, from the displacement and the history on the device:
//!
//! ```no_run
//! # use prisma::*;
//! # use prisma::gpu::*;
//! # fn f(ctx: &GpuContext, data: &mut GlobalData, plugins: &PluginManager, bc: &[(usize, f64)]) -> Result<()> {
//! let asm = GpuAssembler::matrix_free(ctx, data, plugins, Precision::F64)?;
//! let mut solver = GpuMatrixFree::new(ctx, &asm, data, plugins, FreePreconditioner::default())?;
//! // one linear system: asm.assemble(), and then with rhs = -R
//! # let (rhs, mut du) = (vec![0.0; data.num_dofs()], vec![0.0; data.num_dofs()]);
//! solver.solve(data, &rhs, bc, &mut du, 1e-8, 2000)?;
//! // or Newton's method
//! let mut linear = |d: &GlobalData, rhs: &[f64], bc: &[(usize, f64)], du: &mut [f64]| {
//!     Ok(solver.solve(d, rhs, bc, du, 1e-8, 2000)?.iterations)
//! };
//! statics::Statics::new(data, plugins, bc)
//!     .gpu(Some(&asm))
//!     .matrix_free(&mut linear)
//!     .solve(&statics::StaticsOptions::default())?;
//! # Ok(()) }
//! ```
//!
//! **Every element and material** works. [`Solid`](crate::elements::Solid) applies the
//! tangent at the integration points, see
//! [`ElementKernel::product_wgsl`]; for others all entries of the element matrix are computed
//! in each product, which is several times slower. The material is evaluated in each product,
//! too, so a costly one makes the solution slow.
//!
//! **Preconditioner.** [`FreePreconditioner::Multigrid`] is the smoothed aggregation of
//! [`Amg`], with about as many iterations, and 7 instead of 5 products with `K` in each. The
//! levels below the finest have matrices. They are built from the element matrices, which the
//! device computes in batches, see [`FinestLevel`].
//!
//! **Limits.** `K` must be symmetric and positive definite. In f32 there is no iterative
//! refinement, because that needs an exact residual; use f64 where bending dominates.

use super::codegen::{self, Matrices};
use super::solver::{GpuPcg, GpuSolveStats};
use super::{DispatchInfo, GpuAssembler, GpuContext, Precision, WORKGROUP_SIZE, storage_entry};
use crate::amg::matrix_free::{self, Batch, FinestLevel};
use crate::amg::{Amg, AmgOptions};
use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::kernel::{ElementKernel, Stage};
use crate::memory::{MemSpace, MemoryReport};
use crate::plugin::PluginManager;
use std::ops::Range;
use std::time::Instant;
use wgpu::util::DeviceExt;

/// Preconditioner of [`GpuMatrixFree`].
#[derive(Clone, Debug)]
pub enum FreePreconditioner {
    /// The diagonal of `K`. Least memory, but the iterations grow with the mesh.
    Jacobi,
    /// Smoothed aggregation without a matrix on the finest level.
    Multigrid(AmgOptions),
}

impl Default for FreePreconditioner {
    fn default() -> Self {
        Self::Multigrid(AmgOptions::default())
    }
}

/// Largest buffer for element matrices, in bytes.
const BATCH_BYTES: usize = 8 << 20;
/// Tolerance of a solution in f32, relative to the right-hand side.
const F32_RTOL: f64 = 1e-6;

/// Elements of one block, and the shaders that write their matrices.
struct Block {
    elems: Range<usize>,
    /// Rows of an element matrix
    nd: usize,
    shaders: Range<usize>,
}

/// Conjugate gradients without `K`. Build it once for an assembler, and solve with it for
/// the state that the assembler's fields have at that time.
pub struct GpuMatrixFree<'a> {
    ctx: &'a GpuContext,
    asm: &'a GpuAssembler<'a>,
    preconditioner: FreePreconditioner,
    layout: wgpu::BindGroupLayout,
    /// Products with the element matrices, and `(pipeline, first, count)` for each color
    products: Vec<wgpu::ComputePipeline>,
    dispatches: Vec<(usize, u32, u32)>,
    /// Shaders that write the element matrices
    matrices: Vec<wgpu::ComputePipeline>,
    blocks: Vec<Block>,
    /// A bit for each dof
    fixed: wgpu::Buffer,
    /// Of the last solution
    report: String,
    solver_memory: MemoryReport,
    setup_seconds: f64,
    solve_seconds: f64,
}

impl<'a> GpuMatrixFree<'a> {
    /// `asm` is an assembler for `data` and `plugins`, usually
    /// [`GpuAssembler::matrix_free`].
    pub fn new(
        ctx: &'a GpuContext,
        asm: &'a GpuAssembler<'a>,
        data: &GlobalData,
        plugins: &PluginManager,
        preconditioner: FreePreconditioner,
    ) -> Result<Self> {
        asm.check_layout(data)?;
        let dev = &ctx.device;
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<DispatchInfo>() as u64),
        };
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("matrix_free"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: uniform,
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
            ],
        });
        let pipeline_layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("matrix_free"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let index = &asm.sizes.index_layout;
        let (map, k) = (&asm.map_split, &asm.k_split);
        let prelude = |m| codegen::prelude(data, &asm.fields, index, map, k, asm.precision, m);
        let (multiply, write) = (prelude(Matrices::Multiply)?, prelude(Matrices::Write)?);

        let (mut products, mut dispatches) = (Vec::new(), Vec::new());
        let (mut matrices, mut blocks) = (Vec::new(), Vec::new());
        for (b, block) in data.blocks.iter().enumerate() {
            let shaders = matrices.len();
            let colors = &asm.colors[b];
            for name in &block.kernels {
                let kernel = plugins.kernel(name)?;
                if kernel.stage() != Stage::Assemble || !has_matrix(kernel.as_ref()) {
                    continue;
                }
                let source = codegen::product_shader(&multiply, kernel.as_ref());
                let label = format!("{name}, product");
                products.push(super::compile(ctx, &pipeline_layout, &label, &source)?);
                let source = codegen::matrices_shader(&write, &kernel.wgsl());
                let label = format!("{name}, matrices");
                matrices.push(super::compile(ctx, &pipeline_layout, &label, &source)?);
                for c in colors {
                    dispatches.push((products.len() - 1, c.start as u32, c.len() as u32));
                }
            }
            if block.elems.is_empty() || shaders == matrices.len() {
                continue;
            }
            blocks.push(Block {
                elems: block.elems.clone(),
                nd: data.element_nodes(block.elems.start).len() * data.ndof_per_node,
                shaders: shaders..matrices.len(),
            });
        }
        let bits = 4 * asm.num_dofs.div_ceil(32).max(1) as u64;
        let fixed = ctx.storage("the fixed dofs", bits)?;
        Ok(Self {
            ctx,
            asm,
            preconditioner,
            layout,
            products,
            dispatches,
            matrices,
            blocks,
            fixed,
            report: String::new(),
            solver_memory: MemoryReport::new(""),
            setup_seconds: 0.0,
            solve_seconds: 0.0,
        })
    }

    pub fn precision(&self) -> Precision {
        self.asm.precision
    }
    pub(super) fn num_dofs(&self) -> usize {
        self.asm.num_dofs
    }
    pub(super) fn dispatches(&self) -> &[(usize, u32, u32)] {
        &self.dispatches
    }
    pub(super) fn pipelines(&self) -> &[wgpu::ComputePipeline] {
        &self.products
    }
    pub(super) fn fixed_dofs(&self) -> &wgpu::Buffer {
        &self.fixed
    }

    /// `output` is the buffer with the vectors, or for the element matrices.
    pub(super) fn bind_group(
        &self,
        uniforms: &wgpu::Buffer,
        output: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let size = std::mem::size_of::<DispatchInfo>() as u64;
        self.ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("matrix_free"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: uniforms,
                            offset: 0,
                            size: wgpu::BufferSize::new(size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.asm.index_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.fixed.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.asm.field_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: output.as_entire_binding(),
                    },
                ],
            })
    }

    /// Run `(pipeline, first element, count)` of `pipelines` one after the other. `output` is
    /// cleared before, from the byte `clear` on.
    fn run(
        &self,
        pipelines: &[wgpu::ComputePipeline],
        dispatches: impl Iterator<Item = (usize, u32, u32)>,
        info: DispatchInfo,
        output: &wgpu::Buffer,
        clear: u64,
    ) {
        let dev = &self.ctx.device;
        let limits = dev.limits();
        let align = limits.min_uniform_buffer_offset_alignment.max(16) as usize;
        let max_groups = limits.max_compute_workgroups_per_dimension;
        let mut uniforms: Vec<u8> = Vec::new();
        let mut list = Vec::new();
        for (pipeline, first, count) in dispatches {
            let groups = count.div_ceil(WORKGROUP_SIZE).max(1);
            let gx = groups.min(max_groups);
            let info = DispatchInfo {
                first,
                count,
                threads_x: gx * WORKGROUP_SIZE,
                ..info
            };
            list.push((pipeline, uniforms.len() as u32, gx, groups.div_ceil(gx)));
            uniforms.extend_from_slice(bytemuck::bytes_of(&info));
            uniforms.resize(uniforms.len().next_multiple_of(align), 0);
        }
        let mut enc = dev.create_command_encoder(&Default::default());
        enc.clear_buffer(output, clear, None);
        if !list.is_empty() {
            let uniforms = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("matrix_free_dispatches"),
                contents: &uniforms,
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let group = self.bind_group(&uniforms, output);
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (pipeline, offset, x, y) in list {
                pass.set_pipeline(&pipelines[pipeline]);
                pass.set_bind_group(0, &group, &[offset]);
                pass.dispatch_workgroups(x, y, 1);
            }
        }
        self.ctx.queue.submit([enc.finish()]);
    }

    fn output_buffer(&self, bytes: usize) -> Result<wgpu::Buffer> {
        let limits = self.ctx.device.limits();
        super::check_storage_binding(&limits, "matrix-free solver", bytes)?;
        self.ctx
            .storage("the vectors of the matrix-free solver", bytes.max(8) as u64)
    }

    /// `K v` for the state on the device, with the rows and columns of all dofs.
    pub fn product(&self, v: &[f64]) -> Result<Vec<f64>> {
        let vectors = self.output_buffer(2 * v.len() * self.precision().bytes())?;
        self.product_in(&vectors, v)
    }

    fn product_in(&self, vectors: &wgpu::Buffer, v: &[f64]) -> Result<Vec<f64>> {
        let (n, precision) = (self.num_dofs(), self.precision());
        if v.len() != n {
            return Err(Error::Gpu(format!("vector length must be {n}")));
        }
        let bytes = (n * precision.bytes()) as u64;
        let entries = precision.encode(v.iter().copied());
        self.ctx.write(vectors, 0, &entries)?;
        let info = DispatchInfo {
            y: n as u32,
            ..Default::default()
        };
        let dispatches = self.dispatches.iter().copied();
        self.run(&self.products, dispatches, info, vectors, bytes);
        let raw = self.ctx.read_buffer(vectors, bytes, bytes)?;
        Ok(precision.decode(&raw))
    }

    /// Elements of a block whose matrices are computed together.
    fn batch(&self, block: &Block) -> usize {
        let size = block.nd * block.nd * self.precision().bytes();
        (BATCH_BYTES / size).max(1).min(block.elems.len())
    }

    /// Call `f` with the matrices of all elements, in batches.
    pub fn element_matrices(&self, f: &mut dyn FnMut(Batch)) -> Result<()> {
        let real = self.precision().bytes();
        for block in &self.blocks {
            let size = block.nd * block.nd * real;
            let per_batch = self.batch(block);
            let buffer = self.output_buffer(per_batch * size)?;
            let mut first = block.elems.start;
            while first < block.elems.end {
                let elems = first..(first + per_batch).min(block.elems.end);
                let count = elems.len();
                let dispatches = (block.shaders.clone()).map(|s| (s, first as u32, count as u32));
                self.run(&self.matrices, dispatches, Default::default(), &buffer, 0);
                let raw = self.ctx.read_buffer(&buffer, 0, (count * size) as u64)?;
                first = elems.end;
                f(Batch {
                    elems,
                    matrices: &self.precision().decode(&raw),
                });
            }
        }
        Ok(())
    }

    pub(crate) fn set_fixed(&self, prescribed: &[(usize, f64)]) -> Result<()> {
        let n = self.num_dofs();
        let mut bits = vec![0u32; n.div_ceil(32).max(1)];
        for &(d, _) in prescribed {
            bits[d / 32] |= 1 << (d % 32);
        }
        let bytes = bytemuck::cast_slice(&bits);
        self.ctx.write(&self.fixed, 0, bytes)
    }

    /// Solve `K x = rhs` for the state on the device to `‖r‖ ≤ rtol ‖rhs‖`, with the values
    /// `prescribed` for some dofs; `rhs` is not used there. Starts from zero.
    ///
    /// In f32 the tolerance is at least 1e-6 and the residual that of the iteration, which
    /// can be much smaller than the true one.
    pub fn solve(
        &mut self,
        data: &GlobalData,
        rhs: &[f64],
        prescribed: &[(usize, f64)],
        x: &mut [f64],
        rtol: f64,
        max_iter: usize,
    ) -> Result<GpuSolveStats> {
        self.asm.check_layout(data)?;
        let n = self.num_dofs();
        if rhs.len() != n || x.len() != n {
            return Err(Error::Gpu(format!("vector length must be {n}")));
        }
        let clock = Instant::now();
        let mut fixed = vec![false; n];
        for &(d, _) in prescribed {
            fixed[d] = true;
        }
        self.set_fixed(prescribed)?;
        let vectors = self.output_buffer(2 * n * self.precision().bytes())?;

        // the forces of the prescribed values
        let mut b = rhs.to_vec();
        if prescribed.iter().any(|p| p.1 != 0.0) {
            let mut g = vec![0.0; n];
            prescribed.iter().for_each(|&(d, v)| g[d] = v);
            let f = self.product_in(&vectors, &g)?;
            b.iter_mut().zip(&f).for_each(|(b, f)| *b -= f);
        }
        prescribed.iter().for_each(|&(d, _)| b[d] = 0.0);
        // with the rows and columns of the unit matrix for these dofs
        let mut inner = vec![0.0; n];
        let mut product = |v: &[f64], y: &mut [f64]| -> Result<()> {
            for i in 0..n {
                inner[i] = if fixed[i] { 0.0 } else { v[i] };
            }
            let kv = self.product_in(&vectors, &inner)?;
            for i in 0..n {
                y[i] = if fixed[i] { v[i] } else { kv[i] };
            }
            Ok(())
        };

        let mut host = MemoryReport::new("");
        let (pcg, report) = match &self.preconditioner {
            FreePreconditioner::Jacobi => {
                let mut diagonal = vec![0.0; n];
                self.element_matrices(&mut |batch| {
                    matrix_free::add_diagonal(data, &batch, &mut diagonal);
                })?;
                let dinv = matrix_free::inverse_diagonal(&diagonal, &fixed)?;
                (GpuPcg::free(self.ctx, self, Err(dinv))?, String::new())
            }
            FreePreconditioner::Multigrid(opts) => {
                let mut elements = |f: &mut dyn FnMut(Batch)| self.element_matrices(f);
                let finest = FinestLevel::new(data, &fixed, opts, &mut elements, &mut product)?;
                let amg = Amg::new(
                    finest.coarse.view(),
                    &finest.coarse_blocks,
                    &finest.coarse_nullspace,
                    opts,
                )?;
                let bytes = finest.memory_bytes();
                host.add("P0, R0, D0⁻¹, A1", MemSpace::Host, bytes, "");
                let what = "P and the graph, during the setup";
                host.add(
                    "transient: multigrid",
                    MemSpace::Host,
                    finest.transient_bytes,
                    what,
                );
                let bytes = amg.memory_bytes();
                host.add("levels below", MemSpace::Host, bytes, "without A1");
                let report = report(&finest, &amg, data);
                (GpuPcg::free(self.ctx, self, Ok((&finest, &amg)))?, report)
            }
        };
        let setup_seconds = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        x.fill(0.0);
        let stats = match self.precision() {
            Precision::F64 => {
                let residual = |x: &[f64], r: &mut [f64]| {
                    product(x, r)?;
                    r.iter_mut().zip(&b).for_each(|(r, b)| *r = b - *r);
                    Ok(())
                };
                pcg.refine(residual, &b, x, rtol, max_iter)
            }
            Precision::F32 => pcg
                .solve_device(&b, x, rtol.max(F32_RTOL), max_iter)
                .map(|s| GpuSolveStats {
                    iterations: s.iterations,
                    refinements: 1,
                    rel_residual: s.rel_residual,
                    converged: s.converged,
                }),
        };
        let mut memory = pcg.memory_report();
        memory.add(
            "fixed dofs",
            MemSpace::Device,
            self.fixed.size() as usize,
            "a bit for each dof",
        );
        memory.add(
            "vectors for single products",
            MemSpace::Device,
            vectors.size() as usize,
            "of the residual and the setup",
        );
        memory.extend(host);
        drop(pcg);
        self.solver_memory = memory;
        self.setup_seconds = setup_seconds;
        self.report = report;
        self.solve_seconds = clock.elapsed().as_secs_f64();
        prescribed.iter().for_each(|&(d, v)| x[d] = v);
        stats
    }

    /// Levels of the multigrid of the last solution; empty with Jacobi.
    pub fn report(&self) -> &str {
        &self.report
    }
    /// Memory of the last solution on the device and the host. With `K` it would be that of
    /// the matrix, the hierarchy and [`GpuPcg`].
    pub fn memory_report(&self) -> MemoryReport {
        self.solver_memory.clone()
    }
    /// Bytes on the device that only the setup of the last solution needed: a batch of element
    /// matrices and its readback. They are freed before the iteration, and not in
    /// [`memory_report`](Self::memory_report).
    pub fn setup_bytes(&self) -> usize {
        let batch = |b: &Block| self.batch(b) * b.nd * b.nd * self.precision().bytes();
        2 * self.blocks.iter().map(batch).max().unwrap_or(0)
    }
    /// Seconds of the last solution for the preconditioner and for the iteration.
    pub fn seconds(&self) -> (f64, f64) {
        (self.setup_seconds, self.solve_seconds)
    }
}

/// Whether a kernel adds to `K` at all; loads do not.
fn has_matrix(kernel: &dyn ElementKernel) -> bool {
    kernel.product_wgsl().is_some() || kernel.wgsl().contains("add_k(")
}

/// The table of [`Amg::report`] with the finest level in front.
fn report(finest: &FinestLevel, amg: &Amg, data: &GlobalData) -> String {
    let rows = data.num_dofs();
    let mut s = format!(
        "SA-AMG without a matrix on the finest level: {} levels, setup {:.3} s\n  \
         level       rows      nodes          nnz   nnz/row\n  \
         {:>5} {rows:>10} {:>10} {:>12} {:>9}\n",
        amg.num_levels() + 1,
        finest.setup_seconds + amg.setup_seconds(),
        0,
        data.num_nodes(),
        "-",
        "-"
    );
    for (i, l) in amg.levels().iter().enumerate() {
        s += &format!(
            "  {:>5} {:>10} {:>10} {:>12} {:>9.1}\n",
            i + 1,
            l.rows,
            l.nodes,
            l.nnz,
            l.nnz as f64 / l.rows.max(1) as f64
        );
    }
    // smoother and coarse solve
    s += amg.report().lines().last().unwrap_or_default();
    s.push('\n');
    s
}
