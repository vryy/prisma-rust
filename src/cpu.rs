//! Host (f64) assembly using each kernel's
//! [`CpuElementKernel`](crate::kernel::CpuElementKernel) implementation.
//!
//! * [`assemble`], [`run_stage`]: serial reference, used to verify GPU kernels
//!   and as a fallback.
//! * [`CpuAssembler`]: multithreaded, the host counterpart of
//!   [`GpuAssembler`](crate::gpu::GpuAssembler).

use crate::coloring::ColorPlan;
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::kernel::{ElementOutput, Stage};
use crate::memory::{MemSpace, MemoryReport, vec_bytes};
use crate::plugin::PluginManager;
use crate::sparsity::{CsrMatrix, CsrPattern};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Run all kernels of `stage` on the host. For [`Stage::Assemble`] returns
/// `(K, R)` with `R = f_int - f_ext`; elemental field writes go into `data`.
pub fn run_stage(
    data: &mut GlobalData,
    plugins: &PluginManager,
    stage: Stage,
) -> Result<(CsrMatrix, Vec<f64>)> {
    let pattern = CsrPattern::from_mesh(data);
    let mut k = CsrMatrix::zeros(pattern);
    let r = visit_stage(data, plugins, stage, |_, dofs, ke| {
        for (&gi, row) in dofs.iter().zip(ke.chunks(dofs.len())) {
            for (&gj, &value) in dofs.iter().zip(row) {
                let slot = k.pattern.find(gi, gj).unwrap();
                k.values[slot] += value;
            }
        }
    })?;
    Ok((k, r))
}

/// Run a stage without allocating a global stiffness matrix. Returns the residual.
pub fn run_stage_without_matrix(
    data: &mut GlobalData,
    plugins: &PluginManager,
    stage: Stage,
) -> Result<Vec<f64>> {
    visit_stage(data, plugins, stage, |_, _, _| {})
}

/// Consume each local tangent before moving on to the next element.
pub(crate) fn visit_stage(
    data: &mut GlobalData,
    plugins: &PluginManager,
    stage: Stage,
    mut tangent: impl FnMut(usize, &[usize], Vec<f64>),
) -> Result<Vec<f64>> {
    let ndpn = data.ndof_per_node;
    let mut r: Vec<f64> = if stage == Stage::Assemble {
        data.field(names::EXTERNAL_FORCE)?
            .data
            .iter()
            .map(|f| -f)
            .collect()
    } else {
        vec![0.0; data.num_dofs()]
    };

    let mut writes: Vec<(usize, String, Vec<f64>)> = Vec::new();
    for block in &data.blocks {
        for kname in &block.kernels {
            let kernel = plugins.kernel(kname)?;
            if kernel.stage() != stage {
                continue;
            }
            let cpu = kernel
                .cpu()
                .ok_or_else(|| Error::UnknownKernel(format!("{kname} (no CPU implementation)")))?;
            for e in block.elems.clone() {
                let mut out = ElementOutput::default();
                cpu.compute(data, e, &mut out);
                let dofs: Vec<usize> = data
                    .element_nodes(e)
                    .iter()
                    .flat_map(|&n| (0..ndpn).map(move |c| n as usize * ndpn + c))
                    .collect();
                for (&gi, value) in dofs.iter().zip(out.re) {
                    r[gi] += value;
                }
                if !out.ke.is_empty() {
                    tangent(e, &dofs, out.ke);
                }
                writes.extend(out.field_writes.into_iter().map(|(n, v)| (e, n, v)));
            }
        }
    }
    for (e, name, v) in writes {
        data.field_mut(&name)?.entity_mut(e).copy_from_slice(&v);
    }
    Ok(r)
}

/// Host assembly of `K` and `R`.
pub fn assemble(data: &mut GlobalData, plugins: &PluginManager) -> Result<(CsrMatrix, Vec<f64>)> {
    run_stage(data, plugins, Stage::Assemble)
}

/// Elements per parallel task.
const CHUNK: usize = 32;

/// Writes to elemental fields by one task: `(element, field, values)`, sorted by
/// element.
type FieldWrites = Vec<(usize, String, Vec<f64>)>;

/// Multithreaded host assembler (f64) on the current `rayon` thread pool.
///
/// Like [`GpuAssembler`](crate::gpu::GpuAssembler) it computes the sparsity
/// pattern, the scatter map and the element coloring once and reuses them in
/// every assembly. Elements of one color share no node, so they are added
/// concurrently, and the result is bit-identical for any number of threads. It
/// differs from [`assemble`] by round-off, because the order of summation does.
pub struct CpuAssembler {
    pattern: CsrPattern,
    map_ptr: Vec<u32>,
    scatter: Vec<u32>,
    colors: ColorPlan,
    // Bits of f64. The coloring rules out concurrent updates of one entry;
    // relaxed atomics express that without `unsafe` and compile to plain moves.
    k: Vec<AtomicU64>,
    r: Vec<AtomicU64>,
}

fn add(slot: &AtomicU64, v: f64) {
    slot.store((f64::from_bits(slot.load(Relaxed)) + v).to_bits(), Relaxed);
}

fn values(v: &[AtomicU64]) -> Vec<f64> {
    v.par_iter()
        .map(|v| f64::from_bits(v.load(Relaxed)))
        .collect()
}

impl CpuAssembler {
    /// Build sparsity, coloring and scatter map for the mesh of `data`.
    pub fn new(data: &GlobalData) -> Self {
        let pattern = CsrPattern::from_mesh(data);
        let (map_ptr, scatter) = pattern.scatter_map(data);
        let zeros = |n: usize| (0..n).map(|_| AtomicU64::new(0)).collect();
        Self {
            map_ptr,
            scatter,
            colors: ColorPlan::build(data),
            k: zeros(pattern.nnz()),
            r: zeros(data.num_dofs()),
            pattern,
        }
    }

    /// Zero `K`, set `R = -f_ext`, then run every [`Stage::Assemble`] kernel.
    /// Elemental field writes go into `data`.
    pub fn assemble(&mut self, data: &mut GlobalData, plugins: &PluginManager) -> Result<()> {
        self.check_mesh(data)?;
        self.k.par_iter_mut().for_each(|k| *k.get_mut() = 0);
        let f = &data.field(names::EXTERNAL_FORCE)?.data;
        (self.r.par_iter_mut().zip(f)).for_each(|(r, f)| *r.get_mut() = (-f).to_bits());
        self.run_stage(data, plugins, Stage::Assemble)
    }

    /// Run all kernels of `stage`, without resetting `K` and `R`. As in
    /// [`run_stage`], they all see the elemental fields as they were before it.
    pub fn run_stage(
        &mut self,
        data: &mut GlobalData,
        plugins: &PluginManager,
        stage: Stage,
    ) -> Result<()> {
        self.check_mesh(data)?;
        let mut writes: Vec<Vec<FieldWrites>> = Vec::new();
        for (block, colors) in data.blocks.iter().zip(&self.colors.per_block) {
            for kname in &block.kernels {
                let kernel = plugins.kernel(kname)?;
                if kernel.stage() != stage {
                    continue;
                }
                let cpu = kernel.cpu().ok_or_else(|| {
                    Error::UnknownKernel(format!("{kname} (no CPU implementation)"))
                })?;
                for color in colors {
                    let elems = &self.colors.elems[color.clone()];
                    let run = |elems: &[u32]| {
                        let mut writes = FieldWrites::new();
                        for &e in elems {
                            let e = e as usize;
                            let mut out = ElementOutput::default();
                            cpu.compute(data, e, &mut out);
                            self.scatter(data, e, &out);
                            writes.extend(out.field_writes.into_iter().map(|(n, v)| (e, n, v)));
                        }
                        writes
                    };
                    writes.push(elems.par_chunks(CHUNK).map(run).collect());
                }
            }
        }
        for color in &writes {
            write_fields(data, color)?;
        }
        Ok(())
    }

    /// Add the matrix and residual of element `e`.
    fn scatter(&self, data: &GlobalData, e: usize, out: &ElementOutput) {
        let ndpn = data.ndof_per_node;
        if !out.re.is_empty() {
            for (&n, re) in data.element_nodes(e).iter().zip(out.re.chunks(ndpn)) {
                for (c, &v) in re.iter().enumerate() {
                    add(&self.r[data.dof(n as usize, c)], v);
                }
            }
        }
        if !out.ke.is_empty() {
            let map = &self.scatter[self.map_ptr[e] as usize..self.map_ptr[e + 1] as usize];
            let nen = data.element_nodes(e).len();
            let (lengths, slots) = map.split_at(nen);
            // one row of the element matrix after the other
            for (i, row) in out.ke.chunks(nen * ndpn).enumerate() {
                let (a, ci) = (i / ndpn, i % ndpn);
                let shift = ci * lengths[a] as usize;
                for (&slot, block) in slots[a * nen..].iter().zip(row.chunks(ndpn)) {
                    let first = slot as usize + shift;
                    for (k, &v) in self.k[first..first + ndpn].iter().zip(block) {
                        add(k, v);
                    }
                }
            }
        }
    }

    fn check_mesh(&self, data: &GlobalData) -> Result<()> {
        if data.num_elements() + 1 == self.map_ptr.len() && data.num_dofs() == self.r.len() {
            Ok(())
        } else {
            Err(Error::Mesh(
                "the mesh changed after the assembler was built; rebuild it".into(),
            ))
        }
    }

    pub fn pattern(&self) -> &CsrPattern {
        &self.pattern
    }
    /// Copy of the global stiffness matrix.
    pub fn stiffness(&self) -> CsrMatrix {
        CsrMatrix {
            pattern: self.pattern.clone(),
            values: values(&self.k),
        }
    }
    /// Host memory of the assembler, without the copies it hands out.
    pub fn memory_report(&self) -> MemoryReport {
        let mut m = MemoryReport::new("CPU assembler (host, f64)");
        let p = &self.pattern;
        let mut add = |name: &str, bytes, note: String| m.add(name, MemSpace::Host, bytes, note);
        add(
            "CSR pattern",
            vec_bytes(&p.row_ptr) + vec_bytes(&p.col_idx),
            format!("u32: {} rows, nnz = {}", p.nrows, p.nnz()),
        );
        add(
            "scatter map",
            vec_bytes(&self.map_ptr) + vec_bytes(&self.scatter),
            format!("u32: {}, one per node pair", self.scatter.len()),
        );
        let elems = &self.colors.elems;
        add(
            "color lists",
            vec_bytes(elems),
            format!("u32: {}", elems.len()),
        );
        add(
            "K values",
            vec_bytes(&self.k),
            format!("f64: {}", self.k.len()),
        );
        add("R", vec_bytes(&self.r), format!("f64: {}", self.r.len()));
        m
    }
    /// Copy of the global residual `R = f_int - f_ext`.
    pub fn residual(&self) -> Vec<f64> {
        values(&self.r)
    }
}

/// Store the field writes of one color in parallel. The elements ascend over all
/// tasks, so each task owns a separate slice of the field.
fn write_fields(data: &mut GlobalData, tasks: &[FieldWrites]) -> Result<()> {
    let mut names: Vec<&str> = Vec::new();
    for (_, name, _) in tasks.iter().flatten() {
        if !names.contains(&name.as_str()) {
            names.push(name);
        }
    }
    for name in names {
        let field = data.field_mut(name)?;
        let ncomp = field.ncomp();
        let mut rest = &mut field.data[..];
        let mut start = 0;
        let mut slices = Vec::with_capacity(tasks.len());
        for task in tasks {
            let end = task.last().map_or(start, |(e, ..)| e + 1);
            let (slice, tail) = rest.split_at_mut((end - start) * ncomp);
            slices.push((start, slice, task));
            (rest, start) = (tail, end);
        }
        slices.into_par_iter().for_each(|(start, slice, task)| {
            for (e, _, v) in task.iter().filter(|(_, n, _)| n == name) {
                let i = (e - start) * ncomp;
                slice[i..i + ncomp].copy_from_slice(v);
            }
        });
    }
    Ok(())
}
