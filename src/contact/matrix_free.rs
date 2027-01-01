//! Apply the condensed contact tangent without forming K or Tᵀ K T.
use super::{Contact, ContactOptions, ContactStats, M3, SpMat};
use crate::amg::matrix_free::add_diagonal;
use crate::cpu;
use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::gpu::{GpuMatrixFree, Precision};
use crate::gpu::{GpuPcg, solver::ContactMaps};
use crate::kernel::Stage;
use crate::memory::{MemSpace, MemoryReport};
use crate::plugin::PluginManager;
use crate::solver::{Jacobi, pcg_operator};
use std::time::Instant;

#[derive(Default)]
pub(super) struct Operator<'a> {
    pub gpu: Option<GpuMatrixFree<'a>>,
    pub device_solve: bool,
    // The host kernels return dense local tangents. Keep them for one Newton
    // iteration so the material update runs only once per trial displacement.
    local: Vec<(Vec<usize>, Vec<f64>)>,
    diagonal: Vec<f64>,
}

impl Operator<'_> {
    pub fn assemble(&mut self, data: &mut GlobalData, plugins: &PluginManager) -> Result<Vec<f64>> {
        self.local.clear();
        self.diagonal = vec![0.0; data.num_dofs()];
        cpu::visit_stage(data, plugins, Stage::Assemble, |_, dofs, ke| {
            for (i, &d) in dofs.iter().enumerate() {
                self.diagonal[d] += ke[i * dofs.len() + i];
            }
            self.local.push((dofs.to_vec(), ke));
        })
    }

    pub fn diagonal(&self, data: &GlobalData) -> Result<Vec<f64>> {
        if let Some(gpu) = &self.gpu {
            let mut diagonal = vec![0.0; data.num_dofs()];
            gpu.element_matrices(&mut |batch| add_diagonal(data, &batch, &mut diagonal))?;
            Ok(diagonal)
        } else {
            Ok(self.diagonal.clone())
        }
    }

    pub fn product(&self, x: &[f64]) -> Result<Vec<f64>> {
        if let Some(gpu) = &self.gpu {
            return gpu.product(x);
        }
        let mut y = vec![0.0; x.len()];
        for (dofs, ke) in &self.local {
            for (&i, row) in dofs.iter().zip(ke.chunks_exact(dofs.len())) {
                y[i] += row.iter().zip(dofs).map(|(a, &j)| a * x[j]).sum::<f64>();
            }
        }
        Ok(y)
    }
}

// diag(Aᵀ D A), using D = I for the transverse friction operator.
fn add_diagonal_product(a: &SpMat, diagonal: Option<&[f64]>, out: &mut [f64]) {
    for i in 0..a.nrows {
        let (cols, values) = a.view().row(i);
        let d = diagonal.map_or(1.0, |v| v[i]);
        for (&j, &v) in cols.iter().zip(values) {
            out[j as usize] += d * v * v;
        }
    }
}

impl Contact<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_free(
        &mut self,
        data: &GlobalData,
        (t, tt, across): (&SpMat, &SpMat, Option<&SpMat>),
        removed: &[M3],
        loaded: &[f64],
        c: &[f64],
        jump: &[(usize, f64)],
        v: &mut [f64],
        opts: &ContactOptions,
        clock: Instant,
        stats: &mut ContactStats,
    ) -> Result<()> {
        let op = self.free.as_ref().unwrap();
        let (n, dim) = (v.len(), data.dim);
        let diagonal = op.diagonal(data)?;
        let mut pre = vec![0.0; n];
        add_diagonal_product(t, Some(&diagonal), &mut pre);
        let friction = across.map(|g| g.view().matmul(t.view()));
        if let Some(gt) = &friction {
            add_diagonal_product(gt, None, &mut pre);
        }
        let friction_t = friction.as_ref().map(|gt| gt.view().transpose());
        let mut slip = vec![0.0; friction.as_ref().map_or(0, |g| g.nrows)];
        // Same positive stiffness on eliminated components as in condense().
        let mut blocks = Vec::new();
        for (a, node) in self.nodes.iter().enumerate() {
            if self.status[a].closed() {
                let first = node.node as usize * dim;
                let scale = diagonal[first..first + dim].iter().sum::<f64>() / dim as f64;
                for i in 0..dim {
                    pre[first + i] += scale * removed[a][i][i];
                }
                blocks.push((first, scale, &removed[a]));
            }
        }
        let mut tx = vec![0.0; n];
        let mut apply = |x: &[f64], y: &mut [f64]| -> Result<()> {
            t.view().spmv(x, &mut tx);
            tt.view().spmv(&op.product(&tx)?, y);
            if let (Some(gt), Some(transpose)) = (&friction, &friction_t) {
                gt.view().spmv(x, &mut slip);
                transpose.view().spmv_add(&slip, y);
            }
            for &(first, scale, q) in &blocks {
                for i in 0..dim {
                    y[first + i] += scale * (0..dim).map(|j| q[i][j] * x[first + j]).sum::<f64>();
                }
            }
            Ok(())
        };

        // Solve for a correction with zero prescribed entries. The Krylov
        // vectors stay in that subspace because Jacobi preserves zeros.
        let mut force = op.product(c)?;
        for (f, r) in force.iter_mut().zip(loaded) {
            *f += r;
        }
        let mut rhs = vec![0.0; n];
        tt.view().spmv(&force, &mut rhs);
        for &(d, value) in jump {
            v[d] = value;
        }
        if jump.iter().any(|&(_, value)| value != 0.0) {
            apply(v, &mut force)?;
            for (r, f) in rhs.iter_mut().zip(force) {
                *r += f;
            }
        }
        rhs.iter_mut().for_each(|r| *r = -*r);
        for &(d, _) in jump {
            rhs[d] = 0.0;
            pre[d] = 1.0;
        }
        // Slender beams can require several iterations per dof with Jacobi.
        let max_iter = (4 * n).max(4000);
        let tol = match &op.gpu {
            Some(gpu) if gpu.precision() == Precision::F32 => opts.linear_tol.max(1e-6),
            _ => opts.linear_tol,
        };
        self.hierarchy.clear();
        self.memory.clear();
        if let (true, Some(gpu), Some((ctx, _))) = (op.device_solve, &op.gpu, self.gpu) {
            // Q contains just the diagonal blocks on closed slave nodes.
            let mut q = SpMat {
                nrows: n,
                ncols: n,
                ptr: vec![0],
                ..Default::default()
            };
            blocks.sort_unstable_by_key(|b| b.0);
            for (first, scale, block) in blocks {
                q.ptr.resize(first + 1, q.idx.len() as u32);
                for row in &block[..dim] {
                    for (j, value) in row[..dim].iter().enumerate() {
                        q.idx.push((first + j) as u32);
                        q.val.push(scale * value);
                    }
                    q.ptr.push(q.idx.len() as u32);
                }
            }
            q.ptr.resize(n + 1, q.idx.len() as u32);
            let maps = ContactMaps {
                t: t.view(),
                transpose: tt.view(),
                friction: friction
                    .as_ref()
                    .zip(friction_t.as_ref())
                    .map(|(g, gt)| (g.view(), gt.view())),
                removed: q.view(),
            };
            gpu.set_fixed(jump)?;
            let inverse = pre
                .iter()
                .map(|&d| if d == 0.0 { 1.0 } else { d.recip() })
                .collect();
            let pcg = GpuPcg::contact(ctx, gpu, maps, inverse)?;
            self.memory.push(pcg.memory_report());
            stats.setup_seconds += clock.elapsed().as_secs_f64();
            let clock = Instant::now();
            // The prescribed jump is already accounted for in rhs.
            v.fill(0.0);
            let cg = pcg.solve_device(&rhs, v, tol, max_iter)?;
            if !cg.converged {
                return Err(Error::Solver(format!(
                    "matrix-free GPU contact PCG stopped after {} iterations at residual {:.1e}",
                    cg.iterations, cg.rel_residual
                )));
            }
            for &(d, value) in jump {
                v[d] = value;
            }
            stats.solve_seconds += clock.elapsed().as_secs_f64();
            stats.linear_iterations += cg.iterations;
            return Ok(());
        }
        let mut jacobi = Jacobi::from_diagonal(&pre);
        let mut memory = MemoryReport::new("Matrix-free contact");
        memory.add("diagonal", MemSpace::Host, n * 8, "Jacobi");
        let bytes = op
            .local
            .iter()
            .map(|(d, k)| std::mem::size_of_val(&d[..]) + std::mem::size_of_val(&k[..]))
            .sum();
        memory.add("element tangents and dofs", MemSpace::Host, bytes, "");
        self.memory.push(memory);
        stats.setup_seconds += clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let cg = pcg_operator(&rhs, v, rhs.clone(), &mut jacobi, tol, max_iter, |x, y| {
            apply(x, y)?;
            for &(d, _) in jump {
                y[d] = 0.0;
            }
            Ok(())
        })?;
        stats.solve_seconds += clock.elapsed().as_secs_f64();
        stats.linear_iterations += cg.iterations;
        Ok(())
    }
}
