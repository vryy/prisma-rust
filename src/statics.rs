//! Static equilibrium of solids by [Newton's method](crate::newton), with a line
//! search where it is needed.
//!
//! ```no_run
//! # use prisma::*;
//! # fn f(data: &mut GlobalData, plugins: &PluginManager, bc: &[(usize, f64)]) -> Result<()> {
//! // `external_force` holds the load, `displacement` the state to start from
//! let stats = statics::Statics::new(data, plugins, bc).solve(&statics::StaticsOptions::default())?;
//! println!("{} iterations", stats.newton.iterations);
//! # Ok(()) }
//! ```

use crate::cpu;
use crate::data::{GlobalData, names};
use crate::error::Result;
use crate::gpu::GpuAssembler;
use crate::newton::{self, Criterion, NewtonOptions, NewtonStats, NonlinearProblem};
use crate::plugin::PluginManager;
use crate::solver;
use crate::sparsity::CsrMatrix;

/// Solves `K du = rhs`, with the boundary conditions already applied, and
/// returns the iterations. `du` is zero on entry. Must fail if `K` is not
/// positive definite, as conjugate gradients do.
pub type LinearSolver<'a> =
    dyn FnMut(&CsrMatrix, &GlobalData, &[f64], &mut [f64]) -> Result<usize> + 'a;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LineSearch {
    Never,
    /// Full steps first, which need fewer iterations if they converge. If they
    /// do not, start again with the line search.
    #[default]
    WhenNeeded,
    Always,
}

#[derive(Clone, Copy, Debug)]
pub struct StaticsOptions {
    /// Converged when the last correction is at most this, relative to the
    /// displacement. About 1e-4 for assembly in f32.
    pub tol: f64,
    /// Linear solves without line search before giving up.
    pub max_iter: usize,
    /// The same with line search, which needs more in large steps.
    pub max_iter_line_search: usize,
    pub line_search: LineSearch,
}

impl Default for StaticsOptions {
    fn default() -> Self {
        Self {
            tol: 1e-8,
            max_iter: 20,
            max_iter_line_search: 50,
            line_search: LineSearch::WhenNeeded,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct StaticsStats {
    /// Of the attempt that converged.
    pub newton: NewtonStats,
    /// Whether that attempt used the line search.
    pub line_search: bool,
    /// Linear solves spent on an attempt without line search that failed.
    pub discarded: usize,
}

/// One load increment. Dead loads in `external_force` and any kinematics and
/// material; history is not committed.
pub struct Statics<'a> {
    data: &'a mut GlobalData,
    plugins: &'a PluginManager,
    prescribed: &'a [(usize, f64)],
    gpu: Option<&'a GpuAssembler<'a>>,
    linear_solver: Option<&'a mut LinearSolver<'a>>,
}

impl<'a> Statics<'a> {
    /// `prescribed` are `(dof, displacement)` at the end of the increment.
    pub fn new(
        data: &'a mut GlobalData,
        plugins: &'a PluginManager,
        prescribed: &'a [(usize, f64)],
    ) -> Self {
        Self {
            data,
            plugins,
            prescribed,
            gpu: None,
            linear_solver: None,
        }
    }
    /// Assemble on the GPU instead of the CPU.
    pub fn gpu(mut self, asm: Option<&'a GpuAssembler<'a>>) -> Self {
        self.gpu = asm;
        self
    }
    /// Use this instead of SA-AMG-PCG on the CPU.
    pub fn linear_solver(mut self, solver: &'a mut LinearSolver<'a>) -> Self {
        self.linear_solver = Some(solver);
        self
    }

    /// Find the equilibrium, starting from `displacement`. After an error
    /// `displacement` is the one before, so the load can be raised in smaller
    /// increments.
    pub fn solve(self, opts: &StaticsOptions) -> Result<StaticsStats> {
        if let Some(asm) = self.gpu {
            asm.upload_field(self.data, names::EXTERNAL_FORCE)?;
        }
        let start = self.data.field(names::DISPLACEMENT)?.data.clone();
        let mut problem = Equilibrium {
            data: self.data,
            plugins: self.plugins,
            gpu: self.gpu,
            linear_solver: self.linear_solver,
            fixed: self.prescribed.iter().map(|&(d, _)| (d, 0.0)).collect(),
            k: None,
        };
        let mut stats = StaticsStats::default();
        let mut result = Ok(());
        for search in [false, true] {
            let skipped = match search {
                false => LineSearch::Always,
                true => LineSearch::Never,
            };
            if opts.line_search == skipped {
                continue;
            }
            stats.discarded = stats.newton.iterations;
            stats.line_search = search;
            let mut x = start.clone();
            result = problem.attempt(&mut x, self.prescribed, opts, search, &mut stats.newton);
            if result.is_ok() {
                break;
            }
        }
        if let Err(e) = result {
            problem.data.field_mut(names::DISPLACEMENT)?.data = start;
            return Err(e);
        }
        Ok(stats)
    }
}

struct Equilibrium<'a> {
    data: &'a mut GlobalData,
    plugins: &'a PluginManager,
    gpu: Option<&'a GpuAssembler<'a>>,
    linear_solver: Option<&'a mut LinearSolver<'a>>,
    /// Prescribed dofs with their increment, zero.
    fixed: Vec<(usize, f64)>,
    /// `K` at the last residual, if it was assembled on the CPU.
    k: Option<CsrMatrix>,
}

impl Equilibrium<'_> {
    fn attempt(
        &mut self,
        x: &mut [f64],
        prescribed: &[(usize, f64)],
        opts: &StaticsOptions,
        search: bool,
        stats: &mut NewtonStats,
    ) -> Result<()> {
        *stats = NewtonStats::default();
        // Prescribed displacements are reached by one full step, in which the
        // rest of the body follows linearly. After that they are constant.
        let mut first = None;
        let jump: Vec<_> = (prescribed.iter().map(|&(d, v)| (d, v - x[d]))).collect();
        if jump.iter().any(|j| j.1 != 0.0) {
            let mut r = vec![0.0; x.len()];
            self.residual(x, &mut r)?;
            let norm = self.norm(&r);
            let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
            let mut dx = vec![0.0; x.len()];
            stats.iterations = 1;
            let its = self.solve_system(&mut rhs, &mut dx, &jump)?;
            x.iter_mut().zip(&dx).for_each(|(x, d)| *x += d);
            // exactly, not just to the tolerance of the linear solver
            prescribed.iter().for_each(|&(d, v)| x[d] = v);
            first = Some((its, norm));
        }
        let options = NewtonOptions {
            tol: 0.0,
            dx_tol: opts.tol,
            min_iter: 0,
            max_iter: match search {
                true => opts.max_iter_line_search,
                false => opts.max_iter,
            } - first.is_some() as usize,
            line_search: search,
            criterion: Criterion::Work,
            min_step: 1e-4,
        };
        let result = newton::solve(self, x, &options, stats);
        if let Some((its, norm)) = first {
            stats.iterations += 1;
            stats.linear_iterations += its;
            stats.residuals.insert(0, norm);
            stats.steps.insert(0, 1.0);
        }
        result
    }

    fn solve_system(
        &mut self,
        rhs: &mut [f64],
        dx: &mut [f64],
        prescribed: &[(usize, f64)],
    ) -> Result<usize> {
        let mut k = match (self.k.take(), self.gpu) {
            (None, Some(asm)) => asm.download_stiffness()?,
            (k, _) => k.expect("assembled with the residual"),
        };
        solver::apply_dirichlet(&mut k, rhs, prescribed);
        match &mut self.linear_solver {
            Some(solve) => solve(&k, self.data, rhs, dx),
            None => Ok(solver::amg_pcg(&k, self.data, rhs, dx, 1e-10, 2000)?.iterations),
        }
    }
}

impl NonlinearProblem for Equilibrium<'_> {
    /// Without the reactions at prescribed dofs.
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> Result<()> {
        let u = &mut self.data.field_mut(names::DISPLACEMENT)?.data;
        u.copy_from_slice(x);
        let values = match self.gpu {
            Some(asm) => {
                asm.upload_field(self.data, names::DISPLACEMENT)?;
                asm.assemble();
                asm.download_residual()?
            }
            None => {
                let (k, r) = cpu::assemble(self.data, self.plugins)?;
                self.k = Some(k);
                r
            }
        };
        r.copy_from_slice(&values);
        self.fixed.iter().for_each(|&(d, _)| r[d] = 0.0);
        Ok(())
    }
    fn solve_linear(&mut self, rhs: &[f64], dx: &mut [f64]) -> Result<usize> {
        let fixed = std::mem::take(&mut self.fixed);
        let result = self.solve_system(&mut rhs.to_vec(), dx, &fixed);
        self.fixed = fixed;
        result
    }
}
