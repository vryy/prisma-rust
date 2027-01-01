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
//!
//! [`LoadPath`] follows the equilibrium beyond limit points, where the load that a
//! structure carries falls, with the [arc-length method](crate::arc_length).

use crate::amg::sparse::dot;
use crate::amg::{Amg, AmgOptions};
use crate::arc_length::{ArcLength, ArcLengthOptions, PathProblem, PathStep, Solved};
use crate::cpu;
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::gpu::{GpuAssembler, GpuContext, GpuMinres, GpuPreconditioner, Precision};
use crate::ilu::{BlockIlu, IluPattern};
use crate::ldl::SparseLdl;
use crate::memory::{MemSpace, MemoryReport};
use crate::newton::{self, Criterion, NewtonOptions, NewtonStats, NonlinearProblem};
use crate::plugin::PluginManager;
use crate::solver::{self, Equilibration};
use crate::sparsity::CsrMatrix;

/// Solves `K du = rhs`, with the boundary conditions already applied, and
/// returns the iterations. `du` is zero on entry. For [`Criterion::Work`] it must fail
/// if `K` is not positive definite, as conjugate gradients do.
pub type LinearSolver<'a> =
    dyn FnMut(&CsrMatrix, &GlobalData, &[f64], &mut [f64]) -> Result<usize> + 'a;

/// Solves for the tangent at the current state without a matrix: the arguments are the model,
/// the right-hand side, the prescribed `(dof, value)` and the solution, zero on entry.
/// Returns the iterations. See [`GpuMatrixFree::solve`](crate::gpu::GpuMatrixFree::solve).
pub type MatrixFreeSolver<'a> =
    dyn FnMut(&GlobalData, &[f64], &[(usize, f64)], &mut [f64]) -> Result<usize> + 'a;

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
    /// Also converged when the norm of the forces out of balance is at most this, whatever the
    /// correction. For soil at failure, where `K` is almost singular and tiny forces go with large
    /// corrections. An absolute value, so choose it relative to the load; 0, the default, turns
    /// it off.
    pub residual_tol: f64,
    /// Linear solves without line search before giving up.
    pub max_iter: usize,
    /// The same with line search, which needs more in large steps.
    pub max_iter_line_search: usize,
    pub line_search: LineSearch,
    /// When the line search accepts a step. [`Criterion::Work`], the default, needs a
    /// symmetric positive definite `K`. For materials with an unsymmetric tangent, such as
    /// [`MohrCoulomb`](crate::materials::MohrCoulomb), use [`Criterion::Residual`].
    pub criterion: Criterion,
}

impl Default for StaticsOptions {
    fn default() -> Self {
        Self {
            tol: 1e-8,
            residual_tol: 0.0,
            max_iter: 20,
            max_iter_line_search: 50,
            line_search: LineSearch::WhenNeeded,
            criterion: Criterion::Work,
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

/// GMRES with SA-AMG on the CPU, for [`Statics::linear_solver`]. `K` need not be symmetric
/// or positive definite, but the further it is from that, the more iterations it takes.
pub fn solve_amg_gmres(
    k: &CsrMatrix,
    data: &GlobalData,
    rhs: &[f64],
    du: &mut [f64],
) -> Result<usize> {
    let mut amg = Amg::for_model(k, data, &AmgOptions::default())?;
    Ok(solver::gmres_with(k, rhs, du, &mut amg, 1e-10, 2000)?.iterations)
}

/// GMRES with an incomplete LU ([`BlockIlu`]) on the CPU, for [`Statics::linear_solver`].
/// For the unsymmetric `K` of nonassociated plasticity near failure it needs far fewer
/// iterations than [`solve_amg_gmres`], at least on 2-D meshes; for large meshes in 3-D the
/// factors take much memory.
pub fn solve_ilu_gmres(
    k: &CsrMatrix,
    data: &GlobalData,
    rhs: &[f64],
    du: &mut [f64],
) -> Result<usize> {
    let pattern = IluPattern::new(&k.pattern, data.ndof_per_node, 2);
    let mut ilu = BlockIlu::new(&pattern, k)?;
    Ok(solver::gmres_with(k, rhs, du, &mut ilu, 1e-10, 2000)?.iterations)
}

/// One load increment, or time step if there is [pore water](crate::elements::pore_water): the
/// last of `dim + 1` dofs of a node is then its pressure. With a [nonlocal](crate::elements::implicit_gradient)
/// material it is the nonlocal variable. Such a system is scaled before the
/// linear solver gets it, and needs one for indefinite or unsymmetric matrices. Dead loads in `external_force` and any kinematics and
/// material; history is not committed.
pub struct Statics<'a> {
    data: &'a mut GlobalData,
    plugins: &'a PluginManager,
    prescribed: &'a [(usize, f64)],
    ties: &'a [(usize, usize)],
    gpu: Option<&'a GpuAssembler<'a>>,
    linear_solver: Option<&'a mut LinearSolver<'a>>,
    matrix_free: Option<&'a mut MatrixFreeSolver<'a>>,
}

/// The dof that decides over each dof. Fails if tied dofs are not equal in `x`.
fn check_ties(x: &[f64], ties: &[(usize, usize)]) -> Result<Vec<usize>> {
    if ties.is_empty() {
        return Ok(Vec::new());
    }
    let masters = solver::resolve_ties(x.len(), ties)?;
    match (0..x.len()).find(|&i| x[i] != x[masters[i]]) {
        None => Ok(masters),
        Some(i) => Err(Error::Solver(format!(
            "tied dofs {i} and {} have different displacements at the start",
            masters[i]
        ))),
    }
}

/// Move the residual of tied dofs to those that decide over them.
fn gather_ties(r: &mut [f64], masters: &[usize]) {
    for (i, &m) in masters.iter().enumerate() {
        if m != i {
            r[m] += std::mem::take(&mut r[i]);
        }
    }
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
            ties: &[],
            gpu: None,
            linear_solver: None,
            matrix_free: None,
        }
    }
    /// Keep dofs equal to others, given as `(slave, master)`, see [`solver::tie_dofs`]. They
    /// must be equal at the start. If one of them is prescribed, so must the other be.
    pub fn ties(mut self, ties: &'a [(usize, usize)]) -> Self {
        self.ties = ties;
        self
    }
    /// Assemble on the GPU instead of the CPU.
    pub fn gpu(mut self, asm: Option<&'a GpuAssembler<'a>>) -> Self {
        self.gpu = asm;
        self
    }
    /// Use this instead of SA-AMG-PCG on the CPU, for example [`solve_ilu_gmres`] or
    /// [`solve_amg_gmres`] if `K` is not symmetric.
    pub fn linear_solver(mut self, solver: &'a mut LinearSolver<'a>) -> Self {
        self.linear_solver = Some(solver);
        self
    }

    /// Solve without `K`, for an assembler on the GPU. Not with [`ties`](Self::ties), pore
    /// pressure or a nonlocal variable.
    pub fn matrix_free(mut self, solver: &'a mut MatrixFreeSolver<'a>) -> Self {
        self.matrix_free = Some(solver);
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
        let masters = check_ties(&start, self.ties)?;
        let x = &self.data.coords().data;
        let (lo, hi) = (x.iter()).fold((f64::MAX, f64::MIN), |(l, h), &x| (l.min(x), h.max(x)));
        let dim = self.data.dim;
        let extra = self.data.ndof_per_node == dim + 1;
        let nonlocal = extra && crate::elements::implicit_gradient::is_nonlocal(self.data);
        let pressure = extra.then_some((dim, hi - lo));
        if self.matrix_free.is_some() && (self.gpu.is_none() || extra || !self.ties.is_empty()) {
            return Err(Error::Solver(
                "the solution without K needs an assembler on the GPU, and is not for tied dofs, \
                 pore pressure or a nonlocal variable"
                    .into(),
            ));
        }
        let mut problem = Equilibrium {
            data: self.data,
            plugins: self.plugins,
            gpu: self.gpu,
            linear_solver: self.linear_solver,
            matrix_free: self.matrix_free,
            fixed: self.prescribed.iter().map(|&(d, _)| (d, 0.0)).collect(),
            ties: self.ties,
            masters,
            k: None,
            pressure,
            nonlocal,
            volume_weight: None,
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
    matrix_free: Option<&'a mut MatrixFreeSolver<'a>>,
    /// Prescribed dofs with their increment, zero.
    fixed: Vec<(usize, f64)>,
    /// `(slave, master)`, and the dof that decides over each dof.
    ties: &'a [(usize, usize)],
    masters: Vec<usize>,
    /// `K` at the last residual, if it was assembled on the CPU.
    k: Option<CsrMatrix>,
    /// If the last dof of each node is a pore pressure, or a nonlocal variable: displacements per
    /// node and the size of the model.
    pressure: Option<(usize, f64)>,
    /// Whether it is a nonlocal variable.
    nonlocal: bool,
    /// With pore pressure: force per volume, to measure the balance of the water in the same
    /// unit as the forces. The same for the equation of the nonlocal variable.
    volume_weight: Option<f64>,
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
            tol: opts.residual_tol,
            dx_tol: opts.tol,
            min_iter: 0,
            max_iter: match search {
                true => opts.max_iter_line_search,
                false => opts.max_iter,
            } - first.is_some() as usize,
            line_search: search,
            criterion: opts.criterion,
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
        if let Some(solve) = &mut self.matrix_free {
            return solve(self.data, rhs, prescribed, dx);
        }
        let mut k = match (self.k.take(), self.gpu) {
            (None, Some(asm)) => asm.download_stiffness()?,
            (k, _) => k.expect("assembled with the residual"),
        };
        if !self.ties.is_empty() {
            solver::tie_dofs(&mut k, rhs, self.ties)?;
        }
        solver::apply_dirichlet(&mut k, rhs, prescribed);
        // forces and volumes of water differ by many orders of magnitude
        let scaling = self.pressure.map(|_| Equilibration::new(&mut k));
        if let Some(s) = &scaling {
            s.apply(rhs);
        }
        let iterations = match &mut self.linear_solver {
            Some(solve) => solve(&k, self.data, rhs, dx)?,
            None => solver::amg_pcg(&k, self.data, rhs, dx, 1e-10, 2000)?.iterations,
        };
        if let Some(s) = &scaling {
            s.apply(dx);
        }
        if !self.ties.is_empty() {
            solver::copy_tied(dx, self.ties)?;
        }
        Ok(iterations)
    }
}

impl NonlinearProblem for Equilibrium<'_> {
    /// Without the reactions at prescribed dofs.
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> Result<()> {
        let u = &mut self.data.field_mut(names::DISPLACEMENT)?.data;
        u.copy_from_slice(x);
        let values = match self.gpu {
            Some(asm) => {
                let finite = asm.assemble_state(self.data, self.plugins)?;
                self.k = None;
                match finite {
                    true => asm.download_residual()?,
                    false => vec![f64::NAN; r.len()],
                }
            }
            None => {
                let (k, r) = cpu::assemble(self.data, self.plugins)?;
                self.k = Some(k);
                r
            }
        };
        r.copy_from_slice(&values);
        if let (Some((dim, _)), None) = (self.pressure, self.volume_weight) {
            if let (None, Some(asm)) = (&self.k, self.gpu) {
                self.k = Some(asm.download_stiffness()?);
            }
            self.volume_weight = (self.k.as_ref()).map(|k| match self.nonlocal {
                true => nonlocal_weight(k, dim),
                false => volume_weight(k, dim),
            });
        }
        gather_ties(r, &self.masters);
        self.fixed.iter().for_each(|&(d, _)| r[d] = 0.0);
        Ok(())
    }
    fn norm(&self, r: &[f64]) -> f64 {
        let (Some((dim, _)), Some(w)) = (self.pressure, self.volume_weight) else {
            return dot(r, r).sqrt();
        };
        let nodes = r.chunks(dim + 1);
        let sum = nodes.map(|r| dot(&r[..dim], &r[..dim]) + (w * r[dim]).powi(2));
        sum.sum::<f64>().sqrt()
    }
    /// With pore pressure the displacements decide. The equations are linear in the pressure, so
    /// after a full step only the displacement leaves an error. Its size can be zero in undrained
    /// soil; steps far below the size of the model are then round-off.
    fn is_last_step(&self, dx: &[f64], x: &[f64], tol: f64) -> bool {
        let Some((dim, size)) = self.pressure else {
            return dot(dx, dx).sqrt() <= tol * dot(x, x).sqrt();
        };
        let norm = |v: &[f64]| {
            let u = v.chunks(dim + 1).flat_map(|v| &v[..dim]);
            u.map(|v| v * v).sum::<f64>().sqrt()
        };
        let nodes = (x.len() / (dim + 1)) as f64;
        // a nonlocal variable has a say in the stress; porosity and damage are of the order of 1
        let last = |v: &[f64]| {
            let v = v.iter().skip(dim).step_by(dim + 1);
            v.map(|v| v * v).sum::<f64>().sqrt()
        };
        if self.nonlocal && last(dx) > tol * last(x).max(1e-2 * nodes.sqrt()) {
            return false;
        }
        norm(dx) <= tol * norm(x).max(1e-6 * size * nodes.sqrt())
    }
    fn solve_linear(&mut self, rhs: &[f64], dx: &mut [f64]) -> Result<usize> {
        let fixed = std::mem::take(&mut self.fixed);
        let result = self.solve_system(&mut rhs.to_vec(), dx, &fixed);
        self.fixed = fixed;
        result
    }
}

/// Largest stiffness over the largest coupling of forces and pressure, an area: the force that
/// goes with a volume.
fn volume_weight(k: &CsrMatrix, dim: usize) -> f64 {
    let p = &k.pattern;
    let (mut stiffness, mut area) = (0.0f64, 0.0f64);
    for i in (0..k.nrows()).filter(|i| i % (dim + 1) != dim) {
        for s in p.row_ptr[i] as usize..p.row_ptr[i + 1] as usize {
            let largest = match p.col_idx[s] as usize % (dim + 1) == dim {
                true => &mut area,
                false => &mut stiffness,
            };
            *largest = largest.max(k.values[s].abs());
        }
    }
    let w = stiffness / area;
    if w.is_finite() && w > 0.0 { w } else { 1.0 }
}

/// The same for a nonlocal variable, whose equation is that of an energy: the ratio of the
/// largest stiffnesses makes both residuals energies relative to their own stiffness.
fn nonlocal_weight(k: &CsrMatrix, dim: usize) -> f64 {
    let mut largest = [0.0f64; 2];
    for i in 0..k.nrows() {
        if let Some(s) = k.pattern.find(i, i) {
            let m = &mut largest[usize::from(i % (dim + 1) == dim)];
            *m = m.max(k.values[s].abs());
        }
    }
    let w = (largest[0] / largest[1]).sqrt();
    if w.is_finite() && w > 0.0 { w } else { 1.0 }
}

/// Solves `K x_i = rhs_i` for every `i`, with the boundary conditions already applied.
/// `x` is zero on entry. `K` is symmetric if the material's tangent is, but not
/// positive definite on unstable parts of the path.
pub type PathSolver<'a> =
    dyn FnMut(&CsrMatrix, &GlobalData, &[Vec<f64>], &mut [Vec<f64>]) -> Result<Solved> + 'a;

/// Direct solution with [`SparseLdl`], the default of [`LoadPath`]. Counts the negative
/// eigenvalues. For symmetric `K`.
pub fn solve_direct(
    k: &CsrMatrix,
    data: &GlobalData,
    rhs: &[Vec<f64>],
    x: &mut [Vec<f64>],
) -> Result<Solved> {
    // After assembly in f32, K is symmetric only to round-off. Close to a limit point
    // that is as large as its smallest eigenvalue.
    let mut k = k.clone();
    let asymmetry = k.symmetrize();
    if asymmetry > 1e-5 {
        return Err(Error::Solver(format!(
            "K is not symmetric (relative difference {asymmetry:.1e}); use another linear solver"
        )));
    }
    let f = SparseLdl::new(&k, data.ndof_per_node)?;
    for (b, x) in rhs.iter().zip(x) {
        f.solve_refined(&k, b, x)?;
    }
    Ok(Solved {
        iterations: 0,
        negative: Some(f.negative()),
        // the factors, the symmetric K, and the vectors of the refinement
        host_bytes: f.memory_bytes() + matrix_bytes(&k) + 3 * 8 * k.nrows(),
        ..Default::default()
    })
}

/// MINRES with SA-AMG, for [`LoadPath::linear_solver`]. For symmetric `K`. Needs less
/// memory than [`solve_direct`] on large compact meshes, but does not count the negative
/// eigenvalues. [`solve_amg_minres_gpu`] does the same on the GPU.
pub fn solve_amg_minres(
    k: &CsrMatrix,
    data: &GlobalData,
    rhs: &[Vec<f64>],
    x: &mut [Vec<f64>],
) -> Result<Solved> {
    let mut amg = Amg::for_model(k, data, &indefinite_options())?;
    let solved = each(rhs, x, |b, x| {
        let s = solver::minres_with(k, b, x, &mut amg, MINRES_RTOL, MINRES_ITERATIONS)?;
        Ok((s.iterations, s.rel_residual))
    })?;
    Ok(Solved {
        // MINRES itself needs eight vectors
        host_bytes: amg.memory_bytes() + 8 * 8 * k.nrows(),
        setup_seconds: amg.setup_seconds(),
        report: amg.report(),
        ..solved
    })
}

/// [`solve_amg_minres`] with the iteration on the GPU ([`GpuMinres`]) and the AMG setup
/// on the CPU, for [`LoadPath::linear_solver`]. In f32, iterative refinement can fail
/// close to a limit point, because rounding changes the smallest eigenvalue of `K`; the
/// path then has to be followed in f64 or with another solver.
#[allow(clippy::type_complexity)] // the arguments of `PathSolver`
pub fn solve_amg_minres_gpu<'a>(
    ctx: &'a GpuContext,
    precision: Precision,
) -> impl FnMut(&CsrMatrix, &GlobalData, &[Vec<f64>], &mut [Vec<f64>]) -> Result<Solved> + 'a {
    move |k, data, rhs, x| {
        let amg = Amg::for_model(k, data, &indefinite_options())?;
        let minres = GpuMinres::new(ctx, k, GpuPreconditioner::Amg(&amg), precision)?;
        let solved = each(rhs, x, |b, x| {
            let s = minres.solve(k, b, x, MINRES_RTOL, MINRES_ITERATIONS)?;
            Ok((s.iterations, s.rel_residual))
        })?;
        Ok(Solved {
            // two vectors for the refinement
            host_bytes: amg.memory_bytes() + 2 * 8 * k.nrows(),
            device_bytes: minres.device_bytes(),
            setup_seconds: amg.setup_seconds(),
            report: amg.report(),
            ..solved
        })
    }
}

const MINRES_RTOL: f64 = 1e-9;
const MINRES_ITERATIONS: usize = 5000;

fn indefinite_options() -> AmgOptions {
    AmgOptions {
        indefinite: true,
        ..Default::default()
    }
}

/// Solve for every right-hand side with `solve`, which returns the iterations and the
/// relative residual.
fn each(
    rhs: &[Vec<f64>],
    x: &mut [Vec<f64>],
    mut solve: impl FnMut(&[f64], &mut [f64]) -> Result<(usize, f64)>,
) -> Result<Solved> {
    let mut iterations = 0;
    for (b, x) in rhs.iter().zip(x) {
        let (its, residual) = solve(b, x)?;
        iterations += its;
        // round-off near a limit point is no problem, anything more is
        if residual > 1e-5 {
            return Err(Error::Solver(format!(
                "MINRES stopped at a residual of {residual:.1e}"
            )));
        }
    }
    Ok(Solved {
        iterations,
        ..Default::default()
    })
}

fn matrix_bytes(k: &CsrMatrix) -> usize {
    k.memory_report("K").total(MemSpace::Host)
}

/// What an [`Interaction`] adds to the equations.
#[derive(Clone, Debug, Default)]
pub struct Reaction {
    /// To `R`, for every dof: the derivative of an energy by the displacement.
    pub r: Vec<f64>,
    /// To `K`, as `(row, column, value)`: the derivative of `r`. Entries for the same place are
    /// added.
    pub k: Vec<(u32, u32, f64)>,
}

/// Forces between parts of a model that no element has, such as
/// [contact](crate::contact::shell). For [`LoadPath::interaction`].
pub trait Interaction {
    /// At this `displacement`. After an error the step is halved.
    fn evaluate(&mut self, displacement: &[f64]) -> Result<Reaction>;
}

/// To look at it between the steps, while the path has it.
impl<T: Interaction> Interaction for &std::cell::RefCell<T> {
    fn evaluate(&mut self, displacement: &[f64]) -> Result<Reaction> {
        self.borrow_mut().evaluate(displacement)
    }
}

/// The equilibrium path of a solid under loads that grow in proportion to a load factor
/// `λ`, stable or not. Follows it through snap-through, where the load falls, and
/// snap-back, where the displacement of the load falls too.
///
/// ```no_run
/// # use prisma::{*, arc_length::ArcLengthOptions, statics::LoadPath};
/// # fn f(data: &mut GlobalData, plugins: &PluginManager, bc: &[(usize, f64)]) -> Result<()> {
/// // `external_force` holds the load at the load factor 1
/// let mut path = LoadPath::new(data, plugins, bc)?;
/// while path.load() < 1.0 {
///     let step = path.step(&ArcLengthOptions::default())?;
///     let u = path.data().field(names::DISPLACEMENT)?;
///     println!("{} {} {:?}", step.load, u.get(0, 0), step.negative);
/// }
/// # Ok(()) }
/// ```
///
/// It goes straight on where another path branches off. To follow the other one, for
/// buckling, give the mesh or the load a small imperfection.
pub struct LoadPath<'a> {
    problem: PathEquilibrium<'a>,
    path: ArcLength,
}

struct PathEquilibrium<'a> {
    data: &'a mut GlobalData,
    plugins: &'a PluginManager,
    /// Loads and prescribed displacements at the load factor 1.
    force: Vec<f64>,
    prescribed: &'a [(usize, f64)],
    /// `(slave, master)`, and the dof that decides over each dof.
    ties: &'a [(usize, usize)],
    masters: Vec<usize>,
    cpu: Option<cpu::CpuAssembler>,
    gpu: Option<&'a GpuAssembler<'a>>,
    linear_solver: Option<&'a mut PathSolver<'a>>,
    interaction: Option<&'a mut dyn Interaction>,
    /// Its part of `K` at the last residual.
    interaction_k: Vec<(u32, u32, f64)>,
    /// The last residual, with the forces at supports and tied dofs.
    reactions: Vec<f64>,
    /// Largest so far, in bytes: `K` for the linear solver, and the memory of the solver
    /// on the host and on the GPU.
    memory: [usize; 3],
    /// Of the preconditioners: number, seconds for the setup, description of the last.
    preconditioner: (usize, f64, String),
}

impl<'a> LoadPath<'a> {
    /// `external_force` and `prescribed`, as `(dof, displacement)`, hold the values at
    /// the load factor 1. The path starts at `displacement` with the load factor 0.
    pub fn new(
        data: &'a mut GlobalData,
        plugins: &'a PluginManager,
        prescribed: &'a [(usize, f64)],
    ) -> Result<Self> {
        let x = data.field(names::DISPLACEMENT)?.data.clone();
        Ok(Self {
            problem: PathEquilibrium {
                force: data.field(names::EXTERNAL_FORCE)?.data.clone(),
                data,
                plugins,
                prescribed,
                ties: &[],
                masters: Vec::new(),
                cpu: None,
                gpu: None,
                linear_solver: None,
                interaction: None,
                interaction_k: Vec::new(),
                reactions: Vec::new(),
                memory: [0; 3],
                preconditioner: Default::default(),
            },
            path: ArcLength::new(x, 0.0),
        })
    }
    /// `displacement` is the equilibrium at this load factor instead, for example from
    /// [`Statics`].
    pub fn start_at(mut self, load: f64) -> Self {
        self.path = ArcLength::new(self.path.x().to_vec(), load);
        self
    }
    /// Keep dofs equal to others, given as `(slave, master)`, see [`solver::tie_dofs`].
    /// Fails if they are not equal at the start, or if one dof is tied twice.
    pub fn ties(mut self, ties: &'a [(usize, usize)]) -> Result<Self> {
        let masters = check_ties(self.path.x(), ties)?;
        self.problem.ties = ties;
        self.problem.masters = masters;
        Ok(self)
    }
    /// Assemble on the GPU instead of the CPU.
    pub fn gpu(mut self, asm: Option<&'a GpuAssembler<'a>>) -> Self {
        self.problem.gpu = asm;
        self
    }
    /// Use this instead of [`solve_direct`]. It must allow an indefinite `K`; conjugate
    /// gradients do not.
    pub fn linear_solver(mut self, solver: &'a mut PathSolver<'a>) -> Self {
        self.problem.linear_solver = Some(solver);
        self
    }

    /// Forces that no element has, such as [contact](crate::contact::shell). `K` gets entries
    /// where the parts of the model touch, which [`tie_dofs`](solver::tie_dofs) does not see.
    pub fn interaction(mut self, interaction: &'a mut dyn Interaction) -> Self {
        self.problem.interaction = Some(interaction);
        self
    }

    /// `R` for every dof after a step, zero but for the forces of the supports, and those between
    /// tied dofs. With the forces of [`Self::interaction`].
    pub fn reactions(&self) -> &[f64] {
        &self.problem.reactions
    }
    /// Load factor of the current point.
    pub fn load(&self) -> f64 {
        self.path.load()
    }
    /// The model, with `displacement` and `external_force` at the current point.
    pub fn data(&self) -> &GlobalData {
        self.problem.data
    }
    /// To compute stresses, or to commit the history of the material after a step.
    /// Changing `displacement` or `external_force` has no effect on the path.
    pub fn data_mut(&mut self) -> &mut GlobalData {
        self.problem.data
    }

    /// Where the memory goes, on the host and on the GPU: the model, the assembler, and
    /// the largest linear system and solver so far. Not included is what is needed only
    /// for a moment inside the setup of a solver.
    pub fn memory_report(&self) -> MemoryReport {
        let p = &self.problem;
        let mut m = MemoryReport::new("Memory");
        let [matrix, solver_host, solver_device] = p.memory;
        let n = self.path.x().len();
        let data = p.data.memory_report().total(MemSpace::Host);
        m.add("model", MemSpace::Host, data, "mesh and fields");
        let assembler = match (p.gpu, &p.cpu) {
            (Some(asm), _) => asm.memory_report(),
            (None, Some(cpu)) => cpu.memory_report(),
            _ => MemoryReport::default(),
        };
        let bytes = assembler.total(MemSpace::Host);
        m.add("assembler", MemSpace::Host, bytes, "");
        m.add("K", MemSpace::Host, matrix, "copy for the linear solver");
        // the load, the displacement and the tangent at the start of the step, its
        // change, the new displacement, R, two right-hand sides, two solutions and
        // their copies
        let note = format!("12 of the path, f64 x {n}");
        m.add("vectors", MemSpace::Host, 12 * 8 * n, note);
        let note = "factors, or preconditioner and work vectors";
        m.add("linear solver", MemSpace::Host, solver_host, note);
        if let Some(asm) = p.gpu {
            let persistent = asm.device_bytes();
            m.add("assembler", MemSpace::Device, persistent, "");
            let staging = assembler.total(MemSpace::Device) - persistent;
            m.add("staging", MemSpace::Device, staging, "while K is read back");
        }
        if solver_device > 0 {
            let note = "K, preconditioner and work vectors";
            m.add("linear solver", MemSpace::Device, solver_device, note);
        }
        m
    }

    /// How many preconditioners were built and the seconds that took, and a description of
    /// the last one, for example the AMG hierarchy. `None` for a solver without one.
    pub fn preconditioner_report(&self) -> Option<(usize, f64, &str)> {
        let (count, seconds, report) = &self.problem.preconditioner;
        (*count > 0).then_some((*count, *seconds, report))
    }

    /// Go to the next equilibrium. History is not committed; do that after every step.
    /// After an error the model is as it was before the step.
    pub fn step(&mut self, opts: &ArcLengthOptions) -> Result<PathStep> {
        let result = self.path.step(&mut self.problem, opts);
        if result.is_err() {
            let (x, load) = (self.path.x(), self.path.load());
            self.problem.apply(x, load)?;
        }
        result
    }
}

impl PathEquilibrium<'_> {
    fn apply(&mut self, x: &[f64], load: f64) -> Result<()> {
        let u = &mut self.data.field_mut(names::DISPLACEMENT)?.data;
        u.copy_from_slice(x);
        let f = &mut self.data.field_mut(names::EXTERNAL_FORCE)?.data;
        (f.iter_mut().zip(&self.force)).for_each(|(f, p)| *f = load * p);
        Ok(())
    }
}

impl PathProblem for PathEquilibrium<'_> {
    /// At prescribed dofs, the distance from the prescribed value.
    fn residual(&mut self, x: &[f64], load: f64, r: &mut [f64]) -> Result<()> {
        self.apply(x, load)?;
        let values = match self.gpu {
            Some(asm) => {
                asm.upload_field(self.data, names::EXTERNAL_FORCE)?;
                match asm.assemble_state(self.data, self.plugins)? {
                    true => asm.download_residual()?,
                    false => vec![f64::NAN; r.len()],
                }
            }
            None => {
                let data = &mut *self.data;
                let cpu = (self.cpu).get_or_insert_with(|| cpu::CpuAssembler::new(data));
                cpu.assemble(data, self.plugins)?;
                cpu.residual()
            }
        };
        r.copy_from_slice(&values);
        if let Some(interaction) = &mut self.interaction {
            let add = interaction.evaluate(x)?;
            r.iter_mut().zip(&add.r).for_each(|(r, a)| *r += a);
            self.interaction_k = add.k;
        }
        self.reactions.clear();
        self.reactions.extend_from_slice(r);
        gather_ties(r, &self.masters);
        for &(d, v) in self.prescribed {
            r[d] = x[d] - load * v;
        }
        Ok(())
    }

    fn solve_linear(
        &mut self,
        r: Option<&[f64]>,
        tangent: &mut [f64],
        correction: &mut [f64],
    ) -> Result<Solved> {
        let mut k = match (self.gpu, &self.cpu) {
            (Some(asm), _) => asm.download_stiffness()?,
            (None, cpu) => (cpu.as_ref())
                .expect("assembled with the residual")
                .stiffness(),
        };
        let mut load = self.force.clone();
        solver::tie_dofs(&mut k, &mut load, self.ties)?;
        if !self.interaction_k.is_empty() {
            let mut entries = self.interaction_k.clone();
            if !self.masters.is_empty() {
                for (i, j, _) in &mut entries {
                    *i = self.masters[*i as usize] as u32;
                    *j = self.masters[*j as usize] as u32;
                }
            }
            k.add_entries(&entries);
        }
        // The elimination of the prescribed dofs changes K, so their part of the second
        // right-hand side comes first.
        let mut rhs = Vec::new();
        if let Some(r) = r {
            let mut b: Vec<f64> = r.iter().map(|r| -r).collect();
            let mut fixed = vec![0.0; b.len()];
            self.prescribed.iter().for_each(|&(d, _)| fixed[d] = -r[d]);
            if fixed.iter().any(|&f| f != 0.0) {
                let mut kf = vec![0.0; b.len()];
                k.spmv(&fixed, &mut kf);
                b.iter_mut().zip(&kf).for_each(|(b, f)| *b -= f);
            }
            self.prescribed.iter().for_each(|&(d, _)| b[d] = fixed[d]);
            rhs.push(b);
        }
        solver::apply_dirichlet(&mut k, &mut load, self.prescribed);
        rhs.push(load);
        let mut x = vec![vec![0.0; tangent.len()]; rhs.len()];
        let solved = match &mut self.linear_solver {
            Some(solve) => solve(&k, self.data, &rhs, &mut x)?,
            None => solve_direct(&k, self.data, &rhs, &mut x)?,
        };
        for x in &mut x {
            solver::copy_tied(x, self.ties)?;
        }
        let used = [matrix_bytes(&k), solved.host_bytes, solved.device_bytes];
        for (largest, used) in self.memory.iter_mut().zip(used) {
            *largest = used.max(*largest);
        }
        if !solved.report.is_empty() {
            self.preconditioner.0 += 1;
            self.preconditioner.1 += solved.setup_seconds;
            self.preconditioner.2.clone_from(&solved.report);
        }
        tangent.copy_from_slice(&x.pop().expect("one for the load"));
        if let Some(x) = x.pop() {
            correction.copy_from_slice(&x);
        }
        Ok(solved)
    }
}
