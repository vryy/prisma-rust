//! Solver for the Navier-Stokes equations: liquids and gases, Newtonian or not,
//! from creeping to supersonic flow. See [`elements::flow`](crate::elements::flow)
//! for the equations and their discretisation, and
//! [`materials::viscosity`](crate::materials::viscosity) for the fluids.
//!
//! [`NavierStokes::step`] advances in time, and [`NavierStokes::steady`] looks for a
//! steady flow. All equations are solved together and implicitly, so the time step
//! is not limited by the speed of sound. Each step is one nonlinear system, solved
//! by [Newton's method with line search](crate::newton). There are two solvers for
//! its [linear systems](LinearSolver):
//!
//! * with a GPU, GMRES with an algebraic [multigrid method](crate::amg::schwarz), both
//!   [on the GPU](crate::gpu::gmres). The tangent does not leave the device;
//! * without one, [GMRES](crate::solver::gmres_with) with a [block ILU](crate::ilu),
//!   which gets more fill when GMRES converges too slowly.
//!
//! # Boundary conditions
//!
//! What is not [prescribed](NavierStokes::prescribe) at a node is found from the
//! equations there, with no heat flux and no viscous stress through the boundary.
//!
//! | boundary | prescribe |
//! |---|---|
//! | inflow, liquid or subsonic gas | velocity, temperature |
//! | inflow, supersonic | everything |
//! | outflow, liquid or subsonic gas | pressure |
//! | outflow, supersonic (but for a thin layer at a wall) | nothing |
//! | wall | velocity; also the temperature, unless the wall is adiabatic |
//! | symmetry, or a wall without friction | the normal velocity |
//!
//! Fluid must not enter through an outflow, because nothing says how warm it is. Place
//! that boundary where the flow really leaves, not along the stream.
//!
//! If the pressure is prescribed nowhere, a liquid needs it at one node.
//!
//! The elements at a subsonic inflow of gas must be longer in every direction than
//! `viscosity / (density * sound speed)`, about the mean free path of the molecules.
//! In smaller ones, which only a very rarefied gas has, the pressure at the inflow
//! is not stable unless it is prescribed as well.
//!
//! Friction heats the fluid. Where it does not flow away, at walls and in closed
//! vortices, only conduction limits the temperature, so do not make the
//! `prandtl_number` very large when looking for a steady flow.
//!
//! ```no_run
//! use prisma::{elements::{FlowPlugin, Shape}, flow::*, materials::Newtonian, *};
//! // lid-driven cavity, Re = 100
//! let (coords, conn) = mesh_gen::box_mesh(Shape::Q4, [32, 32, 0], [1.0; 3]);
//! let mut data = GlobalData::new(2, 4, coords)?;   // four dofs per node: p, u, v, T
//! data.add_block("liquid", 4, &conn, &["q4_flow_newtonian"])?;
//! let mut plugins = PluginManager::new();
//! plugins.add(FlowPlugin::new(Shape::Q4, Newtonian))?;
//! plugins.setup(&mut data)?;
//! data.field_mut("viscosity")?.fill(0.01);
//!
//! let mut ns = NavierStokes::new(data, plugins, None)?;   // or Some((&ctx, precision))
//! ns.set_state(|_| FlowState { temperature: 1.0, ..Default::default() })?;
//! let walls = ns.nodes_where(|x| x[0] == 0.0 || x[0] == 1.0 || x[1] == 0.0);
//! let lid = ns.nodes_where(|x| x[1] == 1.0);
//! for c in 0..2 {
//!     ns.prescribe(&walls, Unknown::Velocity(c), |_| 0.0)?;
//!     ns.prescribe(&lid, Unknown::Velocity(c), |_| if c == 0 { 1.0 } else { 0.0 })?;
//! }
//! ns.prescribe(&[0], Unknown::Pressure, |_| 0.0)?;
//! ns.steady(&SteadyOptions::new(0.1))?;
//! ns.write_vtk("cavity.vtk")?;
//! # Ok::<(), prisma::Error>(())
//! ```

use crate::amg::schwarz::SchwarzPlan;
use crate::amg::sparse::dot;
use crate::data::{GlobalData, names};
use crate::elements::flow::{Fluid, State, pressure_force, volume};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::gpu::{GpuAssembler, GpuContext, GpuGmres, Precision};
use crate::ilu::{BlockIlu, IluPattern};
use crate::memory::{MemSpace, MemoryReport, vec_bytes};
use crate::newton::{self, NewtonOptions, NewtonStats, NonlinearProblem};
use crate::plugin::PluginManager;
use crate::solver::{GMRES_RESTART, apply_dirichlet, gmres_with};
use crate::sparsity::CsrMatrix;
use crate::{cpu, io};
use std::collections::BTreeMap;
use std::time::Instant;

/// Relative tolerance of the linear solves is between these.
const LINEAR_RTOL: [f64; 2] = [1e-4, 1e-2];
/// Smallest one in f32, well above round-off.
const LINEAR_RTOL_F32: f64 = 1e-3;
/// Systems in a row that multigrid may fail to solve before only the ILU is used.
const MAX_FAILURES: usize = 3;
/// Into how many parts [`NavierStokes::advance`] may divide a step.
const MAX_SPLIT: usize = 64;
/// More than this, and the ILU gets more fill or the multigrid method a new setup.
const MAX_LINEAR_ITER: usize = 150;
const MAX_FILL: usize = 15;
/// Fields that the elements write.
const OUTPUTS: [&str; 3] = ["viscous_flux", "shear_rate", "apparent_viscosity"];

/// How [`NavierStokes`] solves its linear systems.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearSolver {
    /// GMRES with multigrid on the GPU; the default if there is one. A system that it
    /// cannot solve is left to [`Ilu`](Self::Ilu), see [`LinearStats`]. That happens in
    /// f32 for a gas that is enclosed at a Mach number of about 0.01 or less, as its
    /// mean pressure is lost in round-off; f64 has no difficulty.
    Multigrid,
    /// GMRES with an incomplete factorisation on the CPU.
    Ilu,
}

/// What the linear solver did since the [`NavierStokes`] was made.
#[derive(Clone, Debug, Default)]
pub struct LinearStats {
    pub solves: usize,
    pub iterations: usize,
    /// Multigrid setups; one is used again as long as it works.
    pub setups: usize,
    /// Nodes on each level of the multigrid method.
    pub levels: Vec<usize>,
    /// Systems for which multigrid failed and the ILU was used.
    pub fallbacks: usize,
    /// Why multigrid is not used any more, such as a too small GPU or repeated failure.
    pub unavailable: Option<String>,
    /// Assemblies of the residual and tangent, and the time that they took, with the
    /// transfer of the residual from the GPU.
    pub assemblies: usize,
    pub assembly_seconds: f64,
    /// Time to plan and set up the preconditioners, on the CPU and the GPU.
    pub setup_seconds: f64,
    /// Time in GMRES.
    pub iteration_seconds: f64,
    /// Table of the multigrid levels; empty if there was no multigrid.
    pub hierarchy: String,
    /// Most basis vectors that GMRES had on the CPU.
    basis: usize,
    /// Of the last multigrid plan.
    plan_bytes: usize,
    nnz: usize,
}

/// The multigrid solver and the iterations that it needed with a new setup.
struct Multigrid<'c> {
    solver: GpuGmres<'c>,
    fresh: Option<usize>,
    last: usize,
    /// The patches contain all neighbours.
    wide: bool,
    /// How many systems in a row it could not solve. A new plan is not worth trying
    /// then.
    failures: usize,
}

/// The primary unknowns at a point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlowState {
    /// Relative to the field `reference_pressure`.
    pub pressure: f64,
    /// The last component is ignored in 2-D.
    pub velocity: [f64; 3],
    /// Absolute for a gas.
    pub temperature: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unknown {
    Pressure,
    /// Component of the velocity.
    Velocity(usize),
    Temperature,
}

#[derive(Clone, Debug)]
pub struct StepStats {
    pub newton: NewtonStats,
    /// Root mean square change of the unknowns, relative to the largest speed, the
    /// range of the pressure and the temperature.
    pub change: f64,
}

/// For [`NavierStokes::steady`].
#[derive(Clone, Copy, Debug)]
pub struct SteadyOptions {
    /// First time step.
    pub dt: f64,
    /// The time step doubles while Newton's method converges easily, up to this.
    pub max_dt: f64,
    /// Converged when a step of the size `max_dt` [changes](StepStats::change) the
    /// flow by at most this.
    pub tol: f64,
    /// Time steps before giving up, including those that were repeated.
    pub max_steps: usize,
}

impl SteadyOptions {
    /// `dt` is best a fraction of the time that the fluid takes to pass the
    /// domain; steps grow up to 10^4 times that.
    pub fn new(dt: f64) -> Self {
        Self {
            dt,
            max_dt: 1e4 * dt,
            tol: 5e-5,
            max_steps: 200,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SteadyStats {
    pub steps: usize,
    /// Of `steps`, those that failed and were repeated with a smaller time step.
    pub rejected: usize,
    pub newton_iterations: usize,
    pub linear_iterations: usize,
    /// Of the last step.
    pub change: f64,
}

/// A flow and its state.
pub struct NavierStokes<'c> {
    data: GlobalData,
    plugins: PluginManager,
    gpu: Option<GpuAssembler<'c>>,
    /// Equation of state of the gas elements at each node; empty in liquids.
    gas: Vec<Vec<Fluid>>,
    /// Prescribed values by dof.
    prescribed: BTreeMap<usize, f64>,
    /// Level of fill of the ILU and its pattern, once it has been used.
    fill: Option<(usize, IluPattern)>,
    context: Option<&'c GpuContext>,
    multigrid: Option<Multigrid<'c>>,
    linear: LinearStats,
    /// For the next steps. Without a GPU it is always the ILU.
    pub linear_solver: LinearSolver,
    /// Volume of the elements.
    size: Vec<f64>,
    /// 2-norm of the area that belongs to each node.
    area: f64,
    /// Part of the way that `flow_frozen` moves to the present state.
    relaxation: f64,
    /// State before the last one, and the step between them.
    previous: Option<(f64, Vec<f64>)>,
    /// Values of `flow_viscous` at the start of the last step, without extrapolation.
    last_flux: Vec<f64>,
    /// `R` of the last assembly, before prescribed dofs are removed.
    reaction: Vec<f64>,
    time: f64,
    /// Tolerance and limits for Newton's method. `tol` is relative to the largest
    /// fluxes of mass, momentum and energy.
    pub newton: NewtonOptions,
    /// BDF2 instead of backward Euler (default). The first step after
    /// [`set_state`](Self::set_state) is always backward Euler.
    pub second_order: bool,
    /// Number of times a step is solved again with the stabilisation of its own
    /// result instead of the one expected before. 0 (default) is enough unless
    /// shocks move by more than an element per step.
    pub corrections: usize,
    last_newton: NewtonStats,
}

/// Whether density and temperature of the gas are positive; `m` unknowns per node.
fn physical(gas: &[Vec<Fluid>], x: &[f64], m: usize) -> bool {
    (x.chunks_exact(m).zip(gas))
        .all(|(y, gas)| gas.iter().all(|g| y[m - 1] > 0.0 && g.state(y).rho > 0.0))
}

/// The nonlinear system of one time step.
struct Step<'s, 'c> {
    data: &'s mut GlobalData,
    plugins: &'s PluginManager,
    gpu: Option<&'s GpuAssembler<'c>>,
    gas: &'s [Vec<Fluid>],
    /// Dofs with a prescribed value, which `x` already has.
    fixed: &'s [(usize, f64)],
    fill: &'s mut Option<(usize, IluPattern)>,
    /// If multigrid is to be used.
    context: Option<&'c GpuContext>,
    multigrid: &'s mut Option<Multigrid<'c>>,
    linear: &'s mut LinearStats,
    reaction: &'s mut Vec<f64>,
    /// Tangent of the last residual; on the GPU it is downloaded when needed.
    k: Option<CsrMatrix>,
    /// Typical size of each unknown.
    scale: Vec<f64>,
    /// Typical size of the residual of each equation, without friction.
    size: Vec<f64>,
    /// The part of it per unit of stress.
    area: f64,
    /// One over the size of the residual with everything; from the first assembly.
    weight: Vec<f64>,
    tol: f64,
    /// Of the device.
    epsilon: f64,
}

impl<'c> Step<'_, 'c> {
    fn tangent(&mut self) -> Result<CsrMatrix> {
        match (self.k.take(), self.gpu) {
            (Some(k), _) => Ok(k),
            (None, Some(asm)) => asm.download_stiffness(),
            (None, None) => unreachable!("residual() stores the tangent"),
        }
    }

    /// The scaled system on the host.
    fn scaled_system(&mut self, rhs: &[f64]) -> Result<(CsrMatrix, Vec<f64>)> {
        let mut k = self.tangent()?;
        let m = self.scale.len();
        let mut b: Vec<f64> = (rhs.iter().enumerate())
            .map(|(i, r)| r * self.weight[i % m])
            .collect();
        for i in 0..k.nrows() {
            let row = k.pattern.row_ptr[i] as usize..k.pattern.row_ptr[i + 1] as usize;
            (k.values[row].iter_mut()).for_each(|v| *v *= self.weight[i % m]);
        }
        let zero: Vec<(usize, f64)> = self.fixed.iter().map(|&(d, _)| (d, 0.0)).collect();
        apply_dirichlet(&mut k, &mut b, &zero);
        Ok((k, b))
    }

    fn solve_ilu(&mut self, rhs: &[f64], dx: &mut [f64], rtol: f64) -> Result<usize> {
        let (k, b) = self.scaled_system(rhs)?;
        let m = self.scale.len();
        // fill pays off in 2-D, but is expensive in 3-D
        let first = if m == 4 { 1 } else { 0 };
        let mut setup = Instant::now();
        let (mut fill, mut pattern) =
            (self.fill.take()).unwrap_or_else(|| (first, IluPattern::new(&k.pattern, m, first)));
        let mut iterations = 0;
        let result = loop {
            let ilu = BlockIlu::new(&pattern, &k);
            self.linear.setup_seconds += setup.elapsed().as_secs_f64();
            let solve = Instant::now();
            let solved =
                ilu.and_then(|mut ilu| gmres_with(&k, &b, dx, &mut ilu, rtol, MAX_LINEAR_ITER));
            self.linear.iteration_seconds += solve.elapsed().as_secs_f64();
            setup = Instant::now();
            let vectors = solved.as_ref().map_or(MAX_LINEAR_ITER, |s| s.iterations);
            self.linear.basis = self.linear.basis.max(vectors.min(GMRES_RESTART) + 1);
            match solved {
                Ok(s) => break Ok(iterations + s.iterations),
                Err(e) if fill >= MAX_FILL => break Err(e),
                Err(_) => iterations += MAX_LINEAR_ITER,
            }
            fill = 2 * fill + 1;
            pattern = IluPattern::new(&k.pattern, m, fill);
            dx.fill(0.0);
        };
        *self.fill = Some((fill, pattern));
        result
    }

    /// Iterations, or `None` if multigrid does not solve this system.
    fn solve_multigrid(
        &mut self,
        ctx: &'c GpuContext,
        asm: &GpuAssembler<'c>,
        rhs: &[f64],
        dx: &mut [f64],
        rtol: f64,
    ) -> Result<Option<usize>> {
        let mut iterations = 0;
        let failed = self.multigrid.as_ref().is_some_and(|mg| mg.failures > 0);
        let solid = self.scale.len() == 5;
        // Attempt 2 has aggregates and patches made for this very matrix, and 3 wide
        // patches. In 2-D those do not help.
        let (mut attempt, mut planned) = (0, false);
        while attempt < if failed { 2 } else { 3 + usize::from(solid) } {
            let wide = attempt == 3 || self.multigrid.as_ref().is_some_and(|mg| mg.wide);
            if attempt >= 2 || self.multigrid.is_none() {
                let start = Instant::now();
                let (k, _) = self.scaled_system(rhs)?;
                let plan = match wide {
                    true => SchwarzPlan::wide(&k, self.scale.len()),
                    false => SchwarzPlan::new(&k, self.scale.len()),
                };
                planned = true;
                // free the memory first
                *self.multigrid = None;
                let matrix = asm.device_buffers()?.0;
                let solver = GpuGmres::new(ctx, &k.pattern, &plan, Some(&matrix), asm.precision())?;
                self.linear.levels = solver.levels().to_vec();
                self.linear.hierarchy = plan.report();
                self.linear.plan_bytes = plan.memory_bytes();
                self.linear.setup_seconds += start.elapsed().as_secs_f64();
                *self.multigrid = Some(Multigrid {
                    solver,
                    fresh: None,
                    last: 10,
                    wide,
                    failures: 0,
                });
            }
            let mg = self.multigrid.as_mut().expect("made above");
            if attempt != 1 {
                let fixed = self.fixed.iter().map(|&(d, _)| d);
                mg.solver.load(&self.weight, &self.scale, fixed);
            }
            let old = mg
                .fresh
                .filter(|f| attempt == 0 && mg.last <= f + f / 2 + 5);
            let most = match old {
                Some(fresh) => (2 * fresh + 10).min(MAX_LINEAR_ITER),
                None => {
                    let start = Instant::now();
                    mg.solver.factorise();
                    asm.sync()?;
                    self.linear.setup_seconds += start.elapsed().as_secs_f64();
                    self.linear.setups += 1;
                    MAX_LINEAR_ITER
                }
            };
            let expected = mg.last * 3 / 4;
            let start = Instant::now();
            let solved = mg
                .solver
                .solve(&self.weight, &self.scale, rhs, dx, rtol, most, expected);
            self.linear.iteration_seconds += start.elapsed().as_secs_f64();
            match solved {
                Ok(s) => {
                    iterations += s.iterations;
                    mg.last = s.iterations;
                    if old.is_none() {
                        mg.fresh = Some(s.iterations);
                    }
                    if s.converged {
                        mg.failures = 0;
                        return Ok(Some(iterations));
                    }
                }
                Err(Error::Solver(_)) => dx.fill(0.0), // broke down
                Err(e) => return Err(e),
            }
            mg.fresh = None;
            attempt = match (planned && solid, wide) {
                (true, false) => 3,
                (true, true) => break,
                _ => attempt + 1,
            };
        }
        if let Some(mg) = self.multigrid {
            mg.failures += 1;
            if mg.failures >= MAX_FAILURES {
                let reason = format!("it failed for {MAX_FAILURES} systems in a row");
                self.linear.unavailable = Some(reason);
                self.context = None;
            }
        }
        Ok(None)
    }
}

impl NonlinearProblem for Step<'_, '_> {
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> Result<()> {
        let m = self.scale.len();
        // Newton's method shortens a step that leaves the physical states
        if !physical(self.gas, x, m) {
            r.fill(f64::NAN);
            return Ok(());
        }
        (self.data.field_mut(names::DISPLACEMENT)?.data).copy_from_slice(x);
        let start = Instant::now();
        match self.gpu {
            Some(asm) => {
                asm.upload_field(self.data, names::DISPLACEMENT)?;
                asm.assemble();
                self.k = None;
                r.copy_from_slice(&asm.download_residual()?);
            }
            None => {
                let (k, res) = cpu::assemble(self.data, self.plugins)?;
                self.linear.nnz = k.pattern.nnz();
                self.k = Some(k);
                r.copy_from_slice(&res);
            }
        }
        self.linear.assemblies += 1;
        self.linear.assembly_seconds += start.elapsed().as_secs_f64();
        self.reaction.copy_from_slice(r);
        self.fixed.iter().for_each(|&(d, _)| r[d] = 0.0);
        if self.weight.is_empty() {
            // Do not compare with the entries of `k`, except for round-off: they are
            // huge where a fluid with a yield stress does not flow, and any residual
            // would look small.
            let mut size = self.size.clone();
            if let Some(asm) = self.gpu {
                asm.download_field(self.data, "shear_rate")?;
                asm.download_field(self.data, "apparent_viscosity")?;
            }
            let rate = &self.data.field("shear_rate")?.data;
            let mu = &self.data.field("apparent_viscosity")?.data;
            let friction = (rate.iter().zip(mu)).fold(0.0, |m: f64, (r, mu)| m.max(r * mu));
            for c in 1..m {
                let speed = if c == m - 1 { self.scale[1] } else { 1.0 };
                size[c] += friction * self.area * speed;
            }
            let terms = match (&*self.multigrid, self.context) {
                (Some(mg), Some(_)) => mg.solver.row_sizes(&self.scale)?,
                _ => {
                    let k = self.tangent()?;
                    let terms = (0..k.nrows())
                        .map(|i| {
                            let row = k.pattern.row_ptr[i]..k.pattern.row_ptr[i + 1];
                            row.map(|s| s as usize)
                                .map(|s| (k.values[s], k.pattern.col_idx[s] as usize % m))
                                .map(|(v, c)| v.abs() * self.scale[c])
                                .sum()
                        })
                        .collect();
                    self.k = Some(k);
                    terms
                }
            };
            let mut terms2 = vec![0.0; m];
            (terms.iter().enumerate()).for_each(|(i, t)| terms2[i % m] += t * t);
            let round_off = 4.0 * self.epsilon / self.tol;
            self.weight = (size.iter().zip(&terms2))
                .map(|(s, t)| 1.0 / (s + round_off * t.sqrt()))
                .collect();
        }
        Ok(())
    }

    fn solve_linear(&mut self, rhs: &[f64], dx: &mut [f64]) -> Result<usize> {
        self.linear.solves += 1;
        let rtol = 0.1 * self.tol / self.norm(rhs);
        if let (Some(ctx), Some(asm)) = (self.context, self.gpu) {
            let least = match asm.precision() {
                Precision::F32 => LINEAR_RTOL_F32,
                Precision::F64 => LINEAR_RTOL[0],
            };
            let rtol = rtol.clamp(least, LINEAR_RTOL[1]);
            match self.solve_multigrid(ctx, asm, rhs, dx, rtol) {
                Ok(Some(iterations)) => {
                    self.linear.iterations += iterations;
                    return Ok(iterations);
                }
                Ok(None) => self.linear.fallbacks += 1,
                Err(e) => {
                    self.linear.unavailable = Some(e.to_string());
                    self.context = None;
                }
            }
            dx.fill(0.0);
        }
        let rtol = rtol.clamp(LINEAR_RTOL[0], LINEAR_RTOL[1]);
        let iterations = self.solve_ilu(rhs, dx, rtol)?;
        self.linear.iterations += iterations;
        Ok(iterations)
    }

    fn norm(&self, r: &[f64]) -> f64 {
        let m = self.scale.len();
        let scaled: Vec<f64> = (r.iter().enumerate())
            .map(|(i, r)| r * self.weight.get(i % m).unwrap_or(&f64::NAN))
            .collect();
        dot(&scaled, &scaled).sqrt()
    }
}

impl<'c> NavierStokes<'c> {
    /// `data` must have been [set up](PluginManager::setup) with `*_flow_*` kernels
    /// and hold the material parameters. Assembles and solves on the given GPU, or on
    /// the CPU.
    pub fn new(
        data: GlobalData,
        plugins: PluginManager,
        gpu: Option<(&'c GpuContext, Precision)>,
    ) -> Result<Self> {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        let not_negative = |v: f64| v.is_finite() && v >= 0.0;
        for (name, ok) in [
            ("density", &positive as &dyn Fn(f64) -> bool),
            ("heat_capacity", &positive),
            ("gas_constant", &not_negative),
            ("conductivity", &not_negative),
            ("prandtl_number", &positive),
            ("shock_capturing", &not_negative),
        ] {
            if !data.field(name)?.data.iter().all(|v| ok(*v)) {
                return Err(Error::Mesh(format!("invalid {name}")));
            }
        }
        let mut gas = vec![Vec::new(); data.num_nodes()];
        for e in 0..data.num_elements() {
            let fluid = Fluid::new(&data, e);
            for &n in data.element_nodes(e) {
                let list: &mut Vec<Fluid> = &mut gas[n as usize];
                // positive density and temperature do not depend on the constant
                if fluid.gas > 0.0 && list.is_empty() {
                    list.push(fluid);
                }
            }
        }
        let context = gpu.map(|g| g.0);
        let gpu = match gpu {
            Some((ctx, p)) => Some(GpuAssembler::with_precision(ctx, &data, &plugins, p)?),
            None => None,
        };
        let tol = match gpu.as_ref().map(|asm| asm.precision()) {
            Some(Precision::F32) => 1e-5,
            _ => 1e-8,
        };
        let size: Vec<f64> = (0..data.num_elements()).map(|e| volume(&data, e)).collect();
        let mut nodal = vec![0.0; data.num_nodes()];
        for (e, size) in size.iter().enumerate() {
            let nodes = data.element_nodes(e);
            (nodes.iter()).for_each(|&n| nodal[n as usize] += size / nodes.len() as f64);
        }
        let power = 2.0 * (data.dim - 1) as f64 / data.dim as f64;
        let area = nodal.iter().map(|v| v.powf(power)).sum::<f64>().sqrt();
        Ok(Self {
            fill: None,
            linear_solver: match context {
                Some(_) => LinearSolver::Multigrid,
                None => LinearSolver::Ilu,
            },
            context,
            multigrid: None,
            linear: LinearStats::default(),
            reaction: vec![0.0; data.num_dofs()],
            size,
            area,
            relaxation: 1.0,
            data,
            plugins,
            gpu,
            gas,
            prescribed: BTreeMap::new(),
            previous: None,
            last_flux: Vec::new(),
            time: 0.0,
            newton: NewtonOptions {
                tol,
                min_iter: 1,
                // fluids with a yield stress need many, as the viscosity changes
                // abruptly where they start to flow
                max_iter: 40,
                min_step: 1e-2,
                ..Default::default()
            },
            second_order: false,
            corrections: 0,
            last_newton: NewtonStats::default(),
        })
    }

    /// Set the flow from a function of the position, and the time to 0. Prescribed
    /// values stay and take effect in the first step.
    pub fn set_state(&mut self, f: impl Fn(&[f64]) -> FlowState) -> Result<()> {
        let dim = self.data.dim;
        let y: Vec<f64> = (self.data.coords().data.chunks(dim))
            .flat_map(|x| {
                let s = f(x);
                let mut y = vec![s.pressure];
                y.extend(&s.velocity[..dim]);
                y.push(s.temperature);
                y
            })
            .collect();
        self.data.field_mut(names::DISPLACEMENT)?.data = y;
        // unknown until the first step has been solved
        self.data.field_mut("viscous_flux")?.fill(0.0);
        self.previous = None;
        self.time = 0.0;
        Ok(())
    }

    /// Nodes whose position satisfies a condition.
    pub fn nodes_where(&self, f: impl Fn(&[f64]) -> bool) -> Vec<usize> {
        let x = self.data.coords().data.chunks(self.data.dim);
        x.enumerate().filter(|(_, x)| f(x)).map(|p| p.0).collect()
    }

    fn dof(&self, node: usize, unknown: Unknown) -> Result<usize> {
        let dim = self.data.dim;
        let c = match unknown {
            Unknown::Pressure => 0,
            Unknown::Velocity(i) if i < dim => i + 1,
            Unknown::Velocity(i) => {
                return Err(Error::Mesh(format!("no velocity component {i} in {dim}-D")));
            }
            Unknown::Temperature => dim + 1,
        };
        if node >= self.data.num_nodes() {
            return Err(Error::Mesh(format!("node {node} out of range")));
        }
        Ok(self.data.dof(node, c))
    }

    /// Prescribe an unknown at some nodes, as a function of the position. Replaces
    /// what was prescribed there. The value holds at the end of a step, so for one
    /// that changes with time call this before every step.
    pub fn prescribe(
        &mut self,
        nodes: &[usize],
        unknown: Unknown,
        value: impl Fn(&[f64]) -> f64,
    ) -> Result<()> {
        for &n in nodes {
            let dof = self.dof(n, unknown)?;
            let v = value(self.data.coords().entity(n));
            self.prescribed.insert(dof, v);
        }
        Ok(())
    }

    /// Undo [`prescribe`](Self::prescribe).
    pub fn release(&mut self, nodes: &[usize], unknown: Unknown) -> Result<()> {
        for &n in nodes {
            let dof = self.dof(n, unknown)?;
            self.prescribed.remove(&dof);
        }
        Ok(())
    }

    /// Advance by `dt`. After an error the state is the one before the step, so it
    /// can be repeated with a smaller `dt`.
    pub fn step(&mut self, dt: f64) -> Result<StepStats> {
        self.last_newton = NewtonStats::default();
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(Error::Solver(format!("invalid time step {dt}")));
        }
        let start = self.data.field(names::DISPLACEMENT)?.data.clone();
        let outputs = OUTPUTS;
        let before = outputs.map(|name| self.data.field(name).map(|f| f.data.clone()));
        let reaction = self.reaction.clone();
        let result = self.try_step(dt, &start);
        if result.is_err() {
            self.data.field_mut(names::DISPLACEMENT)?.data = start;
            for (name, values) in outputs.iter().zip(before) {
                self.data.field_mut(name)?.data = values?;
            }
            self.reaction = reaction;
        } else {
            self.previous = Some((dt, start));
            self.time += dt;
        }
        result
    }

    fn try_step(&mut self, dt: f64, start: &[f64]) -> Result<StepStats> {
        let weights = match &self.previous {
            Some((last, y)) if self.second_order => {
                self.data.field_mut("flow_old2")?.data.copy_from_slice(y);
                let r = dt / last;
                [
                    (1.0 + 2.0 * r) / ((1.0 + r) * dt),
                    -(1.0 + r) / dt,
                    r * r / ((1.0 + r) * dt),
                ]
            }
            _ => {
                // not used, but it must be a valid state
                (self.data.field_mut("flow_old2")?.data).copy_from_slice(start);
                [1.0 / dt, -1.0 / dt, 0.0]
            }
        };
        (self.data.field_mut("time_weights")?.data).copy_from_slice(&weights);
        self.data.field_mut("flow_old")?.data.copy_from_slice(start);
        let mut x = start.to_vec();
        let fixed: Vec<(usize, f64)> = self.prescribed.iter().map(|(d, v)| (*d, *v)).collect();
        fixed.iter().for_each(|&(d, v)| x[d] = v);
        if let Some(asm) = &self.gpu {
            // everything, in case the caller changed other fields
            asm.upload_fields(&self.data)?;
        }
        let scale = self.scales(&x);
        let area = self.area;
        let size = self.flux_scales(&x, &scale).map(|f| f * area);
        let epsilon = match self.gpu.as_ref().map(|asm| asm.precision()) {
            Some(Precision::F32) => f64::from(f32::EPSILON),
            _ => f64::EPSILON,
        };
        let m = scale.len();
        let mut total = NewtonStats::default();
        for pass in 0..=self.corrections {
            let guess = if pass == 0 {
                self.extrapolate(dt, &x)
            } else {
                None
            };
            let w = self.relaxation;
            let frozen = &mut self.data.field_mut("flow_frozen")?.data;
            // an average of two physical states is one, too
            (frozen.iter_mut().zip(guess.as_ref().unwrap_or(&x)))
                .for_each(|(f, x)| *f = w * x + (1.0 - w) * *f);
            let mut flux = self.average_viscous_flux()?;
            if pass == 0 {
                let last = std::mem::replace(&mut self.last_flux, flux.clone());
                if let (Some(_), Some((last_dt, _))) = (&guess, &self.previous) {
                    let r = dt / last_dt;
                    (flux.iter_mut().zip(last)).for_each(|(f, l)| *f += r * (*f - l));
                }
            }
            self.data.field_mut("flow_viscous")?.data = flux;
            if let Some(asm) = &self.gpu {
                asm.upload_field(&self.data, "flow_frozen")?;
                asm.upload_field(&self.data, "flow_viscous")?;
            }
            let mut problem = Step {
                data: &mut self.data,
                plugins: &self.plugins,
                gpu: self.gpu.as_ref(),
                gas: &self.gas,
                fixed: &fixed,
                fill: &mut self.fill,
                context: (self.context)
                    .filter(|_| self.linear_solver == LinearSolver::Multigrid)
                    .filter(|_| self.linear.unavailable.is_none()),
                multigrid: &mut self.multigrid,
                linear: &mut self.linear,
                reaction: &mut self.reaction,
                k: None,
                scale: scale.clone(),
                size: match m {
                    4 => vec![size[0], size[1], size[1], size[2]],
                    _ => vec![size[0], size[1], size[1], size[1], size[2]],
                },
                area,
                weight: Vec::new(),
                tol: self.newton.tol,
                epsilon,
            };
            let result = newton::solve(&mut problem, &mut x, &self.newton, &mut self.last_newton);
            if pass == 0 {
                total = self.last_newton.clone();
            } else {
                total.iterations += self.last_newton.iterations;
                total.linear_iterations += self.last_newton.linear_iterations;
                total.backtracks += self.last_newton.backtracks;
                total.residuals.extend(&self.last_newton.residuals);
                total.steps.extend(&self.last_newton.steps);
            }
            self.last_newton = total.clone();
            result?;
            if let Some(asm) = &self.gpu {
                for name in OUTPUTS {
                    asm.download_field(&mut self.data, name)?;
                }
            }
        }
        Ok(StepStats {
            newton: total,
            change: self.change(&x, start, &scale),
        })
    }

    /// Estimate of the state after a step of BDF2, linear in time: with the
    /// stabilisation of the old state the scheme would be of first order. `None` if
    /// that is not possible or not physical.
    fn extrapolate(&self, dt: f64, x: &[f64]) -> Option<Vec<f64>> {
        let (last_dt, last) = self.previous.as_ref().filter(|_| self.second_order)?;
        let r = dt / last_dt;
        let y: Vec<f64> = x.iter().zip(last).map(|(x, l)| x + r * (x - l)).collect();
        physical(&self.gas, &y, self.data.dim + 2).then_some(y)
    }

    /// Values of `flow_viscous`, from the `viscous_flux` of the elements around each
    /// node.
    fn average_viscous_flux(&self) -> Result<Vec<f64>> {
        let flux = self.data.field("viscous_flux")?;
        let n = self.data.field("flow_viscous")?.ncomp();
        let mut sum = vec![0.0; self.data.num_nodes() * n];
        let mut count = vec![0.0; self.data.num_nodes()];
        for e in 0..self.data.num_elements() {
            let nodes = self.data.element_nodes(e).iter().map(|&n| n as usize);
            // one value for the element, or one for each node
            let values = flux.entity(e).chunks(n).cycle();
            for (node, values) in nodes.zip(values) {
                count[node] += self.size[e];
                let sum = sum[node * n..].iter_mut();
                (sum.zip(values)).for_each(|(s, f)| *s += self.size[e] * f);
            }
        }
        for (s, c) in sum.chunks_exact_mut(n).zip(&count) {
            s.iter_mut().for_each(|s| *s /= c.max(f64::MIN_POSITIVE));
        }
        Ok(sum)
    }

    /// Typical size of the pressure variation, the velocity and the temperature.
    fn scales(&self, x: &[f64]) -> Vec<f64> {
        let m = self.data.dim + 2;
        let (mut low, mut high) = (f64::MAX, f64::MIN);
        let (mut speed, mut heat, mut rho) = (0.0, 0.0, 0.0);
        for (n, y) in x.chunks_exact(m).enumerate() {
            low = y[0].min(low);
            high = y[0].max(high);
            speed = dot(&y[1..m - 1], &y[1..m - 1]).max(speed);
            heat = y[m - 1].abs().max(heat);
            rho = self.gas[n].first().map_or(0.0, |g| g.state(y).rho).max(rho);
        }
        if rho <= 0.0 {
            let density = self.data.field("density").expect("registered");
            rho = density.data.iter().fold(0.0, |m, v| v.max(m));
        }
        let mut p = (high - low).max(rho * speed);
        if p <= 0.0 {
            p = 1.0; // at rest
        }
        let mut scale = vec![(p / rho).sqrt(); m];
        scale[0] = p;
        scale[m - 1] = if heat > 0.0 { heat } else { 1.0 };
        scale
    }

    /// Typical flux of mass, momentum and energy without friction, given
    /// [`scales`](Self::scales).
    fn flux_scales(&self, x: &[f64], scale: &[f64]) -> [f64; 3] {
        let m = scale.len();
        let mut capacity = [0.0f64; 2];
        for e in 0..self.data.num_elements() {
            let fluid = Fluid::new(&self.data, e);
            for &n in self.data.element_nodes(e) {
                let n = n as usize * m;
                let c = fluid.capacity(&fluid.state(&x[n..n + m]));
                (0..2).for_each(|i| capacity[i] = capacity[i].max(c[i]));
            }
        }
        let (p, speed, heat) = (scale[0], scale[1], scale[m - 1]);
        [
            capacity[0] * speed,
            capacity[0] * speed * speed + p,
            (capacity[1] * heat + p) * speed,
        ]
    }

    /// Advance by `dt` in one [`step`](Self::step), or in shorter ones if that fails:
    /// each failure halves them, and they grow again after a success. Returns how many
    /// it took and what they did together. After an error the state is that of the last
    /// step that succeeded.
    pub fn advance(&mut self, dt: f64) -> Result<(usize, StepStats)> {
        let start = self.data.field(names::DISPLACEMENT)?.data.clone();
        let mut all = NewtonStats::default();
        // in parts of the shortest step allowed
        let (mut done, mut size, mut steps) = (0, MAX_SPLIT, 0);
        while done < MAX_SPLIT {
            let result = self.step(dt * size as f64 / MAX_SPLIT as f64);
            all.iterations += self.last_newton.iterations;
            all.linear_iterations += self.last_newton.linear_iterations;
            all.backtracks += self.last_newton.backtracks;
            all.residuals.extend(&self.last_newton.residuals);
            all.steps.extend(&self.last_newton.steps);
            match result {
                Ok(_) => {
                    steps += 1;
                    done += size;
                    // only to a multiple of the next size, so that the end is met
                    if done % (2 * size) == 0 {
                        size *= 2;
                    }
                }
                Err(e) if size == 1 => return Err(e),
                Err(_) => size /= 2,
            }
        }
        let now = &self.data.field(names::DISPLACEMENT)?.data;
        let change = self.change(now, &start, &self.scales(&start));
        let newton = all;
        Ok((steps, StepStats { newton, change }))
    }

    /// Root mean square of the change, relative to the typical sizes.
    fn change(&self, now: &[f64], start: &[f64], scale: &[f64]) -> f64 {
        let change = (now.iter().zip(start).enumerate())
            .map(|(i, (a, b))| ((a - b) / scale[i % scale.len()]).powi(2))
            .sum::<f64>();
        (change / now.len() as f64).sqrt()
    }

    /// Advance with growing time steps until the flow is steady. A step that fails
    /// is repeated with a quarter of its size. Fails if the flow does not become
    /// steady, for example because vortices are shed; the state is then the one
    /// reached.
    pub fn steady(&mut self, o: &SteadyOptions) -> Result<SteadyStats> {
        let second_order = std::mem::replace(&mut self.second_order, false);
        let result = self.try_steady(o);
        self.second_order = second_order;
        self.relaxation = 1.0;
        result
    }

    fn try_steady(&mut self, o: &SteadyOptions) -> Result<SteadyStats> {
        let mut stats = SteadyStats::default();
        let mut dt = o.dt.min(o.max_dt);
        while stats.steps < o.max_steps {
            stats.steps += 1;
            let result = self.step(dt);
            stats.newton_iterations += self.last_newton.iterations;
            stats.linear_iterations += self.last_newton.linear_iterations;
            match result {
                Ok(s) => {
                    if dt >= o.max_dt {
                        if s.change <= o.tol {
                            stats.change = s.change;
                            return Ok(stats);
                        }
                        // the coefficients of shock capturing can alternate
                        // between two states
                        if s.change > 0.8 * stats.change {
                            self.relaxation = (0.5 * self.relaxation).max(0.1);
                        }
                    }
                    stats.change = s.change;
                    if s.newton.iterations <= 6 {
                        let growth = if s.change <= o.tol { 10.0 } else { 2.0 };
                        dt = (growth * dt).min(o.max_dt);
                    }
                }
                Err(e) => {
                    stats.rejected += 1;
                    dt *= 0.25;
                    if dt < 1e-6 * o.dt {
                        return Err(e);
                    }
                }
            }
        }
        Err(Error::Solver(format!(
            "the flow is not steady after {} steps, the last one changed it by {:.1e}",
            stats.steps, stats.change
        )))
    }

    /// What the linear solver did so far.
    pub fn linear_stats(&self) -> &LinearStats {
        &self.linear
    }
    /// The assembler on the GPU, if there is one.
    pub fn assembler(&self) -> Option<&GpuAssembler<'c>> {
        self.gpu.as_ref()
    }
    /// Host memory of the linear systems and their solver, with what is only needed
    /// at times. [`GlobalData::memory_report`] has the fields.
    pub fn solver_memory(&self) -> MemoryReport {
        let mut m = MemoryReport::new("Linear systems + solver (host)");
        let mut add = |name: &str, bytes: usize, note: String| {
            if bytes > 0 {
                m.add(name, MemSpace::Host, bytes, note);
            }
        };
        let n = self.data.num_dofs();
        let l = &self.linear;
        let nnz = self.gpu.as_ref().map_or(l.nnz, |g| g.pattern().nnz());
        let note = match self.gpu {
            Some(_) => "for the plan and the ILU only, freed afterwards",
            None => "f64 + u32",
        };
        if self.gpu.is_none() || self.fill.is_some() || l.plan_bytes > 0 {
            let bytes = 12 * nnz + 4 * (n + 1);
            add("K", bytes, format!("nnz = {nnz}, {note}"));
        }
        let vectors = "f64: x, R, dx, trial state";
        add("Newton vectors", 4 * 8 * n, format!("{vectors} (4 x {n})"));
        let history = self.previous.as_ref().map_or(0, |p| vec_bytes(&p.1))
            + vec_bytes(&self.last_flux)
            + vec_bytes(&self.reaction);
        let note = "f64: last state, viscous flux, reactions";
        add("history", history, note.into());
        let fixed = self.prescribed.len();
        let bytes = 2 * fixed * std::mem::size_of::<(usize, f64)>();
        add("Dirichlet list", bytes, format!("{fixed} dofs"));
        add(
            "multigrid plan",
            l.plan_bytes,
            "u32, freed afterwards".into(),
        );
        if let Some((fill, ilu)) = &self.fill {
            let (pattern, values) = ilu.memory_bytes();
            add("ILU pattern", pattern, format!("fill {fill}"));
            let note = format!("f64: nnz = {}, freed after each system", ilu.nnz());
            add("ILU factors", values, note);
        }
        if l.basis > 0 {
            let count = l.basis + 3;
            let note = format!("f64: basis, r, z, b (up to {count} x {n})");
            add("GMRES vectors", count * 8 * n, note);
        }
        m
    }
    /// Device memory of the multigrid solver, if it is used.
    pub fn gpu_solver_memory(&self) -> Option<&MemoryReport> {
        self.multigrid.as_ref().map(|mg| mg.solver.memory_report())
    }
    /// Level of fill of the ILU, which rises when GMRES needs it; `None` if it has not
    /// been used.
    pub fn ilu_fill(&self) -> Option<usize> {
        self.fill.as_ref().map(|f| f.0)
    }
    /// What Newton's method did in the last [`step`](Self::step), also if that
    /// failed.
    pub fn last_newton(&self) -> &NewtonStats {
        &self.last_newton
    }
    /// Sum of all steps since [`set_state`](Self::set_state).
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Force of the fluid on the part of the boundary with these nodes, pressure
    /// (relative to `reference_pressure`) and friction, as of the last step; per
    /// unit thickness in 2-D. The velocity must be prescribed there.
    pub fn force(&self, nodes: &[usize]) -> [f64; 3] {
        let mut selected = vec![false; self.data.num_nodes()];
        nodes.iter().for_each(|&n| selected[n] = true);
        let mut force = [0.0; 3];
        for e in 0..self.data.num_elements() {
            let p = pressure_force(&self.data, e, &selected);
            (0..3).for_each(|i| force[i] += p[i]);
        }
        for &n in nodes {
            for i in 0..self.data.dim {
                force[i] -= self.reaction[self.data.dof(n, i + 1)];
            }
        }
        force
    }

    /// Heat that enters the fluid per time through the wall with these nodes, as of
    /// the last step. The temperature must be prescribed there.
    pub fn heat_flow(&self, nodes: &[usize]) -> f64 {
        let last = self.data.dim + 1;
        (nodes.iter())
            .map(|&n| self.reaction[self.data.dof(n, last)])
            .sum()
    }

    /// The unknowns at every node.
    pub fn state(&self) -> Vec<FlowState> {
        let y = self.data.field(names::DISPLACEMENT);
        let dim = self.data.dim;
        (y.expect("always registered").data.chunks_exact(dim + 2))
            .map(|y| FlowState {
                pressure: y[0],
                velocity: [0, 1, 2].map(|i| if i < dim { y[i + 1] } else { 0.0 }),
                temperature: y[dim + 1],
            })
            .collect()
    }

    /// A quantity from the equation of state, averaged over the elements at a node.
    fn derived(&self, f: impl Fn(&Fluid, &State) -> f64) -> Vec<f64> {
        let y = self.data.field(names::DISPLACEMENT);
        let y = y.expect("always registered");
        let mut sum = vec![(0.0, 0.0); self.data.num_nodes()];
        for e in 0..self.data.num_elements() {
            let fluid = Fluid::new(&self.data, e);
            for &n in self.data.element_nodes(e) {
                let s = &mut sum[n as usize];
                s.0 += f(&fluid, &fluid.state(y.entity(n as usize)));
                s.1 += 1.0;
            }
        }
        sum.iter().map(|(v, n)| v / f64::max(*n, 1.0)).collect()
    }
    /// Density at every node.
    pub fn density(&self) -> Vec<f64> {
        self.derived(|_, s| s.rho)
    }
    /// Mach number at every node, 0 in a liquid.
    pub fn mach_number(&self) -> Vec<f64> {
        self.derived(Fluid::mach)
    }

    pub fn data(&self) -> &GlobalData {
        &self.data
    }
    /// To change material parameters or loads between steps. Do not switch elements
    /// between liquid and gas.
    pub fn data_mut(&mut self) -> &mut GlobalData {
        &mut self.data
    }

    /// Mesh and results, in the format of [`io::write_vtk`]: `pressure`, `velocity`,
    /// `temperature`, `density` and `mach_number` at the nodes, `shear_rate` and
    /// `apparent_viscosity` in the elements.
    pub fn write_vtk(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let path = path.as_ref();
        let mut out = GlobalData::new(self.data.dim, 1, self.data.coords().data.clone())?;
        for b in &self.data.blocks {
            let ptr = |e: usize| self.data.elem_ptr[e] as usize;
            let conn = &self.data.connectivity[ptr(b.elems.start)..ptr(b.elems.end)];
            out.add_block(&b.name, b.nodes_per_element, conn, &[])?;
        }
        let state = self.state();
        let scalar = |f: fn(&FlowState) -> f64| state.iter().map(f).collect::<Vec<f64>>();
        for (name, n, values) in [
            ("pressure", 1, scalar(|s| s.pressure)),
            (
                "velocity",
                3,
                state.iter().flat_map(|s| s.velocity).collect(),
            ),
            ("temperature", 1, scalar(|s| s.temperature)),
            ("density", 1, self.density()),
            ("mach_number", 1, self.mach_number()),
        ] {
            out.register_field(FieldSpec::node(name, n))?;
            out.field_mut(name)?.data = values;
        }
        for name in ["shear_rate", "apparent_viscosity"] {
            out.register_field(FieldSpec::element(name, 1))?;
            out.field_mut(name)?.data = self.data.field(name)?.data.clone();
        }
        io::write_vtk(&out, path)
            .map_err(|e| Error::Input(format!("cannot write {}: {e}", path.display())))
    }
}
