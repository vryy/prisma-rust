//! Explicit and implicit dynamics of solid elements with adaptive time steps.
//!
//! # Initial conditions
//!
//! A solve starts from the fields `displacement` and `velocity`, which are zero unless they
//! are set before: the body is at rest in its undeformed shape. The acceleration at the start
//! is no input. It follows from the equation of motion, `M a = f(0) - f_int(u)`.
//!
//! [`LoadHistory`] says how the load acts from there on. By default it grows linearly from
//! zero to its full value at the end of the time, so that a body at rest starts without
//! acceleration. With [`LoadHistory::Step`] all of it acts from the start. Prescribed
//! displacements always grow linearly from zero. A second solve goes on from the end of the
//! first, but its load has the same history again.

use crate::amg::{Amg, AmgOptions};
use crate::constitutive::COMMIT_STATE;
use crate::cpu;
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::gpu::{GpuAssembler, Precision};
use crate::kernel::Stage;
use crate::model::Increments;
use crate::newton::{self, NewtonOptions, NewtonStats, NonlinearProblem};
use crate::plugin::PluginManager;
use crate::solver;
use crate::sparsity::CsrMatrix;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DynamicsMethod {
    /// Central difference with a stability-limited lumped-mass step.
    Explicit,
    /// [`Newmark`]'s method with Newton equilibrium iterations.
    #[default]
    Implicit,
}

/// How the external force acts over the time of a solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoadHistory {
    /// It grows linearly from zero to its full value at the end. The body swings about the
    /// static solution of the current load, the less the slower the load grows.
    #[default]
    Ramp,
    /// All of it acts from the start and stays, like gravity on a body that is let go. A
    /// linear structure swings between its state at rest and twice the static solution.
    Step,
}

impl LoadHistory {
    /// The part of the load that acts at `time`.
    pub fn factor(self, time: f64, period: f64) -> f64 {
        match self {
            Self::Ramp => (time / period).clamp(0.0, 1.0),
            Self::Step => 1.0,
        }
    }
}

/// Parameters of Newmark's method, for the step from `u, v, a` to `u', v', a'`:
///
/// ```text
/// u' = u + dt v + dt^2 ((1/2 - beta) a + beta a')
/// v' = v + dt ((1 - gamma) a + gamma a')
/// ```
///
/// * `gamma = 1/2` is second-order accurate and does not damp. More damps the motion, fast
///   oscillations most, but is only first-order accurate. Less would let it grow and is an error.
/// * `beta >= gamma / 2` is stable for any time step. Below, the step is limited by the highest
///   frequency of the mesh, see [`Newmark::is_unconditionally_stable`].
///
/// Common choices: average acceleration (1/4, 1/2), the default; linear acceleration
/// (1/6, 1/2); with damping, [`Newmark::damped`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Newmark {
    pub beta: f64,
    pub gamma: f64,
}

impl Default for Newmark {
    fn default() -> Self {
        Self::damped(0.5)
    }
}

impl Newmark {
    /// `beta = (gamma + 1/2)^2 / 4`, which damps the highest frequencies most for this
    /// `gamma`. Average acceleration for `gamma = 1/2`.
    pub fn damped(gamma: f64) -> Self {
        Self {
            beta: 0.25 * (gamma + 0.5) * (gamma + 0.5),
            gamma,
        }
    }
    pub fn is_unconditionally_stable(self) -> bool {
        2.0 * self.beta >= self.gamma
    }
    /// An error unless `0 < beta <= 1` and `1/2 <= gamma <= 1`.
    pub fn check(self) -> Result<()> {
        if !(self.beta > 0.0 && self.beta <= 1.0) {
            return Err(Error::Input(format!(
                "Newmark's beta must be above 0 and at most 1, not {}; beta = 0 is the explicit \
                 method",
                self.beta
            )));
        }
        if !(0.5..=1.0).contains(&self.gamma) {
            return Err(Error::Input(format!(
                "Newmark's gamma must be from 0.5 to 1, not {}; below 0.5 oscillations grow",
                self.gamma
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DynamicsOptions {
    /// Time integration procedure.
    pub method: DynamicsMethod,
    /// Initial, total, minimum and maximum time increments.
    pub increments: Increments,
    /// How the external force acts over this time.
    pub load: LoadHistory,
    /// Newton settings for implicit steps. Here `tol` is relative to the largest of the
    /// applied, internal and inertia forces. A full step is also the last one if it
    /// changes the displacement by at most `dx_tol` of the increment; 0 stands for `tol`.
    /// With assembly in f32, residuals within the round-off of the internal force also pass.
    pub newton: NewtonOptions,
    /// Parameters of implicit steps.
    pub newmark: Newmark,
    /// Multiplier for the explicit stability limit.
    pub critical_dt_safety_factor: f64,
    /// Maximum step growth after an accepted step.
    pub growth_factor: f64,
}

impl Default for DynamicsOptions {
    fn default() -> Self {
        Self {
            method: DynamicsMethod::Implicit,
            increments: Increments {
                initial: 0.01,
                period: 1.0,
                min: 1e-6,
                max: 0.1,
            },
            load: LoadHistory::default(),
            newton: NewtonOptions::default(),
            newmark: Newmark::default(),
            critical_dt_safety_factor: 0.9,
            growth_factor: 1.25,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct DynamicsStats {
    /// Accepted time steps.
    pub steps: usize,
    /// Implicit attempts rejected before cutting back.
    pub rejected_steps: usize,
    /// Reached step time.
    pub final_time: f64,
    /// Smallest accepted time increment.
    pub smallest_step: f64,
    /// Largest accepted time increment.
    pub largest_step: f64,
    /// Most Newton iterations in any accepted implicit step.
    pub max_newton_iterations: usize,
    /// Newton iterations across accepted implicit steps.
    pub newton_iterations: usize,
    /// Linear system solves across accepted implicit steps.
    pub linear_solves: usize,
    /// PCG iterations across accepted implicit steps.
    pub linear_iterations: usize,
    /// Estimated peak host bytes for solver working storage.
    pub peak_solver_bytes: usize,
    /// AMG setups, one for each linear solve, also of rejected steps.
    pub amg_setups: usize,
    /// Seconds in all AMG setups.
    pub amg_setup_seconds: f64,
    /// The last AMG hierarchy, see [`Amg::report`]. Empty without a linear solve.
    pub amg_report: String,
}

/// Size of the next time step: `dt`, or less so that no tiny rest remains at the end. A
/// step of the size of the round-off in the time cannot be solved.
fn fit_step(dt: f64, remaining: f64) -> f64 {
    if 1.001 * dt >= remaining {
        remaining
    } else if 2.0 * dt > 1.001 * remaining {
        0.5 * remaining
    } else {
        dt
    }
}

/// Time after a step of `dt`, exactly the period after the last one.
fn end_of_step(time: f64, dt: f64, period: f64) -> f64 {
    if dt >= period - time {
        period
    } else {
        time + dt
    }
}

/// Solver work performed during one accepted dynamics increment.
#[derive(Clone, Copy, Debug, Default)]
pub struct DynamicsStepStats {
    /// One-based accepted increment number.
    pub step: usize,
    /// Time reached by this increment.
    pub time: f64,
    /// Accepted time increment.
    pub increment: f64,
    /// Newton iterations (zero for explicit integration).
    pub newton_iterations: usize,
    /// Newton line-search shortenings (zero for explicit integration).
    pub shortened: usize,
    /// Linear solver iterations (CG for implicit integration; zero for explicit).
    pub linear_iterations: usize,
}

/// The body after an accepted step, see [`Dynamics::solve_with_state`].
pub struct DynamicsState<'a> {
    /// Time, size and solver work of the step.
    pub stats: DynamicsStepStats,
    data: &'a mut GlobalData,
    plugins: &'a PluginManager,
    gpu: Option<&'a GpuAssembler<'a>>,
}

impl DynamicsState<'_> {
    /// Displacement, velocity, acceleration and external force are those of this time. With
    /// assembly on the GPU, results of the elements are not: see [`results`](Self::results).
    pub fn data(&self) -> &GlobalData {
        self.data
    }
    /// The data after running [`Stage::PostProcess`], with these fields of this time, such as
    /// `stress`, copied back from the GPU.
    pub fn results(&mut self, fields: &[&str]) -> Result<&GlobalData> {
        match self.gpu {
            Some(assembler) => {
                assembler.run_stage(Stage::PostProcess);
                for name in fields {
                    assembler.download_field(self.data, name)?;
                }
            }
            None => {
                for name in fields {
                    self.data.field(name)?;
                }
                cpu::run_stage(self.data, self.plugins, Stage::PostProcess)?;
            }
        }
        Ok(self.data)
    }
}

/// A solid dynamics solve. The model supplies its HRZ-lumped mass and the
/// prescribed displacements at the end of the step.
pub struct Dynamics<'a, 'g> {
    data: &'a mut GlobalData,
    plugins: &'a PluginManager,
    mass: &'a [f64],
    prescribed: Vec<(usize, f64)>,
    gpu: Option<&'g GpuAssembler<'g>>,
    /// That of the options.
    load: LoadHistory,
}

impl<'a, 'g> Dynamics<'a, 'g> {
    /// Register the nodal and global fields required by the dynamics solver.
    /// Call before constructing a [`GpuAssembler`] for this model.
    pub fn register_fields(data: &mut GlobalData) -> Result<()> {
        for name in ["velocity", "acceleration"] {
            data.register_field(FieldSpec::node(name, data.ndof_per_node))?;
        }
        data.register_field(FieldSpec::global("time", 1))?;
        Ok(())
    }

    /// Create a solve from global data, its element plugins, the diagonal mass
    /// from [`crate::Analysis::mass`], and final prescribed displacements.
    pub fn new(
        data: &'a mut GlobalData,
        plugins: &'a PluginManager,
        mass: &'a [f64],
        prescribed: &[(usize, f64)],
    ) -> Result<Self> {
        if mass.len() != data.num_dofs() {
            return Err(Error::Mesh(format!(
                "mass has {} entries, expected {}",
                mass.len(),
                data.num_dofs()
            )));
        }
        if let Some((i, _)) = mass
            .iter()
            .enumerate()
            .find(|(_, m)| !(m.is_finite() && **m > 0.0))
        {
            return Err(Error::Mesh(format!(
                "degree of freedom {i} has no positive mass; define a positive material density"
            )));
        }
        if let Some(&(dof, value)) = prescribed
            .iter()
            .find(|&&(dof, value)| dof >= data.num_dofs() || !value.is_finite())
        {
            return Err(Error::Mesh(format!(
                "invalid prescribed displacement ({dof}, {value})"
            )));
        }
        Self::register_fields(data)?;
        Ok(Self {
            data,
            plugins,
            mass,
            prescribed: prescribed.to_vec(),
            gpu: None,
            load: LoadHistory::default(),
        })
    }

    /// Assemble solid element residuals and stiffness on the GPU.
    pub fn gpu(mut self, assembler: &'g GpuAssembler<'g>) -> Self {
        self.gpu = Some(assembler);
        self
    }

    /// Advance to the end of `options.increments.period`, under the external force with the
    /// history `options.load` and prescribed displacements that grow linearly.
    pub fn solve(&mut self, options: &DynamicsOptions) -> Result<DynamicsStats> {
        self.solve_with(options, |_, _, _| Ok(()))
    }

    /// As [`solve`](Self::solve), calling `monitor` after each accepted step
    /// with the current time, displacement and velocity in global dof order.
    pub fn solve_with(
        &mut self,
        options: &DynamicsOptions,
        mut monitor: impl FnMut(f64, &[f64], &[f64]) -> Result<()>,
    ) -> Result<DynamicsStats> {
        self.solve_with_step_stats(options, |step, displacement, velocity| {
            monitor(step.time, displacement, velocity)
        })
    }

    /// As [`solve`](Self::solve), reporting solver work after each accepted
    /// increment along with displacement and velocity in global dof order.
    pub fn solve_with_step_stats(
        &mut self,
        options: &DynamicsOptions,
        mut monitor: impl FnMut(DynamicsStepStats, &[f64], &[f64]) -> Result<()>,
    ) -> Result<DynamicsStats> {
        self.solve_with_state(options, |state| {
            let data = state.data();
            monitor(
                state.stats,
                &data.field(names::DISPLACEMENT)?.data,
                &data.field("velocity")?.data,
            )
        })
    }

    /// As [`solve`](Self::solve), calling `monitor` after each accepted step with all global
    /// data of this time, for example to write a file:
    ///
    /// ```no_run
    /// # use prisma::*;
    /// # fn f(mut dynamics: Dynamics, options: &DynamicsOptions) -> Result<()> {
    /// dynamics.solve_with_state(options, |state| {
    ///     let file = format!("step_{:03}.vtk", state.stats.step);
    ///     let data = state.results(&["stress", "von_mises"])?;
    ///     io::write_vtk(data, file).map_err(|e| Error::Input(e.to_string()))
    /// })?;
    /// # Ok(()) }
    /// ```
    pub fn solve_with_state(
        &mut self,
        options: &DynamicsOptions,
        mut monitor: impl FnMut(&mut DynamicsState) -> Result<()>,
    ) -> Result<DynamicsStats> {
        validate_options(options)?;
        self.load = options.load;
        let force = self.data.field(names::EXTERNAL_FORCE)?.data.clone();
        if force.iter().any(|v| !v.is_finite()) {
            return Err(Error::Solver(
                "dynamic external force contains a non-finite value".into(),
            ));
        }
        match options.method {
            DynamicsMethod::Explicit => self.explicit(options, &force, &mut monitor),
            DynamicsMethod::Implicit => self.implicit(options, &force, &mut monitor),
        }
    }

    fn implicit(
        &mut self,
        options: &DynamicsOptions,
        force: &[f64],
        monitor: &mut dyn FnMut(&mut DynamicsState) -> Result<()>,
    ) -> Result<DynamicsStats> {
        let inc = options.increments;
        let Newmark { beta, gamma } = options.newmark;
        let mut stats = DynamicsStats::default();
        let mut time = 0.0;
        let mut proposed = inc.initial.min(inc.max);
        let mut internal_force = self.initial_acceleration(force, inc.period)?;
        while time < inc.period {
            let mut dt = fit_step(proposed, inc.period - time);
            let min_dt = inc.min.min(dt);
            loop {
                let saved = self.data.clone();
                let end = end_of_step(time, dt, inc.period);
                let attempt = self.implicit_step(
                    dt,
                    end,
                    inc.period,
                    force,
                    beta,
                    gamma,
                    options.newton,
                    internal_force,
                    &mut stats,
                );
                match attempt {
                    Ok((newton, linear_solves, linear_iterations, norm)) => {
                        internal_force = norm;
                        stats.steps += 1;
                        stats.newton_iterations += newton.iterations;
                        stats.linear_solves += linear_solves;
                        stats.linear_iterations += linear_iterations;
                        stats.final_time = end;
                        stats.smallest_step = if stats.steps == 1 {
                            dt
                        } else {
                            stats.smallest_step.min(dt)
                        };
                        stats.largest_step = stats.largest_step.max(dt);
                        stats.max_newton_iterations =
                            stats.max_newton_iterations.max(newton.iterations);
                        time = end;
                        proposed = if newton.iterations <= 4 {
                            (dt * options.growth_factor).min(inc.max)
                        } else {
                            dt
                        };
                        self.monitor(
                            DynamicsStepStats {
                                step: stats.steps,
                                time: end,
                                increment: dt,
                                newton_iterations: newton.iterations,
                                shortened: newton.backtracks,
                                linear_iterations,
                            },
                            monitor,
                        )?;
                        break;
                    }
                    Err(e) if matches!(&e, Error::Solver(_)) && dt > min_dt => {
                        *self.data = saved;
                        stats.rejected_steps += 1;
                        dt = (dt * 0.5).max(min_dt);
                    }
                    Err(e) => {
                        *self.data = saved;
                        return match e {
                            Error::Solver(message) => Err(Error::Solver(format!(
                                "implicit dynamics failed at time {time:.6e} with dt {dt:.6e}: \
                                 {message}"
                            ))),
                            other => Err(other),
                        };
                    }
                }
            }
        }
        self.set_load(force, inc.period, inc.period)?;
        self.data.field_mut("time")?.data[0] = inc.period;
        Ok(stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn implicit_step(
        &mut self,
        dt: f64,
        end_time: f64,
        period: f64,
        force: &[f64],
        beta: f64,
        gamma: f64,
        mut newton_options: NewtonOptions,
        internal_force: f64,
        totals: &mut DynamicsStats,
    ) -> Result<(NewtonStats, usize, usize, f64)> {
        let u_old = self.data.field(names::DISPLACEMENT)?.data.clone();
        let v_old = self.data.field("velocity")?.data.clone();
        let a_old = self.data.field("acceleration")?.data.clone();
        let dt2 = dt * dt;
        let inv_beta_dt2 = 1.0 / (beta * dt2);
        let predictor: Vec<f64> = u_old
            .iter()
            .zip(&v_old)
            .zip(&a_old)
            .map(|((&u, &v), &a)| u + dt * v + dt2 * (0.5 - beta) * a)
            .collect();
        let end_bc: Vec<_> = self
            .prescribed
            .iter()
            .map(|&(d, v)| (d, v * end_time / period))
            .collect();
        let fixed: Vec<_> = end_bc.iter().map(|&(d, _)| (d, 0.0)).collect();
        self.set_load(force, end_time, period)?;
        self.set_time_increment(dt)?;
        let mut x = predictor.clone();
        for &(d, value) in &end_bc {
            x[d] = value;
        }
        let inertia: Vec<f64> = a_old.iter().zip(self.mass).map(|(a, m)| a * m).collect();
        let applied = &self.data.field(names::EXTERNAL_FORCE)?.data;
        let scale = norm(applied).max(norm(&inertia)).max(internal_force);
        if newton_options.dx_tol == 0.0 {
            newton_options.dx_tol = newton_options.tol;
        }
        let mut problem = ImplicitStep {
            start: &u_old,
            scale,
            round_off: None,
            tol: newton_options.tol,
            internal_force,
            totals,
            data: self.data,
            plugins: self.plugins,
            mass: self.mass,
            predictor: &predictor,
            fixed,
            inv_beta_dt2,
            gpu: self.gpu,
            k: None,
            linear_solves: 0,
            linear_iterations: 0,
        };
        let mut stats = NewtonStats::default();
        newton::solve(&mut problem, &mut x, &newton_options, &mut stats)?;
        let linear_solves = problem.linear_solves;
        let linear_iterations = problem.linear_iterations;
        let internal_force = problem.internal_force;
        drop(problem);
        let mut acceleration: Vec<f64> = x
            .iter()
            .zip(&predictor)
            .map(|(&u, &p)| (u - p) * inv_beta_dt2)
            .collect();
        let mut velocity: Vec<f64> = v_old
            .iter()
            .zip(&a_old)
            .zip(&acceleration)
            .map(|((&v, &a0), &a1)| v + dt * ((1.0 - gamma) * a0 + gamma * a1))
            .collect();
        // The motion of these is given. Newmark's formula turns the jump of the velocity at
        // the start into an oscillation that never ends.
        for &(d, value) in &self.prescribed {
            velocity[d] = value / period;
            acceleration[d] = 0.0;
        }
        self.data.field_mut(names::DISPLACEMENT)?.data = x;
        self.data.field_mut("velocity")?.data = velocity;
        self.data.field_mut("acceleration")?.data = acceleration;
        self.data.field_mut("time")?.data[0] = end_time;
        self.commit_state()?;
        Ok((stats, linear_solves, linear_iterations, internal_force))
    }

    /// `M a = f(0) - f_int(u)`. Returns the norm of the internal force.
    fn initial_acceleration(&mut self, force: &[f64], period: f64) -> Result<f64> {
        self.set_load(force, 0.0, period)?;
        let assembled = self.assemble();
        self.set_load(force, period, period)?;
        let (_, residual) = assembled?;
        let factor = self.load.factor(0.0, period);
        let internal: Vec<f64> = (residual.iter().zip(force))
            .map(|(r, f)| r + factor * f)
            .collect();
        let mut acceleration = self.acceleration_from_residual(&residual);
        self.zero_constrained_acceleration(&mut acceleration);
        self.data.field_mut("acceleration")?.data = acceleration;
        Ok(norm(&internal))
    }

    fn explicit(
        &mut self,
        options: &DynamicsOptions,
        force: &[f64],
        monitor: &mut dyn FnMut(&mut DynamicsState) -> Result<()>,
    ) -> Result<DynamicsStats> {
        let inc = options.increments;
        let mut stats = DynamicsStats::default();
        let mut time = 0.0;
        let mut previous_dt = 0.0;
        let mut proposed = inc.initial.min(inc.max);
        let mut half_velocity: Option<Vec<f64>> = None;

        while time < inc.period {
            let saved = self.data.clone();
            self.set_load(force, time, inc.period)?;
            let (k, residual) = match self.assemble() {
                Ok(v) => v,
                Err(e) => {
                    *self.data = saved;
                    return Err(e);
                }
            };
            stats.peak_solver_bytes = stats
                .peak_solver_bytes
                .max(k.memory_bytes() + residual.capacity() * std::mem::size_of::<f64>());
            let mut acceleration = self.acceleration_from_residual(&residual);
            self.zero_constrained_acceleration(&mut acceleration);
            let critical = explicit_critical_dt(&k, self.mass) * options.critical_dt_safety_factor;
            if critical.is_nan() || critical <= 0.0 {
                *self.data = saved;
                return Err(Error::Solver(format!(
                    "explicit stability limit is invalid at time {time:.6e}"
                )));
            }
            let remaining = inc.period - time;
            let min_dt = inc.min.min(remaining);
            if critical < min_dt {
                *self.data = saved;
                return Err(Error::Solver(format!(
                    "explicit stability limit {critical:.6e} is below the minimum time step {min_dt:.6e}"
                )));
            }
            let dt = fit_step(proposed.min(critical), remaining);

            let mut half = match half_velocity.take() {
                Some(v) => v,
                None => {
                    let v = self.data.field("velocity")?.data.clone();
                    v.iter()
                        .zip(&acceleration)
                        .map(|(&v, &a)| v - 0.5 * dt * a)
                        .collect()
                }
            };
            let half_interval = if previous_dt == 0.0 {
                dt
            } else {
                0.5 * (previous_dt + dt)
            };
            half.iter_mut()
                .zip(&acceleration)
                .for_each(|(v, &a)| *v += half_interval * a);

            let start = self.data.field(names::DISPLACEMENT)?.data.clone();
            let end = end_of_step(time, dt, inc.period);
            let mut displacement: Vec<f64> =
                start.iter().zip(&half).map(|(&u, &v)| u + dt * v).collect();
            for &(d, value) in &self.prescribed {
                displacement[d] = value * end / inc.period;
            }
            self.data.field_mut(names::DISPLACEMENT)?.data = displacement;
            self.set_load(force, end, inc.period)?;
            self.set_time_increment(dt)?;
            let (_, next_residual) = match self.assemble() {
                Ok(v) => v,
                Err(e) => {
                    *self.data = saved;
                    return Err(e);
                }
            };
            let mut next_acceleration = self.acceleration_from_residual(&next_residual);
            self.zero_constrained_acceleration(&mut next_acceleration);
            let mut velocity: Vec<f64> = half
                .iter()
                .zip(&next_acceleration)
                .map(|(&v, &a)| v + 0.5 * dt * a)
                .collect();
            for &(d, value) in &self.prescribed {
                velocity[d] = value / inc.period;
            }
            self.data.field_mut("velocity")?.data = velocity;
            self.data.field_mut("acceleration")?.data = next_acceleration;
            self.data.field_mut("time")?.data[0] = end;
            if let Err(e) = self.commit_state() {
                *self.data = saved;
                return Err(e);
            }
            stats.steps += 1;
            stats.final_time = end;
            stats.smallest_step = if stats.steps == 1 {
                dt
            } else {
                stats.smallest_step.min(dt)
            };
            stats.largest_step = stats.largest_step.max(dt);
            time = end;
            previous_dt = dt;
            proposed = (dt * options.growth_factor).min(inc.max);
            half_velocity = Some(half);
            self.monitor(
                DynamicsStepStats {
                    step: stats.steps,
                    time: end,
                    increment: dt,
                    ..DynamicsStepStats::default()
                },
                monitor,
            )?;
        }
        self.set_load(force, inc.period, inc.period)?;
        self.data.field_mut("time")?.data[0] = inc.period;
        Ok(stats)
    }

    fn acceleration_from_residual(&self, residual: &[f64]) -> Vec<f64> {
        residual
            .iter()
            .zip(self.mass)
            .map(|(&r, &m)| -r / m)
            .collect()
    }

    fn zero_constrained_acceleration(&self, acceleration: &mut [f64]) {
        for &(dof, _) in &self.prescribed {
            acceleration[dof] = 0.0;
        }
    }

    fn set_load(&mut self, force: &[f64], time: f64, period: f64) -> Result<()> {
        let scale = self.load.factor(time, period);
        self.data
            .field_mut(names::EXTERNAL_FORCE)?
            .data
            .iter_mut()
            .zip(force)
            .for_each(|(f, &base)| *f = scale * base);
        Ok(())
    }

    /// For materials that depend on the strain rate, such as Johnson-Cook.
    fn set_time_increment(&mut self, dt: f64) -> Result<()> {
        if let Ok(field) = self.data.field_mut("time_increment") {
            field.fill(dt);
            if let Some(assembler) = self.gpu {
                assembler.upload_field(self.data, "time_increment")?;
            }
        }
        Ok(())
    }

    fn assemble(&mut self) -> Result<(CsrMatrix, Vec<f64>)> {
        match self.gpu {
            Some(assembler) => {
                assembler.upload_field(self.data, names::DISPLACEMENT)?;
                assembler.upload_field(self.data, names::EXTERNAL_FORCE)?;
                assembler.assemble();
                Ok((
                    assembler.download_stiffness()?,
                    assembler.download_residual()?,
                ))
            }
            None => cpu::assemble(self.data, self.plugins),
        }
    }

    fn commit_state(&mut self) -> Result<()> {
        match self.gpu {
            Some(assembler) => {
                assembler.run_stage(COMMIT_STATE);
                assembler.sync()
            }
            None => cpu::run_stage(self.data, self.plugins, COMMIT_STATE).map(|_| ()),
        }
    }

    fn monitor(
        &mut self,
        stats: DynamicsStepStats,
        monitor: &mut dyn FnMut(&mut DynamicsState) -> Result<()>,
    ) -> Result<()> {
        monitor(&mut DynamicsState {
            stats,
            data: self.data,
            plugins: self.plugins,
            gpu: self.gpu,
        })
    }
}

struct ImplicitStep<'a, 'g> {
    data: &'a mut GlobalData,
    plugins: &'a PluginManager,
    mass: &'a [f64],
    predictor: &'a [f64],
    /// Displacement at the start of the step.
    start: &'a [f64],
    /// Norm of the forces that residuals are relative to; 0 if none is known yet.
    scale: f64,
    /// The scale for which `tol` is the round-off of the assembly at the start of the step.
    round_off: Option<f64>,
    tol: f64,
    /// Norm of the internal force at the last residual, reactions included.
    internal_force: f64,
    totals: &'a mut DynamicsStats,
    fixed: Vec<(usize, f64)>,
    inv_beta_dt2: f64,
    gpu: Option<&'g GpuAssembler<'g>>,
    k: Option<CsrMatrix>,
    linear_solves: usize,
    linear_iterations: usize,
}

/// Norm of `|K| |x|`, the size of the terms that cancel in the internal force `K x`.
fn sum_of_magnitudes(k: &CsrMatrix, x: &[f64]) -> f64 {
    let p = &k.pattern;
    let row = |i: usize| {
        let slots = p.row_ptr[i] as usize..p.row_ptr[i + 1] as usize;
        slots
            .map(|s| (k.values[s] * x[p.col_idx[s] as usize]).abs())
            .sum::<f64>()
    };
    norm(&(0..p.nrows).map(row).collect::<Vec<_>>())
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|v| v * v).sum::<f64>().sqrt()
}

impl NonlinearProblem for ImplicitStep<'_, '_> {
    fn norm(&self, r: &[f64]) -> f64 {
        // without any force r is zero
        norm(r) / self.scale.max(f64::MIN_POSITIVE)
    }
    fn is_last_step(&self, dx: &[f64], x: &[f64], tol: f64) -> bool {
        let increment: Vec<f64> = x.iter().zip(self.start).map(|(a, b)| a - b).collect();
        norm(dx) <= tol * norm(&increment)
    }
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> Result<()> {
        self.data
            .field_mut(names::DISPLACEMENT)?
            .data
            .copy_from_slice(x);
        let (mut k, mut residual) = match self.gpu {
            Some(assembler) => {
                assembler.upload_field(self.data, names::DISPLACEMENT)?;
                assembler.upload_field(self.data, names::EXTERNAL_FORCE)?;
                assembler.assemble();
                (
                    assembler.download_stiffness()?,
                    assembler.download_residual()?,
                )
            }
            None => cpu::assemble(self.data, self.plugins)?,
        };
        let applied = &self.data.field(names::EXTERNAL_FORCE)?.data;
        let internal: Vec<f64> = residual.iter().zip(applied).map(|(r, f)| r + f).collect();
        self.internal_force = norm(&internal);
        if self.scale == 0.0 {
            // nothing but a prescribed motion, in the first step
            self.scale = self.internal_force;
        }
        if self.round_off.is_none() {
            let f32_assembly = (self.gpu).is_some_and(|a| a.precision() == Precision::F32);
            self.round_off = Some(match f32_assembly && self.tol > 0.0 {
                true => f64::from(f32::EPSILON) * sum_of_magnitudes(&k, x) / self.tol,
                false => 0.0,
            });
        }
        for i in 0..residual.len() {
            residual[i] += self.mass[i] * (x[i] - self.predictor[i]) * self.inv_beta_dt2;
        }
        for (d, &mass) in self.mass.iter().enumerate() {
            let diagonal = k
                .pattern
                .find(d, d)
                .expect("diagonal is in the mesh pattern");
            k.values[diagonal] += mass * self.inv_beta_dt2;
        }
        for &(d, _) in &self.fixed {
            residual[d] = 0.0;
        }
        r.copy_from_slice(&residual);
        self.k = Some(k);
        Ok(())
    }

    fn solve_linear(&mut self, rhs: &[f64], dx: &mut [f64]) -> Result<usize> {
        let mut k = self.k.take().expect("residual assembled before solve");
        let mut rhs = rhs.to_vec();
        solver::apply_dirichlet(&mut k, &mut rhs, &self.fixed);
        let mut amg = Amg::for_model(&k, self.data, &AmgOptions::default())?;
        let n = k.nrows();
        let vectors = 6 * n * std::mem::size_of::<f64>();
        self.totals.peak_solver_bytes =
            (self.totals.peak_solver_bytes).max(k.memory_bytes() + amg.memory_bytes() + vectors);
        self.totals.amg_setups += 1;
        self.totals.amg_setup_seconds += amg.setup_seconds();
        self.totals.amg_report = amg.report();
        let iterations = solver::pcg_with(&k, &rhs, dx, &mut amg, 1e-10, 2000)?.iterations;
        // Only now, so that no step passes without a solve, whose result is the acceleration.
        self.scale = self.scale.max(self.round_off.unwrap_or(0.0));
        self.linear_solves += 1;
        self.linear_iterations += iterations;
        Ok(iterations)
    }
}

fn explicit_critical_dt(k: &CsrMatrix, mass: &[f64]) -> f64 {
    let p = &k.pattern;
    let mut max_ratio: f64 = 0.0;
    for i in 0..p.nrows {
        let row_sum = (p.row_ptr[i] as usize..p.row_ptr[i + 1] as usize)
            .map(|slot| k.values[slot].abs())
            .sum::<f64>();
        max_ratio = max_ratio.max(row_sum / mass[i]);
    }
    if max_ratio > 0.0 {
        2.0 / max_ratio.sqrt()
    } else {
        f64::INFINITY
    }
}

fn validate_options(options: &DynamicsOptions) -> Result<()> {
    let inc = options.increments;
    if !(inc.initial.is_finite()
        && inc.period.is_finite()
        && inc.min.is_finite()
        && inc.max.is_finite()
        && inc.initial > 0.0
        && inc.period > 0.0
        && inc.min > 0.0
        && inc.max >= inc.min
        && inc.initial >= inc.min
        && inc.initial <= inc.max
        && inc.min <= inc.period
        && inc.initial <= inc.period)
    {
        return Err(Error::Solver("invalid dynamic time increments".into()));
    }
    if options.method == DynamicsMethod::Implicit {
        options.newmark.check()?;
    }
    if !(options.growth_factor.is_finite() && options.growth_factor > 1.0) {
        return Err(Error::Solver(
            "dynamic time-step growth factor must be finite and greater than one".into(),
        ));
    }
    if !(options.critical_dt_safety_factor.is_finite()
        && options.critical_dt_safety_factor > 0.0
        && options.critical_dt_safety_factor <= 1.0)
    {
        return Err(Error::Solver(
            "explicit critical time-step safety factor must be in (0, 1]".into(),
        ));
    }
    Ok(())
}
