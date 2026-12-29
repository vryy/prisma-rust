//! Consolidation of saturated soil over time, with steps that adapt to the flow of the water.
//!
//! For models with [pore water](crate::elements::pore_water). There is no inertia: what
//! changes over time is the volume of water in the pores, and the load. Each step is one of implicit
//! Euler, which is stable for any size, solved by [`Statics`].
//!
//! # Size of the steps
//!
//! Consolidation slows down as it goes on, from minutes after a load to years at the end, so equal
//! steps are either too coarse at the start or far too many. [`ConsolidationOptions::pressure_change`]
//! limits what the pressure may change anywhere in a step, as `UTOL` does in Abaqus. A step that
//! exceeds it is repeated with a shorter one, and the next is chosen to just stay below it. A step in
//! which Newton's method does not converge is halved, as when soil comes close to failure.
//!
//! Steps cannot be arbitrarily short: see [`pore_water`](crate::elements::pore_water#time) for
//! the size below which the pressure overshoots at a drained surface.
//! [`ConsolidationOptions::min_step`] is therefore accepted even if the pressure changes more.
//!
//! # Stages
//!
//! A solve goes on from the present `displacement`, pressure and history. In between, the model
//! may get a new load, or be built again with more elements.

use crate::constitutive::COMMIT_STATE;
use crate::cpu;
use crate::data::{GlobalData, names};
use crate::elements::pore_water::{begin_step, idle_dofs, pressure_dof};
use crate::error::{Error, Result};
use crate::gpu::GpuAssembler;
use crate::plugin::PluginManager;
use crate::sparsity::CsrMatrix;
use crate::statics::{LinearSolver, Statics, StaticsOptions, solve_ilu_gmres};

/// When a solve ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Until {
    /// After this time.
    Time(f64),
    /// As soon as the pressure is nowhere larger than `pressure`, in either sense; fails if
    /// that takes longer than `limit`.
    Pressure { pressure: f64, limit: f64 },
}

#[derive(Clone, Copy, Debug)]
pub struct ConsolidationOptions {
    pub until: Until,
    /// Length of the first step.
    pub first_step: f64,
    /// Shorter steps are not tried: below it a solve fails if Newton's method does not converge.
    pub min_step: f64,
    pub max_step: f64,
    /// Largest change of the pressure at any node in one step.
    pub pressure_change: f64,
    /// A step is at most this many times as long as the last.
    pub growth: f64,
    /// Of Newton's method.
    pub statics: StaticsOptions,
}

/// One accepted step.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConsolidationStep {
    /// Since the start of this solve, at the end of the step.
    pub time: f64,
    pub step: f64,
    /// Largest pressure without regard to its sign, and its largest change in the step.
    pub pressure: f64,
    pub pressure_change: f64,
    /// Newton and linear iterations of the step.
    pub newton: usize,
    pub linear: usize,
    /// How often it was repeated with a shorter one.
    pub cuts: usize,
}

/// Sums over a solve.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConsolidationStats {
    pub time: f64,
    pub steps: usize,
    pub newton: usize,
    pub linear: usize,
    pub cuts: usize,
}

/// A solve; see the [module docs](self).
pub struct Consolidation<'a> {
    data: &'a mut GlobalData,
    plugins: &'a PluginManager,
    prescribed: Vec<(usize, f64)>,
    wet: Vec<usize>,
    load_before: Option<Vec<f64>>,
    gpu: Option<&'a GpuAssembler<'a>>,
    linear_solver: Option<&'a mut LinearSolver<'a>>,
}

impl<'a> Consolidation<'a> {
    /// `prescribed` are the values of dofs during the whole solve, such as a pressure of 0 where the
    /// water leaves. [`idle_dofs`] are added. The load is `external_force`, and acts from the
    /// start.
    pub fn new(
        data: &'a mut GlobalData,
        plugins: &'a PluginManager,
        prescribed: &[(usize, f64)],
    ) -> Self {
        let idle = idle_dofs(data);
        let mut wet = vec![true; data.num_nodes()];
        idle.iter()
            .for_each(|b| wet[b.0 / data.ndof_per_node] = false);
        let mut prescribed = [prescribed, &idle].concat();
        prescribed.sort_by_key(|b| b.0);
        prescribed.dedup_by_key(|b| b.0);
        Self {
            wet: (0..wet.len())
                .filter(|&n| wet[n])
                .map(|n| pressure_dof(data, n))
                .collect(),
            data,
            plugins,
            prescribed,
            load_before: None,
            gpu: None,
            linear_solver: None,
        }
    }
    /// The load grows linearly from this one to `external_force` at the end. Only with
    /// [`Until::Time`].
    pub fn load_from(mut self, load: Vec<f64>) -> Self {
        self.load_before = Some(load);
        self
    }
    /// Assemble on the GPU instead of the CPU.
    pub fn gpu(mut self, asm: Option<&'a GpuAssembler<'a>>) -> Self {
        self.gpu = asm;
        self
    }
    /// Use this instead of [`solve_ilu_gmres`]. The system is indefinite.
    pub fn linear_solver(mut self, solver: &'a mut LinearSolver<'a>) -> Self {
        self.linear_solver = Some(solver);
        self
    }

    /// Solve, and call `each` after every accepted step, with the state at its end: `displacement` with
    /// the pressure, and on the CPU also the results of the elements. With assembly on the GPU
    /// these are on the device. After an error the model is in the state after the last accepted
    /// step.
    pub fn solve(
        mut self,
        options: &ConsolidationOptions,
        mut each: impl FnMut(&ConsolidationStep, &mut GlobalData) -> Result<()>,
    ) -> Result<ConsolidationStats> {
        options.check()?;
        let load = self.data.field(names::EXTERNAL_FORCE)?.data.clone();
        if let Some(before) = &self.load_before {
            if before.len() != load.len() {
                return Err(Error::Input(
                    "consolidation: a load of another model".into(),
                ));
            }
            if !matches!(options.until, Until::Time(_)) {
                let e = "consolidation: a load can only grow over a given time";
                return Err(Error::Input(e.into()));
            }
        }
        let end = match options.until {
            Until::Time(t) | Until::Pressure { limit: t, .. } => t,
        };
        let mut stats = ConsolidationStats::default();
        let mut next = options.first_step;
        while end - stats.time > 1e-9 * end {
            let left = end - stats.time;
            // no tiny step at the end
            let mut dt = match next {
                n if n >= left => left,
                n if 2.0 * n > left => 0.5 * left,
                n => n,
            };
            let mut cuts = 0;
            let step = loop {
                let time = if dt == left { end } else { stats.time + dt };
                if let Some(before) = &self.load_before {
                    let f = &mut self.data.field_mut(names::EXTERNAL_FORCE)?.data;
                    let part = time / end;
                    for ((f, a), b) in f.iter_mut().zip(before).zip(&load) {
                        *f = a + part * (b - a);
                    }
                }
                let shortest = dt <= options.min_step * (1.0 + 1e-9);
                let before = self.data.field(names::DISPLACEMENT)?.data.clone();
                match self.attempt(dt, &options.statics) {
                    Ok((newton, linear)) => {
                        let u = &mut self.data.field_mut(names::DISPLACEMENT)?.data;
                        let largest = |f: &dyn Fn(usize) -> f64| {
                            (self.wet.iter()).fold(0.0f64, |m, &d| m.max(f(d).abs()))
                        };
                        let change = largest(&|d| u[d] - before[d]);
                        // a little more is not worth repeating the step
                        if change <= 1.2 * options.pressure_change || shortest {
                            break ConsolidationStep {
                                time,
                                step: dt,
                                pressure: largest(&|d| u[d]),
                                pressure_change: change,
                                newton,
                                linear,
                                cuts,
                            };
                        }
                        u.copy_from_slice(&before);
                        dt *= (0.9 * options.pressure_change / change).max(0.1);
                    }
                    Err(e) if shortest => {
                        self.data.field_mut(names::EXTERNAL_FORCE)?.data = load;
                        return Err(Error::Solver(format!(
                            "consolidation: no equilibrium after {} with a step of {dt}; the \
                             soil may have failed: {e}",
                            stats.time
                        )));
                    }
                    Err(_) => dt *= 0.5,
                }
                cuts += 1;
                dt = dt.max(options.min_step.min(left));
            };
            self.commit()?;
            stats.time = step.time;
            stats.steps += 1;
            stats.newton += step.newton;
            stats.linear += step.linear;
            stats.cuts += cuts;
            let factor =
                0.9 * options.pressure_change / step.pressure_change.max(f64::MIN_POSITIVE);
            next =
                (step.step * factor.min(options.growth)).clamp(options.min_step, options.max_step);
            each(&step, self.data)?;
            if matches!(options.until, Until::Pressure { pressure, .. } if step.pressure <= pressure)
            {
                return Ok(stats);
            }
        }
        match options.until {
            Until::Time(_) => Ok(stats),
            Until::Pressure { pressure, limit } => Err(Error::Solver(format!(
                "consolidation: the pressure is still above {pressure} after {limit}"
            ))),
        }
    }

    /// One step; returns the Newton and linear iterations. After an error the displacement
    /// is the one before.
    fn attempt(&mut self, dt: f64, options: &StaticsOptions) -> Result<(usize, usize)> {
        begin_step(self.data, self.gpu, dt)?;
        let mut linear = |k: &CsrMatrix, d: &GlobalData, b: &[f64], x: &mut [f64]| match &mut self
            .linear_solver
        {
            Some(solve) => solve(k, d, b, x),
            None => solve_ilu_gmres(k, d, b, x),
        };
        let stats = Statics::new(self.data, self.plugins, &self.prescribed)
            .gpu(self.gpu)
            .linear_solver(&mut linear)
            .solve(options)?
            .newton;
        Ok((stats.iterations, stats.linear_iterations))
    }

    /// Accept the history at the solution.
    fn commit(&mut self) -> Result<()> {
        match self.gpu {
            Some(asm) => {
                asm.upload_field(self.data, names::DISPLACEMENT)?;
                asm.assemble();
                asm.run_stage(COMMIT_STATE);
            }
            None => {
                cpu::assemble(self.data, self.plugins)?;
                cpu::run_stage(self.data, self.plugins, COMMIT_STATE)?;
            }
        }
        Ok(())
    }
}

impl ConsolidationOptions {
    fn check(&self) -> Result<()> {
        let end = match self.until {
            Until::Time(t) => t,
            Until::Pressure { pressure, limit } if pressure > 0.0 => limit,
            Until::Pressure { .. } => f64::NAN,
        };
        let positive = |v: f64| v > 0.0 && v.is_finite();
        let ok = [end, self.first_step, self.min_step]
            .into_iter()
            .all(positive)
            && self.min_step <= self.first_step
            && self.first_step <= self.max_step
            && self.pressure_change > 0.0
            && self.growth > 1.0;
        match ok {
            true => Ok(()),
            false => Err(Error::Input(format!(
                "consolidation needs a positive end, 0 < min_step <= first_step <= max_step, \
                 pressure_change > 0 and growth > 1: {self:?}"
            ))),
        }
    }
}
