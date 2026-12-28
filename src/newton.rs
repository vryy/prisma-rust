//! Newton-Raphson method with a backtracking line search.
//!
//! The full step is tried first and kept if it passes the test chosen with
//! [`Criterion`], so near the solution this is plain Newton with its quadratic
//! convergence. Otherwise the step is shortened. With the exact tangent, a short
//! enough step always passes unless the tangent is singular or, for
//! [`Criterion::Work`], not positive definite.

use crate::amg::sparse::{axpy, dot};
use crate::error::{Error, Result};

/// A system of equations `R(x) = 0`.
pub trait NonlinearProblem {
    /// Evaluate `R(x)`. Entries that are not finite mark an invalid `x`; the line
    /// search then shortens the step.
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> Result<()>;
    /// Solve `K dx = rhs`, with `K = dR/dx` at the `x` of the last
    /// [`residual`](Self::residual). `dx` is zero on entry. Returns the
    /// iterations of the linear solver.
    fn solve_linear(&mut self, rhs: &[f64], dx: &mut [f64]) -> Result<usize>;
    /// Size of a residual. Must be a, possibly weighted, 2-norm.
    fn norm(&self, r: &[f64]) -> f64 {
        dot(r, r).sqrt()
    }
    /// Whether the step `dx`, which leads to `x`, is so small that it is the last one; see
    /// [`NewtonOptions::dx_tol`].
    fn is_last_step(&self, dx: &[f64], x: &[f64], tol: f64) -> bool {
        dot(dx, dx).sqrt() <= tol * dot(x, x).sqrt()
    }
}

/// When the line search accepts a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Criterion {
    /// `‖R‖` must fall. Works for any problem.
    #[default]
    Residual,
    /// The work `dx·R` along the step must not have turned positive by more
    /// than 0.8 of its initial size. For problems with a potential and `R` its
    /// gradient, such as static equilibrium, this keeps the step from
    /// overshooting the minimum of the potential. `‖R‖` may rise, as it has to
    /// when a slender part bends: a good step stretches it a little, and that
    /// alone gives large forces.
    Work,
}

#[derive(Clone, Copy, Debug)]
pub struct NewtonOptions {
    /// Converged when the [norm](NonlinearProblem::norm) of `R` is at most this.
    pub tol: f64,
    /// Also converged after a full step `dx` with `‖dx‖ <= dx_tol ‖x‖`. For
    /// residuals without a natural scale, or with round-off. 0 turns it off.
    pub dx_tol: f64,
    /// Linear solves done even if `R` is small enough from the start. For a
    /// sequence of problems that differ by less than `tol`, whose errors would add up.
    pub min_iter: usize,
    /// Linear solves before giving up.
    pub max_iter: usize,
    /// Shorten steps that fail the `criterion`. If off, every step is taken in
    /// full.
    pub line_search: bool,
    pub criterion: Criterion,
    /// Shortest step tried, as a fraction of the full one.
    pub min_step: f64,
}

impl Default for NewtonOptions {
    fn default() -> Self {
        Self {
            tol: 1e-10,
            dx_tol: 0.0,
            min_iter: 0,
            max_iter: 20,
            line_search: true,
            criterion: Criterion::Residual,
            min_step: 1e-3,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct NewtonStats {
    /// Linear solves.
    pub iterations: usize,
    /// Iterations of the linear solver, all solves together.
    pub linear_iterations: usize,
    /// Number of times a step was shortened.
    pub backtracks: usize,
    /// Norm of `R` at the start and after every iteration.
    pub residuals: Vec<f64>,
    /// Length of the step taken in every iteration, 1 for a full Newton step.
    /// One entry is missing if the last iteration failed.
    pub steps: Vec<f64>,
}

/// Solve `R(x) = 0` from the initial guess in `x`. After success, the last
/// residual was evaluated at the solution. After an error, `x` is the last
/// iterate. `stats` is reset, and valid in both cases.
pub fn solve(
    problem: &mut dyn NonlinearProblem,
    x: &mut [f64],
    opts: &NewtonOptions,
    stats: &mut NewtonStats,
) -> Result<()> {
    *stats = NewtonStats::default();
    /// Part of the decrease of `‖R‖` predicted by the tangent that is required.
    const DECREASE: f64 = 1e-4;
    /// Largest accepted work relative to the initial one, see `Criterion::Work`.
    const OVERSHOOT: f64 = 0.8;
    let n = x.len();
    let mut r = vec![0.0; n];
    let mut trial = vec![0.0; n];
    problem.residual(x, &mut r)?;
    let mut norm = problem.norm(&r);
    if !norm.is_finite() {
        return Err(Error::Solver("Newton: R is not finite at the start".into()));
    }
    stats.residuals.push(norm);
    while norm > opts.tol || stats.iterations < opts.min_iter {
        if stats.iterations == opts.max_iter {
            return Err(Error::Solver(format!(
                "Newton did not converge in {} iterations, |R| = {norm:.1e}",
                opts.max_iter
            )));
        }
        r.iter_mut().for_each(|r| *r = -*r);
        let mut dx = vec![0.0; n];
        stats.linear_iterations += problem.solve_linear(&r, &mut dx)?;
        stats.iterations += 1;
        // a correction this small is not worth a search, and may be round-off
        trial.copy_from_slice(x);
        axpy(1.0, &dx, &mut trial);
        let last = opts.dx_tol > 0.0 && problem.is_last_step(&dx, &trial, opts.dx_tol);
        let search = opts.line_search && !last;
        // `dx·R` at the start of the step; negative if `dx` leads downhill
        let work = -dot(&r, &dx);
        if search && opts.criterion == Criterion::Work && work >= 0.0 {
            return Err(Error::Solver(
                "Newton: the step does not lower the potential, K is not positive definite".into(),
            ));
        }

        let mut step = 1.0;
        loop {
            trial.copy_from_slice(x);
            axpy(step, &dx, &mut trial);
            problem.residual(&trial, &mut r)?;
            let new = problem.norm(&r);
            let new_work = dot(&dx, &r);
            let passed = match opts.criterion {
                Criterion::Residual => new <= (1.0 - DECREASE * step) * norm,
                Criterion::Work => new_work <= -OVERSHOOT * work,
            };
            if new.is_finite() && (!search || new <= opts.tol || passed) {
                norm = new;
                break;
            }
            if !search {
                return Err(Error::Solver("Newton diverged, R is not finite".into()));
            }
            step *= match opts.criterion {
                _ if !new.is_finite() => 0.1,
                // minimum of the parabola through ‖R‖² at 0 and `step` with the
                // slope -2 ‖R‖² at 0
                Criterion::Residual => {
                    let ratio = (new / norm).powi(2);
                    (step / (ratio - 1.0 + 2.0 * step)).clamp(0.1, 0.5)
                }
                // zero of the line through the work at 0 and `step`
                Criterion::Work => (work / (work - new_work)).clamp(0.1, 0.9),
            };
            stats.backtracks += 1;
            if step < opts.min_step {
                return Err(Error::Solver(format!(
                    "Newton: the line search found no acceptable step, |R| = {norm:.1e}"
                )));
            }
        }
        x.copy_from_slice(&trial);
        stats.residuals.push(norm);
        stats.steps.push(step);
        if last {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `f(x) = 0` in one variable, with its derivative.
    struct Scalar {
        f: fn(f64) -> (f64, f64),
        slope: f64,
    }
    impl NonlinearProblem for Scalar {
        fn residual(&mut self, x: &[f64], r: &mut [f64]) -> Result<()> {
            (r[0], self.slope) = (self.f)(x[0]);
            Ok(())
        }
        fn solve_linear(&mut self, rhs: &[f64], dx: &mut [f64]) -> Result<usize> {
            dx[0] = rhs[0] / self.slope;
            Ok(1)
        }
    }
    fn run(f: fn(f64) -> (f64, f64), x0: f64, line_search: bool) -> Result<(f64, NewtonStats)> {
        let mut x = [x0];
        let opts = NewtonOptions {
            tol: 1e-13,
            line_search,
            ..Default::default()
        };
        let mut stats = NewtonStats::default();
        solve(&mut Scalar { f, slope: 0.0 }, &mut x, &opts, &mut stats)?;
        assert_eq!(stats.steps.len(), stats.iterations);
        Ok((x[0], stats))
    }

    #[test]
    fn converges_quadratically_with_full_steps() {
        let (x, stats) = run(|x| (x * x - 2.0, 2.0 * x), 1.5, true).unwrap();
        assert!((x - 2f64.sqrt()).abs() < 1e-13);
        assert_eq!(stats.backtracks, 0);
        assert!(stats.steps.iter().all(|&s| s == 1.0));
        assert!(stats.iterations <= 4, "{:?}", stats.residuals);
    }

    /// Newton's method overshoots further each time for `atan` beyond 1.39.
    #[test]
    fn line_search_rescues_divergent_newton() {
        let atan = |x: f64| (x.atan(), 1.0 / (1.0 + x * x));
        assert!(run(atan, 3.0, false).is_err());
        let (x, stats) = run(atan, 3.0, true).unwrap();
        assert!(x.abs() < 1e-12);
        assert!(stats.backtracks > 0 && stats.steps[0] < 1.0);
        assert!(stats.residuals.windows(2).all(|r| r[1] < r[0]));
    }

    /// The first full step for `ln(x)` from 4 ends at x < 0.
    #[test]
    fn line_search_leaves_invalid_states() {
        let ln = |x: f64| (x.ln(), 1.0 / x);
        assert!(run(ln, 4.0, false).is_err());
        assert!((run(ln, 4.0, true).unwrap().0 - 1.0).abs() < 1e-12);
    }

    /// A mass on a stiff rod of length 1 and a soft spring, pulled sideways with
    /// the force 3 from its rest position (1, 0). A step along the circle must
    /// leave it, which raises `‖R‖`.
    struct Pendulum {
        k: f64,
        x: [f64; 2],
    }
    impl NonlinearProblem for Pendulum {
        fn residual(&mut self, x: &[f64], r: &mut [f64]) -> Result<()> {
            self.x = [x[0], x[1]];
            let s = self.k * (x[0] * x[0] + x[1] * x[1] - 1.0);
            (r[0], r[1]) = (s * x[0] + x[0] - 1.0, s * x[1] + x[1] - 3.0);
            Ok(())
        }
        fn solve_linear(&mut self, rhs: &[f64], dx: &mut [f64]) -> Result<usize> {
            let ([x, y], k) = (self.x, self.k);
            let s = k * (x * x + y * y - 1.0) + 1.0;
            let (a, b, d) = (s + 2.0 * k * x * x, 2.0 * k * x * y, s + 2.0 * k * y * y);
            let det = a * d - b * b;
            dx[0] = (d * rhs[0] - b * rhs[1]) / det;
            dx[1] = (a * rhs[1] - b * rhs[0]) / det;
            Ok(1)
        }
    }

    #[test]
    fn work_criterion_lets_the_residual_rise() {
        let run = |criterion| {
            let (mut x, mut stats) = ([1.0, 0.0], NewtonStats::default());
            let opts = NewtonOptions {
                criterion,
                max_iter: 60,
                tol: 1e-9,
                ..Default::default()
            };
            let mut p = Pendulum { k: 1e4, x };
            solve(&mut p, &mut x, &opts, &mut stats).map(|_| (x, stats))
        };
        let (x, stats) = run(Criterion::Work).unwrap();
        assert!((x[1] / x[0] - 3.0).abs() < 1e-2, "{x:?}");
        assert!(stats.residuals.windows(2).any(|r| r[1] > r[0]));
        let slow = run(Criterion::Residual).map_or(usize::MAX, |(_, s)| s.iterations);
        assert!(stats.iterations < slow, "{} vs {slow}", stats.iterations);
    }

    /// Stops on the size of the step when `tol` cannot be reached.
    #[test]
    fn converges_on_the_step() {
        let (mut x, mut stats) = ([1.5], NewtonStats::default());
        let f = |x: f64| (x * x - 2.0, 2.0 * x);
        let opts = NewtonOptions {
            tol: 0.0,
            dx_tol: 1e-6,
            criterion: Criterion::Work,
            ..Default::default()
        };
        solve(&mut Scalar { f, slope: 0.0 }, &mut x, &opts, &mut stats).unwrap();
        assert!((x[0] - 2f64.sqrt()).abs() < 1e-12);
        assert!(stats.iterations <= 4);
    }

    #[test]
    fn reports_that_there_is_no_solution() {
        assert!(run(|x| (x * x + 1.0, 2.0 * x), 3.0, true).is_err());
    }
}
