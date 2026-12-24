//! Newton-Raphson method with a backtracking line search.
//!
//! The full step is tried first and kept if it lowers `‖R‖` enough, so near the
//! solution this is plain Newton with its quadratic convergence. Otherwise the
//! step is shortened. With the exact tangent, a short enough step always lowers
//! `‖R‖` unless the tangent is singular.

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
}

#[derive(Clone, Copy, Debug)]
pub struct NewtonOptions {
    /// Converged when the [norm](NonlinearProblem::norm) of `R` is at most this.
    pub tol: f64,
    /// Linear solves before giving up.
    pub max_iter: usize,
    /// Shorten steps that do not lower the residual. If off, every step is
    /// taken in full.
    pub line_search: bool,
    /// Shortest step tried, as a fraction of the full one.
    pub min_step: f64,
}

impl Default for NewtonOptions {
    fn default() -> Self {
        Self {
            tol: 1e-10,
            max_iter: 20,
            line_search: true,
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
    let n = x.len();
    let mut r = vec![0.0; n];
    let mut trial = vec![0.0; n];
    problem.residual(x, &mut r)?;
    let mut norm = problem.norm(&r);
    if !norm.is_finite() {
        return Err(Error::Solver("Newton: R is not finite at the start".into()));
    }
    stats.residuals.push(norm);
    while norm > opts.tol {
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

        let mut step = 1.0;
        loop {
            trial.copy_from_slice(x);
            axpy(step, &dx, &mut trial);
            problem.residual(&trial, &mut r)?;
            let new = problem.norm(&r);
            if new.is_finite()
                && (!opts.line_search || new <= opts.tol || new <= (1.0 - DECREASE * step) * norm)
            {
                norm = new;
                break;
            }
            if !opts.line_search {
                return Err(Error::Solver("Newton diverged, R is not finite".into()));
            }
            // minimum of the parabola through ‖R‖² at 0 and `step` with the
            // slope -2 ‖R‖² at 0
            let ratio = (new / norm).powi(2);
            let best = step * step / (ratio - 1.0 + 2.0 * step);
            step = match ratio.is_finite() {
                true => best.clamp(0.1 * step, 0.5 * step),
                false => 0.1 * step,
            };
            stats.backtracks += 1;
            if step < opts.min_step {
                return Err(Error::Solver(format!(
                    "Newton: the line search found no lower residual, |R| = {norm:.1e}"
                )));
            }
        }
        x.copy_from_slice(&trial);
        stats.residuals.push(norm);
        stats.steps.push(step);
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

    #[test]
    fn reports_that_there_is_no_solution() {
        assert!(run(|x| (x * x + 1.0, 2.0 * x), 3.0, true).is_err());
    }
}
