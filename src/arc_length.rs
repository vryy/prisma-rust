//! Arc-length method: follows the solutions of `R(x, λ) = 0` along their path, where
//! `λ` is a load factor.
//!
//! Newton's method at a given load finds nothing beyond a limit point, where the load
//! has a maximum, and jumps where the path turns back. Here the load is an unknown
//! too, and the length of the step is prescribed instead (Riks, Crisfield, Ramm):
//!
//! ```text
//! |Δx|² + ψ² Δλ² = Δs²
//! ```
//!
//! With `ψ = 0`, the default, this is Crisfield's cylindrical form. Every step starts
//! along the tangent of the path, in the direction it came from. Newton's method then
//! corrects `x` and `λ` together. Each correction needs one matrix, `K = ∂R/∂x`, and
//! two solutions with it, and satisfies the constraint exactly. Of the two points
//! that do, the one closer to the direction of the step is taken.
//!
//! [`statics::LoadPath`](crate::statics::LoadPath) applies it to solids.

use crate::amg::sparse::{axpy, dot};
use crate::error::{Error, Result};

/// What a linear solver reports.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Solved {
    /// Iterations, all right-hand sides together. 0 for a direct solver.
    pub iterations: usize,
    /// Number of negative eigenvalues of `K`, if the solver knows it.
    pub negative: Option<usize>,
    /// Memory the solver held besides `K` and the vectors it was given, in bytes, on
    /// the host and on the GPU. 0 if unknown.
    pub host_bytes: usize,
    pub device_bytes: usize,
    /// Seconds for the setup of the preconditioner, 0 without one.
    pub setup_seconds: f64,
    /// Description of the preconditioner, such as [`Amg::report`](crate::amg::Amg::report).
    /// Empty without one.
    pub report: String,
}

/// A system of equations `R(x, λ) = 0`.
pub trait PathProblem {
    /// Evaluate `R(x, λ)`. Entries that are not finite mark an invalid `x`.
    fn residual(&mut self, x: &[f64], load: f64, r: &mut [f64]) -> Result<()>;
    /// With `K` at the `x` and `λ` of the last [`residual`](Self::residual), solve
    /// `K tangent = -∂R/∂λ` and, if `r` is given, `K correction = -r`. Both are zero
    /// on entry. `K` is indefinite on unstable parts of the path.
    fn solve_linear(
        &mut self,
        r: Option<&[f64]>,
        tangent: &mut [f64],
        correction: &mut [f64],
    ) -> Result<Solved>;
}

#[derive(Clone, Copy, Debug)]
pub struct ArcLengthOptions {
    /// Change of `λ` in the first step, as predicted by the tangent. It sets the unit
    /// of `min_step` and `max_step`. Negative values start in the other direction.
    pub first_load: f64,
    /// Converged when the last correction of `x` is at most this, relative to `x`.
    /// About 1e-4 for assembly in f32.
    pub tol: f64,
    /// Corrections before the step is halved.
    pub max_iter: usize,
    /// The step grows if it took fewer corrections than this, and shrinks if more.
    pub target_iter: usize,
    /// Shortest and longest step, relative to the first.
    pub min_step: f64,
    pub max_step: f64,
    /// Largest angle, in degrees below 90, between a step and the tangent at either
    /// end. Beyond that the step is halved. Keeps the solution from jumping to another
    /// part of the path or going back, and resolves its turns.
    pub max_turn: f64,
    /// `ψ`, relative to `|dx/dλ|` at the start.
    pub load_weight: f64,
}

impl Default for ArcLengthOptions {
    fn default() -> Self {
        Self {
            first_load: 0.05,
            tol: 1e-8,
            max_iter: 12,
            target_iter: 4,
            min_step: 1e-4,
            max_step: f64::INFINITY,
            max_turn: 30.0,
            load_weight: 0.0,
        }
    }
}

/// A point of the path and how it was found.
#[derive(Clone, Copy, Debug, Default)]
pub struct PathStep {
    /// `λ`.
    pub load: f64,
    /// `dλ/ds` along the path; negative where the load falls.
    pub load_rate: f64,
    /// `λ` at the limit point within this step, if there is one. Interpolated, with an
    /// error of about the fourth power of the step.
    pub limit: Option<f64>,
    /// Number of negative eigenvalues of `K` at this point, if the solver knows it. If
    /// it changes without a limit point, another path branches off.
    pub negative: Option<usize>,
    /// Length of the step, relative to the first.
    pub length: f64,
    /// Corrections in the step that converged.
    pub iterations: usize,
    /// Matrices solved with, including steps that failed.
    pub solves: usize,
    /// Linear systems, including steps that failed: two for each correction, and one
    /// for the tangent at the new point.
    pub systems: usize,
    /// Iterations of the linear solver, including steps that failed.
    pub linear_iterations: usize,
    /// Number of times the step was halved.
    pub cuts: usize,
}

/// `dx/dλ` at a point, and the direction in which the path goes on.
#[derive(Clone)]
struct Tangent {
    dx: Vec<f64>,
    /// Sign of `dλ` along the path.
    sign: f64,
    negative: Option<usize>,
}

/// Position on the path. Advance it with [`step`](Self::step).
pub struct ArcLength {
    x: Vec<f64>,
    load: f64,
    tangent: Option<Tangent>,
    /// Length of the first and of the next step.
    unit: f64,
    next: f64,
    /// `ψ²`.
    weight: f64,
}

impl ArcLength {
    /// Start at a known solution.
    pub fn new(x: Vec<f64>, load: f64) -> Self {
        Self {
            x,
            load,
            tangent: None,
            unit: 0.0,
            next: 0.0,
            weight: 0.0,
        }
    }
    pub fn x(&self) -> &[f64] {
        &self.x
    }
    pub fn load(&self) -> f64 {
        self.load
    }

    /// Go to the next point of the path. After success, the last residual was
    /// evaluated there. After an error, the position is unchanged.
    pub fn step(
        &mut self,
        problem: &mut dyn PathProblem,
        opts: &ArcLengthOptions,
    ) -> Result<PathStep> {
        let mut stats = PathStep::default();
        let tangent = match self.tangent.take() {
            Some(t) => t,
            None => self.start(problem, opts, &mut stats)?,
        };
        // the options may have changed since the last step
        self.next = (self.next).clamp(opts.min_step * self.unit, opts.max_step * self.unit);
        loop {
            match self.attempt(problem, opts, &tangent, self.next, &mut stats) {
                Ok(end) => {
                    self.tangent = Some(end);
                    stats.length = self.next / self.unit;
                    let ratio = opts.target_iter as f64 / stats.iterations.max(1) as f64;
                    self.next *= ratio.sqrt().clamp(0.5, 1.5);
                    return Ok(stats);
                }
                Err(_) if 0.5 * self.next >= opts.min_step * self.unit => {
                    self.next *= 0.5;
                    stats.cuts += 1;
                }
                Err(e) => {
                    self.tangent = Some(tangent);
                    return Err(Error::Solver(format!(
                        "arc-length method: no solution with the shortest step beyond \
                         a load factor of {:.6}: {e}",
                        self.load
                    )));
                }
            }
        }
    }

    fn start(
        &mut self,
        problem: &mut dyn PathProblem,
        opts: &ArcLengthOptions,
        stats: &mut PathStep,
    ) -> Result<Tangent> {
        let mut r = vec![0.0; self.x.len()];
        problem.residual(&self.x, self.load, &mut r)?;
        let (dx, negative) = tangent(problem, r.len(), stats)?;
        let size = dot(&dx, &dx).sqrt();
        self.weight = (opts.load_weight * size).powi(2);
        self.unit = opts.first_load.abs() * (size * size + self.weight).sqrt();
        if !(self.unit > 0.0 && self.unit.is_finite()) {
            return Err(Error::Solver(
                "arc-length method: the load has no effect at the start".into(),
            ));
        }
        self.next = self.unit;
        Ok(Tangent {
            dx,
            sign: opts.first_load.signum(),
            negative,
        })
    }

    /// One step of the length `ds`. Changes the position only if it succeeds.
    fn attempt(
        &mut self,
        problem: &mut dyn PathProblem,
        opts: &ArcLengthOptions,
        start: &Tangent,
        ds: f64,
        stats: &mut PathStep,
    ) -> Result<Tangent> {
        let fail = |why: &str| Err(Error::Solver(why.into()));
        let (n, weight) = (self.x.len(), self.weight);
        let speed = (dot(&start.dx, &start.dx) + weight).sqrt();
        let mut dl = start.sign * ds / speed;
        let mut dx: Vec<f64> = start.dx.iter().map(|t| dl * t).collect();
        let mut x = self.x.clone();
        axpy(1.0, &dx, &mut x);
        let mut r = vec![0.0; n];
        let evaluate = |problem: &mut dyn PathProblem, x: &[f64], load: f64, r: &mut [f64]| {
            problem.residual(x, load, r)?;
            match r.iter().all(|r| r.is_finite()) {
                true => Ok(()),
                false => Err(Error::Solver("R is not finite".into())),
            }
        };
        evaluate(problem, &x, self.load + dl, &mut r)?;
        stats.iterations = 0;
        loop {
            if stats.iterations == opts.max_iter {
                return fail("no convergence");
            }
            let (mut t, mut c) = (vec![0.0; n], vec![0.0; n]);
            let s = problem.solve_linear(Some(&r), &mut t, &mut c)?;
            stats.iterations += 1;
            stats.solves += 1;
            stats.systems += 2;
            stats.linear_iterations += s.iterations;
            // the new increment is dx + c + δ t, dl + δ
            let along = dot(&dx, &t) + weight * dl;
            axpy(1.0, &c, &mut dx);
            let a = dot(&t, &t) + weight;
            let b = dot(&dx, &t) + weight * dl;
            let e = dot(&dx, &dx) + weight * dl * dl - ds * ds;
            let root = (b * b - a * e).sqrt();
            if root.is_nan() {
                return fail("the correction does not reach the step length");
            }
            // roots of a δ² + 2 b δ + e; the larger δ goes along the step if t does
            let q = -(b + root.copysign(b));
            let (d1, d2) = if q == 0.0 { (0.0, 0.0) } else { (q / a, e / q) };
            let delta = if along > 0.0 { d1.max(d2) } else { d1.min(d2) };
            axpy(delta, &t, &mut dx);
            dl += delta;
            axpy(delta, &t, &mut c);
            x.copy_from_slice(&self.x);
            axpy(1.0, &dx, &mut x);
            evaluate(problem, &x, self.load + dl, &mut r)?;
            let size = dot(&x, &x).sqrt().max(ds);
            if dot(&c, &c).sqrt() <= opts.tol * size {
                break;
            }
        }
        let limit = opts.max_turn.to_radians().cos();
        // cosine of the angle between the step and dx/dλ, with the sign of dλ
        let cosine = |t: &[f64]| (dot(&dx, t) + weight * dl) / (ds * (dot(t, t) + weight).sqrt());
        if start.sign * cosine(&start.dx) < limit {
            return fail("the path turns too much");
        }
        let (t, negative) = tangent(problem, n, stats)?;
        let c = cosine(&t);
        if c.is_nan() || c.abs() < limit {
            return fail("the path turns too much");
        }
        let end = Tangent {
            sign: c.signum(),
            negative,
            dx: t,
        };
        let rate = |t: &Tangent| t.sign / (dot(&t.dx, &t.dx) + weight).sqrt();
        (stats.load_rate, stats.negative) = (rate(&end), end.negative);
        stats.limit = extremum([self.load, self.load + dl], [rate(start), rate(&end)], ds);
        self.x = x;
        self.load += dl;
        stats.load = self.load;
        Ok(end)
    }
}

/// `dx/dλ` at the last residual.
fn tangent(
    problem: &mut dyn PathProblem,
    n: usize,
    stats: &mut PathStep,
) -> Result<(Vec<f64>, Option<usize>)> {
    let mut t = vec![0.0; n];
    let s = problem.solve_linear(None, &mut t, &mut vec![0.0; n])?;
    stats.solves += 1;
    stats.systems += 1;
    stats.linear_iterations += s.iterations;
    Ok((t, s.negative))
}

/// Extremum of the cubic with these values and slopes at 0 and `ds`, if the slopes
/// have different signs.
fn extremum(value: [f64; 2], slope: [f64; 2], ds: f64) -> Option<f64> {
    if slope[0] * slope[1] >= 0.0 {
        return None;
    }
    let [m0, m1] = slope.map(|m| m * ds);
    let jump = value[1] - value[0];
    let (c2, c3) = (3.0 * jump - 2.0 * m0 - m1, m0 + m1 - 2.0 * jump);
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..60 {
        let t = 0.5 * (lo + hi);
        match (m0 + t * (2.0 * c2 + t * 3.0 * c3)) * m0 > 0.0 {
            true => lo = t,
            false => hi = t,
        }
    }
    Some(value[0] + lo * (m0 + lo * (c2 + lo * c3)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shallow truss of two bars, loaded at the top through a spring:
    /// `x[0]` is the displacement of the top, `x[1]` that of the load, `λ` the load.
    /// With `w = x[0]`, the truss carries `p(w) = w (w - 1) (w - 2)`, with the limit
    /// loads `±2 / (3 √3)` at `w = 1 ∓ 1 / √3`. The load moves by `w + p(w) / spring`,
    /// so it goes back where `p' < -spring`; the smallest `p'` is -1.
    struct Truss {
        spring: f64,
        x: [f64; 2],
    }
    fn p(w: f64) -> f64 {
        w * (w - 1.0) * (w - 2.0)
    }
    impl PathProblem for Truss {
        fn residual(&mut self, x: &[f64], load: f64, r: &mut [f64]) -> Result<()> {
            self.x = [x[0], x[1]];
            let s = self.spring * (x[1] - x[0]);
            (r[0], r[1]) = (p(x[0]) - s, s - load);
            Ok(())
        }
        fn solve_linear(
            &mut self,
            r: Option<&[f64]>,
            tangent: &mut [f64],
            correction: &mut [f64],
        ) -> Result<Solved> {
            let (w, s) = (self.x[0], self.spring);
            let stiffness = 3.0 * w * w - 6.0 * w + 2.0;
            // K = [stiffness + s, -s; -s, s]
            let solve = |b: [f64; 2], x: &mut [f64]| {
                x[0] = (b[0] + b[1]) / stiffness;
                x[1] = x[0] + b[1] / s;
            };
            solve([0.0, 1.0], tangent);
            if let Some(r) = r {
                solve([-r[0], -r[1]], correction);
            }
            Ok(Solved {
                iterations: 1,
                negative: Some(usize::from(stiffness < 0.0)),
                ..Default::default()
            })
        }
    }

    fn follow(spring: f64, opts: &ArcLengthOptions) -> Vec<(PathStep, [f64; 2])> {
        let mut problem = Truss {
            spring,
            x: [0.0; 2],
        };
        let mut path = ArcLength::new(vec![0.0; 2], 0.0);
        let mut points = Vec::new();
        while path.load() < 1.0 {
            let s = path.step(&mut problem, opts).unwrap();
            assert_eq!(s.load, path.load());
            points.push((s, [path.x()[0], path.x()[1]]));
            assert!(points.len() < 1000, "stuck at {:?}", points.last());
        }
        points
    }

    /// Follows the whole path, forward only, with a stiff and a soft spring. The load
    /// falls between the limit points, and with the soft spring its displacement too.
    #[test]
    fn follows_snap_through_and_snap_back() {
        for (spring, snap_back) in [(100.0, false), (0.3, true)] {
            for load_weight in [0.0, 1.0] {
                let opts = ArcLengthOptions {
                    max_step: 2.0,
                    load_weight,
                    ..Default::default()
                };
                let points = follow(spring, &opts);
                let mut last = [0.0; 2];
                let mut back = false;
                for (s, x) in &points {
                    let e = (s.load - p(x[0]))
                        .abs()
                        .max((s.load / spring + x[0] - x[1]).abs());
                    assert!(e < 1e-9, "not on the path: {e:e}");
                    assert!(x[0] > last[0], "went back at {x:?}");
                    back |= x[1] < last[1];
                    let unstable = (x[0] - 1.0).abs() < 1.0 / 3f64.sqrt();
                    assert_eq!(s.negative, Some(usize::from(unstable)));
                    assert_eq!(s.load_rate < 0.0, unstable);
                    last = *x;
                }
                assert_eq!(back, snap_back);
                let limits: Vec<f64> = points.iter().filter_map(|p| p.0.limit).collect();
                let exact = 2.0 / (3.0 * 3f64.sqrt());
                assert_eq!(limits.len(), 2, "{limits:?}");
                assert!((limits[0] - exact).abs() < 1e-3, "{limits:?}");
                assert!((limits[1] + exact).abs() < 1e-3, "{limits:?}");
            }
        }
    }

    /// The first step has the load asked for, to first order.
    #[test]
    fn first_step_and_growth() {
        let opts = ArcLengthOptions {
            first_load: 1e-3,
            ..Default::default()
        };
        let points = follow(100.0, &opts);
        assert!((points[0].0.load - 1e-3).abs() < 1e-5);
        assert!(points.len() < 100, "{} steps", points.len());
    }

    /// A start in the other direction goes to negative loads, where there is no limit.
    #[test]
    fn other_direction() {
        let mut problem = Truss {
            spring: 1.0,
            x: [0.0; 2],
        };
        let mut path = ArcLength::new(vec![0.0; 2], 0.0);
        let opts = ArcLengthOptions {
            first_load: -0.1,
            ..Default::default()
        };
        for _ in 0..10 {
            let s = path.step(&mut problem, &opts).unwrap();
            assert!(s.load < 0.0 && s.load_rate < 0.0 && s.limit.is_none());
        }
        assert!(path.load() < -1.0);
    }

    /// A path that ends gives an error, and the position stays.
    #[test]
    fn reports_where_it_cannot_go_on() {
        /// `x = λ` up to 0.5, invalid beyond.
        struct End;
        impl PathProblem for End {
            fn residual(&mut self, x: &[f64], load: f64, r: &mut [f64]) -> Result<()> {
                r[0] = if x[0] > 0.5 { f64::NAN } else { x[0] - load };
                Ok(())
            }
            fn solve_linear(
                &mut self,
                r: Option<&[f64]>,
                tangent: &mut [f64],
                correction: &mut [f64],
            ) -> Result<Solved> {
                tangent[0] = 1.0;
                correction[0] = r.map_or(0.0, |r| -r[0]);
                Ok(Solved::default())
            }
        }
        let mut path = ArcLength::new(vec![0.0], 0.0);
        let mut points = 0;
        let error = loop {
            match path.step(&mut End, &ArcLengthOptions::default()) {
                Ok(_) => points += 1,
                Err(e) => break e.to_string(),
            }
            assert!(points < 1000);
        };
        assert!(error.contains("shortest step"), "{error}");
        assert!((path.load() - 0.5).abs() < 1e-4 && path.load() == path.x()[0]);
    }
}
