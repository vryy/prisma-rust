//! Log of Newton's method for the plasticity examples: the residual, the step
//! length chosen by the line search and the CG iterations of every iteration.

use prisma::newton::NewtonStats;
use prisma::*;

/// Prints every increment and sums up all of them.
#[derive(Default)]
pub struct NewtonLog {
    /// `|rhs|` and CG iterations of the linear solves in this increment.
    solves: Vec<(f64, Option<usize>)>,
    increments: usize,
    failed: usize,
    iterations: usize,
    most: usize,
    /// Steps that the line search shortened, how often, and the shortest one.
    shortened: usize,
    backtracks: usize,
    shortest: f64,
}

impl NewtonLog {
    /// Call before every increment.
    pub fn start(&mut self, title: &str) {
        self.solves.clear();
        println!("\n{title:<20}  step length    CG       |R|");
    }
    /// Run a linear solve and note its iterations.
    pub fn solve(&mut self, rhs: &[f64], solve: impl FnOnce() -> Result<usize>) -> Result<usize> {
        let norm = rhs.iter().map(|r| r * r).sum::<f64>().sqrt();
        self.solves.push((norm, None));
        let its = solve()?;
        self.solves.last_mut().expect("just added").1 = Some(its);
        Ok(its)
    }
    /// The increment converged. `|R|` is that after the step.
    pub fn converged(&mut self, s: &NewtonStats) {
        println!(
            "{:>20}  {:>11}  {:>4}  {:8.1e}",
            "start", "", "", s.residuals[0]
        );
        for (i, (_, cg)) in self.solves.iter().enumerate() {
            let step = s.steps[i];
            println!(
                "{:>20}  {step:11.4}  {:4}  {:8.1e}{}",
                i + 1,
                cg.unwrap_or(0),
                s.residuals[i + 1],
                if step < 1.0 { "  line search" } else { "" }
            );
        }
        let shortened = s.steps.iter().filter(|&&s| s < 1.0).count();
        let shortest = s.steps.iter().copied().fold(1.0, f64::min);
        print!("{:>20}  {} iterations", "converged", s.iterations);
        match shortened {
            0 => println!(", full steps"),
            _ => println!(", {shortened} shortened by the line search, shortest {shortest:.4}"),
        }
        if self.increments == 0 {
            self.shortest = 1.0;
        }
        self.increments += 1;
        self.iterations += s.iterations;
        self.most = self.most.max(s.iterations);
        self.backtracks += s.backtracks;
        self.shortened += shortened;
        self.shortest = self.shortest.min(shortest);
    }
    /// The increment failed. The step lengths are not known then, and `|R|` is
    /// that before the linear solve; in the first one it cannot be told apart from
    /// the load by prescribed displacements, if they change (`moved`).
    pub fn failed(&mut self, why: &Error, moved: bool) {
        for (i, (norm, cg)) in self.solves.iter().enumerate() {
            let cg = cg.map_or("-".into(), |cg| cg.to_string());
            let norm = match moved && i == 0 {
                true => "-".into(),
                false => format!("{norm:.1e}"),
            };
            println!(
                "{:>20}  {:>11}  {cg:>4}  {norm:>8}  before the step",
                i + 1,
                "-"
            );
        }
        println!("{:>20}  {why}", "failed");
        self.failed += 1;
    }
    pub fn print_summary(&self) {
        println!(
            "Newton  : {} increments, {} more failed",
            self.increments, self.failed
        );
        println!(
            "          {} iterations ({:.1} per increment, at most {})",
            self.iterations,
            self.iterations as f64 / self.increments.max(1) as f64,
            self.most
        );
        print!("          line search shortened {} steps", self.shortened);
        match self.shortened {
            0 => println!(),
            _ => println!(
                ", {} times in total, shortest step {:.3}",
                self.backtracks, self.shortest
            ),
        }
    }
}
