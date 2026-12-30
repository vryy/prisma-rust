//! SA-AMG-preconditioned CG or GMRES for the nonlinear statics examples, with a summary
//! of its work and of the memory of the whole simulation.

use prisma::amg::{Amg, AmgOptions};
use prisma::gpu::{GpuAssembler, GpuContext, GpuPcg, GpuPreconditioner, Precision};
use prisma::ilu::{BlockIlu, IluPattern};
use prisma::memory::{MemSpace, MemoryReport, fmt_bytes, process_rss};
use prisma::*;
use std::time::Instant;

/// SA-AMG-PCG on the GPU or the CPU, or GMRES on the CPU, with what it did.
pub struct Solver<'a> {
    /// GMRES instead of CG, for an unsymmetric `K`.
    gmres: bool,
    /// Precondition GMRES with this incomplete LU. AMG is then for systems on which that
    /// fails.
    ilu: Option<Ilu>,
    /// Device for the linear solves; `None` solves on the CPU.
    gpu: Option<(&'a GpuContext, Precision)>,
    num_bc: usize,
    /// Point Jacobi instead of SA-AMG, for CG.
    pub jacobi: bool,
    /// Tolerance of the residual, relative to the right-hand side.
    pub rtol: f64,
    /// AMG hierarchy and memory of the most recent linear solve.
    amg_report: String,
    memory: MemoryReport,
    gpu_memory: Option<MemoryReport>,
    totals: Totals,
}

/// Level of fill of the incomplete LU.
const FILL: usize = 2;

struct Ilu {
    /// [`FILL`], or `usize::MAX` for the complete factors.
    fill: usize,
    /// Made once and kept until the program ends.
    pattern: Option<&'static IluPattern>,
    /// Use the factors again as long as GMRES needs few iterations with them, at most this many.
    reuse: Option<usize>,
    factors: Option<BlockIlu<'static>>,
    factorisations: usize,
    solves: usize,
    failed: usize,
    iterations: usize,
    seconds: f64,
}

impl Ilu {
    fn add_memory(&self, report: &mut MemoryReport) {
        let (pattern, values) = self.pattern.map_or((0, 0), |p| p.memory_bytes());
        report.add("ILU pattern", MemSpace::Host, pattern, "");
        report.add("ILU factors", MemSpace::Host, values, "f64");
    }
}

/// Sums over all linear solves, failed load steps included.
#[derive(Default)]
struct Totals {
    solves: usize,
    cg: usize,
    /// Seconds in the AMG setup, in `GpuPcg::new` and in the iteration.
    amg_setup: f64,
    gpu_setup: f64,
    iteration: f64,
}

impl<'a> Solver<'a> {
    /// `gpu` is the device for the linear solves; `None` solves on the CPU.
    /// `num_bc` is the number of prescribed dofs, for the memory report.
    pub fn new(gpu: Option<(&'a GpuContext, Precision)>, num_bc: usize) -> Self {
        Self {
            gmres: false,
            ilu: None,
            gpu,
            num_bc,
            jacobi: false,
            rtol: 1e-8,
            amg_report: String::new(),
            memory: MemoryReport::new(""),
            gpu_memory: None,
            totals: Totals::default(),
        }
    }
    /// GMRES on the CPU, for materials with an unsymmetric tangent, with an incomplete LU
    /// or AMG.
    #[allow(dead_code)] // not every example needs it
    pub fn gmres(ilu: bool, num_bc: usize) -> Self {
        Self {
            gmres: true,
            ilu: ilu.then_some(Ilu {
                fill: FILL,
                pattern: None,
                reuse: None,
                factors: None,
                factorisations: 0,
                solves: 0,
                failed: 0,
                iterations: 0,
                seconds: 0.0,
            }),
            ..Self::new(None, num_bc)
        }
    }
    /// Keep all of the fill, which makes the incomplete LU a direct solver: for nearly
    /// singular systems with pore water. For small meshes, above all in 2-D.
    #[allow(dead_code)]
    pub fn complete(mut self) -> Self {
        if let Some(ilu) = &mut self.ilu {
            ilu.fill = usize::MAX;
        }
        self
    }
    /// Keep the factors for the next systems, until GMRES needs more than this many iterations
    /// with them. For materials of which only a small part changes its stiffness at a time.
    #[allow(dead_code)]
    pub fn reuse(mut self, iterations: usize) -> Self {
        if let Some(ilu) = &mut self.ilu {
            ilu.reuse = Some(iterations);
        }
        self
    }
    fn method(&self) -> &'static str {
        if self.gmres { "GMRES" } else { "CG" }
    }
    /// Solves `k du = rhs`; returns the iterations. CG fails if `k` is not positive
    /// definite.
    pub fn solve(
        &mut self,
        k: &CsrMatrix,
        data: &GlobalData,
        rhs: &[f64],
        du: &mut [f64],
    ) -> Result<usize> {
        let rtol = self.rtol;
        let max_iter = if self.jacobi { 20_000 } else { 2000 };
        if let Some(its) = self.solve_ilu(k, data, rhs, du, rtol) {
            return Ok(its);
        }
        let t = Instant::now();
        let mut amg = match self.jacobi {
            true => None,
            false => Some(Amg::for_model(k, data, &AmgOptions::default())?),
        };
        self.totals.solves += 1;
        self.totals.amg_setup += t.elapsed().as_secs_f64();
        self.amg_report = amg
            .as_ref()
            .map_or(String::new(), |a| a.report().to_string());
        self.memory = solver_memory(k, amg.as_ref(), self.num_bc, self.gpu.is_some(), self.gmres);
        if let Some(ilu) = &self.ilu {
            ilu.add_memory(&mut self.memory);
        }

        let its = if let Some((ctx, precision)) = self.gpu {
            let t = Instant::now();
            let pre = match &amg {
                Some(amg) => GpuPreconditioner::Amg(amg),
                None => GpuPreconditioner::Jacobi,
            };
            let pcg = GpuPcg::new(ctx, k, pre, precision)?;
            self.totals.gpu_setup += t.elapsed().as_secs_f64();
            self.gpu_memory = Some(pcg.memory_report());
            let t = Instant::now();
            let st = pcg.solve(k, rhs, du, rtol, max_iter);
            self.totals.iteration += t.elapsed().as_secs_f64();
            let st = st?;
            // stopping at the round-off floor is fine for Newton, stalling early is not
            if !(st.converged || st.rel_residual < 1e-5) {
                return Err(Error::Solver(format!(
                    "GPU PCG stalled at a relative residual of {:.1e}",
                    st.rel_residual
                )));
            }
            st.iterations
        } else {
            let t = Instant::now();
            let solve = if self.gmres {
                solver::gmres_with
            } else {
                solver::pcg_with
            };
            let st = match &mut amg {
                Some(amg) => solve(k, rhs, du, amg, rtol, max_iter),
                None => solver::pcg(k, rhs, du, rtol, max_iter),
            };
            self.totals.iteration += t.elapsed().as_secs_f64();
            st?.iterations
        };
        self.totals.cg += its;
        Ok(its)
    }

    /// `None` if there is no ILU, or if it fails; `du` is then zero.
    fn solve_ilu(
        &mut self,
        k: &CsrMatrix,
        data: &GlobalData,
        rhs: &[f64],
        du: &mut [f64],
        rtol: f64,
    ) -> Option<usize> {
        let ilu = self.ilu.as_mut()?;
        let t = Instant::now();
        let block = data.ndof_per_node;
        let pattern = *(ilu.pattern).get_or_insert_with(|| {
            Box::leak(Box::new(IluPattern::new(&k.pattern, block, ilu.fill)))
        });
        ilu.solves += 1;
        if let (Some(mut old), Some(most)) = (ilu.factors.take(), ilu.reuse) {
            if let Ok(stats) = solver::gmres_with(k, rhs, du, &mut old, rtol, most) {
                ilu.factors = Some(old);
                ilu.seconds += t.elapsed().as_secs_f64();
                ilu.iterations += stats.iterations;
                return Some(stats.iterations);
            }
            du.fill(0.0);
            ilu.iterations += most;
        }
        ilu.factorisations += 1;
        let result = BlockIlu::new(pattern, k).and_then(|mut m| {
            let stats = solver::gmres_with(k, rhs, du, &mut m, rtol, 500)?;
            if ilu.reuse.is_some() {
                ilu.factors = Some(m);
            }
            Ok(stats)
        });
        ilu.seconds += t.elapsed().as_secs_f64();
        let Ok(stats) = result else {
            ilu.failed += 1;
            du.fill(0.0);
            return None;
        };
        ilu.iterations += stats.iterations;
        if self.totals.solves == 0 {
            // AMG, if it is ever used, replaces this
            self.memory = MemoryReport::new("Global stiffness K + solver");
            self.memory.extend(k.memory_report(""));
            let bytes = (solver::GMRES_RESTART + 6) * k.nrows() * 8;
            let name = "R, rhs, du, GMRES vectors";
            self.memory.add(name, MemSpace::Host, bytes, "f64");
            ilu.add_memory(&mut self.memory);
        }
        Some(stats.iterations)
    }

    /// Prints iterations, times and the last AMG hierarchy.
    pub fn print_summary(&self) {
        let n = &self.totals;
        if let Some(ilu) = &self.ilu {
            let solved = ilu.solves - ilu.failed;
            let name = match ilu.fill {
                usize::MAX => "LU    ".to_string(),
                fill => format!("ILU({fill})"),
            };
            println!(
                "{name}  : {} linear solves, {} GMRES iterations ({:.0} per solve), {:.2} s; {} failed",
                ilu.solves,
                ilu.iterations,
                ilu.iterations as f64 / solved.max(1) as f64,
                ilu.seconds,
                ilu.failed
            );
            if ilu.reuse.is_some() {
                println!(
                    "          {} factorisations, used again in between",
                    ilu.factorisations
                );
            }
            if n.solves == 0 {
                return;
            }
        }
        println!(
            "{:<8}: {} linear solves, {} {} iterations ({:.0} per solve)",
            if self.jacobi { "Jacobi" } else { "AMG" },
            n.solves,
            n.cg,
            self.method(),
            n.cg as f64 / n.solves as f64
        );
        print!("          ");
        if !self.jacobi {
            print!("AMG setup {:.2} s, ", n.amg_setup);
        }
        if self.gpu.is_some() {
            print!("GPU solver setup {:.2} s, ", n.gpu_setup);
        }
        println!("iteration {:.2} s", n.iteration);
        if self.jacobi {
            return;
        }
        println!("          hierarchy of the last solve:");
        for line in self.amg_report.lines() {
            println!("          {line}");
        }
    }

    /// Prints where the host and device memory goes.
    /// `asm` is `None` if the assembly runs on the CPU.
    pub fn print_memory(&self, data: &GlobalData, asm: Option<&GpuAssembler>) {
        let (solver, gpu_solver) = (&self.memory, self.gpu_memory.as_ref());
        println!("\n================ memory footprint ================\n");
        let host = data.memory_report();
        let gpu = asm.map_or(MemoryReport::new(""), |a| a.memory_report());
        println!("{host}");
        if asm.is_some() {
            println!("{gpu}");
        }
        println!("{solver}");
        if let Some(m) = gpu_solver {
            println!("{m}");
        }

        let mut all = MemoryReport::new("Summary");
        let persistent = asm.map_or(0, |a| a.device_bytes());
        let staging = gpu.total(MemSpace::Device) - persistent;
        let solver_dev = gpu_solver.map_or(0, |m| m.total(MemSpace::Device));
        let peak = persistent + solver_dev + staging;
        for (name, space, bytes) in [
            ("global data", MemSpace::Host, host.total(MemSpace::Host)),
            (
                "assembler (host side)",
                MemSpace::Host,
                gpu.total(MemSpace::Host),
            ),
            (
                "linear system + solver",
                MemSpace::Host,
                solver.total(MemSpace::Host),
            ),
            ("persistent GPU buffers", MemSpace::Device, persistent),
            ("GPU solver buffers", MemSpace::Device, solver_dev),
            ("transient staging (peak)", MemSpace::Device, staging),
        ] {
            if bytes > 0 {
                all.add(name, space, bytes, "");
            }
        }
        print!("{all}");
        let (ne, n) = (data.num_elements(), data.num_dofs());
        let total = all.total(MemSpace::Host);
        println!(
            "  per element: host {} | GPU {}    per dof: host {} | GPU {}",
            fmt_bytes(total / ne),
            fmt_bytes(peak / ne),
            fmt_bytes(total / n),
            fmt_bytes(peak / n)
        );
        if let Some((rss, peak)) = process_rss() {
            println!(
                "  process RSS: current {}, peak {}  (includes the GPU driver)",
                fmt_bytes(rss),
                fmt_bytes(peak)
            );
        }
    }
}

/// Host memory of one Newton iteration's linear system and its solver.
fn solver_memory(
    k: &CsrMatrix,
    amg: Option<&Amg>,
    num_bc: usize,
    gpu_solve: bool,
    gmres: bool,
) -> MemoryReport {
    let n = k.nrows();
    let mut m = k.memory_report("Global stiffness K + solver");
    let vectors = [
        ("R, rhs, du", 3, "f64"),
        if gpu_solve {
            ("refinement vectors", 2, "f64: r, c")
        } else if gmres {
            let basis = solver::GMRES_RESTART + 1;
            ("GMRES work vectors", basis + 2, "f64: basis, r, z; at most")
        } else {
            ("PCG work vectors", 4, "f64: r, z, p, Ap")
        },
        (
            "Jacobi preconditioner",
            amg.is_none() as usize,
            "f64: diag^-1",
        ),
    ];
    for (name, count, what) in vectors.into_iter().filter(|v| v.1 > 0) {
        let note = format!("{what} ({count} x {n})");
        m.add(name, MemSpace::Host, count * n * 8, note);
    }
    let bytes = num_bc * std::mem::size_of::<(usize, f64)>();
    m.add("Dirichlet list", MemSpace::Host, bytes, "");
    if let Some(amg) = amg {
        m.extend(amg.memory_report());
    }
    m
}
