//! SA-AMG-preconditioned CG for the nonlinear statics examples, with a summary of
//! its work and of the memory of the whole simulation.

use prisma::amg::{Amg, AmgOptions};
use prisma::gpu::{GpuAssembler, GpuContext, GpuPcg, GpuPreconditioner, Precision};
use prisma::memory::{MemSpace, MemoryReport, fmt_bytes, process_rss};
use prisma::*;
use std::time::Instant;

/// SA-AMG-PCG on the GPU or the CPU, with what it did.
pub struct Solver<'a> {
    /// Device for the linear solves; `None` solves on the CPU.
    gpu: Option<(&'a GpuContext, Precision)>,
    num_bc: usize,
    /// AMG hierarchy and memory of the most recent linear solve.
    amg_report: String,
    memory: MemoryReport,
    gpu_memory: Option<MemoryReport>,
    totals: Totals,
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
            gpu,
            num_bc,
            amg_report: String::new(),
            memory: MemoryReport::new(""),
            gpu_memory: None,
            totals: Totals::default(),
        }
    }
    /// Solves `k du = rhs`; returns the CG iterations. Fails if `k` is not
    /// positive definite.
    pub fn solve(
        &mut self,
        k: &CsrMatrix,
        data: &GlobalData,
        rhs: &[f64],
        du: &mut [f64],
    ) -> Result<usize> {
        let (rtol, max_iter) = (1e-8, 2000);
        let t = Instant::now();
        let mut amg = Amg::for_model(k, data, &AmgOptions::default())?;
        self.totals.solves += 1;
        self.totals.amg_setup += t.elapsed().as_secs_f64();
        self.amg_report = amg.report().to_string();
        self.memory = solver_memory(k, &amg, self.num_bc, self.gpu.is_some());

        let its = if let Some((ctx, precision)) = self.gpu {
            let t = Instant::now();
            let pcg = GpuPcg::new(ctx, k, GpuPreconditioner::Amg(&amg), precision)?;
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
            let st = solver::pcg_with(k, rhs, du, &mut amg, rtol, max_iter);
            self.totals.iteration += t.elapsed().as_secs_f64();
            st?.iterations
        };
        self.totals.cg += its;
        Ok(its)
    }

    /// Prints iterations, times and the last AMG hierarchy.
    pub fn print_summary(&self) {
        let n = &self.totals;
        println!(
            "AMG     : {} linear solves, {} CG iterations ({:.0} per solve)",
            n.solves,
            n.cg,
            n.cg as f64 / n.solves as f64
        );
        print!("          AMG setup {:.2} s, ", n.amg_setup);
        if self.gpu.is_some() {
            print!("GPU solver setup {:.2} s, ", n.gpu_setup);
        }
        println!("iteration {:.2} s", n.iteration);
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
fn solver_memory(k: &CsrMatrix, amg: &Amg, num_bc: usize, gpu_solve: bool) -> MemoryReport {
    let n = k.nrows();
    let mut m = k.memory_report("Global stiffness K + solver");
    let vectors = [
        ("R, rhs, du", 3, "f64"),
        if gpu_solve {
            ("refinement vectors", 2, "f64: r, c")
        } else {
            ("PCG work vectors", 4, "f64: r, z, p, Ap")
        },
    ];
    for (name, count, what) in vectors {
        let note = format!("{what} ({count} x {n})");
        m.add(name, MemSpace::Host, count * n * 8, note);
    }
    let bytes = num_bc * std::mem::size_of::<(usize, f64)>();
    m.add("Dirichlet list", MemSpace::Host, bytes, "");
    m.extend(amg.memory_report());
    m
}
