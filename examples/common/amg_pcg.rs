//! SA-AMG-preconditioned CG or GMRES for the nonlinear statics examples, with a summary
//! of its work and of the memory of the whole simulation.

use prisma::amg::{Amg, AmgOptions};
use prisma::gpu::{
    FreePreconditioner, GpuAssembler, GpuContext, GpuLu, GpuMatrixFree, GpuPcg, GpuPreconditioner,
    Precision, StiffnessBuffer,
};
use prisma::ilu::{BlockIlu, IluPattern};
use prisma::memory::{MemSpace, MemoryReport, fmt_bytes, process_rss};
use prisma::*;
use std::time::Instant;

/// SA-AMG-PCG on the GPU or the CPU, or GMRES on the CPU, with what it did.
pub struct Solver<'a> {
    /// GMRES instead of CG, for an unsymmetric `K`.
    gmres: bool,
    /// Precondition GMRES with this incomplete LU. The complete LU, in 2-D, or AMG is then for
    /// systems on which that fails.
    ilu: Option<Ilu>,
    complete: Option<Ilu>,
    /// The direct solver on the GPU, before all of these.
    direct: Option<Direct<'a>>,
    /// Device for the linear solves; `None` solves on the CPU.
    gpu: Option<(&'a GpuContext, Precision)>,
    num_bc: usize,
    /// Point Jacobi instead of SA-AMG, for CG.
    pub jacobi: bool,
    /// The assembler's `K` on the device. The linear solves use its memory, as every
    /// one has a new `K`.
    pub shared: Option<StiffnessBuffer>,
    /// Tolerance of the residual, relative to the right-hand side.
    pub rtol: f64,
    /// AMG hierarchy and memory of the most recent linear solve.
    amg_report: String,
    memory: MemoryReport,
    gpu_memory: Option<MemoryReport>,
    /// On the device, freed before the iteration.
    setup_bytes: usize,
    totals: Totals,
}

/// Level of fill of the incomplete LU.
const FILL: usize = 2;
/// Largest system for the complete LU after the incomplete one has failed.
const MAX_COMPLETE: usize = 50_000;

/// [`GpuLu`], made for the first system, with what it did.
struct Direct<'a> {
    ctx: &'a GpuContext,
    precision: Precision,
    lu: Option<GpuLu<'a>>,
    solves: usize,
    failed: usize,
    iterations: usize,
    setup: f64,
    seconds: f64,
}

impl Direct<'_> {
    /// `None` if `k` is singular for it; `du` is then zero. What the GPU cannot do, for
    /// example without enough memory, is an error.
    fn solve(
        &mut self,
        k: &CsrMatrix,
        block: usize,
        rhs: &[f64],
        du: &mut [f64],
        rtol: f64,
    ) -> Result<Option<usize>> {
        // in f32 each iteration gains a few digits, fewer if k is nearly singular
        const MAX_ITER: usize = 100;
        let lu = match &self.lu {
            Some(lu) => lu,
            None => {
                let t = Instant::now();
                let lu = GpuLu::new(self.ctx, &k.pattern, block, self.precision)?;
                self.setup = t.elapsed().as_secs_f64();
                self.lu.insert(lu)
            }
        };
        let t = Instant::now();
        let result = lu.solve(k, rhs, du, rtol, MAX_ITER);
        self.solves += 1;
        self.seconds += t.elapsed().as_secs_f64();
        match result {
            Ok(stats) => {
                self.iterations += stats.iterations;
                Ok(Some(stats.iterations))
            }
            Err(Error::Solver(_)) => {
                self.failed += 1;
                du.fill(0.0);
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }
    fn print_summary(&self) {
        let (layers, widest) = self.lu.as_ref().map_or((0, 0), |lu| lu.layers());
        println!(
            "GPU LU  : {} linear solves, {} GMRES iterations ({:.0} per solve), {:.2} s, setup {:.2} s; {} failed",
            self.solves,
            self.iterations,
            self.iterations as f64 / (self.solves - self.failed).max(1) as f64,
            self.seconds,
            self.setup,
            self.failed
        );
        println!("          {layers} layers of at most {widest} unknowns");
    }
}

struct Ilu {
    /// [`FILL`], or `usize::MAX` for the complete factors.
    fill: usize,
    pattern: Option<IluPattern>,
    solves: usize,
    failed: usize,
    iterations: usize,
    seconds: f64,
}

impl Ilu {
    fn new(fill: usize) -> Self {
        Self {
            fill,
            pattern: None,
            solves: 0,
            failed: 0,
            iterations: 0,
            seconds: 0.0,
        }
    }
    /// `None` if it fails; `du` is then zero.
    fn solve(
        &mut self,
        k: &CsrMatrix,
        data: &GlobalData,
        rhs: &[f64],
        du: &mut [f64],
        rtol: f64,
    ) -> Option<usize> {
        let t = Instant::now();
        let block = data.ndof_per_node;
        let pattern =
            (self.pattern).get_or_insert_with(|| IluPattern::new(&k.pattern, block, self.fill));
        let result = BlockIlu::new(pattern, k)
            .and_then(|mut m| solver::gmres_with(k, rhs, du, &mut m, rtol, 500));
        self.solves += 1;
        self.seconds += t.elapsed().as_secs_f64();
        let Ok(stats) = result else {
            self.failed += 1;
            du.fill(0.0);
            return None;
        };
        self.iterations += stats.iterations;
        Some(stats.iterations)
    }
    fn name(&self) -> String {
        match self.fill {
            usize::MAX => "LU".to_string(),
            fill => format!("ILU({fill})"),
        }
    }
    fn print_summary(&self) {
        println!(
            "{:<8}: {} linear solves, {} GMRES iterations ({:.0} per solve), {:.2} s; {} failed",
            self.name(),
            self.solves,
            self.iterations,
            self.iterations as f64 / (self.solves - self.failed).max(1) as f64,
            self.seconds,
            self.failed
        );
    }
    fn add_memory(&self, report: &mut MemoryReport) {
        let (pattern, values) = (self.pattern.as_ref()).map_or((0, 0), |p| p.memory_bytes());
        report.add(
            format!("{} pattern", self.name()),
            MemSpace::Host,
            pattern,
            "",
        );
        report.add(
            format!("{} factors", self.name()),
            MemSpace::Host,
            values,
            "f64",
        );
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
            complete: None,
            direct: None,
            gpu,
            num_bc,
            jacobi: false,
            shared: None,
            rtol: 1e-8,
            amg_report: String::new(),
            memory: MemoryReport::new(""),
            gpu_memory: None,
            setup_bytes: 0,
            totals: Totals::default(),
        }
    }
    /// GMRES on the CPU, for materials with an unsymmetric tangent, with an incomplete LU
    /// or AMG.
    #[allow(dead_code)] // not every example needs it
    pub fn gmres(ilu: bool, num_bc: usize) -> Self {
        Self {
            gmres: true,
            ilu: ilu.then(|| Ilu::new(FILL)),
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
    /// Solve directly on the GPU, and on the CPU only what fails there.
    #[allow(dead_code)]
    pub fn on_gpu(mut self, ctx: &'a GpuContext, precision: Precision) -> Self {
        self.direct = Some(Direct {
            ctx,
            precision,
            lu: None,
            solves: 0,
            failed: 0,
            iterations: 0,
            setup: 0.0,
            seconds: 0.0,
        });
        self
    }
    fn method(&self) -> &'static str {
        if self.gmres { "GMRES" } else { "CG" }
    }
    /// The preconditioner for `--matrix-free`.
    #[allow(dead_code)] // not every example needs it
    pub fn free_preconditioner(&self) -> FreePreconditioner {
        match self.jacobi {
            true => FreePreconditioner::Jacobi,
            false => FreePreconditioner::default(),
        }
    }
    /// The same as [`solve`](Self::solve) without `K`, for the state that is on the device,
    /// with the values `bc` of prescribed dofs.
    #[allow(dead_code)]
    pub fn solve_free(
        &mut self,
        operator: &mut GpuMatrixFree,
        data: &GlobalData,
        rhs: &[f64],
        bc: &[(usize, f64)],
        du: &mut [f64],
    ) -> Result<usize> {
        let max_iter = if self.jacobi { 20_000 } else { 2000 };
        let result = operator.solve(data, rhs, bc, du, self.rtol, max_iter);
        let (setup, iteration) = operator.seconds();
        self.totals.solves += 1;
        self.totals.amg_setup += setup;
        self.totals.iteration += iteration;
        self.amg_report = operator.report().to_string();
        let mut device = operator.memory_report();
        self.memory = MemoryReport::new("Solver without K (host)");
        let vectors = "f64: R, rhs, du, and 4 of the solver";
        let bytes = 7 * rhs.len() * 8;
        self.memory.add("vectors", MemSpace::Host, bytes, vectors);
        for i in device.items.iter().filter(|i| i.space == MemSpace::Host) {
            self.memory.add(&i.name, i.space, i.bytes, &i.detail);
        }
        device.items.retain(|i| i.space == MemSpace::Device);
        self.gpu_memory = Some(device);
        self.setup_bytes = operator.setup_bytes();
        let stats = result?;
        if !(stats.converged || stats.rel_residual < 1e-5) {
            return Err(Error::Solver(format!(
                "PCG without K stalled at a relative residual of {:.1e}",
                stats.rel_residual
            )));
        }
        self.totals.cg += stats.iterations;
        Ok(stats.iterations)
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
        if let Some(direct) = &mut self.direct {
            let its = direct.solve(k, data.ndof_per_node, rhs, du, rtol)?;
            self.gpu_memory = direct.lu.as_ref().map(|lu| lu.memory_report().clone());
            if let Some(its) = its {
                if direct.solves - direct.failed == 1 {
                    self.memory = MemoryReport::new("Global stiffness K + solver");
                    self.memory.extend(k.memory_report(""));
                    let bytes = (solver::GMRES_RESTART + 6) * k.nrows() * 8;
                    let name = "R, rhs, du, GMRES vectors";
                    self.memory.add(name, MemSpace::Host, bytes, "f64");
                }
                return Ok(its);
            }
        }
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
        for ilu in self.ilu.iter().chain(&self.complete) {
            ilu.add_memory(&mut self.memory);
        }

        let its = if let Some((ctx, precision)) = self.gpu {
            let t = Instant::now();
            let pre = match &amg {
                Some(amg) => GpuPreconditioner::Amg(amg),
                None => GpuPreconditioner::Jacobi,
            };
            let pcg = match &self.shared {
                Some(buffer) => GpuPcg::sharing(ctx, buffer, k, pre)?,
                None => GpuPcg::new(ctx, k, pre, precision)?,
            };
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

    /// `None` if there is no ILU, or if it and the complete LU fail; `du` is then zero.
    fn solve_ilu(
        &mut self,
        k: &CsrMatrix,
        data: &GlobalData,
        rhs: &[f64],
        du: &mut [f64],
        rtol: f64,
    ) -> Option<usize> {
        let ilu = self.ilu.as_mut()?;
        let mut its = ilu.solve(k, data, rhs, du, rtol);
        // soil at failure is nearly singular, and AMG rarely does better than the ILU
        if its.is_none() && ilu.fill != usize::MAX && data.dim == 2 && k.nrows() <= MAX_COMPLETE {
            let complete = self.complete.get_or_insert_with(|| Ilu::new(usize::MAX));
            its = complete.solve(k, data, rhs, du, rtol);
        }
        let its = its?;
        if self.totals.solves == 0 {
            // AMG, if it is ever used, replaces this
            self.memory = MemoryReport::new("Global stiffness K + solver");
            self.memory.extend(k.memory_report(""));
            let bytes = (solver::GMRES_RESTART + 6) * k.nrows() * 8;
            let name = "R, rhs, du, GMRES vectors";
            self.memory.add(name, MemSpace::Host, bytes, "f64");
            for ilu in self.ilu.iter().chain(&self.complete) {
                ilu.add_memory(&mut self.memory);
            }
        }
        Some(its)
    }

    /// Prints iterations, times and the last AMG hierarchy.
    pub fn print_summary(&self) {
        let n = &self.totals;
        if let Some(direct) = &self.direct {
            direct.print_summary();
            if direct.failed == 0 {
                return;
            }
        }
        for ilu in self.ilu.iter().chain(&self.complete) {
            ilu.print_summary();
        }
        if self.ilu.is_some() && n.solves == 0 {
            return;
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
        // not at the same time if the matrix of the assembler had to make room
        let freed = asm.map_or(0, |a| a.freed_bytes());
        let mut items = gpu_solver.iter().flat_map(|m| &m.items);
        let setup_vectors = items.find(|i| i.name == "vectors for single products");
        let setup_vectors = setup_vectors.map_or(0, |i| i.bytes);
        let peak = match freed {
            // the setup without K needs the vectors for products, but not yet the rest
            0 => persistent + (solver_dev + staging).max(self.setup_bytes + setup_vectors),
            _ => (persistent + staging).max(persistent - freed + solver_dev),
        };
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
            ("GPU assembler buffers", MemSpace::Device, persistent),
            ("GPU solver buffers", MemSpace::Device, solver_dev),
            ("transient staging (peak)", MemSpace::Device, staging),
            ("transient solver setup", MemSpace::Device, self.setup_bytes),
        ] {
            if bytes > 0 {
                let detail = match name {
                    "transient solver setup" => "element matrices, freed before the solve",
                    _ => "",
                };
                all.add(name, space, bytes, detail);
            } else if name == "GPU solver buffers" && asm.is_some() {
                all.add(name, space, 0, "none, the linear solver runs on the CPU");
            }
        }
        print!("{all}");
        if self.setup_bytes > 0 {
            println!("  At most {} on the GPU at a time", fmt_bytes(peak));
        }
        if freed > 0 {
            println!(
                "  The GPU memory was full: {} of the assembler (scatter map, K) were freed for the\n  \
                 solver, and built again for the next assembly. In use at a time: {}",
                fmt_bytes(freed),
                fmt_bytes(peak)
            );
        }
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
