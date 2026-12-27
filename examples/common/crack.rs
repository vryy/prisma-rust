//! Newton's method for bodies with embedded cracks, on the GPU or the CPU. Shared by
//! `l_panel_crack` and `beam_crack`.

use prisma::amg::schwarz::SchwarzPlan;
use prisma::amg::{Amg, AmgOptions};
use prisma::gpu::{GpuAssembler, GpuContext, GpuGmres, Precision};
use prisma::memory::{MemSpace, MemoryReport, fmt_bytes, process_rss};
use prisma::newton::{self, NewtonOptions, NewtonStats, NonlinearProblem};
use prisma::solver::{apply_dirichlet, gmres_with};
use prisma::*;
use std::time::Instant;

/// Fields that change on the host. Not all elements have all of them.
const INPUT: [&str; 6] = [
    "displacement",
    "crack_normal",
    "crack_side",
    "crack_points",
    "crack_rotation",
    "crack_history",
];
/// Fields the elements write and the host needs.
const OUTPUT: [&str; 5] = [
    "stress",
    "crack_opening",
    "crack_traction",
    "crack_max_opening",
    "crack_modes",
];

/// The GPU, unless it is not wanted or there is none, and the precision: f64 if the
/// device has it and f32 is not asked for.
pub fn device(cpu: bool, f32: bool) -> (Option<GpuContext>, Precision) {
    let ctx = match cpu {
        true => None,
        false => GpuContext::new()
            .inspect_err(|e| println!("warning   : {e}; using the CPU"))
            .ok(),
    };
    let precision = match &ctx {
        Some(ctx) if f32 || !ctx.supports_f64() => Precision::F32,
        _ => Precision::F64,
    };
    (ctx, precision)
}

/// Largest opening of the crack in an element so far, 0 if it has not opened.
pub fn largest_opening(data: &GlobalData, e: usize) -> f64 {
    let k = data.field("crack_max_opening").expect("always there");
    k.entity(e).iter().fold(0.0, |m, k| m.max(*k))
}

/// Edge length of a cube, or square, as large as the box around the element.
fn size(data: &GlobalData, e: usize) -> f64 {
    let nodes = data.element_nodes(e);
    let extent = |i: usize| {
        let x = nodes.iter().map(|&n| data.coords().get(n as usize, i));
        x.clone().fold(f64::MIN, f64::max) - x.fold(f64::MAX, f64::min)
    };
    let volume: f64 = (0..data.dim).map(extent).product();
    volume.powf(1.0 / data.dim as f64)
}

/// Assembly and linear solver on the GPU. The matrix never leaves it.
pub struct Device<'a> {
    assembler: GpuAssembler<'a>,
    solver: GpuGmres<'a>,
    /// Iterations of the last solution.
    last: usize,
}

/// What the linear solver did, and where the time went.
#[derive(Default)]
pub struct Linear {
    assemblies: usize,
    solves: usize,
    iterations: usize,
    assembly_seconds: f64,
    setup_seconds: f64,
    iteration_seconds: f64,
    /// Levels of the preconditioner.
    hierarchy: String,
    /// Host memory of the preconditioner on the CPU.
    memory: Option<MemoryReport>,
}

/// What the line search of Newton's method did, also in attempts that failed.
#[derive(Default)]
pub struct Search {
    /// Newton steps taken in full, and shortened ones.
    pub full: usize,
    pub shortened: usize,
    /// Number of times a step was shortened; one step can be more than once.
    pub backtracks: usize,
}

/// A body with embedded cracks, for given displacements.
pub struct Problem<'a> {
    pub data: GlobalData,
    plugins: &'a PluginManager,
    cpu: cpu::CpuAssembler,
    gpu: Option<Device<'a>>,
    /// Prescribed dofs, with a zero increment.
    fixed: Vec<(usize, f64)>,
    /// Dofs of the load.
    load: Vec<usize>,
    /// `K` of the last residual, and the sum of the forces at `load`.
    k: Option<CsrMatrix>,
    pub force: f64,
    /// Newton has converged when the residual, in N, is below this.
    tol: f64,
    /// Or when the last correction is below this part of the displacement.
    dx_tol: f64,
    linear: Linear,
    /// Shorten Newton steps that do not lower the residual. On by default.
    pub line_search: bool,
    /// Print every Newton iteration.
    pub verbose: bool,
    pub search: Search,
}

impl NonlinearProblem for Problem<'_> {
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> Result<()> {
        let start = Instant::now();
        self.data.field_mut("displacement")?.data.copy_from_slice(x);
        let res = match &self.gpu {
            Some(Device { assembler, .. }) => {
                for name in INPUT {
                    if self.data.field(name).is_ok() {
                        assembler.upload_field(&self.data, name)?;
                    }
                }
                assembler.assemble();
                assembler.download_residual()?
            }
            None => {
                self.cpu.assemble(&mut self.data, self.plugins)?;
                self.k = Some(self.cpu.stiffness());
                self.cpu.residual()
            }
        };
        r.copy_from_slice(&res);
        self.force = self.load.iter().map(|&d| r[d]).sum();
        self.fixed.iter().for_each(|&(d, _)| r[d] = 0.0);
        self.linear.assemblies += 1;
        self.linear.assembly_seconds += start.elapsed().as_secs_f64();
        Ok(())
    }
    fn solve_linear(&mut self, rhs: &[f64], dx: &mut [f64]) -> Result<usize> {
        let start = Instant::now();
        self.linear.solves += 1;
        if let Some(gpu) = &mut self.gpu {
            let (one, fixed) = (vec![1.0; self.data.dim], self.fixed.iter().map(|f| f.0));
            gpu.solver.load(&one, &one, fixed);
            gpu.solver.factorise();
            gpu.assembler.sync()?; // for the times
            self.linear.setup_seconds += start.elapsed().as_secs_f64();
            let start = Instant::now();
            let rtol = match gpu.assembler.precision() {
                Precision::F64 => 1e-8,
                Precision::F32 => 1e-4,
            };
            let s = (gpu.solver).solve(&one, &one, rhs, dx, rtol, 1000, gpu.last * 3 / 4)?;
            if !s.converged && s.rel_residual > 0.1 {
                return Err(Error::Solver(format!(
                    "GMRES on the GPU stopped at a residual of {:.1e}",
                    s.rel_residual
                )));
            }
            gpu.last = s.iterations;
            self.linear.iterations += s.iterations;
            self.linear.iteration_seconds += start.elapsed().as_secs_f64();
            return Ok(s.iterations);
        }
        let mut k = (self.k.take()).ok_or(Error::Solver("no stiffness matrix".into()))?;
        let mut rhs = rhs.to_vec();
        apply_dirichlet(&mut k, &mut rhs, &self.fixed);
        let soft = self.uncracked()?;
        let mut amg = Amg::for_model(&soft, &self.data, &AmgOptions::default())?;
        self.linear.setup_seconds += start.elapsed().as_secs_f64();
        let start = Instant::now();
        let iterations = gmres_with(&k, &rhs, dx, &mut amg, 1e-8, 2000)?.iterations;
        self.linear.iterations += iterations;
        self.linear.iteration_seconds += start.elapsed().as_secs_f64();
        self.linear.hierarchy = amg.report();
        self.linear.memory = Some(amg.memory_report());
        Ok(iterations)
    }
}

impl<'a> Problem<'a> {
    /// `fixed` are the dofs with given displacements, `load` those of them that move.
    pub fn new(
        ctx: Option<&'a GpuContext>,
        precision: Precision,
        mut data: GlobalData,
        plugins: &'a PluginManager,
        fixed: Vec<(usize, f64)>,
        load: Vec<usize>,
    ) -> Result<Self> {
        let mut cpu = cpu::CpuAssembler::new(&data);
        let mut linear = Linear::default();
        let gpu = match ctx {
            Some(ctx) => {
                // the plan of the multigrid method, from the body without a crack
                cpu.assemble(&mut data, plugins)?;
                let mut k = cpu.stiffness();
                apply_dirichlet(&mut k, &mut vec![0.0; data.num_dofs()], &fixed);
                let plan = SchwarzPlan::new(&k, data.dim);
                linear.hierarchy = plan.report();
                let assembler = GpuAssembler::with_precision(ctx, &data, plugins, precision)?;
                let matrix = Some(assembler.device_buffers().0);
                let solver = GpuGmres::new(ctx, &k.pattern, &plan, matrix, precision)?;
                Some(Device {
                    assembler,
                    solver,
                    last: 20,
                })
            }
            None => None,
        };
        // In f32 the correction decides, or the round-off, see `equilibrium`.
        let (tol, dx_tol) = match precision {
            Precision::F64 => (1e-5, 0.0),
            Precision::F32 => (0.1, 1e-5),
        };
        Ok(Self {
            data,
            plugins,
            cpu,
            gpu,
            fixed,
            load,
            k: None,
            force: 0.0,
            tol,
            dx_tol,
            linear,
            line_search: true,
            verbose: false,
            search: Search::default(),
        })
    }

    /// Stiffness of the body with soft elements in place of the cracks. It is
    /// symmetric positive definite, as AMG needs it, and close to `K`.
    fn uncracked(&mut self) -> Result<CsrMatrix> {
        let mut soft = self.data.clone();
        soft.field_mut("crack_normal")?.fill(0.0);
        for e in 0..soft.num_elements() {
            let k = largest_opening(&soft, e);
            if k > 0.0 {
                // springs in series: the element, and the crack with its secant stiffness
                let energy = soft.field("fracture_energy")?.get(e, 0);
                let strength = soft.field("tensile_strength")?.get(e, 0);
                let young = soft.field("youngs_modulus")?.get(e, 0);
                let secant = strength * (-strength * k / energy).exp() / k;
                let softened = young / (1.0 + young / (secant * size(&soft, e))).min(1e6);
                soft.field_mut("youngs_modulus")?.set(e, 0, softened);
            }
        }
        self.cpu.assemble(&mut soft, self.plugins)?;
        let mut k = self.cpu.stiffness();
        apply_dirichlet(&mut k, &mut vec![0.0; soft.num_dofs()], &self.fixed);
        Ok(k)
    }

    /// Equilibrium for the prescribed values in `x`.
    pub fn equilibrium(&mut self, x: &mut [f64], stats: &mut NewtonStats) -> Result<()> {
        // Round-off of the forces: that of the displacement times the stiffness of an
        // element, in all dofs.
        let round_off = match self.gpu.as_ref().map(|g| g.assembler.precision()) {
            Some(Precision::F32) => {
                let u = x.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
                let young = self.data.field("youngs_modulus")?.get(0, 0);
                let thickness = match self.data.dim {
                    2 => self.data.field("thickness")?.get(0, 0),
                    _ => size(&self.data, 0),
                };
                f64::from(f32::EPSILON) * u * young * thickness * (x.len() as f64).sqrt()
            }
            _ => 0.0,
        };
        let opts = NewtonOptions {
            tol: self.tol.max(round_off),
            dx_tol: self.dx_tol,
            max_iter: 40,
            line_search: self.line_search,
            ..Default::default()
        };
        let result = newton::solve(self, x, &opts, stats);
        let full = stats.steps.iter().filter(|&&s| s == 1.0).count();
        self.search.full += full;
        self.search.shortened += stats.steps.len() - full;
        self.search.backtracks += stats.backtracks;
        if self.verbose {
            for (i, step) in stats.steps.iter().enumerate() {
                let (r0, r1) = (stats.residuals[i], stats.residuals[i + 1]);
                println!(
                    "           Newton {:2}: |R| {r0:.1e} -> {r1:.1e} N, step length {step:.3}",
                    i + 1
                );
            }
        }
        result?;
        if let Some(gpu) = &self.gpu {
            for name in OUTPUT {
                if self.data.field(name).is_ok() {
                    gpu.assembler.download_field(&mut self.data, name)?;
                }
            }
        }
        Ok(())
    }
}

/// A line on the line search.
pub fn print_search(problem: &Problem) {
    let s = &problem.search;
    println!(
        "\nNewton    : line search {}, {} steps taken in full, {} shortened, {} backtracks",
        if problem.line_search { "on" } else { "off" },
        s.full,
        s.shortened,
        s.backtracks
    );
}

/// Iterations, times and levels of the linear solver.
pub fn print_solver(problem: &Problem, seconds: f64) {
    let l = &problem.linear;
    let (device, method) = match problem.gpu {
        Some(_) => ("GPU", "multigrid"),
        None => ("CPU", "SA-AMG"),
    };
    println!(
        "\nsolve     : {device} GMRES with {method}, {} linear systems, {} iterations ({:.1} per system)",
        l.solves,
        l.iterations,
        l.iterations as f64 / l.solves.max(1) as f64
    );
    let other = seconds - l.assembly_seconds - l.setup_seconds - l.iteration_seconds;
    println!(
        "            {seconds:.2} s: {} assemblies {:.2} s, solver setup {:.2} s, iterations \
         {:.2} s, other {:.2} s",
        l.assemblies, l.assembly_seconds, l.setup_seconds, l.iteration_seconds, other
    );
    for line in l.hierarchy.lines() {
        println!("            {line}");
    }
}

/// Where the host and device memory goes.
pub fn print_memory(problem: &Problem) {
    println!("\n================ memory footprint ================\n");
    let mut reports = vec![("global data", problem.data.memory_report())];
    let mut staging = 0;
    match &problem.gpu {
        Some(gpu) => {
            let m = gpu.assembler.memory_report();
            staging = m.total(MemSpace::Device) - gpu.assembler.device_bytes();
            reports.push(("assembler", m));
            reports.push(("linear solver", gpu.solver.memory_report().clone()));
        }
        None => {
            reports.push((
                "stiffness K",
                problem.cpu.stiffness().memory_report("Stiffness K"),
            ));
            reports.extend(problem.linear.memory.clone().map(|m| ("linear solver", m)));
        }
    }
    let mut all = MemoryReport::new("Summary");
    for (name, report) in &reports {
        println!("{report}");
        for space in [MemSpace::Host, MemSpace::Device] {
            if report.total(space) > 0 {
                all.add(*name, space, report.total(space), "");
            }
        }
    }
    print!("{all}");
    if staging > 0 {
        println!(
            "  {} on the GPU are staging buffers, not persistent",
            fmt_bytes(staging)
        );
    }
    if let Some((rss, peak)) = process_rss() {
        println!(
            "  process: {} now, {} at most",
            fmt_bytes(rss),
            fmt_bytes(peak)
        );
    }
}
