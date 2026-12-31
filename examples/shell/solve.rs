//! What both theories share: the three problems, the options, the solution
//! and the summary.

use crate::lagrangian::Strain;
use crate::mesh_args;
use prisma::amg::{Amg, AmgOptions};
use prisma::gpu::{GpuAssembler, GpuContext, GpuPcg, GpuPreconditioner, Precision};
use prisma::memory::{MemSpace, MemoryReport, fmt_bytes, process_rss};
use prisma::*;
use std::f64::consts::FRAC_PI_2;
use std::time::Instant;

/// Tolerance of the linear solver, relative to the load.
const RTOL: f64 = 1e-8;

/// A shell on parameters `u`, `v` from 0 to 1. For the roof and the cylinder, `u`
/// runs along the axis x from the diaphragm to the middle and `v` around it from the
/// top; for the hemisphere they are longitude and latitude.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Problem {
    Roof,
    Cylinder,
    Hemisphere,
}
use Problem::*;

impl Problem {
    pub fn title(self) -> &'static str {
        match self {
            Roof => "Scordelis-Lo roof",
            Cylinder => "pinched cylinder",
            Hemisphere => "hemisphere with a hole",
        }
    }
    /// Radius, length along the axis, and angle over `v`.
    pub fn geometry(self) -> (f64, f64, f64) {
        match self {
            Roof => (25.0, 25.0, 40f64.to_radians()),
            Cylinder => (300.0, 300.0, FRAC_PI_2),
            Hemisphere => (10.0, 0.0, 72f64.to_radians()),
        }
    }
    /// Young's modulus, Poisson's ratio, thickness.
    pub fn section(self) -> [f64; 3] {
        match self {
            Roof => [4.32e8, 0.0, 0.25],
            Cylinder => [3e6, 0.3, 3.0],
            Hemisphere => [6.825e7, 0.3, 0.04],
        }
    }
    pub fn area_load(self) -> [f64; 3] {
        [0.0, 0.0, if self == Roof { -90.0 } else { 0.0 }]
    }
    /// Forces at corners, given by `u` and `v`: component and value.
    pub fn point_loads(self) -> Vec<([usize; 2], usize, f64)> {
        match self {
            Roof => vec![],
            Cylinder => vec![([1, 0], 2, -0.25)],
            Hemisphere => vec![([0, 0], 0, 1.0), ([1, 0], 1, -1.0)],
        }
    }
    /// Corner and component of the deflection, and its reference value.
    pub fn deflection(self) -> ([usize; 2], usize, f64) {
        match self {
            Roof => ([1, 1], 2, -0.3024),
            Cylinder => ([1, 0], 2, -1.8248e-5),
            Hemisphere => ([0, 0], 0, 0.094),
        }
    }
    /// Displacements in the output of nonlinear problems: name, dof, sign, explanation.
    /// `dof` gives that of a component at a corner.
    pub fn monitors(self, dof: impl Fn([usize; 2], usize) -> usize) -> Vec<Monitor> {
        let (at, c, _) = self.deflection();
        let first = dof(at, c);
        match self {
            Roof => vec![(
                "down",
                first,
                -1.0,
                "deflection in the middle of the free edge",
            )],
            Cylinder => vec![("down", first, -1.0, "deflection under the force")],
            Hemisphere => vec![
                ("outward", first, 1.0, "deflection under the outward force"),
                (
                    "inward",
                    dof([1, 0], 1),
                    -1.0,
                    "deflection under the inward force",
                ),
            ],
        }
    }
    /// Factor on the loads that turns parts of the shell by a large angle.
    pub fn large_load(self) -> f64 {
        match self {
            Roof => 10.0,
            Cylinder => 5e5,
            Hemisphere => 100.0,
        }
    }
    /// Edges in planes of symmetry: direction of the parameter that is constant, its
    /// value, and the axis normal to the plane.
    pub fn symmetry(self) -> Vec<(usize, usize, usize)> {
        match self {
            Roof => vec![(0, 1, 0), (1, 0, 1)],
            Cylinder => vec![(0, 1, 0), (1, 0, 1), (1, 1, 2)],
            Hemisphere => vec![(0, 0, 1), (0, 1, 0)],
        }
    }
    /// Whether the edge `u = 0` is on a diaphragm, rigid in its plane and free to
    /// warp. The hemisphere needs a support against rigid motion along z instead.
    pub fn diaphragm(self) -> bool {
        self != Hemisphere
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Theory {
    ReissnerMindlin,
    DiscreteKirchhoff,
    /// On NURBS of this degree.
    KirchhoffLove {
        degree: usize,
    },
}

impl Theory {
    /// File for the result.
    pub fn file(self) -> &'static str {
        match self {
            Self::ReissnerMindlin => "shell_reissner_mindlin.vtk",
            Self::DiscreteKirchhoff => "shell_discrete_kirchhoff.vtk",
            Self::KirchhoffLove { .. } => "shell_kirchhoff_love.vtk",
        }
    }
}

pub struct Options {
    pub theory: Theory,
    /// Triangles instead of quadrilaterals, with Reissner-Mindlin.
    pub triangles: bool,
    pub problem: Problem,
    pub n: usize,
    pub strain: Strain,
    /// Yield stress and hardening modulus.
    pub plasticity: Option<[f64; 2]>,
    /// Factor on the loads, for nonlinear problems, and the part of it in the first step.
    pub load: Option<f64>,
    pub first_load: f64,
    pub minres: bool,
    /// Write an input file instead of solving.
    pub export: Option<String>,
    pub cpu: bool,
    f32: bool,
    jacobi: bool,
    gpu_solve: bool,
}

impl Options {
    pub fn from_args() -> Result<Self> {
        let mut o = Self {
            theory: Theory::ReissnerMindlin,
            triangles: false,
            problem: Roof,
            n: 0,
            strain: Strain::from_args(&[Strain::Small, Strain::Total, Strain::Updated])?,
            plasticity: None,
            load: None,
            first_load: 0.02,
            minres: false,
            export: None,
            cpu: false,
            f32: false,
            jacobi: false,
            gpu_solve: false,
        };
        let (mut reissner_mindlin, mut kirchhoff_love, mut discrete_kirchhoff) =
            (false, false, false);
        let (mut degree, mut shape) = (None, None);
        let (mut yield_stress, mut hardening) = (None, None);
        let mut args = std::env::args().skip(1);
        let error = |m: &str| Err(Error::Input(m.into()));
        while let Some(arg) = args.next() {
            let mut positive = || match args.next().and_then(|a| a.parse::<f64>().ok()) {
                Some(v) if v > 0.0 && v.is_finite() => Ok(v),
                _ => Err(Error::Input(format!("{arg} needs a positive number"))),
            };
            match arg.as_str() {
                "--reissner-mindlin" => reissner_mindlin = true,
                "--kirchhoff-love" => kirchhoff_love = true,
                "--discrete-kirchhoff" => discrete_kirchhoff = true,
                a if Strain::FLAGS.contains(&a) => {}
                "--cells" => o.n = mesh_args::count(&arg, &mut args).map_err(Error::Input)?,
                "--yield" => yield_stress = Some(positive()?),
                "--hardening" => hardening = Some(positive()?),
                "--load" => o.load = Some(positive()?),
                "--step" => o.first_load = positive()?,
                "--minres" => o.minres = true,
                "--e" => match args.next().filter(|f| !f.starts_with("--")) {
                    Some(file) => o.export = Some(file),
                    None => return error("--e needs a file name"),
                },
                "--cpu" => o.cpu = true,
                "--out" => _ = args.next(), // read by `output::folder`
                "--f32" => o.f32 = true,
                "--jacobi" => o.jacobi = true,
                "--gpu-solve" => o.gpu_solve = true,
                "--degree" => match args.next().and_then(|a| a.parse().ok()) {
                    Some(p) => degree = Some(p),
                    None => return error("--degree needs a number"),
                },
                "--shape" => match args.next().unwrap_or_default().to_lowercase().as_str() {
                    "q4" => shape = Some(false),
                    "t3" => shape = Some(true),
                    _ => return error("--shape needs q4 or t3"),
                },
                "--problem" => {
                    o.problem = match args.next().as_deref() {
                        Some("roof") => Roof,
                        Some("cylinder") => Cylinder,
                        Some("hemisphere") => Hemisphere,
                        _ => return error("--problem needs one of roof, cylinder, hemisphere"),
                    }
                }
                _ => return error(&mesh_args::unknown(&arg, "--cells <n>")),
            }
        }
        if [reissner_mindlin, kirchhoff_love, discrete_kirchhoff]
            .into_iter()
            .filter(|&selected| selected)
            .count()
            > 1
        {
            return error(
                "choose only one of --reissner-mindlin, --kirchhoff-love or --discrete-kirchhoff",
            );
        }
        if kirchhoff_love {
            let degree = degree.unwrap_or(3);
            o.theory = Theory::KirchhoffLove { degree };
        } else if discrete_kirchhoff {
            o.theory = Theory::DiscreteKirchhoff;
        } else if degree.is_some() {
            return error("--degree needs --kirchhoff-love");
        }
        if kirchhoff_love && shape.is_some() {
            return error(
                "--shape is for Reissner-Mindlin or discrete Kirchhoff; Kirchhoff-Love uses NURBS",
            );
        }
        if discrete_kirchhoff && degree.is_some() {
            return error("--degree needs --kirchhoff-love");
        }
        o.triangles = shape.unwrap_or(false);
        if discrete_kirchhoff && o.triangles {
            return error("--discrete-kirchhoff needs --shape q4");
        }
        if o.triangles && o.export.is_some() {
            return error("--e needs --shape q4; input files have no shells with three nodes");
        }
        if discrete_kirchhoff && o.export.is_some() {
            return error("--e does not support the discrete Kirchhoff shell");
        }
        if yield_stress.is_none() && hardening.is_some() {
            return error("--hardening needs --yield");
        }
        o.plasticity = yield_stress.map(|y| [y, hardening.unwrap_or(0.0)]);
        if discrete_kirchhoff && (o.nonlinear() || o.f32 || o.gpu_solve) {
            return error("--discrete-kirchhoff supports small-strain CPU assembly only");
        }
        if o.nonlinear() {
            if o.f32 || o.jacobi || o.gpu_solve {
                return error("--f32, --jacobi and --gpu-solve are for the linear problem");
            }
            o.load.get_or_insert(o.problem.large_load());
            if o.first_load > 1.0 {
                return error("--step is a part of the load, at most 1");
            }
        } else if o.load.is_some() || o.minres {
            return error(
                "--load and --minres need --total-lagrangian, --updated-lagrangian or --yield",
            );
        }
        if o.n == 0 && o.nonlinear() {
            o.n = 16;
        }
        if o.n == 0 {
            o.n = if kirchhoff_love {
                32
            } else if discrete_kirchhoff {
                16
            } else {
                64
            };
        }
        Ok(o)
    }
    pub fn nonlinear(&self) -> bool {
        !self.strain.is_small() || self.plasticity.is_some()
    }
}

/// Points of the surface with their displacement, three values each.
pub struct Surface {
    pub points: Vec<f64>,
    pub displacement: Vec<f64>,
}

impl Surface {
    /// Factor, a power of ten times 1, 2 or 5, that makes the largest displacement
    /// about a tenth of the size of the shell.
    pub fn warp_scale(&self) -> f64 {
        let size = (0..3)
            .map(|c| {
                let x = self.points.iter().skip(c).step_by(3);
                x.clone().copied().fold(f64::MIN, f64::max) - x.copied().fold(f64::MAX, f64::min)
            })
            .fold(0.0, f64::max);
        let max = (self.displacement.iter()).fold(0.0, |m: f64, u| m.max(u.abs()));
        let scale = 0.1 * size / max;
        let power = 10f64.powf(scale.log10().floor());
        let digit = [5.0, 2.0].into_iter().find(|d| scale >= d * power);
        (digit.unwrap_or(1.0) * power * 1e9).round() / 1e9
    }
}

/// Name, dof, sign, explanation.
pub type Monitor = (&'static str, usize, f64, &'static str);

/// A problem on a mesh, with its loads in `data`.
pub struct Model {
    pub data: GlobalData,
    pub plugins: PluginManager,
    /// Description for the summary.
    pub element: String,
    pub bc: Vec<(usize, f64)>,
    /// Dofs equal to others: `(slave, master)`.
    pub ties: Vec<(usize, usize)>,
    /// Dof whose value is compared with the reference.
    pub monitor: usize,
    /// See [`Problem::monitors`].
    pub monitors: Vec<Monitor>,
}

enum Assembler<'a> {
    Gpu(Box<GpuAssembler<'a>>),
    Cpu(cpu::CpuAssembler),
}

impl Assembler<'_> {
    fn assemble(&mut self, data: &mut GlobalData, plugins: &PluginManager) -> Result<()> {
        match self {
            Self::Gpu(asm) => {
                asm.assemble();
                asm.sync()
            }
            Self::Cpu(asm) => asm.assemble(data, plugins),
        }
    }
    fn system(&self) -> Result<(CsrMatrix, Vec<f64>)> {
        Ok(match self {
            Self::Gpu(asm) => (asm.download_stiffness()?, asm.download_residual()?),
            Self::Cpu(asm) => (asm.stiffness(), asm.residual()),
        })
    }
    /// Stresses for `displacement`.
    fn stresses(&mut self, data: &mut GlobalData, plugins: &PluginManager) -> Result<()> {
        if let Self::Gpu(asm) = self {
            asm.upload_field(data, names::DISPLACEMENT)?;
        }
        self.assemble(data, plugins)?;
        if let Self::Gpu(asm) = self {
            for name in ["stress_top", "stress_bottom"] {
                asm.download_field(data, name)?;
            }
        }
        Ok(())
    }
    fn memory_report(&self) -> MemoryReport {
        match self {
            Self::Gpu(asm) => asm.memory_report(),
            Self::Cpu(asm) => asm.memory_report(),
        }
    }
}

/// Largest von Mises stress on both faces. The normal stress of a face is zero.
pub fn max_von_mises(data: &GlobalData) -> Result<f64> {
    let mut max: f64 = 0.0;
    for name in ["stress_top", "stress_bottom"] {
        for s in data.field(name)?.data.chunks(6) {
            let d = (s[0] - s[1]).powi(2) + (s[1] - s[2]).powi(2) + (s[2] - s[0]).powi(2);
            let shear = s[3] * s[3] + s[4] * s[4] + s[5] * s[5];
            max = max.max((0.5 * d + 3.0 * shear).sqrt());
        }
    }
    Ok(max)
}

/// Solve the problem and print the memory, then a summary. Returns the data with the
/// displacement and the stresses.
pub fn run(opts: &Options, model: Model) -> Result<GlobalData> {
    let Model {
        mut data,
        plugins,
        element,
        bc,
        ties,
        monitor,
        ..
    } = model;
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;

    // f64 on the GPU if possible, otherwise on the CPU
    let ctx = match (
        opts.theory == Theory::DiscreteKirchhoff,
        opts.cpu,
        opts.gpu_solve || opts.f32,
    ) {
        (true, _, _) => None,
        (false, true, false) => None,
        (false, _, true) => Some(GpuContext::new()?),
        (false, false, false) => GpuContext::new().ok(),
    };
    let precision = match (&ctx, opts.f32) {
        (Some(c), false) if c.supports_f64() => Precision::F64,
        _ => Precision::F32,
    };
    let on_gpu = !opts.cpu && (opts.f32 || precision == Precision::F64);
    println!("problem   : {}", opts.problem.title());
    println!(
        "element   : {element}, thickness {}",
        opts.problem.section()[2]
    );
    println!(
        "mesh      : {0} x {0} cells, {1} elements, {2} nodes, {3} dofs",
        opts.n,
        data.num_elements(),
        data.num_nodes(),
        data.num_dofs()
    );
    match &ctx {
        Some(c) => println!(
            "device    : {}, {} f64",
            c.describe(),
            if c.supports_f64() { "with" } else { "without" }
        ),
        None if opts.cpu => println!("device    : CPU (--cpu)"),
        None if opts.theory == Theory::DiscreteKirchhoff => {
            println!("device    : CPU (discrete Kirchhoff assembly)")
        }
        None => println!("device    : CPU, no GPU found"),
    }
    crate::host::print(10);
    let why = match &ctx {
        _ if on_gpu && precision == Precision::F32 => " (--f32: wrong for thin shells)",
        Some(c) if !opts.cpu && !c.supports_f64() => ", because the GPU has none",
        _ => "",
    };
    println!(
        "assembly  : on the {} in {}{why}",
        if on_gpu { "GPU" } else { "CPU" },
        if on_gpu && precision == Precision::F32 {
            "f32"
        } else {
            "f64"
        },
    );
    println!(
        "solver    : PCG on the {}, preconditioner {}\n",
        match (opts.gpu_solve, precision) {
            (false, _) => "CPU in f64",
            (true, Precision::F64) => "GPU in f64",
            (true, Precision::F32) => "GPU in f32, refined on the CPU to f64 accuracy",
        },
        if opts.jacobi { "Jacobi" } else { "SA-AMG" }
    );

    let mut asm = match &ctx {
        Some(c) if on_gpu => {
            let asm = GpuAssembler::with_precision(c, &data, &plugins, precision)?;
            asm.assemble(); // compiles the shader
            asm.sync()?;
            Assembler::Gpu(Box::new(asm))
        }
        _ => Assembler::Cpu(cpu::CpuAssembler::new(&data)),
    };
    let t = Instant::now();
    asm.assemble(&mut data, &plugins)?;
    let assembly_ms = ms(t);

    // linear: one solution of K u = -R(0)
    let (mut k, r) = asm.system()?;
    let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
    solver::tie_dofs(&mut k, &mut rhs, &ties)?;
    solver::apply_dirichlet(&mut k, &mut rhs, &bc);
    let n = data.num_dofs();
    let mut u = vec![0.0; n];
    let t = Instant::now();
    let mut amg = match opts.jacobi {
        true => None,
        false => Some(Amg::for_model(&k, &data, &AmgOptions::default())?),
    };
    let amg_ms = ms(t);
    let mut gpu_solver = None;
    let (iterations, floor) = if let (true, Some(ctx)) = (opts.gpu_solve, &ctx) {
        let pre = match &amg {
            Some(m) => GpuPreconditioner::Amg(m),
            None => GpuPreconditioner::Jacobi,
        };
        let pcg = GpuPcg::new(ctx, &k, pre, precision)?;
        let stats = pcg.solve(&k, &rhs, &mut u, RTOL, 100_000)?;
        gpu_solver = Some(pcg.memory_report());
        (stats.iterations, !stats.converged)
    } else {
        let stats = match &mut amg {
            Some(m) => solver::pcg_with(&k, &rhs, &mut u, m, RTOL, 10_000)?,
            None => solver::pcg(&k, &rhs, &mut u, RTOL, 100_000)?,
        };
        (stats.iterations, false)
    };
    let solve_ms = ms(t);
    let mut ku = vec![0.0; n];
    k.spmv(&u, &mut ku);
    let norm = |v: &mut dyn Iterator<Item = f64>| v.map(|v| v * v).sum::<f64>().sqrt();
    let residual =
        norm(&mut ku.iter().zip(&rhs).map(|(a, b)| a - b)) / norm(&mut rhs.iter().copied());

    solver::copy_tied(&mut u, &ties)?;

    // stresses
    data.field_mut(names::DISPLACEMENT)?.data = u;
    asm.stresses(&mut data, &plugins)?;

    // ------------------------------------------------------------- memory ---
    let host_data = data.memory_report();
    let assembler = asm.memory_report();
    let mut system = k.memory_report("Global stiffness K + solver");
    let vectors = if amg.is_some() { 6 } else { 7 };
    system.add(
        "rhs, u and PCG vectors",
        MemSpace::Host,
        vectors * n * 8,
        format!("f64: {vectors} x {n}"),
    );
    if let Some(m) = &amg {
        system.extend(m.memory_report());
    }
    println!("{host_data}\n{assembler}\n{system}");
    if let Some(r) = &gpu_solver {
        println!("{r}");
    }
    let mut memory = MemoryReport::new("Memory");
    let host = [
        ("global data", &host_data),
        ("assembler (host side)", &assembler),
        ("K, vectors, preconditioner", &system),
    ];
    for (name, report) in host {
        memory.add(name, MemSpace::Host, report.total(MemSpace::Host), "");
    }
    if let Assembler::Gpu(a) = &asm {
        memory.add("assembler", MemSpace::Device, a.device_bytes(), "");
        let staging = assembler.total(MemSpace::Device) - a.device_bytes();
        memory.add("transient staging (peak)", MemSpace::Device, staging, "");
    }
    if let Some(r) = &gpu_solver {
        memory.add("solver", MemSpace::Device, r.total(MemSpace::Device), "");
    }

    // ------------------------------------------------------------ summary ---
    let reference = opts.problem.deflection().2;
    let value = data.field(names::DISPLACEMENT)?.data[monitor];
    println!("================ summary ================\n");
    match (&asm, &ctx) {
        (Assembler::Gpu(_), Some(c)) => {
            println!(
                "assembly  : {assembly_ms:.1} ms on {} [{precision:?}]",
                c.describe()
            );
        }
        _ => println!("assembly  : {assembly_ms:.1} ms on the CPU [F64]"),
    }
    println!(
        "deflection: {value:.5e}, reference {:.5e}, ratio {:.4}",
        reference,
        value / reference
    );
    println!("stress    : max von Mises {:.4e}\n", max_von_mises(&data)?);
    println!(
        "solver    : PCG on the {}, preconditioner {}",
        if opts.gpu_solve { "GPU" } else { "CPU" },
        if opts.jacobi { "Jacobi" } else { "SA-AMG" }
    );
    println!(
        "            {iterations} iterations, |b - K u| / |b| = {residual:.1e} (asked for {RTOL:.0e}{})",
        if floor {
            ", round-off floor reached"
        } else {
            ""
        }
    );
    match &amg {
        Some(m) => {
            println!(
                "            {solve_ms:.0} ms, of which {amg_ms:.0} ms for the setup of the preconditioner"
            );
            for line in m.report().lines() {
                println!("            {line}");
            }
            println!();
        }
        None => println!("            {solve_ms:.0} ms\n"),
    }
    print!("{memory}");
    println!(
        "  per dof: host {}, device {}",
        fmt_bytes(memory.total(MemSpace::Host) / n),
        fmt_bytes(memory.total(MemSpace::Device) / n)
    );
    if let Some((_, peak)) = process_rss() {
        let driver = if ctx.is_some() {
            ", with the GPU driver"
        } else {
            ""
        };
        println!("  process: peak {} resident{driver}", fmt_bytes(peak));
    }
    Ok(data)
}
