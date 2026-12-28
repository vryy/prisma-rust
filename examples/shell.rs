//! The three shells of the "obstacle course" of Belytschko et al. (1985) with the
//! four-node Reissner-Mindlin element, assembled in f64 on the GPU, or on the CPU
//! if the GPU has no f64.
//!
//! | `--problem` | | model | deflection |
//! |---|---|---|---|
//! | `roof` (default) | Scordelis-Lo roof under self-weight, on diaphragms | 1/4 | 0.3024, middle of the free edge |
//! | `cylinder` | pinched cylinder with diaphragms at the ends | 1/8 | 1.8248e-5, under the load |
//! | `hemisphere` | hemisphere with a hole of 18 degrees, two pairs of opposite forces | 1/4 | 0.094, under the load |
//!
//! They test different things: the roof mostly the membrane strains, the cylinder
//! bending together with localised membrane strains, and the hemisphere bending
//! almost without strain of the surface while large parts of it rotate rigidly.
//! An element that locks fails at least one. The reference values are those usually
//! quoted; those of the roof and the hemisphere are known to about 1 %.
//!
//! It first prints the problem, the element, the mesh and the devices, and at the end a
//! summary of the result, the solver and the memory.
//!
//! Run: `cargo run --release --example shell [n] [--reissner-mindlin] [--problem <name>] [--cpu] [--f32] [--jacobi] [--gpu-solve]`
//!
//! `n` is the number of elements along each side, 64 if not given. `--reissner-mindlin`
//! names the theory of the element, the only one so far. `--cpu` assembles
//! on the CPU, which also happens without a GPU or without f64 on it. `--f32` assembles
//! on the GPU in f32 to show why: the bending stiffness of a thin shell is a small
//! difference of large numbers, and the hemisphere becomes far too soft.
//! `--jacobi` replaces the SA-AMG preconditioner, and `--gpu-solve` runs the PCG
//! iteration on the GPU. Writes `shell_reissner_mindlin.vtk`
//! and prints a scale for *Warp By Vector* in ParaView.

use prisma::amg::{Amg, AmgOptions};
use prisma::elements::ShellPlugin;
use prisma::elements::shell::{SHELL_KERNEL, add_area_load};
use prisma::gpu::{GpuAssembler, GpuContext, GpuPcg, GpuPreconditioner, Precision};
use prisma::memory::{MemSpace, MemoryReport, fmt_bytes, process_rss};
use prisma::*;
use std::f64::consts::FRAC_PI_2;
use std::time::Instant;

/// Tolerance of the linear solver, relative to the load.
const RTOL: f64 = 1e-8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Problem {
    Roof,
    Cylinder,
    Hemisphere,
}
use Problem::*;

/// Mesh, supports and loads of a problem on `n x n` elements.
struct Case {
    title: &'static str,
    coords: Vec<f64>,
    conn: Vec<u32>,
    /// Unit normal at each node.
    normals: Vec<[f64; 3]>,
    /// Young's modulus, Poisson's ratio, thickness.
    section: [f64; 3],
    bc: Vec<(usize, f64)>,
    area_load: [f64; 3],
    point_loads: Vec<(usize, f64)>,
    /// Dof whose value is compared with the reference.
    monitor: usize,
    reference: f64,
}

impl Case {
    fn new(problem: Problem, n: usize) -> Self {
        // parameters 0 to 1 -> point on a cylinder along x, or on a sphere
        let (radius, length, angle) = match problem {
            Roof => (25.0, 25.0, 40f64.to_radians()),
            Cylinder => (300.0, 300.0, FRAC_PI_2),
            Hemisphere => (10.0, 0.0, 72f64.to_radians()),
        };
        let map = |u: f64, v: f64| {
            let (sin, cos) = (v * angle).sin_cos();
            match problem {
                Hemisphere => {
                    let (sin_az, cos_az) = (u * FRAC_PI_2).sin_cos();
                    [radius * cos * cos_az, radius * cos * sin_az, radius * sin]
                }
                _ => [u * length, radius * sin, radius * cos],
            }
        };
        let (coords, conn) = mesh_gen::surface_q4([n, n], map);
        let axial = if problem == Hemisphere { 1.0 } else { 0.0 };
        let normals = (coords.chunks(3))
            .map(|x| [axial * x[0] / radius, x[1] / radius, x[2] / radius])
            .collect();

        let node = |i: usize, j: usize| i + j * (n + 1);
        let u_edge = |i: usize| (0..=n).map(move |j| node(i, j));
        let v_edge = |j: usize| (0..=n).map(move |i| node(i, j));
        let mut bc = Vec::new();
        // plane of symmetry with this normal: no displacement along the normal, no
        // rotation about the other axes
        let mut symmetry = |nodes: &mut dyn Iterator<Item = usize>, normal: usize| {
            for n in nodes {
                bc.extend((0..6).filter_map(|c| {
                    let fixed = if c < 3 { c == normal } else { c != 3 + normal };
                    fixed.then_some((6 * n + c, 0.0))
                }));
            }
        };
        match problem {
            Roof => {
                symmetry(&mut u_edge(n), 0);
                symmetry(&mut v_edge(0), 1);
            }
            Cylinder => {
                symmetry(&mut u_edge(n), 0);
                symmetry(&mut v_edge(0), 1);
                symmetry(&mut v_edge(n), 2);
            }
            Hemisphere => {
                symmetry(&mut u_edge(0), 1);
                symmetry(&mut u_edge(n), 0);
                bc.push((6 * node(0, 0) + 2, 0.0)); // rigid body motion along z
            }
        }
        if problem != Hemisphere {
            // the diaphragm is rigid in its plane and free to warp
            bc.extend(u_edge(0).flat_map(|n| [(6 * n + 1, 0.0), (6 * n + 2, 0.0)]));
        }
        // supports that share a corner
        bc.sort_by_key(|b| b.0);
        bc.dedup_by_key(|b| b.0);

        let (title, section, area_load, point_loads, monitor, reference) = match problem {
            Roof => (
                "Scordelis-Lo roof",
                [4.32e8, 0.0, 0.25],
                [0.0, 0.0, -90.0],
                vec![],
                6 * node(n, n) + 2,
                -0.3024,
            ),
            Cylinder => {
                let dof = 6 * node(n, 0) + 2;
                (
                    "pinched cylinder",
                    [3e6, 0.3, 3.0],
                    [0.0; 3],
                    vec![(dof, -0.25)],
                    dof,
                    -1.8248e-5,
                )
            }
            Hemisphere => {
                let (a, b) = (6 * node(0, 0), 6 * node(n, 0) + 1);
                (
                    "hemisphere with a hole",
                    [6.825e7, 0.3, 0.04],
                    [0.0; 3],
                    vec![(a, 1.0), (b, -1.0)],
                    a,
                    0.094,
                )
            }
        };
        Self {
            title,
            coords,
            conn,
            normals,
            section,
            bc,
            area_load,
            point_loads,
            monitor,
            reference,
        }
    }

    fn model(&self) -> Result<(GlobalData, PluginManager)> {
        let mut plugins = PluginManager::new();
        plugins.add(ShellPlugin)?;
        let mut data = GlobalData::new(3, 6, self.coords.clone())?;
        let elems = data.add_block("shell", 4, &self.conn, &[SHELL_KERNEL])?;
        plugins.setup(&mut data)?;
        let names = ["youngs_modulus", "poisson_ratio", "thickness"];
        for (name, value) in names.into_iter().zip(self.section) {
            data.field_mut(name)?.fill(value);
        }
        // the exact normals instead of the averages from `setup`
        data.field_mut("director")?.data = (self.conn.iter())
            .flat_map(|&n| self.normals[n as usize])
            .collect();
        add_area_load(&mut data, elems, self.area_load)?;
        for &(dof, f) in &self.point_loads {
            data.field_mut(names::EXTERNAL_FORCE)?.data[dof] += f;
        }
        Ok((data, plugins))
    }
}

struct Options {
    problem: Problem,
    n: usize,
    cpu: bool,
    f32: bool,
    jacobi: bool,
    gpu_solve: bool,
}

impl Options {
    fn from_args() -> Result<Self> {
        let mut o = Self {
            problem: Roof,
            n: 64,
            cpu: false,
            f32: false,
            jacobi: false,
            gpu_solve: false,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--reissner-mindlin" => {}
                "--cpu" => o.cpu = true,
                "--f32" => o.f32 = true,
                "--jacobi" => o.jacobi = true,
                "--gpu-solve" => o.gpu_solve = true,
                "--problem" => {
                    o.problem = match args.next().as_deref() {
                        Some("roof") => Roof,
                        Some("cylinder") => Cylinder,
                        Some("hemisphere") => Hemisphere,
                        _ => {
                            let m = "--problem needs one of roof, cylinder, hemisphere";
                            return Err(Error::Input(m.into()));
                        }
                    }
                }
                _ => match arg.parse() {
                    Ok(n) if n > 0 => o.n = n,
                    _ => return Err(Error::Input(format!("unknown argument '{arg}'"))),
                },
            }
        }
        Ok(o)
    }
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

/// Factor, a power of ten times 1, 2 or 5, that makes the largest displacement about a
/// tenth of the size of the shell. `u` has `ndof` values per point.
fn warp_scale(points: &[f64], u: &[f64], ndof: usize) -> f64 {
    let size = (0..3)
        .map(|c| {
            let x = points.iter().skip(c).step_by(3);
            x.clone().copied().fold(f64::MIN, f64::max) - x.copied().fold(f64::MAX, f64::min)
        })
        .fold(0.0, f64::max);
    let max = (u.chunks(ndof).flat_map(|u| &u[..3])).fold(0.0, |m: f64, u| m.max(u.abs()));
    let scale = 0.1 * size / max;
    let power = 10f64.powf(scale.log10().floor());
    let digit = [5.0, 2.0].into_iter().find(|d| scale >= d * power);
    (digit.unwrap_or(1.0) * power * 1e9).round() / 1e9
}

/// Largest von Mises stress on both faces. The normal stress of a face is zero.
fn max_von_mises(data: &GlobalData) -> Result<f64> {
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

fn main() -> Result<()> {
    let opts = Options::from_args()?;
    let case = Case::new(opts.problem, opts.n);
    let (mut data, plugins) = case.model()?;
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;

    // f64 on the GPU if possible, otherwise on the CPU
    let ctx = match (opts.cpu, opts.gpu_solve || opts.f32) {
        (true, false) => None,
        (_, true) => Some(GpuContext::new()?),
        _ => GpuContext::new().ok(),
    };
    let precision = match (&ctx, opts.f32) {
        (Some(c), false) if c.supports_f64() => Precision::F64,
        _ => Precision::F32,
    };
    let on_gpu = !opts.cpu && (opts.f32 || precision == Precision::F64);
    println!("problem   : {}", case.title);
    println!(
        "element   : {SHELL_KERNEL}, 4 nodes, 6 dofs per node, thickness {}",
        case.section[2]
    );
    println!(
        "mesh      : {0} x {0} = {1} elements, {2} nodes, {3} dofs",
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
        None => println!("device    : CPU, no GPU found"),
    }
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
    solver::apply_dirichlet(&mut k, &mut rhs, &case.bc);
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

    // stresses
    data.field_mut(names::DISPLACEMENT)?.data = u;
    asm.stresses(&mut data, &plugins)?;
    let path = "shell_reissner_mindlin.vtk";
    io::write_vtk(&data, path).map_err(|e| Error::Mesh(e.to_string()))?;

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
    let value = data.field(names::DISPLACEMENT)?.data[case.monitor];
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
        case.reference,
        value / case.reference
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
    let scale = warp_scale(
        &data.coords().data,
        &data.field(names::DISPLACEMENT)?.data,
        6,
    );
    println!("\nwrote {path}; to see the deformation, use Warp By Vector with scale {scale}");
    Ok(())
}
