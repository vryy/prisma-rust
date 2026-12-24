//! Large bending of a soft cantilever under a dead tip load, with finite
//! strain kinematics and the neo-Hookean material, assembled on the GPU.
//!
//! The linear systems are solved with SA-AMG-preconditioned CG on the GPU: the
//! CG iteration and the AMG V-cycle run on the device in the assembly
//! precision, with f64 iterative refinement in f32 mode. The AMG setup runs on
//! the CPU. `--cpu-solve` runs everything but the assembly on the CPU.
//!
//! Shows the nonlinear solution loop: load steps, Newton's method with a new
//! `K` in every iteration, and load steps that grow while Newton converges fast
//! and are halved when an iterate is invalid (inverted element, indefinite `K`)
//! or Newton does not converge.
//!
//! Each load step is compared with the elastica, the exact solution for an
//! inextensible beam without shear. This beam also stretches and shears, so at
//! full load it deflects 1 to 2 % further.
//!
//! Run: `cargo run --release --example cantilever_finite_strain [nx ny nz] [--shape <name>] [--f64] [--tl] [--cpu-solve]`
//!
//! `--shape` is `hex8` (default), `h20`, `h27`, `t4`, `t10`, or in plane strain
//! `q4`, `q8`, `q9`; `hex8r`, `h20r`, `h27r`, `t10r`, `q8r` and `q9r` use reduced
//! integration. `nx ny nz` are cells along the length, width and height; a cell
//! has six tetrahedra, and 2-D ignores `ny`.
//!
//! `--tl` uses the total instead of the updated Lagrangian formulation. The
//! results are the same, but `stress` is then the second Piola-Kirchhoff
//! stress, so von Mises is left out.

mod common;

use common::Element;
use prisma::amg::{Amg, AmgOptions};
use prisma::elements::{Hex8, Shape, Solid};
use prisma::gpu::{GpuAssembler, GpuContext, GpuPcg, GpuPreconditioner, Precision};
use prisma::materials::NeoHookean;
use prisma::memory::{MemSpace, MemoryReport, fmt_bytes, process_rss};
use prisma::*;
use std::time::Instant;

const LEN: f64 = 10.0;
const WIDTH: f64 = 1.0;
const HEIGHT: f64 = 1.0;
const YOUNG: f64 = 1e6;
const POISSON: f64 = 0.3;
/// Final load as `P L^2 / (E I)`.
const LOAD: f64 = 10.0;
/// First load step, in the same units; later ones adapt.
const FIRST_STEP: f64 = 0.25;
const MAX_NEWTON: usize = 12;

/// Tip `(deflection, shortening) / L` of the elastica for `k = P L^2 / (E I)`:
/// `theta'' = -k cos(theta)`, `theta(0) = 0`, `theta'(1) = 0`, by shooting.
fn elastica(k: f64) -> (f64, f64) {
    let shoot = |curvature: f64| {
        let n = 1000;
        let h = 1.0 / n as f64;
        let f = |y: [f64; 4]| [y[1], -k * y[0].cos(), y[0].sin(), 1.0 - y[0].cos()];
        let step = |y: [f64; 4], d: [f64; 4], s: f64| [0, 1, 2, 3].map(|i| y[i] + s * d[i]);
        let mut y = [0.0, curvature, 0.0, 0.0];
        for _ in 0..n {
            let a = f(y);
            let b = f(step(y, a, h / 2.0));
            let c = f(step(y, b, h / 2.0));
            let d = f(step(y, c, h));
            y = [0, 1, 2, 3].map(|i| y[i] + h / 6.0 * (a[i] + 2.0 * b[i] + 2.0 * c[i] + d[i]));
        }
        y
    };
    // theta' <= sqrt(2 k) at the clamp, since sin(theta) <= 1 at the tip
    let (mut lo, mut hi) = (0.0, (2.0 * k).sqrt());
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if shoot(mid)[1] > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let y = shoot(lo);
    (y[2], y[3])
}

/// Shares of a load spread evenly over the end face, as `(node, share)`. They
/// follow from integrating the shape functions, so with midside nodes they
/// are not equal, and can be zero or negative at the corners.
fn end_face(data: &GlobalData, element: Element, cells: [usize; 3]) -> Vec<(usize, f64)> {
    // shares of the corners, midside nodes and centre of one element's face
    let (count, corners, [corner, mid, centre]) = match element.shape {
        Some(Shape::Q4) => (2, 2, [0.5, 0.0, 0.0]),
        Some(Shape::Q8 | Shape::Q9) => (3, 2, [1.0 / 6.0, 4.0 / 6.0, 0.0]),
        Some(Shape::T4) => (3, 3, [1.0 / 3.0, 0.0, 0.0]),
        Some(Shape::T10) => (6, 3, [0.0, 1.0 / 3.0, 0.0]),
        Some(Shape::H20) => (8, 4, [-1.0 / 12.0, 1.0 / 3.0, 0.0]),
        Some(Shape::H27) => (9, 4, [1.0 / 36.0, 1.0 / 9.0, 4.0 / 9.0]),
        Some(Shape::H8) | None => (4, 4, [0.25, 0.0, 0.0]),
    };
    let faces = match element.shape {
        Some(Shape::T4 | Shape::T10) => 2 * cells[1] * cells[2],
        _ if data.dim == 2 => cells[2],
        _ => cells[1] * cells[2],
    };
    let mut share = std::collections::BTreeMap::new();
    for e in 0..data.num_elements() {
        // in the element's order: corners, midside nodes, centre of the face
        let nodes: Vec<usize> = (data.element_nodes(e).iter().map(|&n| n as usize))
            .filter(|&n| data.coords().get(n, 0) > LEN - 1e-9)
            .collect();
        if nodes.len() != count {
            continue; // not at the end, or touches it only with an edge
        }
        for (i, n) in nodes.into_iter().enumerate() {
            let s = match i {
                _ if i < corners => corner,
                8 => centre,
                _ => mid,
            };
            *share.entry(n).or_insert(0.0) += s / faces as f64;
        }
    }
    share.into_iter().collect()
}

struct Model<'a> {
    data: GlobalData,
    asm: GpuAssembler<'a>,
    /// Clamped dofs with their increment, zero.
    bc: Vec<(usize, f64)>,
    /// Largest displacement correction accepted as converged.
    tol: f64,
    /// Solve on this device instead of the CPU.
    gpu_solve: Option<(&'a GpuContext, Precision)>,
    /// AMG hierarchy and memory of the most recent linear solve.
    amg_report: String,
    solver_mem: MemoryReport,
    gpu_solver_mem: Option<MemoryReport>,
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

impl Model<'_> {
    /// Newton's method at the current load, from the current displacement.
    /// Returns the Newton and CG iterations, or why the load step failed.
    fn solve(&mut self) -> std::result::Result<(usize, usize), String> {
        let mut cg = 0;
        for it in 1..=MAX_NEWTON {
            self.asm
                .upload_field(&self.data, names::DISPLACEMENT)
                .map_err(|e| e.to_string())?;
            self.asm.assemble();
            let r = self.asm.download_residual().map_err(|e| e.to_string())?;
            if r.iter().any(|v| !v.is_finite()) {
                return Err("inverted element".into());
            }
            let mut k = self.asm.download_stiffness().map_err(|e| e.to_string())?;
            let mut rhs: Vec<f64> = r.iter().map(|v| -v).collect();
            solver::apply_dirichlet(&mut k, &mut rhs, &self.bc);
            let mut du = vec![0.0; rhs.len()];
            // fails if K is not positive definite
            cg += self
                .solve_linear(&k, &rhs, &mut du)
                .map_err(|e| e.to_string())?;
            let u = &mut self.data.field_mut(names::DISPLACEMENT).unwrap().data;
            u.iter_mut().zip(&du).for_each(|(u, d)| *u += d);
            if du.iter().all(|d| d.abs() < self.tol) {
                return Ok((it, cg));
            }
        }
        Err(format!("no convergence in {MAX_NEWTON} iterations"))
    }

    /// Solves `k du = rhs` with SA-AMG-PCG; returns the CG iterations.
    fn solve_linear(&mut self, k: &CsrMatrix, rhs: &[f64], du: &mut [f64]) -> Result<usize> {
        let (rtol, max_iter) = (1e-8, 2000);
        let t = Instant::now();
        let mut amg = Amg::for_model(k, &self.data, &AmgOptions::default())?;
        self.totals.solves += 1;
        self.totals.amg_setup += t.elapsed().as_secs_f64();
        self.amg_report = amg.report().to_string();
        self.solver_mem = solver_memory(k, &amg, self.bc.capacity(), self.gpu_solve.is_some());

        let its = if let Some((ctx, precision)) = self.gpu_solve {
            let t = Instant::now();
            let pcg = GpuPcg::new(ctx, k, GpuPreconditioner::Amg(&amg), precision)?;
            self.totals.gpu_setup += t.elapsed().as_secs_f64();
            self.gpu_solver_mem = Some(pcg.memory_report());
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

/// Prints where the host and device memory goes.
fn print_memory(
    data: &GlobalData,
    asm: &GpuAssembler,
    solver: &MemoryReport,
    gpu_solver: Option<&MemoryReport>,
) {
    println!("\n================ memory footprint ================\n");
    let host = data.memory_report();
    let gpu = asm.memory_report();
    println!("{host}\n{gpu}\n{solver}");
    if let Some(m) = gpu_solver {
        println!("{m}");
    }

    let mut all = MemoryReport::new("Summary");
    let persistent = asm.device_bytes();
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

fn main() -> Result<()> {
    let flag = |name: &str| std::env::args().any(|a| a == name);
    let total = flag("--tl");
    let gpu_solve = !flag("--cpu-solve");
    let precision = if flag("--f64") {
        Precision::F64
    } else {
        Precision::F32
    };
    let element = Element::from_args()?;
    let cells = element.cells([80, 4, 4]);

    // model; the height is the last coordinate
    let dim = element.dim();
    let up = dim - 1;
    let mut plugins = PluginManager::new();
    let name = if total {
        element.add_to(
            &mut plugins,
            || Hex8::with_kinematics(TotalLagrangian, NeoHookean::Material),
            |s| Solid::with_kinematics(s, TotalLagrangian, NeoHookean::Material),
        )?
    } else {
        element.add_to(
            &mut plugins,
            || Hex8::with_kinematics(UpdatedLagrangian, NeoHookean::Spatial),
            |s| Solid::with_kinematics(s, UpdatedLagrangian, NeoHookean::Spatial),
        )?
    };
    let mut kernels = vec![name.as_str()];
    if !total {
        kernels.push("von_mises");
    }
    let (coords, conn) = element.mesh(cells, [LEN, WIDTH, HEIGHT]);
    let mut data = GlobalData::new(dim, dim, coords)?;
    data.add_block("beam", element.num_nodes(), &conn, &kernels)?;
    plugins.add(plugins::VonMisesPlugin)?;
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(YOUNG);
    data.field_mut("poisson_ratio")?.fill(POISSON);
    if dim == 2 {
        data.field_mut("thickness")?.fill(WIDTH);
    }

    // clamp x = 0; unit load on x = LEN, spread evenly over the end face
    let mut bc = Vec::new();
    for n in 0..data.num_nodes() {
        if data.coords().get(n, 0) < 1e-9 {
            bc.extend((0..dim).map(|c| (data.dof(n, c), 0.0)));
        }
    }
    let tip = end_face(&data, element, cells);
    let mut unit_load = vec![0.0; data.num_dofs()];
    for &(n, share) in &tip {
        unit_load[data.dof(n, up)] = -share;
    }

    let ctx = GpuContext::new()?;
    println!("device    : {}  [{precision:?}]", ctx.describe());
    println!(
        "model     : {name}, {} elems, {} dofs",
        data.num_elements(),
        data.num_dofs()
    );
    let (kin, law) = if total {
        (
            "total Lagrangian: Green-Lagrange strain, undeformed configuration",
            "2nd Piola-Kirchhoff stress",
        )
    } else {
        (
            "updated Lagrangian: Euler-Almansi strain, current configuration",
            "Cauchy stress",
        )
    };
    println!("kinematics: {kin}");
    println!("material  : compressible neo-Hookean, {law}, E = {YOUNG:.1e} Pa, nu = {POISSON}");
    println!(
        "solver    : Newton, SA-AMG-PCG on the {}",
        if gpu_solve {
            "GPU (AMG setup on the CPU)"
        } else {
            "CPU"
        }
    );
    let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, precision)?;
    let mut model = Model {
        data,
        asm,
        bc,
        tol: match precision {
            Precision::F32 => 1e-4 * LEN,
            Precision::F64 => 1e-8 * LEN,
        },
        gpu_solve: gpu_solve.then_some((&ctx, precision)),
        amg_report: String::new(),
        solver_mem: MemoryReport::new(""),
        gpu_solver_mem: None,
        totals: Totals::default(),
    };

    // load steps
    let bending =
        element.beam_modulus(YOUNG, POISSON) * WIDTH * HEIGHT.powi(3) / 12.0 / (LEN * LEN); // E I / L^2
    println!("\n                            deflection / L      shortening / L");
    println!("PL^2/EI  Newton    CG       FE   elastica       FE   elastica");
    let t = Instant::now();
    let (mut load, mut step) = (0.0, FIRST_STEP);
    while load < LOAD * (1.0 - 1e-9) {
        let next = (load + step).min(LOAD);
        let force = &mut model.data.field_mut(names::EXTERNAL_FORCE)?.data;
        for (f, u) in force.iter_mut().zip(&unit_load) {
            *f = next * bending * u;
        }
        model.asm.upload_field(&model.data, names::EXTERNAL_FORCE)?;

        let converged = model.data.field(names::DISPLACEMENT)?.data.clone();
        match model.solve() {
            Ok((newton, cg)) => {
                load = next;
                if newton <= 6 {
                    step *= 1.5;
                }
                let u = model.data.field(names::DISPLACEMENT)?;
                let mean = |c| tip.iter().map(|&(n, w)| w * u.get(n, c)).sum::<f64>() / LEN;
                let (w, s) = elastica(load);
                println!(
                    "{load:7.3}  {newton:6}  {cg:4}  {:7.4}    {w:7.4}  {:7.4}    {s:7.4}",
                    -mean(up),
                    -mean(0)
                );
            }
            Err(why) => {
                model.data.field_mut(names::DISPLACEMENT)?.data = converged;
                step *= 0.5;
                println!("{next:7.3}  {why}: retry with half the step");
                if step < 1e-3 * FIRST_STEP {
                    return Err(Error::Solver("load step too small".into()));
                }
            }
        }
    }
    println!("\nsolve   : {:.1} s", t.elapsed().as_secs_f64());
    let n = &model.totals;
    println!(
        "AMG     : {} linear solves, {} CG iterations ({:.0} per solve)",
        n.solves,
        n.cg,
        n.cg as f64 / n.solves as f64
    );
    print!("          AMG setup {:.2} s, ", n.amg_setup);
    if gpu_solve {
        print!("GPU solver setup {:.2} s, ", n.gpu_setup);
    }
    println!("iteration {:.2} s", n.iteration);
    println!("          hierarchy of the last solve:");
    for line in model.amg_report.lines() {
        println!("          {line}");
    }

    // stresses and equilibrium at the solution
    let Model {
        mut data,
        asm,
        bc,
        solver_mem,
        gpu_solver_mem,
        ..
    } = model;
    asm.upload_field(&data, names::DISPLACEMENT)?;
    asm.assemble();
    asm.run_stage(Stage::PostProcess);
    asm.download_field(&mut data, "stress")?;
    let r = asm.download_residual()?;
    let reaction: f64 = bc
        .iter()
        .filter(|(d, _)| d % dim == up)
        .map(|(d, _)| r[*d])
        .sum();
    println!(
        "check   : reaction Fz = {reaction:.4e} N (load {:.4e} N)",
        LOAD * bending
    );
    if !total {
        asm.download_field(&mut data, "von_mises")?;
        let vm = data
            .field("von_mises")?
            .data
            .iter()
            .fold(0.0, |m, v| v.max(m));
        println!("result  : max von Mises (element average) {vm:.3e} Pa");
    }

    let file = "cantilever_finite_strain.vtk";
    io::write_vtk(&data, file).map_err(|e| Error::Mesh(e.to_string()))?;
    println!("wrote {file} (undeformed mesh; warp by `displacement` to see the shape)");

    print_memory(&data, &asm, &solver_mem, gpu_solver_mem.as_ref());
    Ok(())
}
