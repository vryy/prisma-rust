//! Linear-solver benchmark on a steel cantilever (Hex8 by default, clamped at x = 0,
//! uniform nodal load): Jacobi-PCG and SA-AMG-PCG on the CPU and on the GPU.
//!
//! K is assembled on the GPU (f64 if the device supports it). Every solver
//! solves the same K; GPU solves are timed as the median of `--reps` runs after
//! one warm-up. Accuracy is reported as the true residual ‖b − K u‖/‖b‖ in f64.
//!
//! The GPU solves in f32 and, if it can, in f64. `--f32` or `--f64` is for only one of them,
//! in which K is then also assembled.
//!
//! Run: `cargo run --release --example solver_bench -- [--cells <nx> <ny> <nz>] [--rtol 1e-8] [--reps 3] [--skip-jacobi] [--matrix-free] [--f32 | --f64] [--shape h8] [--out <folder>] [--e <file>]`
//!
//! Writes the table as `solver_bench.csv` to `output/solver_bench` or the folder of `--out`.
//!
//! `--e <file>` only exports the cantilever as an Abaqus input file, which `prisma --i <file>` runs.
//! This needs no GPU.
//!
//! `--matrix-free` adds the solution without `K`, in the precision in which K is assembled: f64 if
//! the device supports it.
//!
//! `--shape` is `h8`, `h20`, `h27`, `t4`, `t10`, `w6`, `w15`, `p5`, `p13`, or in
//! plane strain `t3`, `t6`, `q4`, `q8`, `q9`,
//! which ignore `ny`. The default is `--cells 120 12 12`, half as many in each direction with
//! quadratic shapes. A cell has six tetrahedra or pyramids, or two wedges or triangles.
//!
//! Note: with a very tight `--rtol` on stiff problems the true residual has an
//! f64 round-off floor (about 1e-10 on these beams); GPU solves then report
//! `converged = false` at that floor.

#[path = "common/export.rs"]
mod export;
#[path = "common/host.rs"]
mod host;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/output.rs"]
mod output;
#[path = "common/precision.rs"]
mod precision;

use prisma::amg::{Amg, AmgOptions};
use prisma::elements::{Integration, Shape, SolidPlugin};
use prisma::gpu::{
    FreePreconditioner, GpuAssembler, GpuContext, GpuMatrixFree, GpuPcg, GpuPreconditioner,
    Precision,
};
use prisma::materials::LinearElastic;
use prisma::model::{Law, Material, Step};
use prisma::*;
use std::time::Instant;

struct Row {
    name: String,
    setup: f64,
    solve: f64,
    iterations: usize,
    refinements: usize,
    res: f64,
    diff: f64,
}

fn true_res(k: &CsrMatrix, b: &[f64], u: &[f64]) -> f64 {
    let mut r = vec![0.0; b.len()];
    k.spmv(u, &mut r);
    let rr: f64 = r.iter().zip(b).map(|(r, b)| (b - r) * (b - r)).sum();
    let bb: f64 = b.iter().map(|b| b * b).sum();
    (rr / bb).sqrt()
}

fn rel_diff(a: &[f64], reference: &[f64]) -> f64 {
    let m = reference.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    a.iter()
        .zip(reference)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
        / m
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// The cantilever for an input file.
fn model(shape: Shape, data: &GlobalData, bc: &[(usize, f64)]) -> Result<Model> {
    let body = export::Body {
        name: "BEAM",
        elems: 0..data.num_elements(),
        element: export::solid_type(shape, Integration::Full),
        material: Material {
            law: Some(Law::Elastic {
                young: 210e9,
                poisson: 0.3,
            }),
            ..Default::default()
        },
    };
    let mut m = export::bodies(data, vec![body]);
    m.title = "Steel cantilever, the same load at every node (m, N)\n\
               Written by the example solver_bench with --e"
        .into();
    export::supports(&mut m, data, bc);
    let (c, loads) = (data.dim - 1, data.field(names::EXTERNAL_FORCE)?);
    let loads = (0..data.num_nodes()).map(|n| (n as u32, c, loads.get(n, c)));
    m.step = Some(Step {
        point_loads: loads.collect(),
        ..export::step(&[1.0], false)
    });
    Ok(m)
}

fn main() -> Result<()> {
    let export = export::file()?;
    let (mut rtol, mut reps, mut skip_jacobi, mut matrix_free) = (1e-8, 3, false, false);
    let mut only = None; // --f32 or --f64
    let (mut name, mut sizes) = ("h8".to_string(), Vec::new());
    let mut args = std::env::args().skip(1).peekable();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cells" => sizes = mesh_args::counts(&arg, &mut args).map_err(Error::Input)?,
            "--rtol" => {
                let value = args.next().and_then(|v| v.parse().ok());
                rtol = (value.filter(|v: &f64| *v > 0.0 && v.is_finite()))
                    .ok_or_else(|| Error::Input("--rtol needs a positive number".into()))?;
            }
            "--reps" => reps = mesh_args::count(&arg, &mut args).map_err(Error::Input)?,
            "--skip-jacobi" => skip_jacobi = true,
            flag if precision::FLAGS.contains(&flag) => {
                only = precision::wanted().map_err(Error::Input)?;
            }
            "--matrix-free" => matrix_free = true,
            "--shape" => name = args.next().unwrap_or_default().to_lowercase(),
            // read by `output::folder` and `export::file`
            "--out" | "--e" => _ = args.next(),
            _ => {
                let message = mesh_args::unknown(&arg, "--cells <nx> <ny> <nz>");
                return Err(Error::Input(message));
            }
        }
    }
    let Some(shape) = Shape::ALL.into_iter().find(|&s| s.name() == name) else {
        let names = Shape::ALL.map(|s| s.name()).join(", ");
        return Err(Error::Input(format!("--shape needs one of {names}")));
    };
    let dim = shape.dim();
    let (nx, ny, nz) = match sizes[..] {
        [nx, ny, nz] => (nx, ny, nz),
        [] if shape.is_quadratic() => (60, 6, 6),
        [] => (120, 12, 12),
        _ => return Err(Error::Input("--cells needs three numbers, nx ny nz".into())),
    };

    // ---- model and GPU assembly ----
    let cells = if dim == 2 { [nx, nz, 0] } else { [nx, ny, nz] };
    let (coords, conn) = mesh_gen::box_mesh(shape, cells, [10.0, 1.0, 1.0]);
    let mut data = GlobalData::new(dim, dim, coords)?;
    let solid = SolidPlugin::new(shape, LinearElastic);
    data.add_block("beam", shape.num_nodes(), &conn, &[solid.name()])?;
    let mut plugins = PluginManager::new();
    plugins.add(solid)?;
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(210e9);
    data.field_mut("poisson_ratio")?.fill(0.3);
    let w = 7850.0 * 9.81 * 10.0 / data.num_nodes() as f64;
    for n in 0..data.num_nodes() {
        data.field_mut(names::EXTERNAL_FORCE)?.entity_mut(n)[dim - 1] = -w;
    }
    let bc: Vec<(usize, f64)> = (0..data.num_nodes())
        .filter(|&n| data.coords().get(n, 0) < 1e-12)
        .flat_map(|n| (0..dim).map(move |c| (dim * n + c, 0.0)))
        .collect();
    if let Some(file) = export {
        return export::write(&model(shape, &data, &bc)?, &file);
    }
    let file = output::folder("solver_bench")?.join("solver_bench.csv");
    let ctx = GpuContext::new()?;
    let asm_prec = only.unwrap_or(match ctx.supports_f64() {
        true => Precision::F64,
        false => Precision::F32,
    });
    let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, asm_prec)?;
    asm.assemble();
    let mut k = asm.download_stiffness()?;
    let mut rhs: Vec<f64> = asm.download_residual()?.iter().map(|r| -r).collect();
    drop(asm);
    solver::apply_dirichlet(&mut k, &mut rhs, &bc);
    let n = k.nrows();
    println!("device : {}  (f64: {})", ctx.describe(), ctx.supports_f64());
    host::print(7);
    println!(
        "problem: {} {name} cantilever, {n} dofs, nnz(K) = {}, K assembled on GPU in {asm_prec:?}, rtol {rtol:e}\n",
        cells[..dim]
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("×"),
        k.pattern.nnz()
    );

    let mut rows = Vec::new();
    // ---- CPU ----
    let t = Instant::now();
    let amg = Amg::for_model(&k, &data, &AmgOptions::default())?;
    let amg_setup = t.elapsed().as_secs_f64();
    print!("{}", amg.report());
    let mut amg_cpu = Amg::for_model(&k, &data, &AmgOptions::default())?;
    let mut u_ref = vec![0.0; n];
    let t = Instant::now();
    let st = solver::pcg_with(&k, &rhs, &mut u_ref, &mut amg_cpu, rtol, 2000)?;
    rows.push(Row {
        name: "CPU  SA-AMG-PCG f64".into(),
        setup: amg_setup,
        solve: t.elapsed().as_secs_f64(),
        iterations: st.iterations,
        refinements: 1,
        res: true_res(&k, &rhs, &u_ref),
        diff: 0.0,
    });
    if !skip_jacobi {
        let mut u = vec![0.0; n];
        let t = Instant::now();
        let st = solver::pcg(&k, &rhs, &mut u, rtol, 200_000)?;
        rows.push(Row {
            name: "CPU  Jacobi-PCG f64".into(),
            setup: 0.0,
            solve: t.elapsed().as_secs_f64(),
            iterations: st.iterations,
            refinements: 1,
            res: true_res(&k, &rhs, &u),
            diff: rel_diff(&u, &u_ref),
        });
    }

    // ---- GPU ----
    let precs = match only {
        Some(p) => vec![p],
        None if ctx.supports_f64() => vec![Precision::F32, Precision::F64],
        None => vec![Precision::F32],
    };
    let mut free_report = None;
    if matrix_free {
        let free = GpuAssembler::matrix_free(&ctx, &data, &plugins, asm_prec)?;
        for pre in [FreePreconditioner::default(), FreePreconditioner::Jacobi] {
            let jacobi = matches!(pre, FreePreconditioner::Jacobi);
            if jacobi && skip_jacobi {
                continue;
            }
            let mut g = GpuMatrixFree::new(&ctx, &free, &data, &plugins, pre)?;
            let mut u = vec![0.0; n];
            let mut times = Vec::new();
            let mut st = None;
            for _ in 0..reps.max(1) {
                st = Some(g.solve(&data, &rhs, &bc, &mut u, rtol, 200_000)?);
                times.push(g.seconds());
            }
            let st = st.expect("at least one solution");
            rows.push(Row {
                name: format!(
                    "GPU  {} {asm_prec:?}, matrix-free",
                    if jacobi { "Jacobi" } else { "SA-AMG" }
                ),
                setup: median(times.iter().map(|t| t.0).collect()),
                solve: median(times.iter().map(|t| t.1).collect()),
                iterations: st.iterations,
                refinements: st.refinements,
                res: true_res(&k, &rhs, &u),
                diff: rel_diff(&u, &u_ref),
            });
            if !jacobi {
                free_report = Some((free.memory_report(), g.memory_report(), g.setup_bytes()));
            }
        }
    }
    let mut gpu_report = None;
    for prec in precs {
        for use_amg in [true, false] {
            if !use_amg && skip_jacobi {
                continue;
            }
            let pre = if use_amg {
                GpuPreconditioner::Amg(&amg)
            } else {
                GpuPreconditioner::Jacobi
            };
            let g = GpuPcg::new(&ctx, &k, pre, prec)?;
            let mut u = vec![0.0; n];
            let mut st = g.solve(&k, &rhs, &mut u, rtol, 200_000)?; // warm-up
            let mut times = Vec::new();
            for _ in 0..reps.max(1) {
                u.fill(0.0);
                let t = Instant::now();
                st = g.solve(&k, &rhs, &mut u, rtol, 200_000)?;
                times.push(t.elapsed().as_secs_f64());
            }
            let p = format!("{prec:?}").to_lowercase();
            rows.push(Row {
                name: format!(
                    "GPU  {}-PCG {p}{}",
                    if use_amg { "SA-AMG" } else { "Jacobi" },
                    if st.converged { "" } else { " (floor)" }
                ),
                setup: g.setup_seconds() + if use_amg { amg_setup } else { 0.0 },
                solve: median(times),
                iterations: st.iterations,
                refinements: st.refinements,
                res: st.rel_residual,
                diff: rel_diff(&u, &u_ref),
            });
            if use_amg && gpu_report.is_none() {
                gpu_report = Some(g.memory_report());
            }
        }
    }

    // ---- table ----
    let base = rows[0].solve;
    println!(
        "\n{:<30} {:>9} {:>9} {:>9} {:>7} {:>6} {:>10} {:>10} {:>9} {:>11}",
        "solver",
        "setup s",
        "solve s",
        "total s",
        "its",
        "dev.",
        "‖r‖/‖b‖",
        "Δu/u_ref",
        "ms/it",
        "vs CPU AMG"
    );
    for r in &rows {
        println!(
            "{:<30} {:>9.3} {:>9.3} {:>9.3} {:>7} {:>6} {:>10.1e} {:>10.1e} {:>9.3} {:>10.2}×",
            r.name,
            r.setup,
            r.solve,
            r.setup + r.solve,
            r.iterations,
            r.refinements,
            r.res,
            r.diff,
            1e3 * r.solve / r.iterations.max(1) as f64,
            base / r.solve
        );
    }
    println!(
        "\nsetup = AMG hierarchy on the CPU (+ upload and recording for GPU solvers); `dev.` = device solves (f32 refinement passes)"
    );
    println!(
        "speed-up column compares solve times only; the AMG setup is shared and reusable across solves"
    );
    let mut csv = String::from(
        "solver,setup_s,solve_s,iterations,device_solves,relative_residual,relative_difference\n",
    );
    for r in &rows {
        csv += &format!(
            "{},{},{},{},{},{:e},{:e}\n",
            r.name, r.setup, r.solve, r.iterations, r.refinements, r.res, r.diff
        );
    }
    std::fs::write(&file, csv)
        .map_err(|e| Error::Input(format!("cannot write {}: {e}", file.display())))?;
    println!("the table is in {}", file.display());
    if let Some(r) = gpu_report {
        println!("\n{r}");
    }
    if let Some((assembler, solver, setup)) = free_report {
        println!("\nmatrix-free:\n{assembler}\n{solver}");
        println!(
            "  and {} for the element matrices during the setup, freed before the solve",
            memory::fmt_bytes(setup)
        );
    }
    Ok(())
}
