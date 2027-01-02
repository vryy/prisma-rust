//! GPU PCG and MINRES (Jacobi and SA-AMG preconditioning) against the host solver.
#![allow(clippy::needless_range_loop)]
use prisma::amg::{Amg, AmgOptions, Smoother};
use prisma::gpu::{GpuAssembler, GpuContext, GpuMinres, GpuPcg, GpuPreconditioner, Precision};
use prisma::*;

fn gpu() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(c) => {
            eprintln!("GPU: {}", c.describe());
            Some(c)
        }
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn rnd(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x % 2_000_001) as f64 / 1_000_000.0 - 1.0
}

/// Distorted steel cantilever with a uniform nodal load, Dirichlet at x = 0
/// applied with `apply_dirichlet` (host assembly).
fn system(nx: usize, ny: usize, nz: usize) -> (GlobalData, CsrMatrix, Vec<f64>) {
    let l = [10.0, 1.0, 1.0];
    let (mut coords, conn) = mesh_gen::box_hex8(nx, ny, nz, l[0], l[1], l[2]);
    let h = [l[0] / nx as f64, l[1] / ny as f64, l[2] / nz as f64];
    for (n, p) in coords.chunks_mut(3).enumerate() {
        if (0..3).all(|c| p[c] > 1e-12 && (p[c] - l[c]).abs() > 1e-12) {
            for c in 0..3 {
                p[c] += 0.2 * h[c] * rnd(3 * n + c);
            }
        }
    }
    let mut data = GlobalData::new(3, 3, coords).unwrap();
    data.add_block("beam", 8, &conn, &["h8_elastic"]).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(elements::ElasticityPlugin).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(210e9);
    data.field_mut("poisson_ratio").unwrap().fill(0.3);
    for n in 0..data.num_nodes() {
        data.field_mut(names::EXTERNAL_FORCE).unwrap().entity_mut(n)[2] =
            -1e3 * (1.0 + 0.5 * rnd(n));
    }
    let (mut k, r) = cpu::assemble(&mut data, &plugins).unwrap();
    let mut rhs: Vec<f64> = r.iter().map(|v| -v).collect();
    let mut bc = Vec::new();
    for n in 0..data.num_nodes() {
        if data.coords().get(n, 0) < 1e-12 {
            bc.extend((0..3).map(|c| (data.dof(n, c), 0.0)));
        }
    }
    solver::apply_dirichlet(&mut k, &mut rhs, &bc);
    (data, k, rhs)
}

fn rel_diff(a: &[f64], b: &[f64]) -> f64 {
    let m = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
        / m
}

fn precisions(ctx: &GpuContext) -> Vec<Precision> {
    let mut p = vec![Precision::F32];
    if ctx.supports_f64() {
        p.push(Precision::F64);
    }
    p
}

#[test]
fn gpu_amg_pcg_matches_host() {
    let Some(ctx) = gpu() else { return };
    let (data, k, rhs) = system(24, 4, 4);
    let opts = AmgOptions {
        max_coarse: 100,
        ..Default::default()
    };
    let mut amg = Amg::for_model(&k, &data, &opts).unwrap();
    assert!(amg.num_levels() >= 3);
    let mut u_cpu = vec![0.0; k.nrows()];
    let s_cpu = solver::pcg_with(&k, &rhs, &mut u_cpu, &mut amg, 1e-10, 500).unwrap();
    for prec in precisions(&ctx) {
        let g = GpuPcg::new(&ctx, &k, GpuPreconditioner::Amg(&amg), prec).unwrap();
        // one device solve: same algorithm as the host, so near-identical iterations
        let mut u = vec![0.0; k.nrows()];
        let st = g
            .solve_device(
                &rhs,
                &mut u,
                if prec == Precision::F64 { 1e-10 } else { 1e-5 },
                500,
            )
            .unwrap();
        eprintln!(
            "{prec:?} device: {} its (host {}), rel res {:.1e}",
            st.iterations, s_cpu.iterations, st.rel_residual
        );
        assert!(st.converged);
        if prec == Precision::F64 {
            assert!(st.iterations.abs_diff(s_cpu.iterations) <= 1);
            assert!(rel_diff(&u, &u_cpu) < 1e-8);
        }
        // full solve with f64 refinement: f64 accuracy in either precision
        let mut u = vec![0.0; k.nrows()];
        let st = g.solve(&k, &rhs, &mut u, 1e-10, 1000).unwrap();
        eprintln!(
            "{prec:?} solve: {} its, {} device solves, true rel res {:.1e}",
            st.iterations, st.refinements, st.rel_residual
        );
        assert!(st.rel_residual <= 1e-10);
        assert!(rel_diff(&u, &u_cpu) < 1e-8);
        assert!(st.iterations <= 3 * s_cpu.iterations);
    }
}

/// `K` minus a multiple of the unit matrix, with negative eigenvalues. MINRES solves it
/// like the host, and conjugate gradients break down.
#[test]
fn gpu_minres_matches_host() {
    let Some(ctx) = gpu() else { return };
    let (data, mut k, rhs) = system(24, 4, 4);
    let opts = AmgOptions {
        max_coarse: 100,
        indefinite: true,
        ..Default::default()
    };
    let diagonal = k.diagonal();
    let largest = diagonal.iter().fold(0.0, |m: f64, d| m.max(*d));
    for (shift, negative) in [(0.0, false), (2e-3, true)] {
        for i in (0..k.nrows()).filter(|&i| diagonal[i] != 1.0) {
            let s = k.pattern.find(i, i).unwrap();
            k.values[s] = diagonal[i] - shift * largest;
        }
        let f = ldl::SparseLdl::new(&k, 3).unwrap();
        assert_eq!(f.negative() > 0, negative);
        let mut exact = vec![0.0; k.nrows()];
        f.solve_refined(&k, &rhs, &mut exact).unwrap();
        let mut amg = Amg::for_model(&k, &data, &opts).unwrap();
        assert!(amg.num_levels() >= 3);
        let mut u = vec![0.0; k.nrows()];
        let host = solver::minres_with(&k, &rhs, &mut u, &mut amg, 1e-9, 1000).unwrap();
        assert!(rel_diff(&u, &exact) < 1e-7);
        for prec in precisions(&ctx) {
            for (name, jacobi) in [("AMG", false), ("Jacobi", true)] {
                let pre = match jacobi {
                    true => GpuPreconditioner::Jacobi,
                    false => GpuPreconditioner::Amg(&amg),
                };
                let g = GpuMinres::new(&ctx, &k, pre, prec).unwrap();
                let run = || {
                    let mut u = vec![0.0; k.nrows()];
                    let st = g.solve(&k, &rhs, &mut u, 1e-9, 50_000).unwrap();
                    (st, u)
                };
                let (st, u) = run();
                eprintln!(
                    "{} negative, {prec:?} {name}: {} its (host AMG {}), {} device solves, {:.1e}",
                    f.negative(),
                    st.iterations,
                    host.iterations,
                    st.refinements,
                    rel_diff(&u, &exact)
                );
                assert!(st.converged && st.rel_residual <= 1e-9);
                assert!(rel_diff(&u, &exact) < 1e-6);
                if !jacobi && prec == Precision::F64 {
                    assert!(st.iterations <= host.iterations * 3 / 2);
                }
                assert!(jacobi || run().1 == u, "not reproducible");
            }
            let cg = GpuPcg::new(&ctx, &k, GpuPreconditioner::Amg(&amg), prec).unwrap();
            let result = cg.solve(&k, &rhs, &mut vec![0.0; k.nrows()], 1e-10, 1000);
            assert_eq!(result.is_err(), negative);
        }
    }
}

#[test]
fn gpu_jacobi_pcg_matches_host() {
    let Some(ctx) = gpu() else { return };
    let (_, k, rhs) = system(16, 3, 3);
    let mut u_cpu = vec![0.0; k.nrows()];
    let s_cpu = solver::pcg(&k, &rhs, &mut u_cpu, 1e-10, 20_000).unwrap();
    for prec in precisions(&ctx) {
        let g = GpuPcg::new(&ctx, &k, GpuPreconditioner::Jacobi, prec).unwrap();
        let mut u = vec![0.0; k.nrows()];
        let st = g.solve(&k, &rhs, &mut u, 1e-10, 20_000).unwrap();
        eprintln!(
            "{prec:?} Jacobi: {} its (host {}), {} device solves",
            st.iterations, s_cpu.iterations, st.refinements
        );
        assert!(st.rel_residual <= 1e-10);
        assert!(rel_diff(&u, &u_cpu) < 1e-8);
    }
}

#[test]
fn gpu_solve_is_deterministic() {
    let Some(ctx) = gpu() else { return };
    let (data, k, rhs) = system(16, 4, 4);
    let amg = Amg::for_model(
        &k,
        &data,
        &AmgOptions {
            max_coarse: 100,
            ..Default::default()
        },
    )
    .unwrap();
    let g = GpuPcg::new(&ctx, &k, GpuPreconditioner::Amg(&amg), Precision::F32).unwrap();
    let run = || {
        let mut u = vec![0.0; k.nrows()];
        g.solve_device(&rhs, &mut u, 1e-5, 200).unwrap();
        u
    };
    let (a, b) = (run(), run());
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
}

#[test]
fn gpu_coarse_relaxation_and_jacobi_smoother() {
    let Some(ctx) = gpu() else { return };
    let (data, k, rhs) = system(20, 4, 4);
    for opts in [
        // coarsest level too large to factorise → Chebyshev relaxation on both sides
        AmgOptions {
            max_coarse: 200,
            max_direct: 10,
            ..Default::default()
        },
        AmgOptions {
            max_coarse: 100,
            smoother: Smoother::Jacobi,
            ..Default::default()
        },
    ] {
        let mut amg = Amg::for_model(&k, &data, &opts).unwrap();
        let mut u_cpu = vec![0.0; k.nrows()];
        let s_cpu = solver::pcg_with(&k, &rhs, &mut u_cpu, &mut amg, 1e-10, 1000).unwrap();
        let g = GpuPcg::new(&ctx, &k, GpuPreconditioner::Amg(&amg), Precision::F32).unwrap();
        eprintln!("{}", g.description());
        let mut u = vec![0.0; k.nrows()];
        let st = g.solve(&k, &rhs, &mut u, 1e-10, 2000).unwrap();
        eprintln!("host {} its, GPU {} its", s_cpu.iterations, st.iterations);
        assert!(st.rel_residual <= 1e-10);
        assert!(rel_diff(&u, &u_cpu) < 1e-8);
    }
}

#[test]
fn gpu_single_level_and_bad_input() {
    let Some(ctx) = gpu() else { return };
    let (data, k, rhs) = system(4, 2, 2);
    let amg = Amg::for_model(&k, &data, &AmgOptions::default()).unwrap();
    assert_eq!(amg.num_levels(), 1);
    let g = GpuPcg::new(&ctx, &k, GpuPreconditioner::Amg(&amg), Precision::F32).unwrap();
    let mut u = vec![0.0; k.nrows()];
    let st = g.solve(&k, &rhs, &mut u, 1e-10, 100).unwrap();
    assert!(st.rel_residual <= 1e-10);
    assert!(g.device_bytes() > 0 && !g.memory_report().items.is_empty());

    let sgs = Amg::for_model(
        &k,
        &data,
        &AmgOptions {
            smoother: Smoother::SymGaussSeidel,
            max_coarse: 20,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(GpuPcg::new(&ctx, &k, GpuPreconditioner::Amg(&sgs), Precision::F32).is_err());
    assert!(g.solve_device(&rhs[1..], &mut u, 1e-6, 10).is_err());
}

/// Arrays above the limit of the device for one buffer are split into several.
/// With a limit of 128 KiB, `K` is, and nothing else changes. In f32, this takes less than
/// 10 buffers in one shader: the GPU of the Android emulator has no more.
#[test]
fn split_buffers_change_nothing() {
    let Some(ctx) = gpu() else { return };
    let small = GpuContext::with_max_binding(128 << 10).unwrap();
    let (data, k, rhs) = system(12, 3, 3);
    assert!(k.values.len() * 4 > 128 << 10);
    let mut plugins = PluginManager::new();
    plugins.add(elements::ElasticityPlugin).unwrap();
    let mut precisions = vec![Precision::F32];
    if ctx.supports_f64() {
        precisions.push(Precision::F64);
    }
    for p in precisions {
        let assemble = |ctx| {
            let asm = GpuAssembler::with_precision(ctx, &data, &plugins, p).unwrap();
            asm.assemble();
            asm.assemble(); // K is cleared in all buffers
            let k = asm.download_stiffness().unwrap();
            (k.values, asm.device_buffers().is_ok())
        };
        let (whole, split) = (assemble(&ctx), assemble(&small));
        assert_eq!(whole.0, split.0, "K in {p:?}");
        assert_eq!((whole.1, split.1), (true, false));

        let amg = Amg::for_model(&k, &data, &AmgOptions::default()).unwrap();
        let solve = |ctx| {
            let pcg = GpuPcg::new(ctx, &k, GpuPreconditioner::Amg(&amg), p).unwrap();
            let mut u = vec![0.0; rhs.len()];
            let stats = pcg.solve(&k, &rhs, &mut u, 1e-8, 1000).unwrap();
            assert!(stats.converged);
            (u, stats.iterations)
        };
        assert!(solve(&ctx) == solve(&small), "solution in {p:?}");

        // in the buffers of the assembler
        let asm = GpuAssembler::with_precision(&small, &data, &plugins, p).unwrap();
        let (buffer, pre) = (asm.stiffness_buffer(), GpuPreconditioner::Amg(&amg));
        let pcg = GpuPcg::sharing(&small, &buffer, &k, pre).unwrap();
        let mut u = vec![0.0; rhs.len()];
        pcg.solve(&k, &rhs, &mut u, 1e-8, 1000).unwrap();
        assert!(u == solve(&ctx).0, "solution with shared K in {p:?}");
    }
}

/// If the assembler and the solver do not fit into the memory together, the matrix of the
/// assembler makes room, and the results are the same.
#[test]
fn assembler_makes_room_for_the_solver() {
    let Some(ctx) = gpu() else { return };
    let (data, k, rhs) = system(16, 8, 8);
    let mut plugins = PluginManager::new();
    plugins.add(elements::ElasticityPlugin).unwrap();
    let amg = Amg::for_model(&k, &data, &AmgOptions::default()).unwrap();
    let solver = |ctx| GpuPcg::new(ctx, &k, GpuPreconditioner::Amg(&amg), Precision::F32);
    let run = |ctx| -> Result<_> {
        let asm = GpuAssembler::new(ctx, &data, &plugins)?;
        let mut results = Vec::new();
        for _ in 0..2 {
            asm.assemble();
            let (k_device, r) = (asm.download_stiffness()?.values, asm.download_residual()?);
            let pcg = solver(ctx)?;
            let mut u = vec![0.0; rhs.len()];
            assert!(pcg.solve(&k, &rhs, &mut u, 1e-8, 1000)?.converged);
            results.push((k_device, r, u));
        }
        Ok((results, asm.freed_bytes(), asm.download_stiffness().is_ok()))
    };
    let (expected, freed, _) = run(&ctx).unwrap();
    assert_eq!(freed, 0);

    let assembler = GpuAssembler::new(&ctx, &data, &plugins).unwrap();
    let (a, s) = (assembler.memory_report(), solver(&ctx).unwrap());
    let a = a.total(prisma::memory::MemSpace::Device);
    assert!(s.device_bytes() < a);
    // for the transfers, 0.5 MiB that wgpu takes for itself, and what the assembler keeps.
    // Well above the least that is enough, which depends on the driver.
    let extra = k.values.len() * 4;
    let limited = |bytes: usize| GpuContext::with_memory_limit(bytes as u64).unwrap();
    let both = assembler.device_bytes() + s.device_bytes();
    let small = a.max(s.device_bytes()) + extra;
    assert!(small < both);
    let ctx = limited(small);
    let (results, freed, kept) = run(&ctx).unwrap();
    if freed == 0 {
        eprintln!("the backend does not tell how much memory is in use");
        return;
    }
    assert!(results == expected);
    assert!(!kept, "K was freed, so there is none to download");

    // K that was not downloaded yet stays, and there is no room for the solver
    let ctx = limited(small);
    let asm = GpuAssembler::new(&ctx, &data, &plugins).unwrap();
    asm.assemble();
    let Err(Error::GpuMemory(message)) = solver(&ctx).map(|_| ()) else {
        panic!("the solver cannot fit");
    };
    assert!(message.contains("The linear solver needs"), "{message}");
    assert_eq!(asm.download_stiffness().unwrap().values, expected[0].0);
    solver(&ctx).unwrap();

    // one of them alone is too large
    let ctx = limited(a / 2);
    let result = GpuAssembler::new(&ctx, &data, &plugins).map(|_| ());
    assert!(matches!(result, Err(Error::GpuMemory(_))));
}

/// With blocks (every dof of a node has the same columns) and, after one entry that breaks
/// them, without: the same solution as on the host.
#[test]
fn matrices_with_and_without_blocks() {
    let Some(ctx) = gpu() else { return };
    let (data, k, rhs) = system(12, 3, 3);
    let mut irregular = k.clone();
    let n = k.nrows() as u32;
    irregular.add_entries(&[(4, n - 1, 0.0), (n - 1, 4, 0.0)]);
    let mut index = Vec::new();
    for k in [&k, &irregular] {
        let mut amg = Amg::for_model(k, &data, &AmgOptions::default()).unwrap();
        let mut u_cpu = vec![0.0; k.nrows()];
        solver::pcg_with(k, &rhs, &mut u_cpu, &mut amg, 1e-10, 500).unwrap();
        for prec in precisions(&ctx) {
            for pre in [GpuPreconditioner::Amg(&amg), GpuPreconditioner::Jacobi] {
                let g = GpuPcg::new(&ctx, k, pre, prec).unwrap();
                let mut u = vec![0.0; k.nrows()];
                g.solve(k, &rhs, &mut u, 1e-9, 20_000).unwrap();
                assert!(rel_diff(&u, &u_cpu) < 1e-7);
                index.push(g.memory_report().items[0].bytes);
            }
        }
    }
    // Jacobi is the last of each half: one column index per 3x3 block of K or per entry
    let (blocks, entries) = (index[index.len() / 2 - 1], index[index.len() - 1]);
    let nnz = k.pattern.nnz();
    assert_eq!(blocks, 4 * (nnz / 9 + k.nrows() / 3 + 1));
    assert_eq!(entries, 4 * (nnz + 2 + k.nrows() + 1));
}

/// A solver in the memory of the assembler's `K`: same result, less memory, and the next
/// assembly is not affected.
#[test]
fn solver_shares_the_stiffness_of_the_assembler() {
    let Some(ctx) = gpu() else { return };
    let (data, k, rhs) = system(12, 3, 3);
    let mut plugins = PluginManager::new();
    plugins.add(elements::ElasticityPlugin).unwrap();
    let amg = Amg::for_model(&k, &data, &AmgOptions::default()).unwrap();
    for prec in precisions(&ctx) {
        let asm = gpu::GpuAssembler::with_precision(&ctx, &data, &plugins, prec).unwrap();
        asm.assemble();
        let before = asm.download_stiffness().unwrap();
        let buffer = asm.stiffness_buffer();
        let own = GpuPcg::new(&ctx, &k, GpuPreconditioner::Amg(&amg), prec).unwrap();
        let shared = GpuPcg::sharing(&ctx, &buffer, &k, GpuPreconditioner::Amg(&amg)).unwrap();
        let (mut u, mut v) = (vec![0.0; k.nrows()], vec![0.0; k.nrows()]);
        own.solve(&k, &rhs, &mut u, 1e-9, 1000).unwrap();
        shared.solve(&k, &rhs, &mut v, 1e-9, 1000).unwrap();
        assert_eq!(u, v);
        let bytes = if prec == Precision::F64 { 8 } else { 4 };
        assert_eq!(
            own.device_bytes() - shared.device_bytes(),
            bytes * k.pattern.nnz()
        );
        asm.assemble();
        assert_eq!(asm.download_stiffness().unwrap().values, before.values);

        // more entries than the assembler has room for: a buffer of its own
        let mut larger = k.clone();
        let n = k.nrows() as u32;
        larger.add_entries(&[(4, n - 1, 0.0), (n - 1, 4, 0.0)]);
        let g = GpuPcg::sharing(&ctx, &buffer, &larger, GpuPreconditioner::Jacobi).unwrap();
        assert!(g.device_bytes() > bytes * larger.pattern.nnz());
        let mut v = vec![0.0; k.nrows()];
        g.solve(&larger, &rhs, &mut v, 1e-9, 20_000).unwrap();
        assert!(rel_diff(&v, &u) < 1e-6);
    }
}

/// The solver uses the assembler's `K` while the memory is full: only the scatter map is
/// freed, and the next assembly has both again.
#[test]
fn shared_stiffness_stays_if_the_memory_is_full() {
    let Some(ctx) = gpu() else { return };
    let (data, k, rhs) = system(16, 8, 8);
    let mut plugins = PluginManager::new();
    plugins.add(elements::ElasticityPlugin).unwrap();
    let amg = Amg::for_model(&k, &data, &AmgOptions::default()).unwrap();
    let run = |ctx: &GpuContext| -> Result<_> {
        let asm = GpuAssembler::new(ctx, &data, &plugins)?;
        let mut results = Vec::new();
        let mut solver_bytes = 0;
        for _ in 0..2 {
            asm.assemble();
            let k_device = asm.download_stiffness()?.values;
            // takes the rest of the memory
            let pre = || GpuPreconditioner::Amg(&amg);
            let other = GpuPcg::new(ctx, &k, pre(), Precision::F32)?;
            let pcg = GpuPcg::sharing(ctx, &asm.stiffness_buffer(), &k, pre())?;
            let mut u = vec![0.0; rhs.len()];
            assert!(pcg.solve(&k, &rhs, &mut u, 1e-8, 1000)?.converged);
            solver_bytes = pcg.device_bytes() + other.device_bytes();
            results.push((k_device, u));
        }
        let bytes = asm.device_bytes() + solver_bytes;
        Ok((results, asm.freed_bytes(), bytes))
    };
    let (expected, freed, both) = run(&ctx).unwrap();
    assert_eq!(freed, 0);
    let map = 4 * data.num_elements() * (8 + 8 * 8);
    // the smallest memory that is enough, in steps smaller than the scatter map
    let (results, freed, _) = (0..64)
        .map(|i| (both + i * map / 4) as u64)
        .find_map(|limit| run(&GpuContext::with_memory_limit(limit).unwrap()).ok())
        .unwrap();
    assert!(results == expected);
    if freed > 0 {
        assert!(
            (map..map + 64).contains(&freed),
            "{freed} bytes, the map has {map}"
        );
    } else {
        eprintln!("the backend does not tell how much memory is in use");
    }
}

/// The direct solver for unsymmetric matrices: a made-up convection in 2-D elasticity, which
/// takes the symmetry, and nearly incompressible. T15 has the largest layers.
#[test]
fn gpu_lu_solves_unsymmetric_systems() {
    use prisma::elements::{Shape, SolidPlugin};
    use prisma::gpu::GpuLu;
    let Some(ctx) = gpu() else { return };
    for (shape, n) in [
        (Shape::Q8, [24, 8, 0]),
        (Shape::T15, [9, 4, 0]),
        (Shape::Q4, [1, 1, 0]),
    ] {
        let (coords, conn) = mesh_gen::box_mesh(shape, n, [3.0, 1.0, 1.0]);
        let mut data = GlobalData::new(2, 2, coords).unwrap();
        let kernel = format!("{}_elastic", shape.name());
        data.add_block("b", shape.num_nodes(), &conn, &[&kernel])
            .unwrap();
        let mut plugins = PluginManager::new();
        plugins
            .add(SolidPlugin::new(shape, prisma::materials::LinearElastic))
            .unwrap();
        plugins.setup(&mut data).unwrap();
        data.field_mut("youngs_modulus").unwrap().fill(2e4);
        data.field_mut("poisson_ratio").unwrap().fill(0.45);
        let mut k = cpu::assemble(&mut data, &plugins).unwrap().0;
        for i in 0..k.nrows() {
            for s in k.pattern.row_ptr[i] as usize..k.pattern.row_ptr[i + 1] as usize {
                let j = k.pattern.col_idx[s] as usize;
                k.values[s] *= 1.0 + 0.2 * (i as f64 - j as f64).signum() * rnd(i + j);
            }
        }
        let exact: Vec<f64> = (0..k.nrows()).map(|i| rnd(i + 7)).collect();
        // with prescribed values, whose rows have another size
        let bc: Vec<_> = (0..data.num_nodes())
            .filter(|&i| data.coords().get(i, 0) < 1e-9)
            .flat_map(|i| [2 * i, 2 * i + 1])
            .map(|d| (d, exact[d]))
            .collect();
        let mut b = vec![0.0; k.nrows()];
        k.spmv(&exact, &mut b);
        solver::apply_dirichlet(&mut k, &mut b, &bc);

        for p in precisions(&ctx) {
            let lu = GpuLu::new(&ctx, &k.pattern, 2, p).unwrap();
            let mut x = vec![0.0; b.len()];
            let st = lu.solve(&k, &b, &mut x, 1e-10, 50).unwrap();
            let error = rel_diff(&x, &exact);
            println!(
                "{shape:?} {p:?}: layers {:?}, {} iterations, {error:.1e}",
                lu.layers(),
                st.iterations
            );
            assert!(st.iterations <= if p == Precision::F64 { 2 } else { 25 });
            assert!(error < 1e-6, "{shape:?} {p:?}: {error:e}");
            // the same object for another matrix
            let mut half = k.clone();
            half.values.iter_mut().for_each(|v| *v *= 2.0);
            lu.solve(&half, &b, &mut x, 1e-10, 50).unwrap();
            x.iter_mut().for_each(|x| *x *= 2.0);
            assert!(rel_diff(&x, &exact) < 1e-6);
            // singular: an error, no wrong solution
            half.values.fill(0.0);
            assert!(lu.solve(&half, &b, &mut x, 1e-10, 50).is_err());
        }
    }
}
