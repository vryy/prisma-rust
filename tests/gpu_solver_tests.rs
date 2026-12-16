//! GPU PCG (Jacobi and SA-AMG preconditioning) against the host solver.
#![allow(clippy::needless_range_loop)]
use prisma::amg::{Amg, AmgOptions, Smoother};
use prisma::gpu::{GpuContext, GpuPcg, GpuPreconditioner, Precision};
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
    data.add_block("beam", 8, &conn, &["hex8_elastic"]).unwrap();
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
