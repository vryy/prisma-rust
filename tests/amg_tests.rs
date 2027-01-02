//! Smoothed-aggregation AMG: kernels, hierarchy invariants and convergence on
//! Hex8 elasticity (host reference assembly) and a scalar Poisson problem.
#![allow(clippy::needless_range_loop)]
use prisma::amg::{self, Amg, AmgOptions, CsrRef, DofBlocks, NearNullspace, Smoother, SpMat};
use prisma::solver::{self, Preconditioner};
use prisma::*;

/// Deterministic pseudo-random numbers in [-1, 1].
fn rnd(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x % 2_000_001) as f64 / 1_000_000.0 - 1.0
}

/// Steel cantilever `[0,10]×[0,1]×[0,1]` under a uniform nodal load in −z,
/// interior nodes perturbed by `distort`·h, assembled on the host.
/// Returns (data, K, rhs = −R, Dirichlet list for x = 0).
fn cantilever(
    nx: usize,
    ny: usize,
    nz: usize,
    distort: f64,
) -> (GlobalData, CsrMatrix, Vec<f64>, Vec<(usize, f64)>) {
    let l = [10.0, 1.0, 1.0];
    let (mut coords, conn) = mesh_gen::box_hex8(nx, ny, nz, l[0], l[1], l[2]);
    let h = [l[0] / nx as f64, l[1] / ny as f64, l[2] / nz as f64];
    for (n, p) in coords.chunks_mut(3).enumerate() {
        if (0..3).all(|c| p[c] > 1e-12 && (p[c] - l[c]).abs() > 1e-12) {
            for c in 0..3 {
                p[c] += distort * h[c] * rnd(3 * n + c);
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
    let w = 7850.0 * 9.81 * 10.0 / data.num_nodes() as f64;
    for n in 0..data.num_nodes() {
        data.field_mut(names::EXTERNAL_FORCE).unwrap().entity_mut(n)[2] = -w;
    }
    let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
    let rhs: Vec<f64> = r.iter().map(|v| -v).collect();
    let mut bc = Vec::new();
    for n in 0..data.num_nodes() {
        if data.coords().get(n, 0) < 1e-12 {
            bc.extend((0..3).map(|c| (data.dof(n, c), 0.0)));
        }
    }
    (data, k, rhs, bc)
}

fn constrained(k: CsrMatrix, rhs: Vec<f64>, bc: &[(usize, f64)]) -> (CsrMatrix, Vec<f64>) {
    let (mut k, mut rhs) = (k, rhs);
    solver::apply_dirichlet(&mut k, &mut rhs, bc);
    (k, rhs)
}

fn rand_sparse(n: usize, m: usize, per_row: usize, salt: usize) -> SpMat {
    let mut ptr = vec![0u32];
    let (mut idx, mut val) = (Vec::new(), Vec::new());
    for i in 0..n {
        let mut cols: Vec<u32> = (0..per_row)
            .map(|t| ((rnd(salt + i * per_row + t) + 1.0) * 0.5 * (m - 1) as f64) as u32)
            .collect();
        cols.sort_unstable();
        cols.dedup();
        for (t, c) in cols.into_iter().enumerate() {
            idx.push(c);
            val.push(rnd(7 * salt + 31 * i + t));
        }
        ptr.push(idx.len() as u32);
    }
    SpMat {
        nrows: n,
        ncols: m,
        ptr,
        idx,
        val,
    }
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

#[test]
fn sparse_kernels_match_dense() {
    let (n, k, m) = (700, 500, 400);
    let a = rand_sparse(n, k, 6, 1);
    let b = rand_sparse(k, m, 5, 2);
    let c = a.view().matmul(b.view());
    let (ad, bd) = (a.view().to_dense(), b.view().to_dense());
    let mut cd = vec![0.0; n * m];
    for i in 0..n {
        for l in 0..k {
            for j in 0..m {
                cd[i * m + j] += ad[i * k + l] * bd[l * m + j];
            }
        }
    }
    assert!(max_abs_diff(&c.view().to_dense(), &cd) < 1e-12);
    let atd = a.view().transpose().view().to_dense();
    for i in 0..n {
        for j in 0..k {
            assert_eq!(ad[i * k + j], atd[j * n + i]);
        }
    }
    let a2 = rand_sparse(n, k, 4, 3);
    let s: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 1e-3).collect();
    let sum = a
        .view()
        .add_scaled(2.0, a2.view(), -0.5, Some(&s))
        .view()
        .to_dense();
    let a2d = a2.view().to_dense();
    for p in 0..n * k {
        assert!((sum[p] - (2.0 * ad[p] - 0.5 * s[p / k] * a2d[p])).abs() < 1e-12);
    }
}

/// The products of the setup against those of plain CSR matrices, also if dofs were
/// eliminated, so that blocks differ in size.
#[test]
fn compact_products_match_csr() {
    use prisma::amg::{CompactMat, Rows, aggregate, compact};
    let (data, k, rhs, bc) = cantilever(14, 4, 4, 0.2);
    let n = k.nrows();
    let fixed = |d: usize| bc.iter().any(|b| b.0 == d) || d % 7 == 3;
    let free: Vec<usize> = (0..n).filter(|&d| !fixed(d)).collect();
    let all: Vec<usize> = (0..n).collect();
    let (k, _) = constrained(k, rhs, &bc);
    for dofs in [all, free] {
        let mut a = SpMat {
            nrows: dofs.len(),
            ncols: dofs.len(),
            ptr: vec![0],
            ..Default::default()
        };
        for &d in &dofs {
            let (columns, values) = CsrRef::from(&k).row(d);
            for (&j, &v) in columns.iter().zip(values) {
                // rows of one node with different columns
                if let Ok(j) = dofs.binary_search(&(j as usize))
                    && (v != 0.0 || d % 2 == 0)
                {
                    a.idx.push(j as u32);
                    a.val.push(v);
                }
            }
            a.ptr.push(a.idx.len() as u32);
        }
        let a = a.view();
        let blocks = DofBlocks::from_dof_nodes(&dofs.iter().map(|d| d / 3).collect::<Vec<_>>());
        let ns = NearNullspace::rigid_body_modes(&data.coords().data, 3).restrict(&dofs);
        let (ptr, idx, w) = aggregate::strength_graph(a, &blocks, 0.0);
        let (agg, count) = aggregate::standard_aggregation(&ptr, &idx, &w);
        let (pt, _, coarse) =
            aggregate::tentative_prolongator(&blocks, &agg, count, &ns.data, ns.k);
        let dinv: Vec<f64> = a.diagonal().iter().map(|d| 1.0 / d).collect();

        let compact_a = CompactMat::<f64>::from_rows(a, &blocks);
        assert_eq!(compact_a.to_dense(), a.to_dense());
        let tentative = CompactMat::from_rows(pt.view(), &blocks);
        let p = compact::smoothed_prolongator(a, &tentative, 0.6, &dinv, &blocks);
        let exact = a.matmul(pt.view());
        let exact = (pt.view()).add_scaled(1.0, exact.view(), -0.6, Some(&dinv));
        let exact = exact.view().to_dense();
        assert!(max_abs_diff(&p.to_dense(), &exact) < 1e-6 * max_abs(&exact));

        let r = compact::transpose(&p, &blocks, &coarse);
        let (pd, rd, nc) = (p.to_dense(), r.to_dense(), pt.ncols);
        assert!((0..pd.len()).all(|s| pd[s] == rd[s % nc * dofs.len() + s / nc]));

        // with the rounded P, so the difference is round-off in f64
        let mut full = SpMat {
            nrows: dofs.len(),
            ncols: nc,
            ptr: vec![0],
            ..Default::default()
        };
        let rows = &p;
        for i in 0..dofs.len() {
            let (columns, values) = rows.row(i);
            full.idx.extend(columns);
            full.val.extend(values.iter().map(|&v| f64::from(v)));
            full.ptr.push(full.idx.len() as u32);
        }
        let exact = a.matmul(full.view());
        let exact = full.view().transpose().view().matmul(exact.view());
        let exact = exact.view().to_dense();
        for compact in [false, true] {
            let mut laps = 0;
            let mut lap = |_| laps += 1;
            let ac = match compact {
                false => compact::galerkin(a, &p, &r, &blocks, &coarse, &mut lap),
                true => compact::galerkin(&compact_a, &p, &r, &blocks, &coarse, &mut lap),
            };
            assert!(laps > 2, "in portions");
            assert!(max_abs_diff(&ac.to_dense(), &exact) < 1e-13 * max_abs(&exact));
        }
    }
}

#[test]
fn rigid_body_modes_are_in_kernel_of_k() {
    let (data, k, _, _) = cantilever(6, 3, 4, 0.25);
    let ns = NearNullspace::rigid_body_modes(&data.coords().data, 3);
    let n = k.nrows();
    let kmax = max_abs(&k.values);
    let mut y = vec![0.0; n];
    for j in 0..6 {
        let v: Vec<f64> = (0..n).map(|d| ns.data[d * 6 + j]).collect();
        k.spmv(&v, &mut y);
        assert!(
            max_abs(&y) < 1e-12 * kmax,
            "rigid mode {j} not in kernel of K"
        );
    }
}

#[test]
fn tentative_prolongator_interpolates_nullspace() {
    let (data, k, _, _) = cantilever(8, 4, 4, 0.2);
    let ns = NearNullspace::rigid_body_modes(&data.coords().data, 3);
    let blocks = DofBlocks::uniform(k.nrows(), 3);
    let (p, i, w) = amg::aggregate::strength_graph(CsrRef::from(&k), &blocks, 0.0);
    let (agg, nagg) = amg::aggregate::standard_aggregation(&p, &i, &w);
    assert!(
        agg.iter().all(|&a| (a as usize) < nagg),
        "every connected node is aggregated"
    );
    let (pt, bc, cb) = amg::aggregate::tentative_prolongator(&blocks, &agg, nagg, &ns.data, 6);
    assert_eq!(cb.ndofs(), pt.ncols);
    for j in 0..6 {
        let c: Vec<f64> = (0..pt.ncols).map(|r| bc[r * 6 + j]).collect();
        let mut y = vec![0.0; pt.nrows];
        pt.view().spmv(&c, &mut y);
        let b: Vec<f64> = (0..pt.nrows).map(|d| ns.data[d * 6 + j]).collect();
        assert!(max_abs_diff(&y, &b) < 1e-12, "P_tent B_c != B for mode {j}");
    }
    let ptp = pt
        .view()
        .transpose()
        .view()
        .matmul(pt.view())
        .view()
        .to_dense();
    for r in 0..pt.ncols {
        for c in 0..pt.ncols {
            let e = if r == c { 1.0 } else { 0.0 };
            assert!(
                (ptp[r * pt.ncols + c] - e).abs() < 1e-12,
                "P_tent columns not orthonormal"
            );
        }
    }
}

#[test]
fn vcycle_is_symmetric_positive_definite() {
    let (data, k, rhs, bc) = cantilever(20, 4, 4, 0.2);
    let (k, _) = constrained(k, rhs, &bc);
    for sm in [
        Smoother::default(),
        Smoother::Jacobi,
        Smoother::SymGaussSeidel,
    ] {
        let opts = AmgOptions {
            smoother: sm,
            max_coarse: 50,
            ..Default::default()
        };
        let mut m = Amg::for_model(&k, &data, &opts).unwrap();
        assert!(m.num_levels() >= 2);
        let n = k.nrows();
        let x: Vec<f64> = (0..n).map(rnd).collect();
        let y: Vec<f64> = (0..n).map(|i| rnd(i + n)).collect();
        let (mut mx, mut my) = (vec![0.0; n], vec![0.0; n]);
        m.apply(&x, &mut mx);
        m.apply(&y, &mut my);
        let (a1, a2) = (amg::sparse::dot(&y, &mx), amg::sparse::dot(&x, &my));
        assert!(
            (a1 - a2).abs() < 1e-10 * a1.abs().max(a2.abs()),
            "{sm:?}: yᵀMx {a1} vs xᵀMy {a2}"
        );
        assert!(amg::sparse::dot(&x, &mx) > 0.0);
    }
}

#[test]
fn amg_matches_jacobi_and_iterations_are_mesh_independent() {
    let mut its = Vec::new();
    for (nx, ny) in [(20, 2), (40, 4), (80, 8)] {
        let (data, k, rhs, bc) = cantilever(nx, ny, ny, 0.0);
        let (k, rhs) = constrained(k, rhs, &bc);
        let mut u_amg = vec![0.0; k.nrows()];
        let s = solver::amg_pcg(&k, &data, &rhs, &mut u_amg, 1e-10, 200).unwrap();
        let mut u_jac = vec![0.0; k.nrows()];
        let sj = solver::pcg(&k, &rhs, &mut u_jac, 1e-10, 20_000).unwrap();
        eprintln!(
            "{nx}x{ny}x{ny}: AMG {} its, Jacobi {} its",
            s.iterations, sj.iterations
        );
        assert!(max_abs_diff(&u_amg, &u_jac) < 1e-7 * max_abs(&u_jac));
        its.push((s.iterations, sj.iterations));
    }
    assert!(its.iter().all(|&(a, _)| a <= 30), "AMG iterations {its:?}");
    let (a, j) = its[its.len() - 1];
    assert!(a * 10 < j, "finest mesh: AMG {a} vs Jacobi {j} iterations");
}

#[test]
fn eliminated_system_gives_same_solution() {
    let (data, k, rhs, bc) = cantilever(30, 4, 4, 0.1);
    // reduced system: remove constrained dofs
    let n = k.nrows();
    let mut fixed = vec![false; n];
    bc.iter().for_each(|&(d, _)| fixed[d] = true);
    let free: Vec<usize> = (0..n).filter(|&d| !fixed[d]).collect();
    let mut map = vec![u32::MAX; n];
    free.iter()
        .enumerate()
        .for_each(|(r, &d)| map[d] = r as u32);
    let mut red = SpMat {
        nrows: free.len(),
        ncols: free.len(),
        ptr: vec![0],
        ..Default::default()
    };
    for &d in &free {
        for s in k.pattern.row_ptr[d] as usize..k.pattern.row_ptr[d + 1] as usize {
            let m = map[k.pattern.col_idx[s] as usize];
            if m != u32::MAX {
                red.idx.push(m);
                red.val.push(k.values[s]);
            }
        }
        red.ptr.push(red.idx.len() as u32);
    }
    let rhs_red: Vec<f64> = free.iter().map(|&d| rhs[d]).collect();
    let ns = NearNullspace::rigid_body_modes(&data.coords().data, 3).restrict(&free);
    let blocks = DofBlocks::from_dof_nodes(&free.iter().map(|d| d / 3).collect::<Vec<_>>());
    let mut m = Amg::new(&red, &blocks, &ns, &AmgOptions::default()).unwrap();
    let mut u1 = vec![0.0; free.len()];
    let s1 = solver::pcg_with(&red, &rhs_red, &mut u1, &mut m, 1e-10, 200).unwrap();

    let (kc, rhs_c) = constrained(k, rhs, &bc);
    let mut u2 = vec![0.0; n];
    let s2 = solver::amg_pcg(&kc, &data, &rhs_c, &mut u2, 1e-10, 200).unwrap();
    assert!(
        s2.iterations <= s1.iterations + 3,
        "{} vs {}",
        s2.iterations,
        s1.iterations
    );
    let umax = max_abs(&u1);
    for (r, &d) in free.iter().enumerate() {
        assert!((u1[r] - u2[d]).abs() < 1e-8 * umax);
    }
}

fn poisson3d(n: usize) -> (SpMat, Vec<f64>) {
    let id = |i: usize, j: usize, k: usize| (i + n * (j + n * k)) as u32;
    let mut m = SpMat {
        nrows: n * n * n,
        ncols: n * n * n,
        ptr: vec![0],
        ..Default::default()
    };
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let mut row = vec![(id(i, j, k), 6.0)];
                if i > 0 {
                    row.push((id(i - 1, j, k), -1.0));
                }
                if i + 1 < n {
                    row.push((id(i + 1, j, k), -1.0));
                }
                if j > 0 {
                    row.push((id(i, j - 1, k), -1.0));
                }
                if j + 1 < n {
                    row.push((id(i, j + 1, k), -1.0));
                }
                if k > 0 {
                    row.push((id(i, j, k - 1), -1.0));
                }
                if k + 1 < n {
                    row.push((id(i, j, k + 1), -1.0));
                }
                row.sort_by_key(|x| x.0);
                for (c, v) in row {
                    m.idx.push(c);
                    m.val.push(v);
                }
                m.ptr.push(m.idx.len() as u32);
            }
        }
    }
    let nn = n * n * n;
    (m, vec![1.0; nn])
}

#[test]
fn poisson_scalar_problem() {
    let mut its = Vec::new();
    for n in [16, 32, 48] {
        let (a, b) = poisson3d(n);
        let ns = NearNullspace::constant(a.nrows, 1);
        let mut m = Amg::new(
            &a,
            &DofBlocks::uniform(a.nrows, 1),
            &ns,
            &AmgOptions::default(),
        )
        .unwrap();
        let mut x = vec![0.0; a.nrows];
        its.push(
            solver::pcg_with(&a, &b, &mut x, &mut m, 1e-8, 200)
                .unwrap()
                .iterations,
        );
    }
    eprintln!("Poisson AMG-PCG iterations: {its:?}");
    assert!(its.iter().all(|&i| i <= 20), "{its:?}");
}

#[test]
fn solve_is_bit_identical_across_thread_counts() {
    let (data, k, rhs, bc) = cantilever(24, 4, 4, 0.2);
    let (k, rhs) = constrained(k, rhs, &bc);
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut u = vec![0.0; k.nrows()];
                solver::amg_pcg(&k, &data, &rhs, &mut u, 1e-10, 200).unwrap();
                u
            })
    };
    let (u1, u3) = (run(1), run(3));
    assert!(u1.iter().zip(&u3).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn rejects_bad_input() {
    let (a, _) = poisson3d(4);
    let ns = NearNullspace::constant(a.nrows, 1);
    assert!(
        Amg::new(
            &a,
            &DofBlocks::uniform(a.nrows - 1, 1),
            &ns,
            &AmgOptions::default()
        )
        .is_err()
    );
    let mut neg = a.clone();
    for s in neg.ptr[3] as usize..neg.ptr[4] as usize {
        if neg.idx[s] == 3 {
            neg.val[s] = -1.0;
        }
    }
    let e = Amg::new(
        &neg,
        &DofBlocks::uniform(a.nrows, 1),
        &ns,
        &AmgOptions::default(),
    );
    assert!(matches!(e, Err(Error::Solver(m)) if m.contains("diagonal[3]")));
}

#[test]
fn small_system_is_solved_directly() {
    let (a, b) = poisson3d(5);
    let ns = NearNullspace::constant(a.nrows, 1);
    let mut m = Amg::new(
        &a,
        &DofBlocks::uniform(a.nrows, 1),
        &ns,
        &AmgOptions::default(),
    )
    .unwrap();
    assert_eq!(m.num_levels(), 1);
    let mut x = vec![0.0; a.nrows];
    let s = solver::pcg_with(&a, &b, &mut x, &mut m, 1e-12, 10).unwrap();
    assert!(s.iterations <= 2);
}

#[test]
fn memory_report_lists_every_level() {
    let (data, k, rhs, bc) = cantilever(40, 4, 4, 0.0);
    let (k, _) = constrained(k, rhs, &bc);
    let m = Amg::for_model(
        &k,
        &data,
        &AmgOptions {
            max_coarse: 100,
            ..Default::default()
        },
    )
    .unwrap();
    let rep = m.memory_report();
    let nl = m.num_levels();
    assert!(nl >= 3);
    // per non-coarsest level: P/R and D⁻¹ (+ A for owned levels); coarsest A and its
    // factor; work vectors
    assert_eq!(rep.items.len(), 2 * (nl - 1) + (nl - 2) + 3);
    assert_eq!(rep.total(memory::MemSpace::Host), m.memory_bytes());
    assert!(m.report().contains("operator complexity"));
}
