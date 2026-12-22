use prisma::*;
use prisma::cpu;

/// Deterministic pseudo-random numbers for mesh distortion.
fn rnd(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x % 2_000_001) as f64 / 1_000_000.0 - 1.0
}

#[test]
fn cpu_patch_test() {
    // 1. Setup mesh and model
    let (nx, ny, nz) = (4, 3, 3);
    let (lx, ly, lz) = (2.0, 1.0, 1.0);
    let (mut coords, conn) = mesh_gen::box_hex8(nx, ny, nz, lx, ly, lz);
    let h = [lx / nx as f64, ly / ny as f64, lz / nz as f64];
    let l = [lx, ly, lz];

    // Distort the mesh (interior nodes)
    let mut boundary = Vec::new();
    for (n, p) in coords.chunks_mut(3).enumerate() {
        let on_b = (0..3).any(|c| p[c].abs() < 1e-12 || (p[c] - l[c]).abs() < 1e-12);
        boundary.push(on_b);
        if !on_b {
            for c in 0..3 {
                p[c] += 0.2 * h[c] * rnd(3 * n + c);
            }
        }
    }

    let mut data = GlobalData::new(3, 3, coords).unwrap();
    data.add_block("solid", 8, &conn, &["hex8_elastic", "von_mises"]).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(elements::ElasticityPlugin).unwrap().add(plugins::VonMisesPlugin).unwrap();
    plugins.setup(&mut data).unwrap();

    // 2. Define exact linear displacement field
    // u = A * x + b
    let a = [
        [1e-3, 2e-4, -3e-4],
        [5e-4, -2e-3, 1e-4],
        [-1e-4, 3e-4, 1.5e-3],
    ];
    let exact = |x: &[f64]| -> [f64; 3] {
        [0, 1, 2].map(|i| (0..3).map(|j| a[i][j] * x[j]).sum::<f64>() + 1e-3)
    };

    // 3. Set material properties
    let (em, nu) = (1000.0, 0.3);
    data.field_mut("youngs_modulus").unwrap().fill(em);
    data.field_mut("poisson_ratio").unwrap().fill(nu);

    // 4. Assemble K and R on CPU
    let (mut k, mut rhs) = cpu::assemble(&mut data, &plugins).unwrap();

    // The residual R from assembly is R = f_int - f_ext.
    // Since we are starting from zero displacement, f_int(0) = 0.
    // So R = 0 - f_ext = -f_ext.
    // We want to solve K u = f_ext, which is K u = -R.
    for r in rhs.iter_mut() {
        *r = -*r;
    }

    let mut bc = Vec::new();
    for n in 0..data.num_nodes() {
        if boundary[n] {
            let ue = exact(data.coords().entity(n));
            for c in 0..3 {
                bc.push((data.dof(n, c), ue[c]));
            }
        }
    }

    solver::apply_dirichlet(&mut k, &mut rhs, &bc);

    // 5. Solve
    let mut du = vec![0.0; data.num_dofs()];
    let st = solver::pcg(&k, &rhs, &mut du, 1e-12, 5000).unwrap();
    eprintln!("CPU PCG: {} its, rel res {:.1e}", st.iterations, st.rel_residual);

    // 6. Check displacement error
    data.field_mut(names::DISPLACEMENT).unwrap().data.copy_from_slice(&du);

    let umax = 3e-3;
    for n in 0..data.num_nodes() {
        let ue = exact(data.coords().entity(n));
        for c in 0..3 {
            let err = (data.field(names::DISPLACEMENT).unwrap().get(n, c) - ue[c]).abs();
            assert!(err < 1e-4 * umax, "node {n} comp {c}: err {err:e}", n=n, c=c, err=err);
        }
    }

    // 7. Re-assemble at the solution: interior residual ~ 0, stress uniform
    // Re-assemble K and R with the new displacement
    let (_, r_new) = cpu::assemble(&mut data, &plugins).unwrap();

    // Run post-processing (stress)
    cpu::run_stage(&mut data, &plugins, kernel::Stage::PostProcess).unwrap();

    let r_int_max = (0..data.num_nodes())
        .filter(|&n| !boundary[n])
        .flat_map(|n| (0..3).map(move |c| (n, c)))
        .fold(0.0f64, |m, (n, c)| m.max(r_new[data.dof(n, c)].abs()));

    let r_scale = r_new.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    eprintln!("interior |R| {r_int_max:.2e} vs boundary reactions {r_scale:.2e}");
    assert!(r_int_max < 1e-3 * r_scale);

    // Check stress uniformity
    let lam = em * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = em / (2.0 * (1.0 + nu));
    let tr = a[0][0] + a[1][1] + a[2][2];
    let sig = |i: usize, j: usize| mu * (a[i][j] + a[j][i]) + if i == j { lam * tr } else { 0.0 };
    let s_exact = [
        sig(0, 0),
        sig(1, 1),
        sig(2, 2),
        sig(0, 1),
        sig(1, 2),
        sig(0, 2),
    ];
    let smax = s_exact.iter().fold(0.0f64, |m, v| m.max(v.abs()));

    for e in 0..data.num_elements() {
        for c in 0..6 {
            let err = (data.field("stress").unwrap().get(e, c) - s_exact[c]).abs();
            assert!(err < 1e-3 * smax, "elem {e} stress {c}: err {err:e}", e=e, c=c, err=err);
        }
    }
}

/// Finite strain patch test: with the boundary of a distorted mesh on a large
/// affine deformation `x -> F x` (stretch, shear and rotation), Newton's method
/// must bring perturbed interior nodes back onto it, with uniform stress.
#[test]
fn finite_strain_patch_test() {
    use prisma::elements::Hex8Plugin;
    use prisma::gpu::{GpuAssembler, GpuContext, Precision};
    use prisma::materials::NeoHookean;

    let f = [[1.3, 0.4, 0.0], [-0.3, 0.9, 0.2], [0.1, 0.0, 1.1]];
    let (em, nu) = (1000.0, 0.3);
    let (n, h) = (4, 0.25);
    let (mut coords, conn) = mesh_gen::box_hex8(n, n, n, 1.0, 1.0, 1.0);
    let mut boundary = Vec::new();
    for (a, p) in coords.chunks_mut(3).enumerate() {
        let on_b = p.iter().any(|&x| x < 1e-12 || x > 1.0 - 1e-12);
        boundary.push(on_b);
        if !on_b {
            for c in 0..3 {
                p[c] += 0.2 * h * rnd(3 * a + c);
            }
        }
    }

    // Exact Cauchy stress, sigma = (mu (F F^T - I) + lam ln J I) / J
    let lam = em * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = em / (2.0 * (1.0 + nu));
    let j = (0..3)
        .map(|i| {
            let (k, l) = ((i + 1) % 3, (i + 2) % 3);
            f[0][i] * (f[1][k] * f[2][l] - f[1][l] * f[2][k])
        })
        .sum::<f64>();
    let cauchy: [[f64; 3]; 3] = [0, 1, 2].map(|i| {
        [0, 1, 2].map(|k| {
            let b: f64 = (0..3).map(|l| f[i][l] * f[k][l]).sum();
            (mu * b + if i == k { lam * j.ln() - mu } else { 0.0 }) / j
        })
    });

    let ctx = GpuContext::new()
        .map_err(|e| eprintln!("skipping the GPU part: {e}"))
        .ok();
    // None = host assembler; tolerance relative to the size of the patch
    let mut runs = vec![(None, 1e-10)];
    if let Some(ctx) = &ctx {
        runs.push((Some(Precision::F32), 1e-5));
        if ctx.supports_f64() {
            runs.push((Some(Precision::F64), 1e-10));
        }
    }

    for (device, tol) in runs {
        for total in [true, false] {
            let plugin = if total {
                Hex8Plugin::with_kinematics(TotalLagrangian, NeoHookean::Material)
            } else {
                Hex8Plugin::with_kinematics(UpdatedLagrangian, NeoHookean::Spatial)
            }
            .unwrap();
            let name = plugin.name().to_string();
            let mut data = GlobalData::new(3, 3, coords.clone()).unwrap();
            data.add_block("solid", 8, &conn, &[&name]).unwrap();
            let mut plugins = PluginManager::new();
            plugins.add(plugin).unwrap();
            plugins.setup(&mut data).unwrap();
            data.field_mut("youngs_modulus").unwrap().fill(em);
            data.field_mut("poisson_ratio").unwrap().fill(nu);

            let exact: Vec<f64> = coords
                .chunks(3)
                .flat_map(|x| {
                    [0, 1, 2].map(|i| (0..3).map(|k| f[i][k] * x[k]).sum::<f64>() - x[i])
                })
                .collect();
            let fixed: Vec<(usize, f64)> = (0..exact.len())
                .filter(|d| boundary[d / 3])
                .map(|d| (d, 0.0))
                .collect();
            let mut u = exact.clone();
            for d in (0..u.len()).filter(|d| !boundary[d / 3]) {
                u[d] += 0.1 * h * rnd(d + 1000);
            }
            data.field_mut(names::DISPLACEMENT).unwrap().data = u;

            let asm = device.map(|p| {
                GpuAssembler::with_precision(ctx.as_ref().unwrap(), &data, &plugins, p).unwrap()
            });
            let assemble = |data: &mut GlobalData| match &asm {
                None => cpu::assemble(data, &plugins).unwrap(),
                Some(asm) => {
                    asm.upload_field(data, names::DISPLACEMENT).unwrap();
                    asm.assemble();
                    asm.download_field(data, "stress").unwrap();
                    (
                        asm.download_stiffness().unwrap(),
                        asm.download_residual().unwrap(),
                    )
                }
            };

            let mut its = 0;
            loop {
                let (mut k, r) = assemble(&mut data);
                let mut rhs: Vec<f64> = r.iter().map(|v| -v).collect();
                solver::apply_dirichlet(&mut k, &mut rhs, &fixed);
                let mut du = vec![0.0; rhs.len()];
                solver::pcg(&k, &rhs, &mut du, 1e-10, 5000).unwrap();
                let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
                u.iter_mut().zip(&du).for_each(|(u, d)| *u += d);
                its += 1;
                if du.iter().all(|d| d.abs() < tol) {
                    break;
                }
                assert!(its < 12, "{name} {device:?}: Newton did not converge");
            }
            assert!(its > 2, "{name}: the perturbation should need iterations");

            let u = &data.field(names::DISPLACEMENT).unwrap().data;
            let err = u
                .iter()
                .zip(&exact)
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            eprintln!("{name} {device:?}: {its} Newton iterations, |u - u_exact| {err:.1e}");
            assert!(err < tol, "{name} {device:?}: {err:e}");

            // interior equilibrium and uniform stress at the solution
            let (_, r) = assemble(&mut data);
            let max = |inside: bool| {
                (0..r.len())
                    .filter(|d| boundary[d / 3] != inside)
                    .fold(0.0f64, |m, d| m.max(r[d].abs()))
            };
            assert!(max(true) < 10.0 * tol * max(false), "{:e}", max(true));

            let s = data.field("stress").unwrap();
            for e in 0..data.num_elements() {
                let v = s.entity(e);
                let s = [[v[0], v[3], v[5]], [v[3], v[1], v[4]], [v[5], v[4], v[2]]];
                for i in 0..3 {
                    for k in 0..3 {
                        // Cauchy stress, from sigma = F S F^T / J for the total form
                        let mut sig = s[i][k];
                        if total {
                            sig = 0.0;
                            for m in 0..3 {
                                for n in 0..3 {
                                    sig += f[i][m] * s[m][n] * f[k][n] / j;
                                }
                            }
                        }
                        let d = (sig - cauchy[i][k]).abs();
                        assert!(d < 10.0 * tol * em, "{name} elem {e}: {d:e}");
                    }
                }
            }
        }
    }
}
