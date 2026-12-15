#![allow(clippy::needless_range_loop)]
use prisma::gpu::{GpuAssembler, GpuContext};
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

/// Deterministic pseudo-random numbers in [-1, 1].
fn rnd(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x % 2_000_001) as f64 / 1_000_000.0 - 1.0
}

/// Distorted box mesh: interior nodes moved by up to 20 % of a cell.
fn model(nx: usize, ny: usize, nz: usize) -> (GlobalData, PluginManager, Vec<bool>) {
    let (lx, ly, lz) = (2.0, 1.0, 1.0);
    let (mut coords, conn) = mesh_gen::box_hex8(nx, ny, nz, lx, ly, lz);
    let h = [lx / nx as f64, ly / ny as f64, lz / nz as f64];
    let l = [lx, ly, lz];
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
    data.add_block("solid", 8, &conn, &["hex8_elastic", "von_mises"])
        .unwrap();
    let mut plugins = PluginManager::new();
    plugins
        .add(elements::ElasticityPlugin)
        .unwrap()
        .add(plugins::VonMisesPlugin)
        .unwrap();
    plugins.setup(&mut data).unwrap();
    (data, plugins, boundary)
}

#[test]
fn coloring_has_no_conflicts() {
    let (data, _, _) = model(6, 5, 4);
    let plan = coloring::ColorPlan::build(&data);
    assert_eq!(plan.elems.len(), data.num_elements());
    for r in &plan.per_block[0] {
        let mut seen = vec![false; data.num_nodes()];
        for &e in &plan.elems[r.clone()] {
            for &n in data.element_nodes(e as usize) {
                assert!(!seen[n as usize], "node shared within a color");
                seen[n as usize] = true;
            }
        }
    }
    assert_eq!(
        plan.num_colors(0),
        8,
        "structured hex mesh should need 8 colors"
    );
}

#[test]
fn field_registry_extension_and_conflicts() {
    let (mut data, _, _) = model(2, 2, 2);
    // a plugin may share an existing field with the same layout ...
    data.register_field(FieldSpec::element("stress", 6))
        .unwrap();
    // ... but not redefine it
    assert!(
        data.register_field(FieldSpec::element("stress", 3))
            .is_err()
    );
    assert!(data.register_field(FieldSpec::node("bad-name", 1)).is_err());
    let id = data
        .register_field(FieldSpec::node("temperature", 1).with_default(293.0))
        .unwrap();
    assert_eq!(data.fields.by_id(id).data.len(), data.num_nodes());
    assert!(data.fields.by_id(id).data.iter().all(|&t| t == 293.0));
}

#[test]
fn gpu_matches_cpu_assembly() {
    let Some(ctx) = gpu() else { return };
    compare_gpu_cpu(&ctx, gpu::Precision::F32, 1e-5);
}

#[test]
fn gpu_matches_cpu_assembly_f64() {
    let Some(ctx) = gpu() else { return };
    if !ctx.supports_f64() {
        eprintln!("skipping: no SHADER_F64");
        return;
    }
    compare_gpu_cpu(&ctx, gpu::Precision::F64, 1e-12);
}

fn compare_gpu_cpu(ctx: &GpuContext, precision: gpu::Precision, tol: f64) {
    let (mut data, plugins, _) = model(5, 4, 3);
    // heterogeneous material and a non-trivial displacement / load state
    for e in 0..data.num_elements() {
        data.field_mut("youngs_modulus")
            .unwrap()
            .set(e, 0, 200.0 + 50.0 * rnd(e));
        data.field_mut("poisson_ratio")
            .unwrap()
            .set(e, 0, 0.25 + 0.1 * rnd(e + 7));
    }
    for v in data
        .field_mut(names::DISPLACEMENT)
        .unwrap()
        .data
        .iter_mut()
        .enumerate()
    {
        *v.1 = 1e-3 * rnd(v.0 + 1000);
    }
    for v in data
        .field_mut(names::EXTERNAL_FORCE)
        .unwrap()
        .data
        .iter_mut()
        .enumerate()
    {
        *v.1 = 0.1 * rnd(v.0 + 5000);
    }

    let asm = GpuAssembler::with_precision(ctx, &data, &plugins, precision).unwrap();
    asm.assemble();
    let kg = asm.download_stiffness().unwrap();
    let rg = asm.download_residual().unwrap();
    let mut gdata = data.clone();
    asm.download_field(&mut gdata, "stress").unwrap();

    let (kc, rc) = cpu::assemble(&mut data, &plugins).unwrap();

    let kmax = kc.values.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let kerr = kg
        .values
        .iter()
        .zip(&kc.values)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    let rmax = rc.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let rerr = rg
        .iter()
        .zip(&rc)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    let s_c = &data.field("stress").unwrap().data;
    let s_g = &gdata.field("stress").unwrap().data;
    let smax = s_c.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let serr = s_g
        .iter()
        .zip(s_c)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!(
        "{precision:?}: rel err K {:.2e}  R {:.2e}  stress {:.2e}",
        kerr / kmax,
        rerr / rmax,
        serr / smax
    );
    assert!(kerr / kmax < tol);
    assert!(rerr / rmax < tol);
    assert!(serr / smax < tol);

    // symmetry of the assembled GPU stiffness
    let p = kg.pattern.clone();
    for i in 0..p.nrows {
        for s in p.row_ptr[i] as usize..p.row_ptr[i + 1] as usize {
            let j = p.col_idx[s] as usize;
            assert!((kg.values[s] - kg.get(j, i)).abs() <= tol * kmax);
        }
    }

    // post-processing stage on GPU vs CPU
    asm.run_stage(Stage::PostProcess);
    asm.download_field(&mut gdata, "von_mises").unwrap();
    cpu::run_stage(&mut data, &plugins, Stage::PostProcess).unwrap();
    for (a, b) in gdata
        .field("von_mises")
        .unwrap()
        .data
        .iter()
        .zip(&data.field("von_mises").unwrap().data)
    {
        assert!((a - b).abs() <= 10.0 * tol * b.abs().max(1e-6));
    }
}

/// Displacement patch test: any linear field must be reproduced exactly on a
/// distorted mesh, with uniform stress and zero interior residual.
#[test]
fn gpu_patch_test() {
    let Some(ctx) = gpu() else { return };
    let (mut data, plugins, boundary) = model(4, 3, 3);
    let (em, nu) = (1000.0, 0.3);
    data.field_mut("youngs_modulus").unwrap().fill(em);
    data.field_mut("poisson_ratio").unwrap().fill(nu);
    let a = [
        [1e-3, 2e-4, -3e-4],
        [5e-4, -2e-3, 1e-4],
        [-1e-4, 3e-4, 1.5e-3],
    ];
    let exact = |x: &[f64]| -> [f64; 3] {
        [0, 1, 2].map(|i| (0..3).map(|j| a[i][j] * x[j]).sum::<f64>() + 1e-3)
    };

    let asm = GpuAssembler::new(&ctx, &data, &plugins).unwrap();
    asm.assemble();
    let mut k = asm.download_stiffness().unwrap();
    let mut rhs: Vec<f64> = asm
        .download_residual()
        .unwrap()
        .iter()
        .map(|r| -r)
        .collect();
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
    let mut du = vec![0.0; data.num_dofs()];
    let st = solver::pcg(&k, &rhs, &mut du, 1e-12, 5000).unwrap();
    eprintln!(
        "PCG: {} its, rel res {:.1e}",
        st.iterations, st.rel_residual
    );
    data.field_mut(names::DISPLACEMENT)
        .unwrap()
        .data
        .copy_from_slice(&du);

    let umax = 3e-3;
    for n in 0..data.num_nodes() {
        let ue = exact(data.coords().entity(n));
        for c in 0..3 {
            let err = (data.field(names::DISPLACEMENT).unwrap().get(n, c) - ue[c]).abs();
            assert!(err < 1e-4 * umax, "node {n} comp {c}: err {err:e}");
        }
    }

    // re-assemble at the solution: interior residual ~ 0, stress uniform
    asm.upload_field(&data, names::DISPLACEMENT).unwrap();
    asm.assemble();
    asm.run_stage(Stage::PostProcess);
    let r = asm.download_residual().unwrap();
    asm.download_field(&mut data, "stress").unwrap();
    asm.download_field(&mut data, "von_mises").unwrap();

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
            assert!(err < 1e-3 * smax, "elem {e} stress {c}: err {err:e}");
        }
    }
    let rint = (0..data.num_nodes())
        .filter(|&n| !boundary[n])
        .flat_map(|n| (0..3).map(move |c| (n, c)))
        .fold(0.0f64, |m, (n, c)| m.max(r[data.dof(n, c)].abs()));
    let rscale = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    eprintln!("interior |R| {rint:.2e} vs boundary reactions {rscale:.2e}");
    assert!(rint < 1e-3 * rscale);
}

/// Splitting the mesh into several blocks must not change the result.
#[test]
fn gpu_multi_block_equals_single_block() {
    let Some(ctx) = gpu() else { return };
    let (coords, conn) = mesh_gen::box_hex8(6, 3, 2, 3.0, 1.0, 1.0);
    let build = |split: usize| {
        let mut d = GlobalData::new(3, 3, coords.clone()).unwrap();
        let cut = split * 8;
        if cut > 0 {
            d.add_block("a", 8, &conn[..cut], &["hex8_elastic"])
                .unwrap();
        }
        d.add_block("b", 8, &conn[cut..], &["hex8_elastic"])
            .unwrap();
        let mut p = PluginManager::new();
        p.add(elements::ElasticityPlugin).unwrap();
        p.setup(&mut d).unwrap();
        (d, p)
    };
    let (d1, p1) = build(0);
    let (d2, p2) = build(13);
    assert_eq!(d2.blocks.len(), 2);
    let a1 = GpuAssembler::new(&ctx, &d1, &p1).unwrap();
    let a2 = GpuAssembler::new(&ctx, &d2, &p2).unwrap();
    a1.assemble();
    a2.assemble();
    let (k1, k2) = (
        a1.download_stiffness().unwrap(),
        a2.download_stiffness().unwrap(),
    );
    let kmax = k1.values.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let err = k1
        .values
        .iter()
        .zip(&k2.values)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(err < 1e-6 * kmax, "rel err {}", err / kmax);
}

#[test]
fn memory_report_matches_layout() {
    let Some(ctx) = gpu() else { return };
    let (data, plugins, _) = model(3, 2, 2);
    for (prec, pb) in [(gpu::Precision::F32, 4usize), (gpu::Precision::F64, 8)] {
        if prec == gpu::Precision::F64 && !ctx.supports_f64() {
            continue;
        }
        let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, prec).unwrap();
        let rep = asm.memory_report();
        let get = |n: &str| rep.items.iter().find(|i| i.name == n).unwrap().bytes;
        let nnz = asm.pattern().nnz();
        assert_eq!(get("K values"), nnz * pb);
        assert_eq!(get("residual R"), data.num_dofs() * pb);
        assert_eq!(get("scatter map"), data.num_elements() * 24 * 24 * 4);
        let fields: usize = data.fields.iter().map(|(_, f)| f.data.len() * pb).sum();
        let listed: usize = rep
            .items
            .iter()
            .filter(|i| i.name.starts_with("field "))
            .map(|i| i.bytes)
            .sum();
        assert_eq!(listed, fields);
        let staging = get("readback staging");
        assert_eq!(rep.total(MemSpace::Device), asm.device_bytes() + staging);
        println!("{rep}");
    }
    let host = data.memory_report();
    assert!(
        host.total(MemSpace::Host)
            >= data
                .fields
                .iter()
                .map(|(_, f)| f.data.len() * 8)
                .sum::<usize>()
    );
}
