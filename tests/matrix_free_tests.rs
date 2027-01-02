//! Solution without the stiffness matrix against that with it.

use prisma::amg::matrix_free::{Batch, FinestLevel};
use prisma::amg::{Amg, AmgOptions, CompactMat, CsrRef, Rows, SpMat};
use prisma::elements::{Integration, Shape, Solid, SolidPlugin};
use prisma::gpu::{FreePreconditioner, GpuAssembler, GpuContext, GpuMatrixFree, Precision};
use prisma::kernel::ElementOutput;
use prisma::materials::{IsotropicHardening, LinearElastic, MetalPlasticity, NeoHookean};
use prisma::memory::MemSpace;
use prisma::mesh_gen::box_mesh;
use prisma::statics::{Statics, StaticsOptions};
use prisma::*;

fn gpu() -> Option<GpuContext> {
    GpuContext::new()
        .inspect_err(|e| eprintln!("skipping GPU test: {e}"))
        .ok()
}

fn precisions(ctx: &GpuContext) -> Vec<(Precision, f64)> {
    let mut p = vec![(Precision::F32, 1e-4)];
    if ctx.supports_f64() {
        p.push((Precision::F64, 1e-11));
    }
    p
}

fn rnd(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x % 2_000_001) as f64 / 1_000_000.0 - 1.0
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn difference(a: &[f64], b: &[f64]) -> f64 {
    let d = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    d.fold(0.0, |m: f64, d| if d.is_nan() { d } else { m.max(d) }) / max_abs(b)
}

/// Body of the size `l` with the origin at `x0`, slightly distorted.
fn model(element: Solid, n: [usize; 3], l: [f64; 3], x0: f64) -> (GlobalData, PluginManager) {
    let shape = element.shape();
    let dim = shape.dim();
    let n = if dim == 2 { [n[0], n[1], 0] } else { n };
    let (mut coords, conn) = box_mesh(shape, n, l);
    for (i, x) in coords.chunks_mut(dim).enumerate() {
        let inside = (0..dim).all(|c| x[c] > 1e-9 && x[c] < l[c] - 1e-9);
        for c in (0..dim).filter(|_| inside) {
            x[c] += 0.05 * l[c] / n[c] as f64 * rnd(3 * i + c);
        }
        x[0] += x0;
    }
    let mut data = GlobalData::new(dim, dim, coords).unwrap();
    let plugin = SolidPlugin::from(element);
    let kernels: Vec<String> = (plugin.kernels().iter().map(|k| k.name().to_string())).collect();
    let kernels: Vec<&str> = kernels.iter().map(|k| k.as_str()).collect();
    data.add_block("body", shape.num_nodes(), &conn, &kernels)
        .unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(plugin).unwrap();
    plugins.setup(&mut data).unwrap();
    for (name, v) in [
        ("youngs_modulus", 200.0),
        ("poisson_ratio", 0.3),
        ("yield_stress", 0.5),
        ("hardening_modulus", 20.0),
    ] {
        if let Ok(f) = data.field_mut(name) {
            f.fill(v);
        }
    }
    (data, plugins)
}

/// All integrations and stress states that a shape has.
fn variants(shape: Shape, base: impl Fn(Shape) -> Solid) -> Vec<Solid> {
    let integrations = [
        Integration::Full,
        Integration::Reduced,
        Integration::MeanDilatation,
        Integration::Incompatible,
        Integration::Modified,
    ];
    let mut all = Vec::new();
    for i in integrations {
        let Ok(e) = base(shape).with_integration(i) else {
            continue;
        };
        all.push(e);
        if shape.dim() == 2 {
            let again = || base(shape).with_integration(i).unwrap();
            all.extend(again().plane_stress().ok());
            all.extend(again().axisymmetric().ok());
        }
    }
    all
}

/// `K v` and the element matrices, for every element in small and finite strain.
#[test]
fn product_is_that_of_the_matrix() {
    let Some(ctx) = gpu() else { return };
    let laws: [(&str, fn(Shape) -> Solid); 5] = [
        ("small strain", |s| Solid::new(s, LinearElastic)),
        ("total", |s| {
            Solid::with_kinematics(s, TotalLagrangian, NeoHookean::Material).unwrap()
        }),
        ("updated", |s| {
            Solid::with_kinematics(s, UpdatedLagrangian, NeoHookean::Spatial).unwrap()
        }),
        ("plastic", |s| {
            let law = MetalPlasticity::small_strain(IsotropicHardening::linear());
            Solid::new(s, law)
        }),
        ("plastic, updated", |s| {
            let law = MetalPlasticity::finite_strain(IsotropicHardening::linear());
            Solid::with_kinematics(s, UpdatedLagrangian, law).unwrap()
        }),
    ];
    let mut direct = 0;
    for shape in Shape::ALL {
        for (law, base) in laws {
            // all laws for the simplest shapes only: compiling the shaders takes long
            let simple = [Shape::H8, Shape::Q4].contains(&shape);
            let covered = match law {
                "small strain" => true,
                "updated" => ![Shape::Q9, Shape::H27, Shape::T3, Shape::T4].contains(&shape),
                _ => simple,
            };
            if !covered {
                continue;
            }
            for element in variants(shape, base) {
                let name = kernel::ElementKernel::name(&element).to_string();
                let product = kernel::ElementKernel::product_wgsl(&element).is_some();
                direct += usize::from(product);
                let (mut data, plugins) = model(element, [2, 2, 1], [1.0, 1.2, 0.7], 0.5);
                let x = data.coords().data.clone();
                let dim = data.dim;
                let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
                for (i, u) in u.iter_mut().enumerate() {
                    let (n, c) = (i / dim, i % dim);
                    let shear = 0.04 * x[n * dim + (c + 1) % dim];
                    *u = 0.05 * x[i] * (1.0 + c as f64) + shear + 0.002 * rnd(i);
                }
                let v: Vec<f64> = (0..data.num_dofs()).map(|i| rnd(i + 99)).collect();
                let precisions = precisions(&ctx);
                let skip = if simple && law == "updated" {
                    0
                } else {
                    precisions.len() - 1
                };
                for &(precision, tol) in &precisions[skip..] {
                    let asm =
                        GpuAssembler::with_precision(&ctx, &data, &plugins, precision).unwrap();
                    asm.assemble();
                    let k = asm.download_stiffness().unwrap();
                    let r = asm.download_residual().unwrap();
                    let mut kv = vec![0.0; v.len()];
                    k.spmv(&v, &mut kv);

                    let free = GpuAssembler::matrix_free(&ctx, &data, &plugins, precision).unwrap();
                    free.assemble();
                    assert_eq!(free.download_residual().unwrap(), r, "{name}");
                    assert!(free.download_stiffness().is_err());
                    let pre = FreePreconditioner::Jacobi;
                    let op = GpuMatrixFree::new(&ctx, &free, &data, &plugins, pre).unwrap();
                    let error = difference(&op.product(&v).unwrap(), &kv);
                    eprintln!("{law} {name} {precision:?}, direct: {product}: {error:.0e}");
                    assert!(
                        error < tol,
                        "{law} {name} {precision:?}, direct: {product}: {error:e}"
                    );

                    let mut sum = CsrMatrix::zeros(k.pattern.clone());
                    op.element_matrices(&mut |batch: Batch| {
                        let nd = shape.num_nodes() * dim;
                        for (e, ke) in batch.elems.zip(batch.matrices.chunks(nd * nd)) {
                            let nodes = data.element_nodes(e);
                            let dof = |i: usize| nodes[i / dim] as usize * dim + i % dim;
                            for (i, v) in ke.iter().enumerate() {
                                let slot = sum.pattern.find(dof(i / nd), dof(i % nd)).unwrap();
                                sum.values[slot] += v;
                            }
                        }
                    })
                    .unwrap();
                    assert!(difference(&sum.values, &k.values) < tol, "{name}");
                }
            }
        }
    }
    assert!(direct >= 50, "only {direct} products without the matrix");
}

/// Steel beam, clamped at one end; the other is moved down and sideways or loaded.
fn beam(element: Solid, n: [usize; 3]) -> (GlobalData, PluginManager, Vec<usize>, Vec<usize>) {
    let (mut data, plugins) = model(element, n, [4.0, 1.0, 1.0], 0.0);
    let dim = data.dim;
    data.field_mut("youngs_modulus").unwrap().fill(210e3);
    let on = |x: f64| -> Vec<usize> {
        (0..data.num_nodes())
            .filter(|&i| (data.coords().get(i, 0) - x).abs() < 1e-9)
            .flat_map(|i| (0..dim).map(move |c| i * dim + c))
            .collect()
    };
    let (clamped, end) = (on(0.0), on(4.0));
    (data, plugins, clamped, end)
}

fn prolongator(p: &CompactMat) -> SpMat {
    let mut out = SpMat {
        nrows: p.nrows(),
        ncols: p.ncols(),
        ptr: vec![0],
        ..Default::default()
    };
    for i in 0..p.nrows() {
        let (columns, values) = p.row(i);
        out.idx.extend(columns);
        out.val.extend(values.iter().map(|&v| f64::from(v)));
        out.ptr.push(out.idx.len() as u32);
    }
    out
}

/// The setup from the element matrices of the CPU gives the exact coarse matrix.
#[test]
fn coarse_matrix_is_the_galerkin_product() {
    for shape in [Shape::H8, Shape::T10, Shape::Q8] {
        let (mut data, plugins, clamped, _) = beam(Solid::new(shape, LinearElastic), [12, 4, 4]);
        // and one dof in the interior
        let mut fixed = vec![false; data.num_dofs()];
        clamped.iter().for_each(|&d| fixed[d] = true);
        let n = fixed.len();
        fixed[n / 2] = true;
        let (mut k, _) = cpu::assemble(&mut data, &plugins).unwrap();
        let bc: Vec<_> = (0..n).filter(|&i| fixed[i]).map(|i| (i, 0.0)).collect();
        solver::apply_dirichlet(&mut k, &mut vec![0.0; n], &bc);
        let kernel = plugins.kernel(&data.blocks[0].kernels[0]).unwrap();
        for smooth_prolongator in [true, false] {
            let opts = AmgOptions {
                smooth_prolongator,
                ..Default::default()
            };
            let mut elements = |f: &mut dyn FnMut(Batch)| {
                // batches of different sizes
                let mut first = 0;
                while first < data.num_elements() {
                    let elems = first..(first + 70 + first / 3).min(data.num_elements());
                    let mut matrices = Vec::new();
                    for e in elems.clone() {
                        let mut out = ElementOutput::default();
                        kernel.cpu().unwrap().compute(&data, e, &mut out);
                        matrices.extend(out.ke);
                    }
                    first = elems.end;
                    f(Batch {
                        elems,
                        matrices: &matrices,
                    });
                }
                Ok(())
            };
            let mut product = |x: &[f64], y: &mut [f64]| {
                k.spmv(x, y);
                bc.iter().for_each(|b| y[b.0] = x[b.0]);
                Ok(())
            };
            let (level, next) =
                FinestLevel::new(&data, &fixed, &opts, &mut elements, &mut product).unwrap();
            // P = (I - w D^-1 K) P_t with the matrix
            let a = CsrRef::from(&k);
            let pt = prolongator(&level.tentative);
            let pt = pt.view();
            let kp = a.matmul(pt);
            let p = pt.add_scaled(1.0, kp.view(), -level.omega, Some(&level.dinv));
            let exact = (p.view().transpose().view()).matmul(a.matmul(p.view()).view());
            let x: Vec<f64> = (0..pt.ncols).map(rnd).collect();
            let (mut y, mut z) = (vec![0.0; x.len()], vec![0.0; x.len()]);
            (&next.matrix).spmv(&x, &mut y);
            exact.view().spmv(&x, &mut z);
            assert!(pt.ncols > 20);
            // P is rounded to f32
            assert!(difference(&y, &z) < 1e-6, "{}", difference(&y, &z));
            assert_eq!(level.omega != 0.0, smooth_prolongator);
        }
    }
}

/// Linear systems with prescribed displacements: the solution and the iterations of AMG with
/// the matrix, in much less memory.
#[test]
fn multigrid_is_as_good_as_with_the_matrix() {
    let Some(ctx) = gpu() else { return };
    let mut cases = vec![(Shape::H8, [32, 8, 8], 0.3), (Shape::Q8, [32, 8, 0], 0.3)];
    if ctx.supports_f64() {
        cases.extend([(Shape::H8, [24, 6, 6], 0.48), (Shape::T10, [12, 3, 3], 0.3)]);
    }
    for (shape, n, poisson) in cases {
        let (mut data, plugins, clamped, end) = beam(Solid::new(shape, LinearElastic), n);
        data.field_mut("poisson_ratio").unwrap().fill(poisson);
        let dim = data.dim;
        let mut bc: Vec<(usize, f64)> = clamped.iter().map(|&d| (d, 0.0)).collect();
        let moved = end.iter().filter(|&&d| d % dim == dim - 1);
        bc.extend(moved.map(|&d| (d, -0.1)));
        for &(precision, _) in &precisions(&ctx) {
            let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, precision).unwrap();
            asm.assemble();
            let mut k = asm.download_stiffness().unwrap();
            let load: Vec<f64> = (0..k.nrows()).map(|i| 5.0 * rnd(i)).collect();
            let mut rhs = load.clone();
            solver::apply_dirichlet(&mut k, &mut rhs, &bc);
            let mut amg = Amg::for_model(&k, &data, &AmgOptions::default()).unwrap();
            let mut exact = vec![0.0; rhs.len()];
            let with = solver::pcg_with(&k, &rhs, &mut exact, &mut amg, 1e-9, 1000).unwrap();

            let free = GpuAssembler::matrix_free(&ctx, &data, &plugins, precision).unwrap();
            for pre in [FreePreconditioner::default(), FreePreconditioner::Jacobi] {
                let jacobi = matches!(pre, FreePreconditioner::Jacobi);
                let mut op = GpuMatrixFree::new(&ctx, &free, &data, &plugins, pre).unwrap();
                let mut x = vec![0.0; rhs.len()];
                let s = op.solve(&data, &load, &bc, &mut x, 1e-9, 5000).unwrap();
                let error = difference(&x, &exact);
                eprintln!(
                    "{} nu {poisson} {precision:?} Jacobi {jacobi}: {} iterations, {} with K, error {error:.1e}",
                    shape.name(),
                    s.iterations,
                    with.iterations
                );
                bc.iter().for_each(|&(d, v)| assert_eq!(x[d], v));
                match precision {
                    Precision::F64 => {
                        assert!(s.converged && s.rel_residual <= 1e-9);
                        assert!(error < 1e-7);
                        if !jacobi {
                            assert!(s.iterations <= with.iterations + with.iterations / 5 + 1);
                        }
                    }
                    Precision::F32 => assert!(error < 3e-3),
                }
                let memory = op.memory_report();
                let kept = (memory.items.iter())
                    .filter(|i| i.space == MemSpace::Device && !i.name.starts_with("transient"));
                let device = free.device_bytes() + kept.map(|i| i.bytes).sum::<usize>();
                if n == [32, 8, 8] {
                    let k = k.pattern.nnz() * if precision == Precision::F64 { 8 } else { 4 };
                    assert!(device < k, "{device} bytes, K alone {k}");
                }
            }
        }
    }
}

/// Newton's method with history and prescribed displacements, in several increments: the
/// same states as with the matrix.
#[test]
fn newton_with_plasticity() {
    let Some(ctx) = gpu() else { return };
    if !ctx.supports_f64() {
        eprintln!("no f64 on this device");
        return;
    }
    let law = || MetalPlasticity::finite_strain(IsotropicHardening::linear());
    let elements: [fn(Solid) -> Solid; 2] = [|s| s, |s| s.mean_dilatation().unwrap()];
    for element in elements {
        let solid =
            || element(Solid::with_kinematics(Shape::H8, UpdatedLagrangian, law()).unwrap());
        let mut results = Vec::new();
        for matrix_free in [false, true] {
            let (mut data, plugins, clamped, end) = beam(solid(), [8, 2, 2]);
            data.field_mut("yield_stress").unwrap().fill(300.0);
            data.field_mut("hardening_modulus").unwrap().fill(1000.0);
            let build = match matrix_free {
                true => GpuAssembler::matrix_free,
                false => GpuAssembler::with_precision,
            };
            let asm = build(&ctx, &data, &plugins, Precision::F64).unwrap();
            let pre = FreePreconditioner::default();
            let mut op = GpuMatrixFree::new(&ctx, &asm, &data, &plugins, pre).unwrap();
            let mut iterations = 0;
            for step in 1..=3 {
                let down = -0.05 * step as f64;
                let mut bc: Vec<(usize, f64)> = clamped.iter().map(|&d| (d, 0.0)).collect();
                bc.extend(end.iter().filter(|&&d| d % 3 == 2).map(|&d| (d, down)));
                let mut linear =
                    |d: &GlobalData, rhs: &[f64], bc: &[(usize, f64)], du: &mut [f64]| {
                        Ok(op.solve(d, rhs, bc, du, 1e-10, 2000)?.iterations)
                    };
                let mut problem = Statics::new(&mut data, &plugins, &bc).gpu(Some(&asm));
                if matrix_free {
                    problem = problem.matrix_free(&mut linear);
                }
                let stats = problem.solve(&StaticsOptions::default()).unwrap();
                iterations += stats.newton.iterations;
                asm.assemble();
                asm.run_stage(COMMIT_STATE);
            }
            asm.download_field(&mut data, "equivalent_plastic_strain")
                .unwrap();
            let p = data
                .field("equivalent_plastic_strain")
                .unwrap()
                .data
                .clone();
            assert!(max_abs(&p) > 1e-3);
            let u = data.field(names::DISPLACEMENT).unwrap().data.clone();
            results.push((u, p, iterations));
        }
        let [(u, p, n), (v, q, m)] = &results[..] else {
            unreachable!()
        };
        assert!(difference(v, u) < 1e-7);
        assert!(difference(q, p) < 1e-6);
        assert!(n.abs_diff(*m) <= 2, "{n} and {m} Newton iterations");
    }
}

#[test]
fn what_needs_the_matrix_is_an_error() {
    let Some(ctx) = gpu() else { return };
    let (mut data, plugins, clamped, _) = beam(Solid::new(Shape::H8, LinearElastic), [2, 1, 1]);
    let bc: Vec<(usize, f64)> = clamped.iter().map(|&d| (d, 0.0)).collect();
    let solve = |_: &GlobalData, _: &[f64], _: &[(usize, f64)], _: &mut [f64]| Ok(0);
    // on the CPU
    let r = Statics::new(&mut data, &plugins, &bc)
        .matrix_free(&mut { solve })
        .solve(&StaticsOptions::default());
    assert!(r.unwrap_err().to_string().contains("without K"));
    // tied dofs
    let asm = GpuAssembler::matrix_free(&ctx, &data, &plugins, Precision::F32).unwrap();
    let r = Statics::new(&mut data, &plugins, &bc)
        .gpu(Some(&asm))
        .ties(&[(20, 23)])
        .matrix_free(&mut { solve })
        .solve(&StaticsOptions::default());
    assert!(r.unwrap_err().to_string().contains("without K"));
}
