//! Cahn-Hilliard element, its time integration, and GMRES.

use prisma::cahn_hilliard::CahnHilliard;
use prisma::elements::{CahnHilliardPlugin, Shape};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::mesh_gen::box_mesh;
use prisma::solver::{Jacobi, gmres_with};
use prisma::*;
use std::f64::consts::PI;

const SHAPES: [Shape; 8] = [
    Shape::T3,
    Shape::T6,
    Shape::Q4,
    Shape::Q8,
    Shape::Q9,
    Shape::H8,
    Shape::H20,
    Shape::H27,
];

/// Deterministic pseudo random number in [-1, 1).
fn rnd(i: usize) -> f64 {
    let mut z = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

fn model(shape: Shape, n: [usize; 3], l: [f64; 3]) -> (GlobalData, PluginManager) {
    let (coords, conn) = box_mesh(shape, n, l);
    let mut data = GlobalData::new(shape.dim(), 2, coords).unwrap();
    let kernel = format!("{}_cahn_hilliard", shape.name());
    data.add_block("alloy", shape.num_nodes(), &conn, &[&kernel])
        .unwrap();
    let mut plugins = PluginManager::new();
    plugins
        .add(CahnHilliardPlugin::new(shape).unwrap())
        .unwrap();
    plugins.setup(&mut data).unwrap();
    (data, plugins)
}
fn fill(data: &mut GlobalData, name: &str, v: f64) {
    data.field_mut(name).unwrap().fill(v);
}
fn solver(shape: Shape, n: [usize; 3], l: [f64; 3], kappa: f64) -> CahnHilliard<'static> {
    let (mut data, plugins) = model(shape, n, l);
    fill(&mut data, "gradient_energy", kappa);
    CahnHilliard::new(data, plugins, None).unwrap()
}

/// Distorted mesh, different material in every element, arbitrary state.
fn arbitrary(shape: Shape) -> (GlobalData, PluginManager) {
    let (mut data, plugins) = model(shape, [2; 3], [1.0; 3]);
    let random = |v: &mut Vec<f64>, mean: f64, size: f64, seed: usize| {
        (v.iter_mut().enumerate()).for_each(|(i, v)| *v = mean + size * rnd(i + seed));
    };
    let x = &mut data.field_mut("coords").unwrap().data;
    (x.iter_mut().enumerate()).for_each(|(i, x)| *x += 0.02 * rnd(i));
    for (i, (name, mean)) in [
        ("displacement", 0.1),
        ("concentration_old", 0.0),
        ("mobility", 1.5),
        ("well_height", 2.0),
        ("gradient_energy", 3.0),
        ("external_force", 0.0),
    ]
    .into_iter()
    .enumerate()
    {
        random(&mut data.field_mut(name).unwrap().data, mean, 0.7, 1000 * i);
    }
    fill(&mut data, "time_step", 0.3);
    (data, plugins)
}

#[test]
fn tangent_is_symmetric_and_the_derivative_of_the_residual() {
    for shape in SHAPES {
        let (mut data, plugins) = arbitrary(shape);
        let (k, _) = cpu::assemble(&mut data, &plugins).unwrap();
        let n = data.num_dofs();
        let scale = k.values.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        for j in (0..n).step_by(1 + n / 40) {
            let h = 1e-5;
            let at = |s: f64| {
                let mut d = data.clone();
                d.field_mut("displacement").unwrap().data[j] += s;
                cpu::assemble(&mut d, &plugins).unwrap().1
            };
            let (hi, lo) = (at(h), at(-h));
            for i in 0..n {
                let kij = k.pattern.find(i, j).map_or(0.0, |s| k.values[s]);
                let kji = k.pattern.find(j, i).map_or(0.0, |s| k.values[s]);
                let fd = (hi[i] - lo[i]) / (2.0 * h);
                assert!((kij - fd).abs() < 1e-8 * scale, "{shape:?} K[{i},{j}]");
                assert!((kij - kji).abs() < 1e-14 * scale, "{shape:?} K[{i},{j}]");
            }
        }
    }
}

#[test]
fn gpu_matches_cpu() {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let mut precisions = vec![(Precision::F32, 4e-5)];
    if ctx.supports_f64() {
        precisions.push((Precision::F64, 1e-13));
    }
    let close = |a: &[f64], b: &[f64], tol: f64, what: &str| {
        let scale = b.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() <= tol * scale, "{what}: {a} {b}");
        }
    };
    for shape in SHAPES {
        let (mut data, plugins) = arbitrary(shape);
        let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
        for &(precision, tol) in &precisions {
            let what = format!("{shape:?} {precision:?}");
            let mut d = data.clone();
            let asm = GpuAssembler::with_precision(&ctx, &d, &plugins, precision).unwrap();
            asm.assemble();
            close(
                &asm.download_stiffness().unwrap().values,
                &k.values,
                tol,
                &what,
            );
            close(&asm.download_residual().unwrap(), &r, tol, &what);
            for name in ["free_energy", "concentration_integral"] {
                fill(&mut d, name, 0.0);
                asm.download_field(&mut d, name).unwrap();
                let expected = &data.field(name).unwrap().data;
                close(&d.field(name).unwrap().data, expected, tol, name);
            }
        }
    }
}

/// The same simulation on the GPU and the CPU, through all solvers.
#[test]
fn time_integration_on_the_gpu_matches_the_cpu() {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let run = |gpu| {
        let (mut data, plugins) = model(Shape::Q4, [16, 16, 0], [1.0; 3]);
        fill(&mut data, "gradient_energy", 0.004);
        let mut ch = CahnHilliard::new(data, plugins, gpu).unwrap();
        ch.set_concentration(|x| 0.4 * (PI * x[0]).cos() * (2.0 * PI * x[1]).cos())
            .unwrap();
        for _ in 0..5 {
            ch.step(0.01).unwrap();
        }
        (ch.concentration(), ch.free_energy())
    };
    let (c, energy) = run(None);
    let mut precisions = vec![(Precision::F32, 1e-3)];
    if ctx.supports_f64() {
        precisions.push((Precision::F64, 1e-7));
    }
    for (p, tol) in precisions {
        let (cg, eg) = run(Some((&ctx, p)));
        let error = (c.iter().zip(&cg)).fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
        assert!(error < tol, "{p:?}: {error:e}");
        assert!((eg / energy - 1.0).abs() < tol, "{p:?}: {eg} {energy}");
    }
}

/// Called with shape functions, position, nodes and volume at a point.
type Integrand<'a> = &'a mut dyn FnMut(&[f64], [f64; 2], &[u32], f64);

/// `c = 0.5 cos(pi x) cos(pi y)` is kept stationary by a source.
#[test]
fn converges_with_the_order_of_the_shape_functions() {
    let kappa = 0.05;
    let c = |x: &[f64]| 0.5 * (PI * x[0]).cos() * (PI * x[1]).cos();
    // -div grad (c^3 - c - kappa lap c)
    let source = |x: &[f64]| {
        let (sx, cx) = (PI * x[0]).sin_cos();
        let (sy, cy) = (PI * x[1]).sin_cos();
        let (c, l) = (c(x), 2.0 * PI * PI);
        let grad2 = 0.25 * PI * PI * ((sx * cy).powi(2) + (cx * sy).powi(2));
        -(6.0 * c * grad2 - 3.0 * c * c * l * c + l * c - kappa * l * l * c)
    };
    let integrate = |shape: Shape, data: &GlobalData, f: Integrand| {
        for e in 0..data.num_elements() {
            let nodes = data.element_nodes(e);
            let at = |a: usize, i: usize| data.coords().get(nodes[a] as usize, i);
            let edge = |a: usize, b: usize| [0, 1].map(|i| at(b, i) - at(a, i));
            let (u, v) = (edge(0, 1), edge(1, 2));
            // of the element over that of the reference element
            let area = match shape {
                Shape::T3 | Shape::T6 => u[0] * v[1] - u[1] * v[0],
                _ => 0.25 * u[0] * v[1],
            };
            for (xi, w) in shape.quadrature() {
                let n = shape.eval(xi).0;
                let x = [0, 1].map(|i| (0..n.len()).map(|a| n[a] * at(a, i)).sum());
                f(&n, x, nodes, w * area);
            }
        }
    };
    for (shape, order, cells) in [
        (Shape::T3, 2.0, [16, 32]),
        (Shape::T6, 3.0, [8, 16]),
        (Shape::Q4, 2.0, [16, 32]),
        (Shape::Q8, 3.0, [8, 16]),
        (Shape::Q9, 3.0, [8, 16]),
    ] {
        let error = cells.map(|n| {
            let dt = 0.1;
            let mut ch = solver(shape, [n, n, 0], [1.0; 3], kappa);
            let mut load = vec![0.0; ch.data().num_dofs()];
            integrate(shape, ch.data(), &mut |n, x, nodes, w| {
                for (n, &node) in n.iter().zip(nodes) {
                    load[2 * node as usize + 1] -= dt * n * source(&x) * w;
                }
            });
            ch.data_mut().field_mut("external_force").unwrap().data = load;
            ch.set_concentration(c).unwrap();
            for _ in 0..10 {
                ch.step(dt).unwrap();
            }
            let u = ch.concentration();
            let mut error = 0.0;
            integrate(shape, ch.data(), &mut |n, x, nodes, w| {
                let uh: f64 = n.iter().zip(nodes).map(|(n, &i)| n * u[i as usize]).sum();
                error += w * (uh - c(&x)).powi(2);
            });
            error.sqrt()
        });
        let observed = (error[0] / error[1]).log2();
        assert!(
            (observed - order).abs() < 0.25,
            "{shape:?}: order {observed}, {error:?}"
        );
        let limit = if shape == Shape::T3 { 2e-3 } else { 1e-3 };
        assert!(error[1] < limit, "{shape:?}: {error:?}");
    }
}

/// A small wave on a uniform mixture grows or decays by
/// `1 / (1 + dt M k^2 (f'' + kappa k^2))` per step of backward Euler.
#[test]
fn small_waves_grow_at_the_rate_of_linear_theory() {
    let (mobility, well, kappa, size) = (2.0, 3.0, 0.01, 1e-5);
    for (mean, waves, grows) in [(0.0, 2.0, true), (0.0, 6.0, false), (0.7, 2.0, false)] {
        let (mut data, plugins) = model(Shape::Q9, [40, 1, 0], [1.0, 0.1, 0.0]);
        fill(&mut data, "gradient_energy", kappa);
        fill(&mut data, "mobility", mobility);
        fill(&mut data, "well_height", well);
        let mut ch = CahnHilliard::new(data, plugins, None).unwrap();
        ch.newton.tol = 1e-13;
        let k = waves * PI;
        ch.set_concentration(|x| mean + size * (k * x[0]).cos())
            .unwrap();
        let dt = 1e-3;
        for _ in 0..5 {
            ch.step(dt).unwrap();
        }
        let ddf = well * (3.0 * mean * mean - 1.0);
        let rate = mobility * k * k * (ddf + kappa * k * k);
        let expected = (1.0 + dt * rate).powi(-5);
        let factor = (ch.concentration()[0] - mean) / size; // node 0 is at x = 0
        assert!(
            (factor / expected - 1.0).abs() < 2e-3,
            "{factor} {expected}"
        );
        assert_eq!(factor > 1.0, grows);
    }
}

/// A flat interface relaxes to `tanh(x / sqrt(2 kappa / W))` with the energy
/// `sqrt(8 kappa W) / 3` per unit area.
#[test]
fn flat_interface_has_the_exact_profile_and_energy() {
    let (well, kappa, height) = (2.0, 0.005, 0.1);
    let (mut data, plugins) = model(Shape::Q9, [60, 2, 0], [2.0, height, 0.0]);
    fill(&mut data, "gradient_energy", kappa);
    fill(&mut data, "well_height", well);
    let mut ch = CahnHilliard::new(data, plugins, None).unwrap();
    ch.set_concentration(|x| ((x[0] - 1.0) / 0.2).tanh())
        .unwrap();
    let mut dt = 0.01;
    for _ in 0..30 {
        ch.step(dt).unwrap();
        dt *= 1.5;
    }
    let exact = height * (8.0 * kappa * well).sqrt() / 3.0;
    assert!((ch.free_energy() / exact - 1.0).abs() < 1e-4);
    let width = (2.0 * kappa / well).sqrt();
    for (x, c) in ch.data().coords().data.chunks(2).zip(ch.concentration()) {
        assert!((c - ((x[0] - 1.0) / width).tanh()).abs() < 1e-3);
    }
    assert!(ch.chemical_potential().iter().all(|mu| mu.abs() < 1e-6));
}

#[test]
fn conserves_mass_and_lowers_the_energy() {
    for (shape, n) in [(Shape::Q4, [24, 24, 0]), (Shape::H8, [8, 8, 8])] {
        let mut ch = solver(shape, n, [1.0; 3], 1e-3);
        ch.set_concentration(|x| 0.2 + 0.1 * rnd((1e6 * (x[0] + 7.0 * x[1])) as usize))
            .unwrap();
        let (mass, mut energy) = (ch.concentration_integral(), ch.free_energy());
        assert!((mass - 0.2).abs() < 0.02);
        let start = energy;
        for _ in 0..30 {
            let dt = ch.unique_time_step();
            ch.step(dt).unwrap();
            assert!(ch.free_energy() < energy, "{shape:?}");
            energy = ch.free_energy();
            assert!((ch.concentration_integral() - mass).abs() < 1e-10);
        }
        assert!(energy < 0.7 * start, "{shape:?}: {start} {energy}");
    }
}

/// The preconditioner bounds the number of GMRES iterations for coarse and fine
/// meshes, small and large steps.
#[test]
fn linear_iterations_do_not_depend_on_the_mesh_and_time_step() {
    for n in [16, 32, 64] {
        for factor in [1e-3, 1e-1, 1.0, 100.0] {
            let mut ch = solver(Shape::Q4, [n, n, 0], [1.0; 3], 4e-3);
            // a disk
            ch.set_concentration(|x| (((x[0].hypot(x[1])) - 0.6) / 0.09).tanh())
                .unwrap();
            let s = ch.step(factor * ch.unique_time_step()).unwrap().newton;
            let per_solve = s.linear_iterations as f64 / s.iterations as f64;
            assert!(per_solve < 25.0, "{n} cells, factor {factor}: {per_solve}");
        }
    }
}

/// A state that does not depend on z evolves in 3-D as it does in 2-D.
#[test]
fn three_dimensions_reproduce_two() {
    for (flat, solid) in [
        (Shape::Q4, Shape::H8),
        (Shape::Q8, Shape::H20),
        (Shape::Q9, Shape::H27),
    ] {
        let run = |shape| {
            let mut ch = solver(shape, [8, 8, 2], [1.0, 1.0, 0.3], 0.004);
            ch.set_concentration(|x| 0.4 * (PI * x[0]).cos() * (2.0 * PI * x[1]).cos() + 0.1)
                .unwrap();
            for _ in 0..5 {
                ch.step(0.01).unwrap();
            }
            ch
        };
        let (a, b) = (run(flat), run(solid));
        assert!((b.free_energy() / (0.3 * a.free_energy()) - 1.0).abs() < 1e-7);
        let (ca, cb) = (a.concentration(), b.concentration());
        let (xa, xb) = (&a.data().coords().data, &b.data().coords().data);
        let mut compared = 0;
        for (x, cb) in xb.chunks(3).zip(&cb) {
            let same = |y: &[f64]| (x[0] - y[0]).abs() + (x[1] - y[1]).abs() < 1e-9;
            if let Some(i) = xa.chunks(2).position(same) {
                assert!((ca[i] - cb).abs() < 1e-6, "{solid:?}: {} {cb}", ca[i]);
                compared += 1;
            }
        }
        assert_eq!(compared, cb.len());
    }
}

/// Full Newton steps first lead away from the solution here, although it is the
/// only one.
#[test]
fn line_search_saves_iterations() {
    let run = |line_search| {
        let mut ch = solver(Shape::Q4, [24, 24, 0], [1.0; 3], 1e-3);
        ch.newton.line_search = line_search;
        ch.set_concentration(|x| 0.05 * rnd((1e6 * (x[0] + 7.0 * x[1])) as usize))
            .unwrap();
        let s = ch.step(ch.unique_time_step()).unwrap().newton;
        (ch.concentration(), s)
    };
    let ((c, with), (c_full, without)) = (run(true), run(false));
    assert!((c.iter().zip(&c_full)).all(|(a, b)| (a - b).abs() < 1e-5));
    assert!(with.backtracks > 0 && without.backtracks == 0);
    assert!(with.iterations < without.iterations, "{with:?} {without:?}");
    assert!(with.residuals.windows(2).all(|r| r[1] < r[0]));
}

#[test]
fn failed_step_leaves_the_state_unchanged() {
    let mut ch = solver(Shape::Q4, [8, 8, 0], [1.0; 3], 0.01);
    ch.set_concentration(|x| 0.3 * (PI * x[0]).cos()).unwrap();
    let before = (ch.concentration(), ch.free_energy());
    ch.newton.max_iter = 1;
    assert!(ch.step(0.1).is_err());
    assert_eq!(ch.last_newton().iterations, 1);
    assert_eq!(before, (ch.concentration(), ch.free_energy()));
    assert!(ch.step(0.0).is_err());
    assert!(ch.step(f64::NAN).is_err());
}

#[test]
fn unsuitable_models_are_rejected() {
    assert!(CahnHilliardPlugin::new(Shape::T4).is_err());
    assert!(CahnHilliardPlugin::new(Shape::T10).is_err());
    assert!(CahnHilliardPlugin::new(Shape::W15).is_err());
    assert!(CahnHilliardPlugin::new(Shape::P5).is_err());
    // one dof per node
    let (coords, conn) = box_mesh(Shape::Q4, [2, 2, 0], [1.0; 3]);
    let mut data = GlobalData::new(2, 1, coords).unwrap();
    data.add_block("alloy", 4, &conn, &["q4_cahn_hilliard"])
        .unwrap();
    let mut plugins = PluginManager::new();
    plugins
        .add(CahnHilliardPlugin::new(Shape::Q4).unwrap())
        .unwrap();
    assert!(plugins.setup(&mut data).is_err());
    // no gradient energy
    let (mut data, plugins) = model(Shape::Q4, [2, 2, 0], [1.0; 3]);
    fill(&mut data, "gradient_energy", 0.0);
    assert!(CahnHilliard::new(data, plugins, None).is_err());
}

/// An unsymmetric convection-diffusion matrix, large enough to restart.
#[test]
fn gmres_solves_unsymmetric_systems() {
    let (coords, conn) = box_mesh(Shape::Q4, [30, 30, 0], [1.0; 3]);
    let mut data = GlobalData::new(2, 1, coords).unwrap();
    data.add_block("mesh", 4, &conn, &[]).unwrap();
    let mut k = CsrMatrix::zeros(CsrPattern::from_mesh(&data));
    for i in 0..k.nrows() {
        for s in k.pattern.row_ptr[i] as usize..k.pattern.row_ptr[i + 1] as usize {
            k.values[s] = match k.pattern.col_idx[s] as usize {
                j if j == i => 8.05,
                j if j > i => -1.6,
                _ => -0.4,
            };
        }
    }
    let exact: Vec<f64> = (0..k.nrows()).map(rnd).collect();
    let mut b = vec![0.0; exact.len()];
    k.spmv(&exact, &mut b);
    let solve = |threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        pool.unwrap().install(|| {
            let mut x = vec![0.0; b.len()];
            let s = gmres_with(&k, &b, &mut x, &mut Jacobi::new(&k), 1e-11, 1000).unwrap();
            assert!(s.iterations > solver::GMRES_RESTART && s.rel_residual <= 1e-11);
            x
        })
    };
    let x = solve(1);
    assert!((x.iter().zip(&exact)).all(|(a, b)| (a - b).abs() < 1e-8));
    assert_eq!(x, solve(3));
    let mut x = vec![0.0; b.len()];
    assert!(gmres_with(&k, &b, &mut x, &mut Jacobi::new(&k), 1e-11, 5).is_err());
}
