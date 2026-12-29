//! Reissner-Mindlin shell element: patch tests, plates against closed forms, the
//! shell obstacle course, and GPU against CPU.

use prisma::amg::{Amg, AmgOptions, NearNullspace};
use prisma::elements::shell::reissner_mindlin::{SHELL_KERNEL, add_area_load};
use prisma::elements::{Shell, ShellPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::LinearElastic;
use prisma::mesh_gen::{surface_q4, triangles};
use prisma::*;

const E: f64 = 200.0;
const NU: f64 = 0.3;

type V3 = [f64; 3];

fn model(coords: Vec<f64>, conn: &[u32], section: V3) -> (GlobalData, PluginManager) {
    model_of(4, coords, conn, section)
}
/// With 3 nodes, two triangles take the place of each quadrilateral.
fn model_of(
    nodes: usize,
    coords: Vec<f64>,
    conn: &[u32],
    [e, nu, h]: V3,
) -> (GlobalData, PluginManager) {
    let shell = Shell::new(LinearElastic);
    let (shell, conn) = match nodes {
        3 => (shell.triangle(), triangles(conn)),
        _ => (shell, conn.to_vec()),
    };
    let kernel = shell.name().to_string();
    let mut plugins = PluginManager::new();
    plugins.add(ShellPlugin::from(shell)).unwrap();
    let mut data = GlobalData::new(3, 6, coords).unwrap();
    data.add_block("shell", nodes, &conn, &[&kernel]).unwrap();
    plugins.setup(&mut data).unwrap();
    let values = [
        ("youngs_modulus", e),
        ("poisson_ratio", nu),
        ("thickness", h),
    ];
    for (name, v) in values {
        data.field_mut(name).unwrap().fill(v);
    }
    (data, plugins)
}

fn rnd(i: usize) -> f64 {
    let x = (i as f64 * 12.9898 + 4.1414).sin() * 43758.5453;
    2.0 * (x - x.floor()) - 1.0
}

/// Curved, distorted and warped patch of 4 x 4 elements.
fn curved() -> (Vec<f64>, Vec<u32>) {
    let (mut x, conn) = surface_q4([4, 4], |u, v| [u, 1.2 * v, 0.3 * u * u - 0.2 * u * v]);
    for (i, x) in x.iter_mut().enumerate() {
        *x += 0.03 * rnd(i);
    }
    (x, conn)
}

/// Axes of a plane that is not aligned with the global axes.
fn axes() -> [V3; 3] {
    let (s, c) = 0.7f64.sin_cos();
    let (t, d) = 0.4f64.sin_cos();
    [[c, s, 0.0], [-s * d, c * d, t], [s * t, -c * t, d]]
}
fn combine(c: V3) -> V3 {
    let a = axes();
    [0, 1, 2].map(|i| c[0] * a[0][i] + c[1] * a[1][i] + c[2] * a[2][i])
}
fn local(x: &[f64]) -> V3 {
    axes().map(|a| a[0] * x[0] + a[1] * x[1] + a[2] * x[2])
}

/// Rectangle `lx x ly` in the inclined plane, `n` elements per side, with interior
/// nodes moved. Also returns which nodes are on the boundary.
fn plate(n: usize, [lx, ly]: [f64; 2], distort: f64) -> (Vec<f64>, Vec<u32>, Vec<bool>) {
    let inside = |p: f64| p > 1e-9 && p < 1.0 - 1e-9;
    let mut boundary = Vec::new();
    let shift = |k: usize| distort * rnd(k) / n as f64;
    let i = std::cell::Cell::new(0);
    let edge = std::cell::RefCell::new(&mut boundary);
    let (x, conn) = surface_q4([n, n], |u, v| {
        i.set(i.get() + 1);
        let free = inside(u) && inside(v);
        edge.borrow_mut().push(!free);
        let (du, dv) = if free {
            (shift(2 * i.get()), shift(2 * i.get() + 1))
        } else {
            (0.0, 0.0)
        };
        combine([lx * (u + du), ly * (v + dv), 0.0])
    });
    (x, conn, boundary)
}

fn solve(data: &mut GlobalData, plugins: &PluginManager, bc: &[(usize, f64)]) {
    let (mut k, r) = cpu::assemble(data, plugins).unwrap();
    let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
    solver::apply_dirichlet(&mut k, &mut rhs, bc);
    let mut u = vec![0.0; rhs.len()];
    solver::amg_pcg(&k, data, &rhs, &mut u, 1e-11, 5000).unwrap();
    data.field_mut(names::DISPLACEMENT).unwrap().data = u;
    cpu::assemble(data, plugins).unwrap(); // stresses
}

/// Compare the stresses with components 11, 22, 12 in the inclined plane.
fn check_stress(data: &GlobalData, name: &str, [s1, s2, s12]: V3, tol: f64) {
    let [a, b, _] = axes();
    let size = s1.abs() + s2.abs() + s12.abs();
    for (e, s) in data.field(name).unwrap().data.chunks(6).enumerate() {
        for (v, (i, j)) in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
            .into_iter()
            .enumerate()
        {
            let exact = s1 * a[i] * a[j] + s2 * b[i] * b[j] + s12 * (a[i] * b[j] + a[j] * b[i]);
            let error = (s[v] - exact).abs() / size;
            assert!(
                error < tol,
                "{name} of element {e}, component {v}: {} != {exact}",
                s[v]
            );
        }
    }
}

/// Prescribes `exact` at the boundary and checks that the interior follows.
fn patch(exact: impl Fn(V3) -> [V3; 2], top: V3, bottom: V3) {
    patch_of(4, &exact, top, bottom);
    patch_of(3, &exact, top, bottom);
}
fn patch_of(nodes: usize, exact: impl Fn(V3) -> [V3; 2], top: V3, bottom: V3) {
    let (x, conn, boundary) = plate(4, [2.0, 1.5], 0.25);
    let (mut data, plugins) = model_of(nodes, x.clone(), &conn, [E, NU, 0.05]);
    let expected: Vec<f64> = (x.chunks(3))
        .flat_map(|x| exact(local(x)).into_iter().flat_map(combine))
        .collect();
    let bc: Vec<_> = (expected.iter().enumerate())
        .filter(|(i, _)| boundary[i / 6])
        .map(|(i, &v)| (i, v))
        .collect();
    solve(&mut data, &plugins, &bc);
    let size = expected.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    for (i, (u, v)) in (data.field(names::DISPLACEMENT).unwrap().data.iter())
        .zip(&expected)
        .enumerate()
    {
        assert!((u - v).abs() < 1e-7 * size, "dof {i}: {u} != {v}");
    }
    check_stress(&data, "stress_top", top, 1e-6);
    check_stress(&data, "stress_bottom", bottom, 1e-6);
}

fn plane_stress([e1, e2, g]: V3) -> V3 {
    let c = E / (1.0 - NU * NU);
    [
        c * (e1 + NU * e2),
        c * (e2 + NU * e1),
        0.5 * E / (1.0 + NU) * g,
    ]
}

#[test]
fn membrane_patch_test() {
    // displacement gradient [[a, b], [c, d]], rotation (c - b) / 2 about the normal
    let [a, b, c, d] = [1e-3, 2e-3, -0.5e-3, 0.7e-3];
    let stress = plane_stress([a, d, b + c]);
    let exact = |x: V3| {
        let u = [a * x[0] + b * x[1], c * x[0] + d * x[1], 0.0];
        [u, [0.0, 0.0, 0.5 * (c - b)]]
    };
    patch(exact, stress, stress);
}

#[test]
fn bending_patch_test() {
    // w = (a x^2 + b y^2) / 2 + c x y without transverse shear
    let [a, b, c] = [1e-3, -2e-3, 0.8e-3];
    let exact = |x: V3| {
        let w = 0.5 * (a * x[0] * x[0] + b * x[1] * x[1]) + c * x[0] * x[1];
        let (wx, wy) = (a * x[0] + c * x[1], b * x[1] + c * x[0]);
        [[0.0, 0.0, w], [wy, -wx, 0.0]]
    };
    let top = plane_stress([a, b, 2.0 * c].map(|k| -0.025 * k));
    patch(exact, top, top.map(|s| -s));
}

#[test]
fn transverse_shear_patch_test() {
    for nodes in [4, 3] {
        transverse_shear_patch_test_of(nodes);
    }
}
fn transverse_shear_patch_test_of(nodes: usize) {
    // w = a x + b y without rotation: strain only from transverse shear
    let exact = |x: V3| [[0.0, 0.0, 1e-3 * x[0] - 2e-3 * x[1]], [0.0; 3]];
    let (x, conn, _) = plate(4, [2.0, 1.5], 0.25);
    let (mut data, plugins) = model_of(nodes, x.clone(), &conn, [E, NU, 0.05]);
    data.field_mut(names::DISPLACEMENT).unwrap().data = (x.chunks(3))
        .flat_map(|x| exact(local(x)).into_iter().flat_map(combine))
        .collect();
    let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
    let u = &data.field(names::DISPLACEMENT).unwrap().data;
    let energy: f64 = r.iter().zip(u).map(|(r, u)| 0.5 * r * u).sum();
    let g = 0.5 * E / (1.0 + NU);
    let exact = 0.5 * 5.0 / 6.0 * g * 5e-6 * 3.0 * 0.05;
    assert!((energy / exact - 1.0).abs() < 1e-10, "{energy} != {exact}");
}

#[test]
fn stiffness_is_symmetric_consistent_and_free_of_force_in_rigid_motion() {
    for nodes in [4, 3] {
        stiffness_is_symmetric_consistent_and_free_of_force_in_rigid_motion_of(nodes);
    }
}
fn stiffness_is_symmetric_consistent_and_free_of_force_in_rigid_motion_of(nodes: usize) {
    let (x, conn) = curved();
    let (mut data, plugins) = model_of(nodes, x.clone(), &conn, [E, NU, 0.1]);
    let modes = NearNullspace::shell_rigid_body_modes(&x);
    let (k, _) = cpu::assemble(&mut data, &plugins).unwrap();
    let size = k.values.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    let n = data.num_dofs();
    for m in 0..6 {
        let mode: Vec<f64> = (0..n).map(|i| modes.data[6 * i + m]).collect();
        let mut f = vec![0.0; n];
        k.spmv(&mode, &mut f);
        assert!(f.iter().all(|f| f.abs() < 1e-12 * size), "mode {m}");
    }
    let u: Vec<f64> = (0..n).map(rnd).collect();
    let mut ku = vec![0.0; n];
    k.spmv(&u, &mut ku);
    data.field_mut(names::DISPLACEMENT).unwrap().data = u;
    let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
    for i in 0..n {
        assert!(
            (r[i] - ku[i]).abs() < 1e-11 * size,
            "R differs from K u at dof {i}"
        );
        for s in k.pattern.row_ptr[i] as usize..k.pattern.row_ptr[i + 1] as usize {
            let t = k.pattern.find(k.pattern.col_idx[s] as usize, i).unwrap();
            assert!((k.values[s] - k.values[t]).abs() < 1e-13 * size);
        }
    }
}

/// `K` of one element has exactly six modes without energy: no spurious ones.
#[test]
fn only_rigid_body_modes_have_no_energy() {
    let x = vec![
        0.0, 0.0, 0.0, 1.1, 0.1, 0.05, 1.0, 0.9, -0.05, -0.1, 1.0, 0.04,
    ];
    let (mut data, plugins) = model(x, &[0, 1, 2, 3], [E, NU, 0.1]);
    let (k, _) = cpu::assemble(&mut data, &plugins).unwrap();
    check_modes(&k);
    // one triangle: `model_of` would make two
    let mut plugins = PluginManager::new();
    plugins
        .add(ShellPlugin::from(Shell::new(LinearElastic).triangle()))
        .unwrap();
    let x = vec![0.0, 0.0, 0.0, 1.1, 0.1, 0.05, 0.2, 0.9, -0.05];
    let mut data = GlobalData::new(3, 6, x).unwrap();
    data.add_block("shell", 3, &[0, 1, 2], &["shell3_elastic"])
        .unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("thickness").unwrap().fill(0.1);
    check_modes(&cpu::assemble(&mut data, &plugins).unwrap().0);
}
fn check_modes(k: &CsrMatrix) {
    let n = k.nrows();
    let mut a = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            a[i][j] = k.values[k.pattern.find(i, j).unwrap()];
        }
    }
    // eigenvalues by Jacobi rotations
    for _ in 0..30 {
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
                let (s, c) = theta.sin_cos();
                for row in a.iter_mut() {
                    (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
                }
                for i in 0..n {
                    (a[p][i], a[q][i]) = (c * a[p][i] - s * a[q][i], s * a[p][i] + c * a[q][i]);
                }
            }
        }
    }
    let mut eigenvalues: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
    eigenvalues.sort_by(f64::total_cmp);
    let max = eigenvalues[n - 1];
    assert!(
        eigenvalues[..6].iter().all(|v| v.abs() < 1e-13 * max),
        "{eigenvalues:?}"
    );
    assert!(eigenvalues[6] > 1e-7 * max, "{eigenvalues:?}");
}

/// Clamped square plate under uniform load. Thin: Kirchhoff, 0.00126532 q L^4 / D.
/// The same mesh must do for any thickness, or the element locks in shear.
#[test]
fn clamped_plate_does_not_lock() {
    for nodes in [4, 3] {
        clamped_plate_does_not_lock_of(nodes);
    }
}
fn clamped_plate_does_not_lock_of(nodes: usize) {
    for h in [1e-1, 1e-2, 1e-3, 1e-4] {
        let n = 16;
        let (x, conn, boundary) = plate(n, [1.0, 1.0], 0.0);
        let (mut data, plugins) = model_of(nodes, x, &conn, [E, NU, h]);
        let normal = axes()[2];
        let q = h.powi(3);
        let elems = 0..data.num_elements();
        add_area_load(&mut data, elems, normal.map(|c| q * c)).unwrap();
        let load: f64 = (data.field(names::EXTERNAL_FORCE).unwrap().data.chunks(6))
            .map(|f| f[0] * normal[0] + f[1] * normal[1] + f[2] * normal[2])
            .sum();
        assert!((load / q - 1.0).abs() < 1e-12);
        let bc: Vec<_> = (0..data.num_dofs())
            .filter(|i| boundary[i / 6])
            .map(|i| (i, 0.0))
            .collect();
        solve(&mut data, &plugins, &bc);
        let u = data
            .field(names::DISPLACEMENT)
            .unwrap()
            .entity((n / 2) * (n + 2));
        let w = u[0] * normal[0] + u[1] * normal[1] + u[2] * normal[2];
        let d = E * h.powi(3) / (12.0 * (1.0 - NU * NU));
        let ratio = w / (0.00126532 * q / d);
        println!("{nodes} nodes, h = {h:e}: {ratio:.4}");
        // the thick plate is softer: 0.001505 (Reissner-Mindlin, h/L = 0.1)
        let expected = if h == 1e-1 {
            0.001505 / 0.00126532
        } else {
            1.0
        };
        let tol = if nodes == 4 { 0.01 } else { 0.08 };
        assert!((ratio / expected - 1.0).abs() < tol, "h = {h}: {ratio}");
    }
}

/// Folds stay sharp, smooth surfaces get the average normal.
#[test]
fn directors() {
    let coords = vec![
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, // flat
        2.0, 0.0, 0.2, 2.0, 1.0, 0.2, // slightly inclined
        0.0, 0.0, 1.0, 0.0, 1.0, 1.0, // upright
    ];
    let conn = [0, 1, 2, 3, 1, 4, 5, 2, 6, 0, 3, 7];
    let (data, _) = model(coords, &conn, [E, NU, 0.1]);
    let d = |e: usize, a: usize| data.field("director").unwrap().entity(e)[3 * a..][..3].to_vec();
    assert_eq!(d(0, 0), [0.0, 0.0, 1.0]);
    assert_eq!(d(2, 1), [1.0, 0.0, 0.0]);
    assert_eq!(d(0, 1), d(1, 0));
    assert!(d(0, 1)[0] < -0.05 && d(0, 1)[2] > 0.9);

    let mut plugins = PluginManager::new();
    plugins.add(ShellPlugin::new(LinearElastic)).unwrap();
    let mut flat = GlobalData::new(3, 6, vec![0.0; 12]).unwrap();
    flat.add_block("shell", 4, &[0, 1, 2, 3], &[SHELL_KERNEL])
        .unwrap();
    assert!(
        plugins
            .setup(&mut flat)
            .unwrap_err()
            .to_string()
            .contains("no area")
    );
}

/// An eighth of the pinched cylinder, with directors from `setup`: on 32 x 32 elements close to the reference 1.8248e-5. SA-AMG needs about
/// as many iterations on the finer mesh.
#[test]
fn pinched_cylinder() {
    for nodes in [4, 3] {
        pinched_cylinder_of(nodes);
    }
}
fn pinched_cylinder_of(nodes: usize) {
    let mut iterations = Vec::new();
    // the triangles are stiffer
    let limits = if nodes == 4 {
        [0.90, 0.97]
    } else {
        [0.82, 0.94]
    };
    for (n, low) in [16, 32].into_iter().zip(limits) {
        let map = |u: f64, v: f64| {
            let (s, c) = (v * std::f64::consts::FRAC_PI_2).sin_cos();
            [300.0 * u, 300.0 * s, 300.0 * c]
        };
        let (x, conn) = surface_q4([n, n], map);
        let (mut data, plugins) = model_of(nodes, x.clone(), &conn, [3e6, 0.3, 3.0]);
        let mut bc = Vec::new();
        for (i, x) in x.chunks(3).enumerate() {
            let mut fix = |dofs: &[usize]| bc.extend(dofs.iter().map(|c| (6 * i + c, 0.0)));
            if x[0] < 1e-9 {
                fix(&[1, 2]);
            }
            if x[0] > 300.0 - 1e-9 {
                fix(&[0, 4, 5]);
            }
            if x[1] < 1e-9 {
                fix(&[1, 3, 5]);
            }
            if x[2] < 1e-9 {
                fix(&[2, 3, 4]);
            }
        }
        let dof = 6 * n + 2;
        data.field_mut(names::EXTERNAL_FORCE).unwrap().data[dof] = -0.25;
        let (mut k, r) = cpu::assemble(&mut data, &plugins).unwrap();
        let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
        solver::apply_dirichlet(&mut k, &mut rhs, &bc);
        let mut u = vec![0.0; rhs.len()];
        let mut amg = Amg::for_model(&k, &data, &AmgOptions::default()).unwrap();
        let stats = solver::pcg_with(&k, &rhs, &mut u, &mut amg, 1e-9, 1000).unwrap();
        let ratio = u[dof] / -1.8248e-5;
        println!(
            "{nodes} nodes, {n}: {ratio:.4}, {} iterations",
            stats.iterations
        );
        assert!(ratio > low && ratio < 1.01, "{n}: {ratio}");
        iterations.push(stats.iterations);
    }
    assert!(2 * iterations[1] < 3 * iterations[0], "{iterations:?}");
}

#[test]
fn gpu_matches_cpu() {
    for nodes in [4, 3] {
        gpu_matches_cpu_of(nodes);
    }
}
fn gpu_matches_cpu_of(nodes: usize) {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let mut precisions = vec![(Precision::F32, 2e-4)];
    if ctx.supports_f64() {
        precisions.push((Precision::F64, 1e-11));
    }
    let (x, conn) = curved();
    let (mut data, plugins) = model_of(nodes, x, &conn, [E, NU, 0.1]);
    let fields = [
        ("youngs_modulus", E, 50.0),
        ("thickness", 0.1, 0.03),
        ("poisson_ratio", 0.2, 0.1),
    ];
    for (name, mean, spread) in fields {
        for (e, v) in data.field_mut(name).unwrap().data.iter_mut().enumerate() {
            *v = mean + spread * rnd(e);
        }
    }
    for name in [names::DISPLACEMENT, names::EXTERNAL_FORCE] {
        for (i, v) in data.field_mut(name).unwrap().data.iter_mut().enumerate() {
            *v = 1e-2 * rnd(i + 7);
        }
    }
    let close = |a: &[f64], b: &[f64], tol: f64, what: &str| {
        let size = b.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        let error = a
            .iter()
            .zip(b)
            .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()))
            / size;
        println!("{what}: {error:e}");
        assert!(a.len() == b.len() && error < tol, "{what}: {error:e}");
    };
    let mut on_device = data.clone();
    let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
    for (precision, tol) in precisions {
        let asm = GpuAssembler::with_precision(&ctx, &on_device, &plugins, precision).unwrap();
        asm.assemble();
        close(
            &asm.download_stiffness().unwrap().values,
            &k.values,
            tol,
            "K",
        );
        close(&asm.download_residual().unwrap(), &r, tol, "R");
        for name in ["stress_top", "stress_bottom"] {
            asm.download_field(&mut on_device, name).unwrap();
            let expected = &data.field(name).unwrap().data;
            close(&on_device.field(name).unwrap().data, expected, tol, name);
        }
    }
}

#[test]
fn vtk_has_quadrilaterals_and_vectors() {
    let (x, conn) = curved();
    let (data, _) = model(x, &conn, [E, NU, 0.1]);
    let path = std::env::temp_dir().join(format!("prisma_shell_{}.vtk", std::process::id()));
    io::write_vtk(&data, &path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(text.contains("CELL_TYPES 16\n9\n"));
    // the first field and the only active vector, for warping
    assert!(text.contains("\nPOINT_DATA 25\nVECTORS displacement double\n"));
    assert_eq!(text.matches("VECTORS").count(), 1);
    for name in ["rotation", "external_force", "external_moment"] {
        assert!(text.contains(&format!("\n{name} 3 25 double\n")), "{name}");
    }
}
