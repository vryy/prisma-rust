//! Kirchhoff-Love shell on NURBS: patch tests, plates against closed forms, a pinched
//! cylinder, symmetry with tied dofs, and GPU against CPU.

#![allow(clippy::needless_range_loop)] // index loops read best in tensor code

use prisma::amg::NearNullspace;
use prisma::elements::{KirchhoffLove, KirchhoffLovePlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::nurbs::{NurbsMesh, Patch, arc};
use prisma::*;
use std::f64::consts::FRAC_PI_2;

const E: f64 = 200.0;
const NU: f64 = 0.3;

type V3 = [f64; 3];

fn model(mesh: &NurbsMesh, [e, nu, h]: V3) -> (GlobalData, PluginManager) {
    let shell = KirchhoffLove::new(mesh.degree).unwrap();
    let mut plugins = PluginManager::new();
    plugins
        .add(KirchhoffLovePlugin::new(mesh.degree).unwrap())
        .unwrap();
    let mut data = GlobalData::new(3, 3, mesh.coords.clone()).unwrap();
    let elems = shell.add_block(&mut data, "shell", mesh).unwrap();
    plugins.setup(&mut data).unwrap();
    shell.init_block(&mut data, elems, mesh).unwrap();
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

/// Patch of a function that is quadratic in each of `u` and `v`.
fn quadratic(f: impl Fn(f64, f64) -> V3) -> Patch {
    // Bernstein coefficients from the values at 0, 1/2 and 1
    const C: [V3; 3] = [[1.0, 0.0, 0.0], [-0.5, 2.0, -0.5], [0.0, 0.0, 1.0]];
    Patch::new([2, 2], |i, j| {
        let mut p = [0.0, 0.0, 0.0, 1.0];
        for a in 0..3 {
            for b in 0..3 {
                let x = f(0.5 * a as f64, 0.5 * b as f64);
                (0..3).for_each(|k| p[k] += C[i][a] * C[j][b] * x[k]);
            }
        }
        p
    })
}

/// Doubly curved, distorted, and rational.
fn curved(degree: usize) -> NurbsMesh {
    let u = arc(1.1);
    let patch = Patch::new([2, 2], |i, j| {
        let (s, w) = (0.5 * j as f64, 1.0 + 0.2 * rnd(3 * i + j).abs());
        let [x, y, q] = u[i];
        let r = 1.0 + 0.3 * s * s;
        [w * x * r, w * y * r + 0.1 * w * q * s, w * q * s, w * q]
    });
    patch.refine(degree, [4, 3]).unwrap()
}

fn solve(
    data: &mut GlobalData,
    plugins: &PluginManager,
    bc: &[(usize, f64)],
    ties: &[(usize, usize)],
) -> Vec<f64> {
    let (mut k, r) = cpu::assemble(data, plugins).unwrap();
    let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
    solver::tie_dofs(&mut k, &mut rhs, ties).unwrap();
    solver::apply_dirichlet(&mut k, &mut rhs, bc);
    let mut u = vec![0.0; rhs.len()];
    solver::amg_pcg(&k, data, &rhs, &mut u, 1e-11, 5000).unwrap();
    solver::copy_tied(&mut u, ties).unwrap();
    data.field_mut(names::DISPLACEMENT).unwrap().data = u.clone();
    cpu::assemble(data, plugins).unwrap(); // stresses
    u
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

/// Prescribes `exact`, a polynomial in the coordinates of an inclined plane, on the two
/// outer rows of control points of a trapezoid, and checks that the interior follows,
/// with the stress 11, 22, 12 on both faces.
fn patch_test(exact: impl Fn(f64, f64) -> V3, top: V3, bottom: V3) {
    // bilinear in u and v, so the squares of x and y are quadratic
    let place = |u: f64, v: f64| {
        [
            2.0 * u + 0.4 * v - 0.3 * u * v,
            1.5 * v + 0.2 * u + 0.5 * u * v,
        ]
    };
    for degree in [2, 3, 4] {
        let refine = |p: Patch| p.refine(degree, [6, 5]).unwrap();
        let mesh = refine(quadratic(|u, v| {
            let [x, y] = place(u, v);
            combine([x, y, 0.0])
        }));
        let expected = refine(quadratic(|u, v| {
            let [x, y] = place(u, v);
            combine(exact(x, y))
        }))
        .coords;
        let (mut data, plugins) = model(&mesh, [E, NU, 0.05]);
        let [nu, nv] = mesh.size();
        let outer = |i: usize, n: usize| i < 2 || i + 2 >= n;
        let bc: Vec<_> = (expected.iter().enumerate())
            .filter(|(d, _)| outer(d / 3 % nu, nu) || outer(d / 3 / nu, nv))
            .map(|(d, &v)| (d, v))
            .collect();
        assert!(bc.len() < expected.len());
        let u = solve(&mut data, &plugins, &bc, &[]);
        let size = expected.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        for (d, (u, v)) in u.iter().zip(&expected).enumerate() {
            assert!(
                (u - v).abs() < 1e-7 * size,
                "degree {degree}, dof {d}: {u} != {v}"
            );
        }
        let [a, b, _] = axes();
        for (name, [s1, s2, s12]) in [("stress_top", top), ("stress_bottom", bottom)] {
            for s in data.field(name).unwrap().data.chunks(6) {
                let pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)];
                for (s, (i, j)) in s.iter().zip(pairs) {
                    let exact =
                        s1 * a[i] * a[j] + s2 * b[i] * b[j] + s12 * (a[i] * b[j] + a[j] * b[i]);
                    let scale = s1.abs() + s2.abs() + s12.abs();
                    assert!((s - exact).abs() < 1e-5 * scale, "{name}: {s} != {exact}");
                }
            }
        }
    }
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
    let [a, b, c, d] = [1e-3, 2e-3, -0.5e-3, 0.7e-3];
    let stress = plane_stress([a, d, b + c]);
    patch_test(|x, y| [a * x + b * y, c * x + d * y, 0.0], stress, stress);
}

#[test]
fn bending_patch_test() {
    let [a, b, c] = [1e-3, -2e-3, 0.8e-3];
    let top = plane_stress([a, b, 2.0 * c].map(|k| -0.025 * k));
    let w = |x: f64, y: f64| [0.0, 0.0, 0.5 * (a * x * x + b * y * y) + c * x * y];
    patch_test(w, top, top.map(|s| -s));
}

#[test]
fn stiffness_is_symmetric_consistent_and_free_of_force_in_rigid_motion() {
    for degree in [2, 3, 4] {
        let mesh = curved(degree);
        let (mut data, plugins) = model(&mesh, [E, NU, 0.1]);
        let (k, _) = cpu::assemble(&mut data, &plugins).unwrap();
        let size = k.values.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        let modes = NearNullspace::rigid_body_modes(&mesh.coords, 3);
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
}

/// The strains against finite differences of the metric and the normal of the deformed
/// surface: the energy of a small random displacement.
#[test]
fn energy_matches_the_deformed_surface() {
    let mesh = curved(3);
    let (h, step) = (0.1, 1e-5);
    let (mut data, plugins) = model(&mesh, [E, NU, h]);
    let u: Vec<f64> = (0..data.num_dofs()).map(|i| 0.1 * rnd(i)).collect();
    data.field_mut(names::DISPLACEMENT).unwrap().data = u.clone();
    let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
    let energy: f64 = r.iter().zip(&u).map(|(r, u)| 0.5 * r * u).sum();

    // first and second fundamental forms at a point, from differences of the position
    let forms = |x: &[f64], s: f64, t: f64| {
        let d = 1e-3;
        let p = |i: i32, j: i32| -> V3 { mesh.eval(x, s + i as f64 * d, t + j as f64 * d) };
        let mix = |f: &dyn Fn(usize) -> f64| [f(0), f(1), f(2)];
        // fourth order; the surface is a polynomial of low degree within an element
        let d1 = |a: V3, b: V3, c: V3, e: V3| {
            mix(&|k| (a[k] - 8.0 * b[k] + 8.0 * c[k] - e[k]) / (12.0 * d))
        };
        let d2 = |a: V3, b: V3, o: V3, c: V3, e: V3| {
            mix(&|k| (-a[k] + 16.0 * b[k] - 30.0 * o[k] + 16.0 * c[k] - e[k]) / (12.0 * d * d))
        };
        let row = |j: i32| d1(p(-2, j), p(-1, j), p(1, j), p(2, j));
        let a1 = row(0);
        let a2 = d1(p(0, -2), p(0, -1), p(0, 1), p(0, 2));
        let a11 = d2(p(-2, 0), p(-1, 0), p(0, 0), p(1, 0), p(2, 0));
        let a22 = d2(p(0, -2), p(0, -1), p(0, 0), p(0, 1), p(0, 2));
        let a12 = d1(row(-2), row(-1), row(1), row(2));
        let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let n = [
            a1[1] * a2[2] - a1[2] * a2[1],
            a1[2] * a2[0] - a1[0] * a2[2],
            a1[0] * a2[1] - a1[1] * a2[0],
        ];
        let area = dot(n, n).sqrt();
        let n = n.map(|v| v / area);
        let metric = [dot(a1, a1), dot(a2, a2), dot(a1, a2)];
        (metric, [dot(a11, n), dot(a22, n), dot(a12, n)], area)
    };
    let moved =
        |f: f64| -> Vec<f64> { mesh.coords.iter().zip(&u).map(|(x, u)| x + f * u).collect() };
    let (plus, minus) = (moved(step), moved(-step));
    let mut sum = 0.0;
    let gauss = [
        (0.5 - 0.5 * 0.861136311594053, 0.5 * 0.347854845137454),
        (0.5 - 0.5 * 0.339981043584856, 0.5 * 0.652145154862546),
        (0.5 + 0.5 * 0.339981043584856, 0.5 * 0.652145154862546),
        (0.5 + 0.5 * 0.861136311594053, 0.5 * 0.347854845137454),
    ];
    let [nu, nv] = mesh.n;
    for e in 0..nu * nv {
        for (r, wr) in gauss {
            for (q, wq) in gauss {
                let s = ((e % nu) as f64 + r) / nu as f64;
                let t = ((e / nu) as f64 + q) / nv as f64;
                let (g, _, area) = forms(&mesh.coords, s, t);
                let (gp, bp, _) = forms(&plus, s, t);
                let (gm, bm, _) = forms(&minus, s, t);
                let det = g[0] * g[1] - g[2] * g[2];
                let inv = [g[1] / det, g[0] / det, -g[2] / det];
                // 1/2 C e : e with C from the inverse metric
                let quad = |e: V3| {
                    let trace = inv[0] * e[0] + inv[1] * e[1] + 2.0 * inv[2] * e[2];
                    let i = [[inv[0], inv[2]], [inv[2], inv[1]]];
                    let e = [[e[0], e[2]], [e[2], e[1]]];
                    let mut square = 0.0;
                    for (a, b, c, d) in (0..16).map(|k| (k & 1, k >> 1 & 1, k >> 2 & 1, k >> 3)) {
                        square += i[a][c] * i[b][d] * e[a][b] * e[c][d];
                    }
                    0.5 * E / (1.0 - NU * NU) * (NU * trace * trace + (1.0 - NU) * square)
                };
                let strain = [0, 1, 2].map(|k| (gp[k] - gm[k]) / (4.0 * step));
                let curvature = [0, 1, 2].map(|k| (bm[k] - bp[k]) / (2.0 * step));
                let w = area * wr * wq / (nu * nv) as f64;
                sum += w * (h * quad(strain) + h.powi(3) / 12.0 * quad(curvature));
            }
        }
    }
    assert!((energy / sum - 1.0).abs() < 1e-3, "{energy} != {sum}");
}

/// Square plate under uniform load, simply supported and clamped, against the series
/// solution 0.00406235 and 0.00126532 q L^4 / D. A quarter with ties for the symmetry
/// gives the same as the whole plate.
#[test]
fn plates_and_symmetry_with_tied_dofs() {
    let h: f64 = 1e-3;
    let d = E * h.powi(3) / (12.0 * (1.0 - NU * NU));
    for degree in [2, 3] {
        for (clamped, exact) in [(false, 0.00406235), (true, 0.00126532)] {
            let deflection = |quarter: bool, n: usize| {
                let (n, l) = if quarter { (n / 2, 0.5) } else { (n, 1.0) };
                let plate = quadratic(|u, v| [l * u, l * v, 0.0]);
                let mesh = plate.refine(degree, [n, n]).unwrap();
                let (mut data, plugins) = model(&mesh, [E, NU, h]);
                let shell = KirchhoffLove::new(degree).unwrap();
                let elems = 0..mesh.num_elements();
                let load = [0.0, 0.0, d];
                shell.add_area_load(&mut data, elems, load).unwrap();
                let total: f64 = data.field(names::EXTERNAL_FORCE).unwrap().data.iter().sum();
                assert!((total / (d * l * l) - 1.0).abs() < 1e-12);
                let m = mesh.size()[0];
                let (mut bc, mut ties) = (vec![], vec![]);
                for a in 0..m * m {
                    let (i, j) = (a % m, a / m);
                    bc.extend([(3 * a, 0.0), (3 * a + 1, 0.0)]); // only bending
                    let far = |i: usize| !quarter && i + 1 + clamped as usize >= m;
                    let near = |i: usize| i <= clamped as usize;
                    if near(i) || near(j) || far(i) || far(j) {
                        bc.push((3 * a + 2, 0.0));
                    } else if quarter && i == m - 1 {
                        ties.push((3 * a + 2, 3 * (a - 1) + 2));
                    } else if quarter && j == m - 1 {
                        ties.push((3 * a + 2, 3 * (a - m) + 2));
                    }
                }
                let u = solve(&mut data, &plugins, &bc, &ties);
                let centre = if quarter { 1.0 } else { 0.5 };
                mesh.eval::<3>(&u, centre, centre)[2]
            };
            let (coarse, whole) = (deflection(false, 8), deflection(false, 16));
            let quarter = deflection(true, 16);
            assert!((quarter / whole - 1.0).abs() < 1e-7, "{quarter} != {whole}");
            let [coarse, fine] = [coarse, whole].map(|w| (w / exact - 1.0).abs());
            println!("degree {degree}, clamped {clamped}: errors {coarse:.1e}, {fine:.1e}");
            if degree == 2 {
                // of second order
                assert!(fine < 0.015 && fine < coarse / 3.5, "{coarse}, {fine}");
            } else {
                assert!(fine < 5e-5, "{fine}");
            }
        }
    }
}

#[test]
fn ties_that_cannot_work_are_errors() {
    let mesh = curved(2);
    let (mut data, plugins) = model(&mesh, [E, NU, 0.1]);
    let (k, _) = cpu::assemble(&mut data, &plugins).unwrap();
    let n = data.num_dofs();
    let tie = |ties: &[(usize, usize)]| {
        let error = solver::tie_dofs(&mut k.clone(), &mut vec![0.0; n], ties);
        error.unwrap_err().to_string()
    };
    assert!(tie(&[(0, n - 3)]).contains("not coupled"));
    assert!(tie(&[(0, 3), (0, 6)]).contains("tied twice"));
}

/// An eighth of the pinched cylinder: 1.8248e-5 under the load.
#[test]
fn pinched_cylinder() {
    let v = arc(FRAC_PI_2);
    let patch = Patch::new([1, 2], |i, j| {
        let [z, y, w] = v[j];
        [300.0 * i as f64 * w, 300.0 * y, 300.0 * z, w]
    });
    let mesh = patch.refine(3, [16, 16]).unwrap();
    let (mut data, plugins) = model(&mesh, [3e6, 0.3, 3.0]);
    let m = mesh.size()[0];
    let (mut bc, mut ties) = (vec![], vec![]);
    // symmetric at the last column, the first and the last row
    for i in 0..m {
        let edges = [
            (mesh.node(m - 1, i), mesh.node(m - 2, i), 0),
            (mesh.node(i, 0), mesh.node(i, 1), 1),
            (mesh.node(i, m - 1), mesh.node(i, m - 2), 2),
        ];
        for (a, next, normal) in edges {
            bc.push((3 * a + normal, 0.0));
            for c in (0..3).filter(|&c| c != normal) {
                if !ties.iter().any(|t: &(usize, usize)| t.0 == 3 * a + c) {
                    ties.push((3 * a + c, 3 * next + c));
                }
            }
        }
        // the diaphragm
        bc.extend([1, 2].map(|c| (3 * mesh.node(0, i) + c, 0.0)));
    }
    // rows tied to a support are supported, too
    for _ in 0..2 {
        for &(a, b) in &ties {
            for (from, to) in [(a, b), (b, a)] {
                if bc.contains(&(from, 0.0)) && !bc.contains(&(to, 0.0)) {
                    bc.push((to, 0.0));
                }
            }
        }
    }
    let dof = 3 * mesh.node(m - 1, 0) + 2;
    data.field_mut(names::EXTERNAL_FORCE).unwrap().data[dof] = -0.25;
    let u = solve(&mut data, &plugins, &bc, &ties);
    let ratio = u[dof] / -1.8248e-5;
    println!("{ratio:.4}");
    assert!(ratio > 0.985 && ratio < 1.0, "{ratio}");
}

#[test]
fn degrees_and_meshes_are_checked() {
    assert!(KirchhoffLove::new(1).is_err());
    let shell = KirchhoffLove::new(3).unwrap();
    let mesh = curved(2);
    let mut data = GlobalData::new(3, 3, mesh.coords.clone()).unwrap();
    assert!(shell.add_block(&mut data, "shell", &mesh).is_err());
}

#[test]
fn gpu_matches_cpu() {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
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
    for degree in [2, 3, 4] {
        let (mut data, plugins) = model(&curved(degree), [E, NU, 0.1]);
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
        let mut on_device = data.clone();
        let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
        let mut precisions = vec![(Precision::F32, 2e-4)];
        if ctx.supports_f64() {
            precisions.push((Precision::F64, 1e-11));
        }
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
}

#[test]
fn surface_export() {
    let (x, quads) = mesh_gen::surface_q4([3, 2], |u, v| [u, v, u * v]);
    let path = std::env::temp_dir().join(format!("prisma_surface_{}.vtk", std::process::id()));
    let fields = [("displacement", 3, x.clone())];
    io::write_vtk_surface(&x, &quads, &fields, &[("s", 1, vec![0.0; 6])], &path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("POLYGONS 6 30\n4 0 1 5 4\n") && text.contains("CELL_DATA 6\n"));
    assert!(text.contains("POINT_DATA 12\nVECTORS displacement double\n"));
    let bad = [("s", 1, vec![0.0; 5])];
    assert!(io::write_vtk_surface(&x, &quads, &[], &bad, &path).is_err());
    std::fs::remove_file(&path).unwrap();
}
