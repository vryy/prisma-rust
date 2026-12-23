//! Reduced integration with hourglass control (`Hex8::reduced`) and the
//! St. Venant-Kirchhoff material, at element level. Comparisons with CalculiX
//! are in `inp_model_tests.rs`.

#![allow(clippy::needless_range_loop)] // index loops read best in tensor code

use prisma::elements::{Hex8, Hex8Plugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{LinearElastic, NeoHookean, StVenantKirchhoff};
use prisma::*;

type Mat = [[f64; 3]; 3];

const E: f64 = 200.0;
const NU: f64 = 0.3;
const STRETCH: Mat = [[1.2, 0.3, 0.0], [-0.1, 0.9, 0.2], [0.1, 0.0, 1.1]];
/// Rotation about (1, 2, 3) by a large angle.
fn rotation() -> Mat {
    let (s, c) = 2.0f64.sin_cos();
    let n = [1.0, 2.0, 3.0].map(|v| v / 14f64.sqrt());
    let cross = [[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]];
    [0, 1, 2].map(|i| {
        [0, 1, 2]
            .map(|j| (if i == j { c } else { 0.0 }) + s * cross[i][j] + (1.0 - c) * n[i] * n[j])
    })
}
fn apply(m: &Mat, v: &[f64]) -> [f64; 3] {
    m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2])
}

fn rnd(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x % 2_000_001) as f64 / 1_000_000.0 - 1.0
}
fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}
#[track_caller]
fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let e = max_abs(&d) / max_abs(b);
    assert!(e <= tol, "relative error {e:e}");
}

fn small() -> Hex8 {
    Hex8::new(LinearElastic)
}
fn svk_tl() -> Hex8 {
    Hex8::with_kinematics(TotalLagrangian, StVenantKirchhoff::Material).unwrap()
}
fn svk_ul() -> Hex8 {
    Hex8::with_kinematics(UpdatedLagrangian, StVenantKirchhoff::Spatial).unwrap()
}
fn neo_ul() -> Hex8 {
    Hex8::with_kinematics(UpdatedLagrangian, NeoHookean::Spatial).unwrap()
}

/// Unit cube of `n`^3 elements; all nodes moved by up to `distort`.
fn model(n: usize, distort: f64, element: Hex8) -> (GlobalData, PluginManager) {
    let (mut coords, conn) = mesh_gen::box_hex8(n, n, n, 1.0, 1.0, 1.0);
    for (i, x) in coords.iter_mut().enumerate() {
        *x += distort * rnd(i);
    }
    let mut data = GlobalData::new(3, 3, coords).unwrap();
    data.add_block("solid", 8, &conn, &[element.name()])
        .unwrap();
    let mut p = PluginManager::new();
    p.add(Hex8Plugin::from(element)).unwrap();
    p.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(E);
    data.field_mut("poisson_ratio").unwrap().fill(NU);
    (data, p)
}

/// `u = f x - x` plus noise.
fn deform(data: &mut GlobalData, f: &Mat, noise: f64) {
    let u: Vec<f64> = (data.coords().data.chunks(3))
        .flat_map(|x| {
            let y = apply(f, x);
            [y[0] - x[0], y[1] - x[1], y[2] - x[2]]
        })
        .enumerate()
        .map(|(i, u)| u + noise * rnd(i + 5))
        .collect();
    data.field_mut(names::DISPLACEMENT).unwrap().data = u;
}

/// Dense K.
fn dense(k: &CsrMatrix) -> Vec<Vec<f64>> {
    let n = k.nrows();
    let at = |i, j| k.pattern.find(i, j).map_or(0.0, |s| k.values[s]);
    (0..n).map(|i| (0..n).map(|j| at(i, j)).collect()).collect()
}

/// Number of zero-energy modes: pivots of a symmetric elimination with diagonal
/// pivoting that are negligible (K is positive semidefinite).
fn zero_modes(k: &CsrMatrix) -> usize {
    let mut a = dense(k);
    let n = a.len();
    let scale = (0..n).fold(0.0f64, |m, i| m.max(a[i][i]));
    for s in 0..n {
        let p = (s..n).max_by(|&i, &j| a[i][i].total_cmp(&a[j][j])).unwrap();
        if a[p][p] < 1e-10 * scale {
            return n - s;
        }
        a.swap(s, p);
        a.iter_mut().for_each(|r| r.swap(s, p));
        for i in s + 1..n {
            let f = a[i][s] / a[s][s];
            for j in s..n {
                a[i][j] -= f * a[s][j];
            }
        }
    }
    0
}

#[test]
fn names() {
    let name = |e: Hex8| e.name().to_string();
    assert_eq!(name(small().reduced()), "hex8r_elastic");
    assert_eq!(name(svk_ul()), "hex8_ul_svk");
    assert_eq!(name(svk_ul().reduced().reduced_with(0.1)), "hex8r_ul_svk");
}

#[test]
fn hourglass_control_removes_exactly_the_spurious_modes() {
    for distort in [0.0, 0.15] {
        let modes = |e| {
            let (mut d, p) = model(1, distort, e);
            zero_modes(&cpu::assemble(&mut d, &p).unwrap().0)
        };
        assert_eq!(modes(small()), 6); // rigid body modes
        assert_eq!(modes(small().reduced()), 6);
        assert_eq!(modes(small().reduced_with(0.0)), 6 + 12); // hourglassing
    }
}

/// Stiffness of the hourglass mode u_x = y z of a unit cube, by hand.
#[test]
fn hourglass_stiffness_of_a_cube() {
    let c = 0.02;
    let (mut d, p) = model(1, 0.0, small().reduced_with(c));
    let h: Vec<f64> = (d.coords().data.chunks(3))
        .flat_map(|x| [(2.0 * x[1] - 1.0) * (2.0 * x[2] - 1.0), 0.0, 0.0])
        .collect();
    d.field_mut(names::DISPLACEMENT).unwrap().data = h.clone();
    let (_, r) = cpu::assemble(&mut d, &p).unwrap();
    // G_a = (+-1, +-1, +-1) / 4, so sum G.G = 1.5; amplitude gamma . u = 8
    let mu = E / (2.0 * (1.0 + NU));
    let expected: Vec<f64> = h.iter().map(|h| c * mu * 1.5 * 8.0 * h).collect();
    close(&r, &expected, 1e-13);
    assert!(max_abs(&d.field("stress").unwrap().data) < 1e-12);
}

/// A homogeneous deformation of a distorted mesh gives the same stress
/// everywhere, no hourglass force and equilibrium at the interior nodes.
#[test]
fn homogeneous_deformation_of_a_distorted_mesh() {
    let tiny = STRETCH.map(|r| r.map(|v| v * 1e-3));
    let small_f = [0, 1, 2].map(|i| [0, 1, 2].map(|j| tiny[i][j] + if i == j { 1.0 } else { 0.0 }));
    let cases = [
        (small as fn() -> Hex8, &small_f),
        (svk_ul, &STRETCH),
        (neo_ul, &STRETCH),
    ];
    for (element, f) in cases {
        let (mut full, pf) = model(3, 0.05, element());
        let (mut red, pr) = model(3, 0.05, element().reduced());
        deform(&mut full, f, 0.0);
        deform(&mut red, f, 0.0);
        let (_, rf) = cpu::assemble(&mut full, &pf).unwrap();
        let (_, rr) = cpu::assemble(&mut red, &pr).unwrap();
        let stress = |d: &GlobalData| d.field("stress").unwrap().data.clone();
        close(&stress(&red), &stress(&full), 1e-11);
        close(&rr, &rf, 1e-11); // with uniform stress both integrate exactly
        for n in 0..red.num_nodes() {
            let (i, j, k) = (n % 4, n / 4 % 4, n / 16);
            if [i, j, k].iter().all(|v| (1..3).contains(v)) {
                assert!(max_abs(&rr[3 * n..3 * n + 3]) < 1e-11 * max_abs(&rr));
            }
        }
    }
}

/// Superimposed rigid rotation: forces rotate with it, hourglass part included.
#[test]
fn finite_strain_is_invariant_under_rotation() {
    let q = rotation();
    for element in [svk_ul as fn() -> Hex8, neo_ul, svk_tl] {
        let (mut d, p) = model(2, 0.05, element().reduced_with(0.5));
        deform(&mut d, &STRETCH, 0.05);
        let (_, r) = cpu::assemble(&mut d, &p).unwrap();
        let x = d.coords().data.clone();
        let u = &mut d.field_mut(names::DISPLACEMENT).unwrap().data;
        for (u, x) in u.chunks_mut(3).zip(x.chunks(3)) {
            let y = apply(&q, &[x[0] + u[0], x[1] + u[1], x[2] + u[2]]);
            (0..3).for_each(|c| u[c] = y[c] - x[c]);
        }
        let (_, rq) = cpu::assemble(&mut d, &p).unwrap();
        let rotated: Vec<f64> = r.chunks(3).flat_map(|v| apply(&q, v)).collect();
        close(&rq, &rotated, 1e-11);
    }
}

/// K is the derivative of R.
#[test]
fn tangents_are_consistent() {
    for element in [
        svk_tl(),
        svk_ul(),
        svk_ul().reduced(),
        neo_ul().reduced_with(0.1),
    ] {
        let (mut data, p) = model(2, 0.04, element);
        deform(&mut data, &STRETCH, 0.03);
        let k = dense(&cpu::assemble(&mut data.clone(), &p).unwrap().0);
        let scale = k.iter().map(|r| max_abs(r)).fold(0.0, f64::max);
        let h = 1e-5;
        for j in 0..data.num_dofs() {
            let r = |s: f64| {
                let mut d = data.clone();
                d.field_mut(names::DISPLACEMENT).unwrap().data[j] += s * h;
                cpu::assemble(&mut d, &p).unwrap().1
            };
            for (i, (a, b)) in r(1.0).iter().zip(r(-1.0)).enumerate() {
                let e = ((a - b) / (2.0 * h) - k[i][j]).abs() / scale;
                assert!(e < 1e-7, "{:?}: {e:e}", p.plugin_names());
            }
        }
    }
}

#[test]
fn st_venant_kirchhoff_forms_agree() {
    let run = |e| {
        let (mut d, p) = model(2, 0.04, e);
        deform(&mut d, &STRETCH, 0.03);
        cpu::assemble(&mut d, &p).unwrap()
    };
    let ((k, r), (kt, rt)) = (run(svk_ul()), run(svk_tl()));
    close(&k.values, &kt.values, 1e-12);
    close(&r, &rt, 1e-12);
    // also for an element turned inside out
    let flip = [[-1.1, 0.0, 0.0], [0.0, 1.0, 0.1], [0.0, 0.0, 1.0]];
    let run = |e| {
        let (mut d, p) = model(1, 0.0, e);
        deform(&mut d, &flip, 0.0);
        cpu::assemble(&mut d, &p).unwrap().1
    };
    close(&run(svk_ul()), &run(svk_tl()), 1e-12);
}

#[test]
fn st_venant_kirchhoff_closed_form() {
    // sigma = F S F^T / J with S = lam tr(E) + 2 mu E, for a diagonal F
    let l = [1.3, 0.8, 1.1];
    let (mut d, p) = model(1, 0.0, svk_ul());
    deform(
        &mut d,
        &[[l[0], 0.0, 0.0], [0.0, l[1], 0.0], [0.0, 0.0, l[2]]],
        0.0,
    );
    cpu::assemble(&mut d, &p).unwrap();
    let (lam, mu) = (
        E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU)),
        E / (2.0 * (1.0 + NU)),
    );
    let e = l.map(|l| 0.5 * (l * l - 1.0));
    let j: f64 = l.iter().product();
    let s = [0, 1, 2].map(|i| (lam * e.iter().sum::<f64>() + 2.0 * mu * e[i]) * l[i] * l[i] / j);
    close(
        d.field("stress").unwrap().entity(0),
        &[s[0], s[1], s[2], 0.0, 0.0, 0.0],
        1e-13,
    );
}

/// Bending of a nearly incompressible beam: full integration locks.
#[test]
fn reduced_integration_does_not_lock() {
    let tip = |element: Hex8| {
        let (coords, conn) = mesh_gen::box_hex8(16, 4, 4, 8.0, 1.0, 1.0);
        let mut d = GlobalData::new(3, 3, coords).unwrap();
        d.add_block("beam", 8, &conn, &[element.name()]).unwrap();
        let mut p = PluginManager::new();
        p.add(Hex8Plugin::from(element)).unwrap();
        p.setup(&mut d).unwrap();
        d.field_mut("youngs_modulus").unwrap().fill(E);
        d.field_mut("poisson_ratio").unwrap().fill(0.4999);
        let nodes = |x: f64| -> Vec<usize> {
            (0..d.num_nodes())
                .filter(|&n| d.coords().get(n, 0) == x)
                .collect()
        };
        let (root, end) = (nodes(0.0), nodes(8.0));
        let bc: Vec<_> = root
            .iter()
            .flat_map(|n| [0, 1, 2].map(|c| (3 * n + c, 0.0)))
            .collect();
        let (mut k, mut r) = cpu::assemble(&mut d, &p).unwrap();
        end.iter()
            .for_each(|n| r[3 * n + 2] = 1e-3 / end.len() as f64);
        solver::apply_dirichlet(&mut k, &mut r, &bc);
        let mut u = vec![0.0; r.len()];
        solver::pcg(&k, &r, &mut u, 1e-10, 50_000).unwrap();
        let mean = end.iter().map(|n| u[3 * n + 2]).sum::<f64>() / end.len() as f64;
        mean / (1e-3 * 8f64.powi(3) / (3.0 * E / 12.0)) // Euler-Bernoulli
    };
    let (full, reduced) = (tip(small()), tip(small().reduced()));
    eprintln!("tip / beam theory: full {full:.3}, reduced {reduced:.3}");
    assert!(full < 0.8);
    assert!((0.95..1.1).contains(&reduced), "{reduced}");
}

#[test]
fn gpu_matches_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let mut runs = vec![(Precision::F32, 2e-5)];
    if ctx.supports_f64() {
        runs.push((Precision::F64, 1e-12));
    }
    for (precision, tol) in runs {
        for element in [
            small as fn() -> Hex8,
            || small().reduced(),
            svk_tl,
            svk_ul,
            || svk_tl().reduced(),
            || svk_ul().reduced(),
            || neo_ul().reduced(),
        ] {
            let (mut d, p) = model(3, 0.04, element());
            deform(&mut d, &STRETCH, 0.03);
            let asm = GpuAssembler::with_precision(&ctx, &d, &p, precision).unwrap();
            asm.assemble();
            let (k, r) = (
                asm.download_stiffness().unwrap(),
                asm.download_residual().unwrap(),
            );
            let mut on_gpu = d.clone();
            asm.download_field(&mut on_gpu, "stress").unwrap();
            let (k_ref, r_ref) = cpu::assemble(&mut d, &p).unwrap();
            close(&k.values, &k_ref.values, tol);
            close(&r, &r_ref, tol);
            close(
                &on_gpu.field("stress").unwrap().data,
                &d.field("stress").unwrap().data,
                tol,
            );
        }
    }
}
