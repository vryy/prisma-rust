//! Plane stress and axisymmetric `Solid` elements, and incompatible modes near
//! incompressibility, at element level. Comparisons with CalculiX are in
//! `inp_model_tests.rs`.

#![allow(clippy::needless_range_loop)] // index loops read best in tensor code

use prisma::elements::{Integration, Shape, Solid, SolidPlugin, StressState};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{LinearElastic, NeoHookean, StVenantKirchhoff};
use prisma::mesh_gen::box_mesh;
use prisma::*;
use std::f64::consts::TAU;

const E: f64 = 200.0;
const NU: f64 = 0.3;
const PS: StressState = StressState::PlaneStress;
const AX: StressState = StressState::Axisymmetric;
/// Inner radius of the axisymmetric models.
const R0: f64 = 0.5;

/// Every 2-D element.
const KINDS: [(Shape, Integration); 10] = [
    (Shape::Q4, Integration::Full),
    (Shape::Q4, Integration::Incompatible),
    (Shape::Q8, Integration::Full),
    (Shape::Q8, Integration::Reduced),
    (Shape::Q9, Integration::Full),
    (Shape::Q9, Integration::Reduced),
    (Shape::T3, Integration::Full),
    (Shape::T6, Integration::Full),
    (Shape::T6, Integration::Modified),
    (Shape::T15, Integration::Full),
];
type Kind = ((Shape, Integration), StressState);
fn kinds() -> impl Iterator<Item = Kind> {
    let bar = (Shape::Q4, Integration::MeanDilatation); // not in plane stress
    (KINDS.into_iter().flat_map(|k| [(k, PS), (k, AX)])).chain([(bar, AX)])
}
/// The integrations of axisymmetric elements.
fn axisymmetric_kinds() -> impl Iterator<Item = (Shape, Integration)> {
    kinds().filter(|k| k.1 == AX).map(|k| k.0)
}

fn finish(e: Solid, ((_, integration), state): Kind) -> Solid {
    let e = e.with_integration(integration).unwrap();
    e.with_stress_state(state).unwrap()
}
fn small(k: Kind) -> Solid {
    finish(Solid::new(k.0.0, LinearElastic), k)
}
fn neo_tl(k: Kind) -> Solid {
    let e = Solid::with_kinematics(k.0.0, TotalLagrangian, NeoHookean::Material);
    finish(e.unwrap(), k)
}
fn neo_ul(k: Kind) -> Solid {
    let e = Solid::with_kinematics(k.0.0, UpdatedLagrangian, NeoHookean::Spatial);
    finish(e.unwrap(), k)
}
fn svk_ul(k: Kind) -> Solid {
    let e = Solid::with_kinematics(k.0.0, UpdatedLagrangian, StVenantKirchhoff::Spatial);
    finish(e.unwrap(), k)
}
type Element = fn(Kind) -> Solid;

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
fn close(a: &[f64], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let e = max_abs(&d) / max_abs(b);
    assert!(e <= tol, "{what}: relative error {e:e}"); // also fails for NaN
}

/// `n x n` cells on a unit square that starts at the radius `R0`. Every node is
/// moved by up to `distort`; midside nodes keep to their edges.
fn model(n: usize, distort: f64, element: Solid) -> (GlobalData, PluginManager) {
    let s = element.shape();
    let corners = s.corners();
    let (mut coords, conn) = box_mesh(s, [n; 3], [1.0; 3]);
    coords.chunks_mut(2).for_each(|x| x[0] += R0);
    for c in conn.chunks(s.num_nodes()) {
        for (i, x) in c
            .iter()
            .take(corners.num_nodes())
            .flat_map(|&a| [2 * a, 2 * a + 1])
            .enumerate()
        {
            let k = x as usize;
            // corners are shared: move them from where the mesh had them
            if i < 8 && (coords[k] * (2 * n) as f64).fract().abs() < 1e-9 {
                coords[k] += distort * rnd(k);
            }
        }
    }
    for c in conn.chunks(s.num_nodes()) {
        for (a, xi) in s.node_coords().iter().enumerate().skip(corners.num_nodes()) {
            let weights = corners.eval(*xi).0;
            for i in 0..2 {
                let at = |b: usize| coords[2 * c[b] as usize + i];
                coords[2 * c[a] as usize + i] =
                    (0..weights.len()).map(|b| weights[b] * at(b)).sum();
            }
        }
    }
    let mut data = GlobalData::new(2, 2, coords).unwrap();
    let mut names = vec![element.name().to_string()];
    names.extend(element.required_kernels());
    let names: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    data.add_block("solid", s.num_nodes(), &conn, &names)
        .unwrap();
    let mut p = PluginManager::new();
    p.add(SolidPlugin::from(element)).unwrap();
    p.setup(&mut data).unwrap();
    material(&mut data, E, NU);
    (data, p)
}
fn material(d: &mut GlobalData, young: f64, poisson: f64) {
    if d.field("youngs_modulus").is_ok() {
        d.field_mut("youngs_modulus").unwrap().fill(young);
        d.field_mut("poisson_ratio").unwrap().fill(poisson);
    }
}

/// `u = (f - 1) x` plus noise.
fn deform(data: &mut GlobalData, f: [[f64; 2]; 2], noise: f64) {
    // The nodes of a T15 are so close together that the noise for the other shapes would
    // strain it by more than one.
    let noise = match data.element_nodes(0).len() {
        15 => 0.2 * noise,
        _ => noise,
    };
    let u = (data.coords().data.chunks(2))
        .flat_map(|x| [0, 1].map(|i| f[i][0] * x[0] + f[i][1] * x[1] - x[i]))
        .enumerate()
        .map(|(i, u)| u + noise * rnd(i + 5))
        .collect();
    data.field_mut(names::DISPLACEMENT).unwrap().data = u;
}
const STRETCH: [[f64; 2]; 2] = [[1.2, 0.3], [-0.1, 0.9]];

fn stress(d: &GlobalData) -> &[f64] {
    &d.field("stress").unwrap().data
}
fn dense(k: &CsrMatrix) -> Vec<Vec<f64>> {
    let n = k.nrows();
    let at = |i, j| k.pattern.find(i, j).map_or(0.0, |s| k.values[s]);
    (0..n).map(|i| (0..n).map(|j| at(i, j)).collect()).collect()
}

/// Nodes that are not on the boundary of the unit square. The corners of the
/// boundary cells may have moved, so this goes by the undistorted mesh.
fn interior(s: Shape, n: usize) -> Vec<usize> {
    let (x, _) = box_mesh(s, [n; 3], [1.0; 3]);
    let inside = |v: &f64| *v > 1e-9 && *v < 1.0 - 1e-9;
    (x.chunks(2).enumerate())
        .filter(|(_, x)| x.iter().all(inside))
        .map(|(n, _)| n)
        .collect()
}

#[test]
fn names_and_invalid_combinations() {
    let q4i = (Shape::Q4, Integration::Incompatible);
    let q8r = (Shape::Q8, Integration::Reduced);
    assert_eq!(small((q4i, PS)).name(), "q4i_ps_elastic");
    assert_eq!(neo_ul((q8r, AX)).name(), "q8r_ax_ul_neo_hooke");
    // the order of the options does not matter
    let e = Solid::new(Shape::Q8, LinearElastic).plane_stress().unwrap();
    assert_eq!(e.reduced().unwrap().name(), "q8r_ps_elastic");
    let bar = || {
        Solid::new(Shape::Q4, LinearElastic)
            .mean_dilatation()
            .unwrap()
    };
    assert_eq!(bar().axisymmetric().unwrap().name(), "q4b_ax_elastic");
    assert!(bar().plane_stress().is_err());
    let e = Solid::new(Shape::Q4, LinearElastic).plane_stress().unwrap();
    assert!(e.mean_dilatation().is_err());
    for s in [Shape::T4, Shape::H8, Shape::H20] {
        assert!(Solid::new(s, LinearElastic).plane_stress().is_err());
        assert!(Solid::new(s, LinearElastic).axisymmetric().is_err());
    }
}

/// Isotropic plane stress is plane strain with other constants. For St.
/// Venant-Kirchhoff that holds in finite strain too, whatever the thickness does.
#[test]
fn plane_stress_is_plane_strain_with_other_constants() {
    let young = E * (1.0 + 2.0 * NU) / (1.0 + NU).powi(2);
    let poisson = NU / (1.0 + NU);
    for kind in KINDS {
        for (element, tol) in [(small as Element, 1e-12), (svk_ul, 1e-11)] {
            let [(ka, ra), (kb, rb)] = [PS, StressState::PlaneStrain].map(|state| {
                let e = element((kind, state));
                // hourglass control depends on the shear modulus, which is the same
                let (mut d, p) = model(2, 0.04, e);
                if state != PS {
                    material(&mut d, young, poisson);
                }
                d.field_mut("thickness").unwrap().fill(0.3);
                deform(&mut d, STRETCH, 0.02);
                let (k, r) = cpu::assemble(&mut d, &p).unwrap();
                if state == PS {
                    assert!(stress(&d).chunks(6).all(|s| s[2] == 0.0));
                }
                (k.values, r)
            });
            close(&ka, &kb, tol, &format!("K {kind:?}"));
            close(&ra, &rb, tol, &format!("R {kind:?}"));
        }
    }
}

/// Homogeneous deformation: the stress of the law at the thickness stretch
/// that makes it vanish out of the plane, on a distorted mesh.
#[test]
fn neo_hookean_plane_stress() {
    let (lam, mu) = (E * NU / (1.3 * 0.4), E / 2.6);
    let shear = [[1.2, 0.3], [-0.1, 0.9]];
    for f in [
        shear,
        [[3.0, 0.0], [0.0, 2.5]],
        [[0.4, 0.0], [0.1, 0.5]],
        [[1.0 + 1e-7, 0.0], [0.0, 1.0]],
    ] {
        let area = f[0][0] * f[1][1] - f[0][1] * f[1][0];
        // mu (t^2 - 1) + lam ln(area t) = 0
        let (mut lo, mut hi) = (1e-6f64, 1e3f64);
        for _ in 0..200 {
            let t = 0.5 * (lo + hi);
            match mu * (t * t - 1.0) + lam * (area * t).ln() > 0.0 {
                true => hi = t,
                false => lo = t,
            }
        }
        let j = area * lo;
        let b = |i: usize, k: usize| f[i][0] * f[k][0] + f[i][1] * f[k][1];
        let normal = |i| (mu * (b(i, i) - 1.0) + lam * j.ln()) / j;
        let exact = [normal(0), normal(1), 0.0, mu * b(0, 1) / j, 0.0, 0.0];
        for kind in KINDS {
            let (mut d, p) = model(3, 0.04, neo_ul((kind, PS)));
            deform(&mut d, f, 0.0);
            let (_, r) = cpu::assemble(&mut d, &p).unwrap();
            let tol = if j < 1.0001 && j > 0.9999 {
                1e-7
            } else {
                1e-10
            };
            for s in stress(&d).chunks(6) {
                close(s, &exact, tol, &format!("{kind:?} {f:?}"));
            }
            for n in interior(kind.0, 3) {
                let f = max_abs(&r[2 * n..2 * n + 2]);
                assert!(f < tol * max_abs(&r), "{kind:?}: {f:e}");
            }
        }
    }
}

/// St. Venant-Kirchhoff has no thickness without stress at this stretch.
#[test]
fn impossible_plane_stress_is_not_finite() {
    let q4 = (Shape::Q4, Integration::Full);
    let (mut d, p) = model(1, 0.0, svk_ul((q4, PS)));
    deform(&mut d, [[2.0, 0.0], [0.0, 2.0]], 0.0);
    let (_, r) = cpu::assemble(&mut d, &p).unwrap();
    assert!(r.iter().any(|v| !v.is_finite()));
}

#[test]
fn stiffness_is_the_derivative_of_the_residual() {
    for k in kinds() {
        for element in [neo_ul as Element, neo_tl] {
            let (mut d, p) = model(1, 0.03, element(k));
            deform(&mut d, STRETCH, 0.02);
            let (km, _) = cpu::assemble(&mut d, &p).unwrap();
            let km = dense(&km);
            let h = 1e-6;
            for j in 0..d.num_dofs() {
                let [hi, lo] = [h, -h].map(|h| {
                    d.field_mut(names::DISPLACEMENT).unwrap().data[j] += h;
                    let r = cpu::assemble(&mut d, &p).unwrap().1;
                    d.field_mut(names::DISPLACEMENT).unwrap().data[j] -= h;
                    r
                });
                let fd: Vec<f64> = (hi.iter().zip(&lo))
                    .map(|(a, b)| (a - b) / (2.0 * h))
                    .collect();
                let col: Vec<f64> = km.iter().map(|row| row[j]).collect();
                close(&fd, &col, 1e-7, element(k).name());
            }
        }
    }
}

#[test]
fn total_and_updated_lagrangian_agree() {
    for k in kinds() {
        let [a, b] = [neo_ul(k), neo_tl(k)].map(|e| {
            let (mut d, p) = model(2, 0.03, e);
            deform(&mut d, STRETCH, 0.02);
            let (k, r) = cpu::assemble(&mut d, &p).unwrap();
            (k.values, r)
        });
        close(&a.0, &b.0, 1e-11, &format!("K {k:?}"));
        close(&a.1, &b.1, 1e-11, &format!("R {k:?}"));
    }
}

/// `u_r = a r`, `u_z = b z` strains a body of revolution uniformly. The stress is
/// exact on a distorted mesh and in equilibrium, and the force on the end is
/// that on the whole ring.
#[test]
fn axisymmetric_patch_test() {
    let (lam, mu) = (E * NU / (1.3 * 0.4), E / 2.6);
    for kind in axisymmetric_kinds() {
        for (element, a, b) in [
            (small as Element, 2e-3, -1e-3),
            (neo_ul, 0.3, -0.2),
            (neo_tl, 0.3, -0.2),
        ] {
            let e = element((kind, AX));
            let (name, finite) = (e.name().to_string(), a > 0.1);
            // round-off grows with the number of nodes and the order
            let tol = if kind.0 == Shape::T15 { 1e-11 } else { 1e-12 };
            let (mut d, p) = model(3, 0.0, e);
            let inside = interior(kind.0, 3);
            // corner nodes inside, so that the ends stay flat
            let linear = kind.0.corners();
            let nc = linear.num_nodes();
            let corners = Vec::from_iter(
                d.connectivity
                    .chunks(kind.0.num_nodes())
                    .flat_map(|c| c.iter().take(nc).map(|&n| n as usize).collect::<Vec<_>>()),
            );
            let conn = d.connectivity.clone();
            let x = &mut d.field_mut(names::COORDS).unwrap().data;
            for &n in inside.iter().filter(|n| corners.contains(n)) {
                x[2 * n] += 0.05 * rnd(n);
                x[2 * n + 1] += 0.05 * rnd(n + 100);
            }
            for c in conn.chunks(kind.0.num_nodes()) {
                for (a, xi) in kind.0.node_coords().iter().enumerate().skip(nc) {
                    let w = linear.eval(*xi).0;
                    for i in 0..2 {
                        let at = |b: usize| x[2 * c[b] as usize + i];
                        x[2 * c[a] as usize + i] = (0..nc).map(|b| w[b] * at(b)).sum();
                    }
                }
            }
            deform(&mut d, [[1.0 + a, 0.0], [0.0, 1.0 + b]], 0.0);
            let (_, r) = cpu::assemble(&mut d, &p).unwrap();
            for n in &inside {
                let f = max_abs(&r[2 * n..2 * n + 2]);
                assert!(f < tol * max_abs(&r), "{name}: {f:e}");
            }
            let (srr, szz) = if finite {
                let j = (1.0 + a).powi(2) * (1.0 + b);
                let s = |f: f64| (mu * (f * f - 1.0) + lam * j.ln()) / j;
                (s(1.0 + a), s(1.0 + b))
            } else {
                let p = lam * (2.0 * a + b);
                (p + 2.0 * mu * a, p + 2.0 * mu * b)
            };
            if !name.contains("_tl_") {
                for s in stress(&d).chunks(6) {
                    close(s, &[srr, szz, srr, 0.0, 0.0, 0.0], 1e-12, &name);
                }
            }
            let top = (d.coords().data.chunks(2).zip(r.chunks(2)))
                .filter(|(x, _)| x[1] > 1.0 - 1e-9)
                .map(|(_, r)| r[1])
                .sum::<f64>();
            let area = 0.5 * TAU * ((R0 + 1.0).powi(2) - R0 * R0);
            let area = if finite {
                area * (1.0 + a).powi(2)
            } else {
                area
            };
            close(&[top], &[szz * area], tol, &name);
        }
    }
}

/// Number of zero-energy modes of a positive semidefinite K.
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

/// Three in the plane, only axial translation in a body of revolution. The
/// reduced Q8 has no hourglass control by default, and one more.
#[test]
fn only_rigid_body_modes_have_no_energy() {
    for k in kinds() {
        let (mut d, p) = model(1, 0.05, small(k));
        let modes = zero_modes(&cpu::assemble(&mut d, &p).unwrap().0);
        let q8r = k.0 == (Shape::Q8, Integration::Reduced);
        let expected = match k.1 {
            StressState::Axisymmetric => 1,
            _ => 3,
        } + usize::from(q8r);
        assert_eq!(modes, expected, "{k:?}");
    }
}

/// Solve with the forces `f` and the prescribed zero dofs.
fn solve(d: &mut GlobalData, p: &PluginManager, f: Vec<f64>, fixed: &[usize]) -> Vec<f64> {
    d.field_mut(names::EXTERNAL_FORCE).unwrap().data = f;
    let (mut k, r) = cpu::assemble(d, p).unwrap();
    let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
    let bc: Vec<_> = fixed.iter().map(|&d| (d, 0.0)).collect();
    solver::apply_dirichlet(&mut k, &mut rhs, &bc);
    let mut u = vec![0.0; rhs.len()];
    solver::amg_pcg(&k, d, &rhs, &mut u, 1e-12, 5000).unwrap();
    d.field_mut(names::DISPLACEMENT).unwrap().data = u.clone();
    cpu::assemble(d, p).unwrap();
    u
}

/// Thick cylinder under internal pressure, held axially, against Lame's
/// solution: for ordinary and nearly incompressible material.
#[test]
fn thick_cylinder() {
    let (ri, ro, pressure) = (1.0, 2.0, 3.0);
    for kind in axisymmetric_kinds() {
        for nu in [0.3, 0.4999] {
            let n = [8, 2, 0];
            let (mut x, conn) = box_mesh(kind.0, n, [ro - ri, 0.25, 0.0]);
            x.chunks_mut(2).for_each(|x| x[0] += ri);
            let mut d = GlobalData::new(2, 2, x).unwrap();
            let e = small((kind, AX));
            d.add_block("b", kind.0.num_nodes(), &conn, &[e.name()])
                .unwrap();
            let mut p = PluginManager::new();
            p.add(SolidPlugin::from(e)).unwrap();
            p.setup(&mut d).unwrap();
            material(&mut d, E, nu);
            let inner: Vec<usize> = (0..d.num_nodes())
                .filter(|&n| d.coords().get(n, 0) < ri + 1e-9)
                .collect();
            // consistent forces of the pressure on the edges
            let total = pressure * TAU * ri * 0.25;
            let weight = |z: f64| {
                let end = !(1e-9..0.25 - 1e-9).contains(&z);
                let mid = ((z / 0.125).fract() - 0.5).abs() < 1e-6;
                if kind.0 == Shape::T15 {
                    // Boole's rule
                    let i = (4.0 * z / 0.125).round() as usize;
                    return [14.0, 32.0, 12.0, 32.0][i % 4] / if end { 360.0 } else { 180.0 };
                }
                match (kind.0.is_quadratic(), end, mid) {
                    // linear between neighbouring nodes
                    _ if kind.1 == Integration::Modified => {
                        if end {
                            0.125
                        } else {
                            0.25
                        }
                    }
                    (true, true, _) => 1.0 / 12.0,
                    (true, _, true) => 4.0 / 12.0,
                    (true, ..) => 2.0 / 12.0,
                    (_, true, _) => 0.25,
                    _ => 0.5,
                }
            };
            let mut f = vec![0.0; d.num_dofs()];
            for &n in &inner {
                f[2 * n] = total * weight(d.coords().get(n, 1));
            }
            close(&[f.iter().sum()], &[total], 1e-12, "load");
            let axial: Vec<usize> = (0..d.num_nodes()).map(|n| 2 * n + 1).collect();
            let u = solve(&mut d, &p, f, &axial);
            let c = pressure * ri * ri / (ro * ro - ri * ri);
            let exact = (1.0 + nu) / E * c * ((1.0 - 2.0 * nu) * ri + ro * ro / ri);
            let ratio = u[2 * inner[0]] / exact;
            println!("{kind:?} nu = {nu}: {ratio:.5}");
            // Q4 locks if nearly incompressible
            let ok = match (kind, nu > 0.4) {
                ((Shape::Q4, Integration::Full), true) => ratio < 0.9,
                ((Shape::Q4 | Shape::T3, _), _) => (ratio - 1.0).abs() < 6e-3,
                (_, true) => (ratio - 1.0).abs() < 1e-2,
                _ => (ratio - 1.0).abs() < 1e-3,
            };
            assert!(ok, "{kind:?} nu = {nu}: {ratio}");
            // sigma_rr + sigma_tt = 2 c in every element, sigma_zz = 2 nu c
            // where these are nearly incompressible, the pressure oscillates
            let oscillates = matches!(kind, (Shape::Q4 | Shape::T3, Integration::Full));
            if !(oscillates && nu > 0.4) {
                for s in stress(&d).chunks(6) {
                    assert!((s[0] + s[2] - 2.0 * c).abs() < 0.08 * pressure, "{s:?}");
                }
            }
        }
    }
}

/// Bending of a nearly incompressible beam, relative to beam theory:
/// incompatible modes and B-bar hardly lock, full integration does.
#[test]
fn incompatible_modes_and_bbar_do_not_lock() {
    let nu = 0.4999;
    let (l, load) = (8.0, 1e-3);
    for (shape, state, limit) in [
        (Shape::Q4, StressState::PlaneStrain, 0.95),
        (Shape::H8, StressState::PlaneStrain, 0.9),
    ] {
        let dim = shape.dim();
        let integrations = [
            Integration::Full,
            Integration::Incompatible,
            Integration::MeanDilatation,
        ];
        let [full, modes, bbar] = integrations.map(|i| {
            let (x, conn) = box_mesh(shape, [32, 4, 4], [l, 1.0, 1.0]);
            let mut d = GlobalData::new(dim, dim, x).unwrap();
            let e = finish(Solid::new(shape, LinearElastic), ((shape, i), state));
            d.add_block("b", shape.num_nodes(), &conn, &[e.name()])
                .unwrap();
            let mut p = PluginManager::new();
            p.add(SolidPlugin::from(e)).unwrap();
            p.setup(&mut d).unwrap();
            material(&mut d, E, nu);
            let at = |x: f64| -> Vec<usize> {
                (0..d.num_nodes())
                    .filter(|&n| (d.coords().get(n, 0) - x).abs() < 1e-9)
                    .collect()
            };
            let (root, tip) = (at(0.0), at(l));
            let mut f = vec![0.0; d.num_dofs()];
            for n in &tip {
                f[dim * n + 1] = load / tip.len() as f64;
            }
            let fixed: Vec<usize> = (root.iter())
                .flat_map(|n| (0..dim).map(move |c| dim * n + c))
                .collect();
            let u = solve(&mut d, &p, f, &fixed);
            let tip_u = tip.iter().map(|n| u[dim * n + 1]).sum::<f64>() / tip.len() as f64;
            let em = if dim == 2 { E / (1.0 - nu * nu) } else { E };
            let g = E / (2.0 * (1.0 + nu));
            tip_u / (load * l.powi(3) / (3.0 * em / 12.0) + load * l / (5.0 / 6.0 * g))
        });
        println!("{shape:?}: full {full:.4}, incompatible modes {modes:.4}, B-bar {bbar:.4}");
        assert!(full < 0.7 && [modes, bbar].iter().all(|r| (limit..1.03).contains(r)));
    }
}

/// Bending of a nearly incompressible annular plate, clamped inside: the hoop
/// mode keeps coarse meshes from locking (without it, 0.4 of the fine result).
#[test]
fn axisymmetric_incompatible_modes_do_not_lock() {
    let deflection = |integration, n: [usize; 3]| {
        let (mut x, conn) = box_mesh(Shape::Q4, n, [10.0, 1.0, 0.0]);
        x.chunks_mut(2).for_each(|x| x[0] += 5.0);
        let mut d = GlobalData::new(2, 2, x).unwrap();
        let e = small(((Shape::Q4, integration), AX));
        d.add_block("b", 4, &conn, &[e.name()]).unwrap();
        let mut p = PluginManager::new();
        p.add(SolidPlugin::from(e)).unwrap();
        p.setup(&mut d).unwrap();
        material(&mut d, E, 0.4999);
        let edge =
            |r: f64| Vec::from_iter((0..d.num_nodes()).filter(|&n| d.coords().get(n, 0) == r));
        let (inner, outer) = (edge(5.0), edge(15.0));
        let mut f = vec![0.0; d.num_dofs()];
        outer
            .iter()
            .for_each(|n| f[2 * n + 1] = 1.0 / outer.len() as f64);
        let fixed = Vec::from_iter(inner.iter().flat_map(|n| [2 * n, 2 * n + 1]));
        solve(&mut d, &p, f, &fixed)[2 * outer[0] + 1]
    };
    let fine = deflection(Integration::Incompatible, [64, 8, 0]);
    let coarse = deflection(Integration::Incompatible, [8, 2, 0]) / fine;
    let full = deflection(Integration::Full, [8, 2, 0]) / fine;
    println!("full {full:.4}, incompatible modes {coarse:.4}");
    assert!(full < 0.1 && (0.9..1.0).contains(&coarse));
}

/// Stress grows with a history variable that counts committed steps.
struct Hardening;
impl ConstitutiveLaw for Hardening {
    fn name(&self) -> &str {
        "hardening"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        Vec::new()
    }
    fn num_state(&self) -> usize {
        2
    }
    // normal stresses are coupled, so that plane stress has to iterate
    fn wgsl(&self) -> String {
        "fn constitutive_law(mp: ptr<function, MaterialPoint>) {
            let m = 1.0 + (*mp).state[0];
            let t = (*mp).strain[0] + (*mp).strain[1] + (*mp).strain[2];
            for (var i = 0u; i < 6u; i++) {
                (*mp).stress[i] = m * (*mp).strain[i];
                (*mp).tangent[7u * i] = m;
            }
            for (var i = 0u; i < 3u; i++) {
                (*mp).stress[i] += m * (t + t * t);
                for (var j = 0u; j < 3u; j++) { (*mp).tangent[6u * i + j] += m * (1.0 + 2.0 * t); }
            }
            (*mp).state[0] += 1.0;
            (*mp).state[1] = real((*mp).qp) + (*mp).strain[2];
        }"
        .into()
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}
impl CpuConstitutiveLaw for Hardening {
    fn evaluate(&self, _: &GlobalData, mp: &mut MaterialPoint) {
        let m = 1.0 + mp.state[0];
        let t: f64 = mp.strain[..3].iter().sum();
        for i in 0..6 {
            mp.stress[i] = m * mp.strain[i];
            mp.tangent[i][i] = m;
        }
        for i in 0..3 {
            mp.stress[i] += m * (t + t * t);
            for j in 0..3 {
                mp.tangent[i][j] += m * (1.0 + 2.0 * t);
            }
        }
        mp.state[0] += 1.0;
        mp.state[1] = mp.qp as f64 + mp.strain[2];
    }
}
fn hardening(k: Kind) -> Solid {
    finish(Solid::new(k.0.0, Hardening), k)
}

/// Local iterations start from the committed history every time.
#[test]
fn iterations_do_not_accumulate_history() {
    for k in kinds() {
        let e = hardening(k);
        let state = format!("{}_state", e.name());
        let (mut d, p) = model(1, 0.03, e);
        deform(&mut d, STRETCH, 0.02);
        for step in 1..=2 {
            cpu::assemble(&mut d, &p).unwrap();
            let s = &d.field(&state).unwrap().data;
            assert!(s.chunks(2).all(|s| s[0] == step as f64), "{k:?}");
            cpu::run_stage(&mut d, &p, COMMIT_STATE).unwrap();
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
        precisions.push((Precision::F64, 1e-11));
    }
    for k in kinds() {
        for element in [small as Element, neo_tl, neo_ul, svk_ul, hardening] {
            for &(precision, tol) in &precisions {
                let (mut d, p) = model(2, 0.03, element(k));
                if let Ok(t) = d.field_mut("thickness") {
                    t.data = (0..t.data.len()).map(|i| 1.0 + 0.3 * rnd(i)).collect();
                }
                deform(&mut d, STRETCH, 0.02);
                let name = format!("{} {precision:?}", element(k).name());
                let mut dg = d.clone();
                let asm = GpuAssembler::with_precision(&ctx, &dg, &p, precision).unwrap();
                let state = format!("{}_state", element(k).name());
                for _ in 0..2 {
                    let (k, r) = cpu::assemble(&mut d, &p).unwrap();
                    asm.assemble();
                    let kg = asm.download_stiffness().unwrap();
                    close(&kg.values, &k.values, tol, &name);
                    close(&asm.download_residual().unwrap(), &r, tol, &name);
                    for f in ["stress", &state] {
                        let Ok(expected) = d.field(f) else { continue };
                        asm.download_field(&mut dg, f).unwrap();
                        close(&dg.field(f).unwrap().data, &expected.data, tol, &name);
                    }
                    cpu::run_stage(&mut d, &p, COMMIT_STATE).unwrap();
                    asm.run_stage(COMMIT_STATE);
                }
            }
        }
    }
}
