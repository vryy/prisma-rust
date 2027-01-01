//! The `Solid` elements (T3, T6, T15, Q4, Q8, Q9, T4, T10, H8, H20, H27, W6, W15, P5, P13), with
//! full and reduced integration, incompatible modes and mean dilatation (B-bar and F-bar), at element
//! level. Plane stress
//! and axisymmetry are in `stress_state_tests.rs`.
//! Comparisons with CalculiX are in `inp_model_tests.rs`.

#![allow(clippy::needless_range_loop)] // index loops read best in tensor code

use prisma::elements::{Hex8Plugin, Integration, Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{LinearElastic, NeoHookean};
use prisma::mesh_gen::{box_hex8, box_mesh};
use prisma::*;

type Mat = [[f64; 3]; 3];

const E: f64 = 200.0;
const NU: f64 = 0.3;
/// In 2-D only the upper left block is used.
const STRETCH: Mat = [[1.2, 0.3, 0.0], [-0.1, 0.9, 0.2], [0.1, 0.0, 1.1]];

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

/// A shape and its integration.
#[derive(Clone, Copy, Debug)]
struct Kind(Shape, Integration);
impl std::ops::Deref for Kind {
    type Target = Shape;
    fn deref(&self) -> &Shape {
        &self.0
    }
}
const REDUCED: [Shape; 5] = [Shape::Q8, Shape::Q9, Shape::T10, Shape::H20, Shape::H27];
const FULL: Integration = Integration::Full;
const RED: Integration = Integration::Reduced;
const INC: Integration = Integration::Incompatible;
const BAR: Integration = Integration::MeanDilatation;
const MOD: Integration = Integration::Modified;
fn full(s: Shape) -> Kind {
    Kind(s, FULL)
}
fn kinds() -> Vec<Kind> {
    let mut k = Shape::ALL.map(full).to_vec();
    k.extend(REDUCED.map(|s| Kind(s, RED)));
    k.extend([Shape::Q4, Shape::H8].map(|s| Kind(s, INC)));
    k.extend([Shape::Q4, Shape::H8].map(|s| Kind(s, BAR)));
    k.extend([Shape::T6, Shape::T10].map(|s| Kind(s, MOD)));
    k
}
fn finish(e: Solid, s: Kind) -> Solid {
    e.with_integration(s.1).unwrap()
}

fn small(s: Kind) -> Solid {
    finish(Solid::new(s.0, LinearElastic), s)
}
fn neo_tl(s: Kind) -> Solid {
    finish(
        Solid::with_kinematics(s.0, TotalLagrangian, NeoHookean::Material).unwrap(),
        s,
    )
}
fn neo_ul(s: Kind) -> Solid {
    finish(
        Solid::with_kinematics(s.0, UpdatedLagrangian, NeoHookean::Spatial).unwrap(),
        s,
    )
}

/// Factor for random moves of the nodes. Those of a T15 are so close together that it would be
/// inverted, or strained by more than one, by moves that suit the other shapes.
fn roughness(s: Shape) -> f64 {
    if s == Shape::T15 { 0.2 } else { 1.0 }
}

/// Unit square or cube of `n` cells per side; all nodes moved by up to `distort`.
fn model(n: usize, distort: f64, element: Solid) -> (GlobalData, PluginManager) {
    let s = element.shape();
    let (mut coords, conn) = box_mesh(s, [n; 3], [1.0; 3]);
    for (i, x) in coords.iter_mut().enumerate() {
        *x += roughness(s) * distort * rnd(i);
    }
    let mut data = GlobalData::new(s.dim(), s.dim(), coords).unwrap();
    let kernels = [element.name().to_string()];
    let mut names: Vec<&str> = kernels.iter().map(|s| s.as_str()).collect();
    let required = element.required_kernels();
    names.extend(required.iter().map(|s| s.as_str()));
    data.add_block("solid", s.num_nodes(), &conn, &names)
        .unwrap();
    let mut p = PluginManager::new();
    p.add(SolidPlugin::from(element)).unwrap();
    p.setup(&mut data).unwrap();
    if data.field("youngs_modulus").is_ok() {
        data.field_mut("youngs_modulus").unwrap().fill(E);
        data.field_mut("poisson_ratio").unwrap().fill(NU);
    }
    (data, p)
}

/// `u = scale (f - 1) x` plus noise.
fn deform(data: &mut GlobalData, f: &Mat, scale: f64, noise: f64) {
    let dim = data.dim;
    let noise = match data.element_nodes(0).len() {
        15 if dim == 2 => roughness(Shape::T15) * noise,
        _ => noise,
    };
    let u: Vec<f64> = (data.coords().data.chunks(dim))
        .flat_map(|x| {
            (0..dim)
                .map(|i| scale * ((0..dim).map(|j| f[i][j] * x[j]).sum::<f64>() - x[i]))
                .collect::<Vec<_>>()
        })
        .enumerate()
        .map(|(i, u)| u + noise * rnd(i + 5))
        .collect();
    data.field_mut(names::DISPLACEMENT).unwrap().data = u;
}

fn dense(k: &CsrMatrix) -> Vec<Vec<f64>> {
    let n = k.nrows();
    let at = |i, j| k.pattern.find(i, j).map_or(0.0, |s| k.values[s]);
    (0..n).map(|i| (0..n).map(|j| at(i, j)).collect()).collect()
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

/// Nodes of a unit box that are on its boundary.
fn boundary(coords: &[f64], dim: usize) -> Vec<usize> {
    (coords.chunks(dim).enumerate())
        .filter(|(_, x)| x.iter().any(|&v| v.abs() < 1e-9 || (v - 1.0).abs() < 1e-9))
        .map(|(n, _)| n)
        .collect()
}

#[test]
fn names_and_generated_meshes() {
    assert_eq!(small(full(Shape::Q4)).name(), "q4_elastic");
    assert_eq!(neo_ul(full(Shape::H27)).name(), "h27_ul_neo_hooke");
    assert!(Solid::with_kinematics(Shape::T4, TotalLagrangian, LinearElastic).is_err());
    assert_eq!(small(Kind(Shape::T10, RED)).name(), "t10r_elastic");
    let twice = neo_ul(Kind(Shape::H20, RED)).reduced_with(0.1).unwrap();
    assert_eq!(twice.name(), "h20r_ul_neo_hooke");
    for s in [
        Shape::T3,
        Shape::T6,
        Shape::T15,
        Shape::Q4,
        Shape::T4,
        Shape::W15,
        Shape::P13,
    ] {
        assert!(Solid::new(s, LinearElastic).reduced().is_err());
    }
    assert_eq!(small(Kind(Shape::H8, FULL)).name(), "h8_elastic");
    assert_eq!(small(Kind(Shape::H8, RED)).name(), "h8r_elastic");
    assert_eq!(neo_ul(Kind(Shape::H8, INC)).name(), "h8i_ul_neo_hooke");
    for s in [
        Shape::T3,
        Shape::T6,
        Shape::T15,
        Shape::Q8,
        Shape::T4,
        Shape::H20,
        Shape::W6,
        Shape::P5,
    ] {
        assert!(Solid::new(s, LinearElastic).incompatible().is_err());
        assert!(Solid::new(s, LinearElastic).mean_dilatation().is_err());
    }
    assert_eq!(small(Kind(Shape::Q4, BAR)).name(), "q4b_elastic");
    assert_eq!(neo_tl(Kind(Shape::H8, BAR)).name(), "h8b_tl_neo_hooke");
    let nodes = |s: Shape| box_mesh(s, [2, 3, 4], [1.0; 3]).0.len() / s.dim();
    assert_eq!(nodes(Shape::T3), 3 * 4);
    assert_eq!(nodes(Shape::T6), 5 * 7);
    assert_eq!(nodes(Shape::T15), 9 * 13);
    assert_eq!(nodes(Shape::Q4), 3 * 4);
    assert_eq!(nodes(Shape::Q9), 5 * 7);
    assert_eq!(nodes(Shape::Q8), 5 * 7 - 6);
    assert_eq!(nodes(Shape::T4), 3 * 4 * 5);
    assert_eq!(nodes(Shape::T10), 5 * 7 * 9);
    assert_eq!(nodes(Shape::H27), 5 * 7 * 9);
    let h20 = 60 + 2 * 20 + 3 * 15 + 4 * 12;
    assert_eq!(nodes(Shape::H20), h20);
    assert_eq!(nodes(Shape::W6), 60);
    // a diagonal in every cell of five levels
    assert_eq!(nodes(Shape::W15), h20 + 6 * 5);
    // the centres, and the midside nodes towards them
    assert_eq!(nodes(Shape::P5), 60 + 24);
    assert_eq!(nodes(Shape::P13), h20 + 24 + 8 * 24);
}

#[test]
fn only_rigid_body_modes_have_no_energy() {
    for s in kinds() {
        for distort in [0.0, 0.05] {
            let (mut d, p) = model(1, distort, small(s));
            let (k, _) = cpu::assemble(&mut d, &p).unwrap();
            // no hourglass control by default for these two
            let spurious = match s {
                Kind(Shape::Q8, RED) => 1,
                Kind(Shape::H20, RED) => 6,
                _ => 0,
            };
            let rigid = if s.dim() == 2 { 3 } else { 6 };
            assert_eq!(zero_modes(&k), rigid + spurious, "{s:?}");
        }
    }
}

#[test]
fn hourglass_control_removes_exactly_the_spurious_modes() {
    // one element, except for T10: six with 6 strains each on 81 dofs
    for (s, spurious) in REDUCED.into_iter().zip([1, 3, 81 - 6 - 36, 6, 27]) {
        let rigid = if s.dim() == 2 { 3 } else { 6 };
        let modes = |c| {
            let e = Solid::new(s, LinearElastic).reduced_with(c).unwrap();
            let (mut d, p) = model(1, 0.05, e);
            zero_modes(&cpu::assemble(&mut d, &p).unwrap().0)
        };
        assert_eq!(modes(0.0), rigid + spurious, "{s:?}");
        assert_eq!(modes(0.01), rigid, "{s:?}");
    }
}

/// Superimposed rigid rotation: forces rotate with it, hourglass part included.
#[test]
fn finite_strain_is_invariant_under_rotation() {
    let (sin, cos) = 2.0f64.sin_cos(); // about z, so that it applies to 2-D too
    for s in REDUCED {
        for element in [neo_ul as fn(Kind) -> Solid, neo_tl] {
            let e = element(full(s)).reduced_with(0.5).unwrap();
            let (mut d, p) = model(2, 0.03, e);
            deform(&mut d, &STRETCH, 1.0, 0.02);
            let (_, mut r) = cpu::assemble(&mut d, &p).unwrap();
            let rotate = |v: &mut [f64]| {
                (v[0], v[1]) = (cos * v[0] - sin * v[1], sin * v[0] + cos * v[1]);
            };
            let x = d.coords().data.clone();
            let u = &mut d.field_mut(names::DISPLACEMENT).unwrap().data;
            for (u, x) in u.chunks_mut(s.dim()).zip(x.chunks(s.dim())) {
                u.iter_mut().zip(x).for_each(|(u, x)| *u += x);
                rotate(u);
                u.iter_mut().zip(x).for_each(|(u, x)| *u -= x);
            }
            r.chunks_mut(s.dim()).for_each(rotate);
            let (_, rotated) = cpu::assemble(&mut d, &p).unwrap();
            close(&rotated, &r, 1e-11, s.name());
        }
    }
}

/// Moves midside, face and centre nodes to where the corners put them.
fn straighten(d: &mut GlobalData, s: Shape) {
    let linear = s.corners();
    let corners = linear.num_nodes();
    let nodes = s.node_coords();
    for e in 0..d.num_elements() {
        let conn: Vec<usize> = d.element_nodes(e).iter().map(|&n| n as usize).collect();
        let x = d.field_mut(names::COORDS).unwrap();
        for (n, xi) in nodes.iter().enumerate().skip(corners) {
            let weight = linear.eval(*xi).0;
            for c in 0..s.dim() {
                let v = (0..corners).map(|a| weight[a] * x.get(conn[a], c)).sum();
                x.set(conn[n], c, v);
            }
        }
    }
}

/// A linear displacement field on a distorted mesh gives the exact uniform stress and no force on interior nodes.
/// Edges may be curved, except for T10, W15, P13 and reduced integration in 3-D, whose
/// few points do not integrate curved elements exactly.
#[test]
fn patch_test() {
    let (lam, mu) = (E * NU / (1.3 * 0.4), E / 2.6);
    for s in kinds() {
        for (element, scale) in [
            (small as fn(Kind) -> Solid, 1e-3),
            (neo_ul, 1.0),
            (neo_tl, 1.0),
        ] {
            let (mut d, p) = model(3, 0.0, element(s));
            let on_boundary = boundary(&d.coords().data, d.dim);
            for (i, x) in d
                .field_mut(names::COORDS)
                .unwrap()
                .data
                .iter_mut()
                .enumerate()
            {
                if !on_boundary.contains(&(i / s.dim())) {
                    *x += 0.02 * roughness(*s) * rnd(i);
                }
            }
            if matches!(*s, Shape::T10 | Shape::W15 | Shape::P13) || (s.1 == RED && s.dim() == 3) {
                straighten(&mut d, *s);
            }
            deform(&mut d, &STRETCH, scale, 0.0);
            let (_, r) = cpu::assemble(&mut d, &p).unwrap();
            let name = element(s).name().to_string();
            let sig = &d.field("stress").unwrap().data;
            for e in sig.chunks(6) {
                close(e, &sig[..6], 1e-11, &name);
            }
            for n in (0..d.num_nodes()).filter(|n| !on_boundary.contains(n)) {
                let f = max_abs(&r[s.dim() * n..s.dim() * (n + 1)]);
                assert!(f < 1e-11 * max_abs(&r), "{name}: {f:e}");
            }
            if scale < 1.0 {
                // plane strain: the third direction does not deform
                let h = |i: usize, j: usize| {
                    let on = i < s.dim() && j < s.dim();
                    let id = if i == j { 1.0 } else { 0.0 };
                    if on {
                        scale * (STRETCH[i][j] - id)
                    } else {
                        0.0
                    }
                };
                let tr = h(0, 0) + h(1, 1) + h(2, 2);
                let shear = |i, j| mu * (h(i, j) + h(j, i));
                let normal = |i| lam * tr + 2.0 * mu * h(i, i);
                let exact = [
                    normal(0),
                    normal(1),
                    normal(2),
                    shear(0, 1),
                    shear(1, 2),
                    shear(0, 2),
                ];
                close(&sig[..6], &exact, 1e-11, &name);
            }
        }
    }
}

/// Displacement of a modified T6 from that of an ordinary one: what the midside nodes move away
/// from the line between the corners times 4/3.
fn bend_edges(d: &GlobalData, u: &mut [f64]) {
    let old = u.to_vec();
    for c in d.connectivity.chunks(6) {
        for (m, [a, b]) in [(3, [0, 1]), (4, [1, 2]), (5, [2, 0])] {
            for i in 0..2 {
                let [m, a, b] = [m, a, b].map(|n: usize| 2 * c[n] as usize + i);
                let line = 0.5 * (old[a] + old[b]);
                u[m] = line + 4.0 / 3.0 * (old[m] - line);
            }
        }
    }
}

/// With these displacements it has the stress and the energy of the ordinary element, in
/// finite strain too.
#[test]
fn modified_t6_is_t6_with_other_midside_nodes() {
    for element in [small, neo_ul, neo_tl] {
        let [a, b] = [FULL, MOD].map(|i| {
            let (mut d, p) = model(2, 0.0, element(Kind(Shape::T6, i)));
            deform(&mut d, &STRETCH, 1.0, 0.02);
            let mut u = d.field(names::DISPLACEMENT).unwrap().data.clone();
            if i == MOD {
                bend_edges(&d, &mut u);
            }
            d.field_mut(names::DISPLACEMENT).unwrap().data = u;
            let (_, r) = cpu::assemble(&mut d, &p).unwrap();
            // virtual work along a given field of the ordinary element
            let mut v: Vec<f64> = (0..r.len()).map(|k| rnd(k + 77)).collect();
            if i == MOD {
                bend_edges(&d, &mut v);
            }
            let work = r.iter().zip(&v).map(|(r, v)| r * v).sum::<f64>();
            (d.field("stress").unwrap().data.clone(), vec![work])
        });
        close(&b.0, &a.0, 1e-11, "stress");
        close(&b.1, &a.1, 1e-11, "work");
    }
}

/// Without hourglass control a single modified T10 has three modes without energy more than it
/// should, and with it none.
#[test]
fn modified_t10_needs_hourglass_control() {
    for (c, expected) in [(0.0, 9), (0.01, 6)] {
        let coords: Vec<f64> = (Shape::T10.node_coords().iter().flatten())
            .enumerate()
            .map(|(i, x)| x + 0.03 * rnd(i))
            .collect();
        let mut d = GlobalData::new(3, 3, coords).unwrap();
        let e = (Solid::new(Shape::T10, LinearElastic).modified_with(c)).unwrap();
        let conn: Vec<u32> = (0..10).collect();
        d.add_block("b", 10, &conn, &[e.name()]).unwrap();
        let mut p = PluginManager::new();
        p.add(SolidPlugin::from(e)).unwrap();
        p.setup(&mut d).unwrap();
        d.field_mut("youngs_modulus").unwrap().fill(E);
        d.field_mut("poisson_ratio").unwrap().fill(NU);
        assert_eq!(
            zero_modes(&cpu::assemble(&mut d, &p).unwrap().0),
            expected,
            "{c}"
        );
    }
    assert!(Solid::new(Shape::Q8, LinearElastic).modified().is_err());
}

/// Pure bending is quadratic in the coordinates, so on an undistorted mesh
/// the quadratic elements reproduce it exactly, and so do incompatible modes.
/// The one point of the reduced T10 cannot, and the modified T10 is not made for it. In the
/// modified T6 the midside nodes move further away from the line between the corners.
#[test]
fn quadratic_elements_bend_exactly() {
    let c = 1e-3;
    // sigma_xx = -E' c y; anticlastic in 3-D, plane strain in 2-D
    let exact = |x: &[f64]| match *x {
        [x, y] => {
            let n = NU / (1.0 - NU);
            vec![-c * x * y, 0.5 * c * (x * x + n * y * y)]
        }
        [x, y, z] => vec![
            -c * x * y,
            0.5 * c * (x * x + NU * (y * y - z * z)),
            c * NU * y * z,
        ],
        _ => unreachable!(),
    };
    let quadratic =
        |s: &Kind| (s.is_quadratic() || s.1 == INC) && !matches!(s, Kind(Shape::T10, RED | MOD));
    for s in kinds().into_iter().filter(quadratic) {
        let (mut d, p) = model(2, 0.0, small(s));
        let mut u: Vec<f64> = d.coords().data.chunks(s.dim()).flat_map(exact).collect();
        if s.1 == MOD {
            bend_edges(&d, &mut u);
        }
        d.field_mut(names::DISPLACEMENT).unwrap().data = u;
        let (_, r) = cpu::assemble(&mut d, &p).unwrap();
        let ends = |x: &[f64]| x[0] < 1e-9 || x[0] > 1.0 - 1e-9;
        for (n, x) in d.coords().data.chunks(s.dim()).enumerate() {
            if !ends(x) {
                let f = max_abs(&r[s.dim() * n..s.dim() * (n + 1)]);
                assert!(f < 1e-12 * max_abs(&r), "{s:?}: {f:e}");
            }
        }
    }
}

#[test]
fn stiffness_is_the_derivative_of_the_residual() {
    for s in kinds() {
        for element in [neo_ul as fn(Kind) -> Solid, neo_tl] {
            let (mut d, p) = model(1, 0.03, element(s));
            deform(&mut d, &STRETCH, 1.0, 0.02);
            let (k, _) = cpu::assemble(&mut d, &p).unwrap();
            let k = dense(&k);
            let h = 1e-6;
            // a handful of columns is enough
            for j in (0..d.num_dofs()).step_by(d.num_dofs() / 8) {
                let mut r = [1.0, -1.0].map(|sign| {
                    d.field_mut(names::DISPLACEMENT).unwrap().data[j] += sign * h;
                    let r = cpu::assemble(&mut d, &p).unwrap().1;
                    d.field_mut(names::DISPLACEMENT).unwrap().data[j] -= sign * h;
                    r
                });
                let (lo, hi) = (r[1].clone(), &mut r[0]);
                hi.iter_mut()
                    .zip(&lo)
                    .for_each(|(a, b)| *a = (*a - b) / (2.0 * h));
                let col: Vec<f64> = k.iter().map(|row| row[j]).collect();
                close(hi, &col, 1e-7, element(s).name());
            }
        }
    }
}

#[test]
fn total_and_updated_lagrangian_agree() {
    for s in kinds() {
        let [a, b] = [neo_ul(s), neo_tl(s)].map(|e| {
            let (mut d, p) = model(2, 0.03, e);
            deform(&mut d, &STRETCH, 1.0, 0.02);
            let (k, r) = cpu::assemble(&mut d, &p).unwrap();
            (k.values, r)
        });
        close(&a.0, &b.0, 1e-12, s.name());
        close(&a.1, &b.1, 1e-12, s.name());
    }
}

/// Plane strain is a slice of a 3-D model that cannot move in z, scaled by the
/// thickness.
#[test]
fn q4_is_a_slice_of_hex8() {
    let thickness = 0.25;
    for (finite, distort) in [(false, 0.0), (true, 0.0), (false, 0.05), (true, 0.05)] {
        let element = if finite { neo_ul } else { small };
        let (mut flat, pf) = model(2, distort, element(full(Shape::Q4)));
        flat.field_mut("thickness").unwrap().fill(thickness);
        deform(&mut flat, &STRETCH, 1.0, 0.02);
        let (_, rf) = cpu::assemble(&mut flat, &pf).unwrap();

        let (mut coords, conn) = box_hex8(2, 2, 1, 1.0, 1.0, thickness);
        let mut u = vec![0.0; coords.len()];
        let uf = &flat.field(names::DISPLACEMENT).unwrap().data;
        for n in 0..coords.len() / 3 {
            let m = n % 9; // both meshes number x first, then y
            coords[3 * n..3 * n + 2].copy_from_slice(&flat.coords().data[2 * m..2 * m + 2]);
            u[3 * n..3 * n + 2].copy_from_slice(&uf[2 * m..2 * m + 2]);
        }
        let plugin = match finite {
            false => Hex8Plugin::new(LinearElastic),
            true => Hex8Plugin::with_kinematics(UpdatedLagrangian, NeoHookean::Spatial).unwrap(),
        };
        let mut d = GlobalData::new(3, 3, coords).unwrap();
        d.add_block("b", 8, &conn, &[plugin.name()]).unwrap();
        let mut p = PluginManager::new();
        p.add(plugin).unwrap();
        p.setup(&mut d).unwrap();
        d.field_mut("youngs_modulus").unwrap().fill(E);
        d.field_mut("poisson_ratio").unwrap().fill(NU);
        d.field_mut(names::DISPLACEMENT).unwrap().data = u;
        let (_, r) = cpu::assemble(&mut d, &p).unwrap();
        // the two layers of nodes share the force
        let sum: Vec<f64> = (0..18)
            .map(|i| r[i / 2 * 3 + i % 2] + r[(i / 2 + 9) * 3 + i % 2])
            .collect();
        close(&rf, &sum, 1e-12, "force");
        let stress = |d: &GlobalData| d.field("stress").unwrap().data.clone();
        close(&stress(&flat), &stress(&d), 1e-12, "stress");
    }
}

/// The integration chosen last counts, and leaves nothing of the one before.
#[test]
fn integration_of_h8_can_be_changed() {
    let assemble = |e: Solid| {
        let (mut d, p) = model(2, 0.05, e);
        deform(&mut d, &STRETCH, 1.0, 0.02);
        let (k, r) = cpu::assemble(&mut d, &p).unwrap();
        (k.values, r)
    };
    let reduced = || neo_ul(Kind(Shape::H8, RED));
    let modes = || neo_ul(Kind(Shape::H8, INC));
    assert!(assemble(reduced().incompatible().unwrap()) == assemble(modes()));
    assert!(assemble(modes().reduced().unwrap()) == assemble(reduced()));
    let bar = || neo_ul(Kind(Shape::H8, BAR));
    assert!(assemble(reduced().mean_dilatation().unwrap()) == assemble(bar()));
    assert!(assemble(bar().incompatible().unwrap()) == assemble(modes()));
}

/// Keeps `tr strain` and `det F` of every point.
struct Volume;
impl ConstitutiveLaw for Volume {
    fn name(&self) -> &str {
        "volume"
    }
    fn accepts(&self, _: StrainMeasure) -> bool {
        true
    }
    fn fields(&self) -> Vec<FieldSpec> {
        Vec::new()
    }
    fn num_state(&self) -> usize {
        2
    }
    fn wgsl(&self) -> String {
        String::new() // only on the CPU
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}
impl CpuConstitutiveLaw for Volume {
    fn evaluate(&self, _: &GlobalData, mp: &mut MaterialPoint) {
        let f = &mp.def_grad;
        let minor = |i: usize, j: usize| f[1][i] * f[2][j] - f[1][j] * f[2][i];
        mp.state[0] = mp.strain[..3].iter().sum();
        mp.state[1] = f[0][0] * minor(1, 2) - f[0][1] * minor(0, 2) + f[0][2] * minor(0, 1);
    }
}

/// B-bar and F-bar: the law sees the change of the volume of the whole element, which is
/// also that computed from the positions of the nodes.
#[test]
fn mean_dilatation_is_that_of_the_element() {
    for s in [Shape::Q4, Shape::H8] {
        for finite in [false, true] {
            let e = match finite {
                false => Solid::new(s, Volume),
                true => Solid::with_kinematics(s, UpdatedLagrangian, Volume).unwrap(),
            };
            let e = e.mean_dilatation().unwrap();
            let state = format!("{}_state", e.name());
            let (mut d, p) = model(2, 0.05, e);
            // B-bar is linear, so compare it with a small change of the volume
            let scale = if finite { 1.0 } else { 1e-7 };
            deform(&mut d, &STRETCH, scale, 0.03 * scale);
            cpu::assemble(&mut d, &p).unwrap();
            let u = &d.field(names::DISPLACEMENT).unwrap().data;
            for e in 0..d.num_elements() {
                let volume = |t: f64| -> f64 {
                    let x: Vec<[f64; 3]> = (d.element_nodes(e).iter())
                        .map(|&n| {
                            [0, 1, 2].map(|c| match c < s.dim() {
                                true => {
                                    let i = n as usize * s.dim() + c;
                                    d.coords().data[i] + t * u[i]
                                }
                                false => 0.0,
                            })
                        })
                        .collect();
                    (s.quadrature().iter())
                        .map(|(xi, w)| {
                            let dn = s.eval(*xi).1;
                            let mut j = [[0.0; 3]; 3];
                            for i in 0..s.dim() {
                                for k in 0..s.dim() {
                                    j[i][k] = x.iter().zip(&dn).map(|(x, d)| x[i] * d[k]).sum();
                                }
                            }
                            if s.dim() == 2 {
                                j[2][2] = 1.0;
                            }
                            let minor = |a: usize, b: usize| j[1][a] * j[2][b] - j[1][b] * j[2][a];
                            w * (j[0][0] * minor(1, 2) - j[0][1] * minor(0, 2)
                                + j[0][2] * minor(0, 1))
                        })
                        .sum()
                };
                let ratio = volume(1.0) / volume(0.0);
                for point in d.field(&state).unwrap().entity(e).chunks(2) {
                    match finite {
                        true => close(&point[1..], &[ratio], 1e-13, "det F"),
                        false => close(&point[..1], &[ratio - 1.0], 1e-5, "tr strain"),
                    }
                }
            }
        }
    }
}

/// F-bar is B-bar if the strain is small.
#[test]
fn fbar_becomes_bbar() {
    for s in [Shape::Q4, Shape::H8].map(|s| Kind(s, BAR)) {
        let [a, b, c] = [small(s), neo_ul(s), neo_tl(s)].map(|e| {
            let (mut d, p) = model(2, 0.05, e);
            deform(&mut d, &STRETCH, 1e-7, 1e-8);
            let (k, r) = cpu::assemble(&mut d, &p).unwrap();
            (k.values, r)
        });
        for f in [b, c] {
            close(&f.0, &a.0, 1e-6, "K");
            close(&f.1, &a.1, 1e-6, "R");
        }
    }
}

/// The average volume can be positive although a point is inverted.
#[test]
fn inverted_point_is_not_finite_with_fbar() {
    let on_gpu = GpuContext::new().ok();
    if on_gpu.is_none() {
        eprintln!("skipping GPU test: no adapter");
    }
    for element in [neo_ul as fn(Kind) -> Solid, neo_tl] {
        let (mut d, p) = model(1, 0.0, element(Kind(Shape::Q4, BAR)));
        // the last corner is pushed through the diagonal
        let u = &mut d.field_mut(names::DISPLACEMENT).unwrap().data;
        (u[6], u[7]) = (-0.9, -0.9);
        let (_, r) = cpu::assemble(&mut d, &p).unwrap();
        assert!(r.iter().any(|v| !v.is_finite()));
        if let Some(ctx) = &on_gpu {
            let asm = GpuAssembler::new(ctx, &d, &p).unwrap();
            asm.assemble();
            let r = asm.download_residual().unwrap();
            assert!(r.iter().any(|v| !v.is_finite()));
        }
    }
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
    fn wgsl(&self) -> String {
        "fn constitutive_law(mp: ptr<function, MaterialPoint>) {
            let m = 1.0 + (*mp).state[0];
            for (var i = 0u; i < 6u; i++) {
                (*mp).stress[i] = m * (*mp).strain[i];
                (*mp).tangent[7u * i] = m;
            }
            (*mp).state[0] += 1.0;
            (*mp).state[1] = real((*mp).qp) + (*mp).strain[0];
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
        for i in 0..6 {
            mp.stress[i] = m * mp.strain[i];
            mp.tangent[i][i] = m;
        }
        mp.state[0] += 1.0;
        mp.state[1] = mp.qp as f64 + mp.strain[0];
    }
}

#[test]
fn gpu_matches_cpu() {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let mut precisions = vec![(Precision::F32, 2e-5)];
    if ctx.supports_f64() {
        precisions.push((Precision::F64, 1e-12));
    }
    let hardening = |s: Kind| finish(Solid::new(s.0, Hardening), s);
    for s in kinds() {
        for element in [small as fn(Kind) -> Solid, neo_tl, neo_ul, hardening] {
            for &(precision, tol) in &precisions {
                let (mut d, p) = model(2, 0.03, element(s));
                if s.dim() == 2 {
                    let t = &mut d.field_mut("thickness").unwrap().data;
                    t.iter_mut()
                        .enumerate()
                        .for_each(|(i, t)| *t = 1.0 + 0.3 * rnd(i));
                }
                deform(&mut d, &STRETCH, 1.0, 0.02);
                let name = format!("{} {precision:?}", element(s).name());
                let mut dg = d.clone();
                let asm = GpuAssembler::with_precision(&ctx, &dg, &p, precision).unwrap();
                let state = format!("{}_state", element(s).name());
                // the second pass starts from the history of the first
                for _ in 0..2 {
                    let (k, r) = cpu::assemble(&mut d, &p).unwrap();
                    asm.assemble();
                    close(
                        &asm.download_stiffness().unwrap().values,
                        &k.values,
                        tol,
                        &name,
                    );
                    close(&asm.download_residual().unwrap(), &r, tol, &name);
                    let fields = ["stress", &state];
                    for f in fields.iter().filter(|f| d.field(f).is_ok()) {
                        asm.download_field(&mut dg, f).unwrap();
                        close(
                            &dg.field(f).unwrap().data,
                            &d.field(f).unwrap().data,
                            tol,
                            &name,
                        );
                    }
                    cpu::run_stage(&mut d, &p, COMMIT_STATE).unwrap();
                    asm.run_stage(COMMIT_STATE);
                }
            }
        }
    }
}

/// Different shapes in one model, each with its own tables.
#[test]
fn shapes_can_be_mixed() {
    let mut coords = Vec::new();
    let mut blocks = Vec::new();
    // full and reduced share the tables of the full element
    for s in [
        full(Shape::Q4),
        full(Shape::Q8),
        full(Shape::Q9),
        Kind(Shape::Q9, RED),
    ] {
        let base = (coords.len() / 2) as u32;
        let (x, conn) = box_mesh(*s, [3, 2, 0], [1.0; 3]);
        coords.extend(x);
        blocks.push((s, conn.iter().map(|n| n + base).collect::<Vec<_>>()));
    }
    let mut d = GlobalData::new(2, 2, coords).unwrap();
    let mut p = PluginManager::new();
    for (s, conn) in &blocks {
        d.add_block(s.name(), s.num_nodes(), conn, &[small(*s).name()])
            .unwrap();
        p.add(SolidPlugin::from(small(*s))).unwrap();
    }
    p.setup(&mut d).unwrap();
    deform(&mut d, &STRETCH, 1.0, 0.0);
    let (k, r) = cpu::assemble(&mut d, &p).unwrap();
    let sig = &d.field("stress").unwrap().data;
    sig.chunks(6)
        .for_each(|e| close(e, &sig[..6], 1e-12, "stress"));
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let asm = GpuAssembler::new(&ctx, &d, &p).unwrap();
    asm.assemble();
    close(
        &asm.download_stiffness().unwrap().values,
        &k.values,
        1e-5,
        "K",
    );
    close(&asm.download_residual().unwrap(), &r, 1e-5, "R");
}

/// Three unit cells along x: a hexahedron, two wedges, and five pyramids around a node in the
/// third cell, whose last face has two tetrahedra instead. Returns the coordinates and the
/// connectivity of each shape.
fn mixed_mesh() -> (Vec<f64>, Vec<(Shape, Vec<u32>)>) {
    let mut x = Vec::new();
    for i in 0..4 {
        for (y, z) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            x.extend([i as f64, y, z]);
        }
    }
    x.extend([2.45, 0.55, 0.48]);
    let n = |i: u32, k: u32| 4 * i + k;
    let h8 = vec![
        n(0, 0),
        n(1, 0),
        n(1, 1),
        n(0, 1),
        n(0, 3),
        n(1, 3),
        n(1, 2),
        n(0, 2),
    ];
    let w6 = vec![
        n(1, 0),
        n(2, 0),
        n(2, 1),
        n(1, 3),
        n(2, 3),
        n(2, 2), //
        n(1, 0),
        n(2, 1),
        n(1, 1),
        n(1, 3),
        n(2, 2),
        n(1, 2),
    ];
    let c = 16;
    let p5 = vec![
        n(2, 0),
        n(2, 1),
        n(2, 2),
        n(2, 3),
        c, // left
        n(2, 0),
        n(3, 0),
        n(3, 1),
        n(2, 1),
        c, // bottom
        n(2, 3),
        n(2, 2),
        n(3, 2),
        n(3, 3),
        c, // top
        n(2, 0),
        n(2, 3),
        n(3, 3),
        n(3, 0),
        c, // front
        n(2, 1),
        n(3, 1),
        n(3, 2),
        n(2, 2),
        c, // back
    ];
    let t4 = vec![
        n(3, 0),
        n(3, 3),
        n(3, 2),
        c, //
        n(3, 0),
        n(3, 2),
        n(3, 1),
        c,
    ];
    let blocks = vec![
        (Shape::H8, h8),
        (Shape::W6, w6),
        (Shape::P5, p5),
        (Shape::T4, t4),
    ];
    (x, blocks)
}

/// The same with midside nodes: H20, W15, P13 and T10.
fn mixed_quadratic_mesh() -> (Vec<f64>, Vec<(Shape, Vec<u32>)>) {
    let (mut x, blocks) = mixed_mesh();
    let mut ids = std::collections::HashMap::new();
    let blocks = (blocks.into_iter())
        .map(|(linear, conn)| {
            let s = match linear {
                Shape::H8 => Shape::H20,
                Shape::W6 => Shape::W15,
                Shape::P5 => Shape::P13,
                _ => Shape::T10,
            };
            let corners = linear.num_nodes();
            let mut out = Vec::new();
            for e in conn.chunks(corners) {
                out.extend(e);
                for xi in &s.node_coords()[corners..] {
                    let w = linear.eval(*xi).0;
                    let ends: Vec<u32> =
                        (0..corners).filter(|&a| w[a] > 0.1).map(|a| e[a]).collect();
                    let (a, b) = (ends[0].min(ends[1]), ends[0].max(ends[1]));
                    assert_eq!(ends.len(), 2);
                    out.push(*ids.entry((a, b)).or_insert_with(|| {
                        for c in 0..3 {
                            x.push(0.5 * (x[3 * a as usize + c] + x[3 * b as usize + c]));
                        }
                        x.len() as u32 / 3 - 1
                    }));
                }
            }
            (s, out)
        })
        .collect();
    (x, blocks)
}

/// The patch test on a mesh of hexahedra, wedges, pyramids and tetrahedra, and for the
/// quadratic ones pure bending, both on a skewed mesh. They pass only if the displacement is
/// continuous at the faces.
#[test]
fn hexahedra_wedges_pyramids_and_tetrahedra_fit_together() {
    for quadratic in [false, true] {
        let (mut coords, blocks) = match quadratic {
            false => mixed_mesh(),
            true => mixed_quadratic_mesh(),
        };
        for x in coords.chunks_mut(3) {
            x[0] += 0.2 * x[1] - 0.1 * x[2];
        }
        let mut d = GlobalData::new(3, 3, coords).unwrap();
        let mut p = PluginManager::new();
        for (s, conn) in &blocks {
            let e = small(full(*s));
            d.add_block(s.name(), s.num_nodes(), conn, &[e.name()])
                .unwrap();
            p.add(SolidPlugin::from(e)).unwrap();
        }
        p.setup(&mut d).unwrap();
        d.field_mut("youngs_modulus").unwrap().fill(E);
        d.field_mut("poisson_ratio").unwrap().fill(NU);
        let volume: f64 = (0..d.num_elements())
            .map(|e| {
                let s = Shape::ALL
                    .into_iter()
                    .find(|s| s.dim() == 3 && s.num_nodes() == d.element_nodes(e).len());
                let nodes = d.element_nodes(e).iter();
                let x: Vec<[f64; 3]> = nodes
                    .map(|&n| d.coords().entity(n as usize).try_into().unwrap())
                    .collect();
                let w = s.unwrap().lumped_mass_weights(&x, false).unwrap();
                w.iter().sum::<f64>()
            })
            .sum();
        assert!((volume - 3.0).abs() < 1e-12, "{volume}");

        let (k, _) = cpu::assemble(&mut d, &p).unwrap();
        assert_eq!(zero_modes(&k), 6);
        let exact = |x: &[f64]| -> [f64; 3] {
            let c = if quadratic { 1e-2 } else { 0.0 };
            let (x, y, z) = (x[0], x[1], x[2]);
            [
                1e-3 * (x + 2.0 * y - z) - c * x * y,
                1e-3 * (0.5 * x - y) + 0.5 * c * (x * x + NU * (y * y - z * z)),
                1e-3 * (y + 3.0 * z) + c * NU * y * z,
            ]
        };
        let u: Vec<f64> = d.coords().data.chunks(3).flat_map(exact).collect();
        // prescribed on the surface, which has all corners but the centre
        let inside: Vec<usize> = (d.coords().data.chunks(3).enumerate())
            .filter(|(_, x)| {
                let x0 = x[0] - 0.2 * x[1] + 0.1 * x[2];
                let on = |v: f64, end: f64| v.abs() < 1e-9 || (v - end).abs() < 1e-9;
                !(on(x0, 3.0) || on(x[1], 1.0) || on(x[2], 1.0))
            })
            .map(|(n, _)| n)
            .collect();
        assert!(inside.contains(&16));
        let bc: Vec<(usize, f64)> = (0..d.num_dofs())
            .filter(|i| !inside.contains(&(i / 3)))
            .map(|i| (i, u[i]))
            .collect();
        let (mut k, r) = cpu::assemble(&mut d, &p).unwrap();
        let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
        solver::apply_dirichlet(&mut k, &mut rhs, &bc);
        let mut v = vec![0.0; u.len()];
        solver::pcg(&k, &rhs, &mut v, 1e-14, 1000).unwrap();
        close(&v, &u, 1e-11, "displacement");
    }
}

/// Cantilever under an end load, solved with SA-AMG-PCG: Timoshenko beam
/// theory, except for T4, H8, W6 and P5, which are too stiff in bending.
#[test]
fn cantilever_with_amg() {
    let (l, load) = (8.0, 1e-3);
    for s in kinds() {
        let (coords, conn) = box_mesh(
            *s,
            if s.dim() == 2 {
                [128, 16, 0]
            } else {
                [16, 2, 2]
            },
            [l, 1.0, 1.0],
        );
        let dim = s.dim();
        let mut d = GlobalData::new(dim, dim, coords).unwrap();
        let element = small(s);
        d.add_block("b", s.num_nodes(), &conn, &[element.name()])
            .unwrap();
        let mut p = PluginManager::new();
        p.add(SolidPlugin::from(element)).unwrap();
        p.setup(&mut d).unwrap();
        d.field_mut("youngs_modulus").unwrap().fill(E);
        d.field_mut("poisson_ratio").unwrap().fill(NU);
        let at = |d: &GlobalData, x: f64| -> Vec<usize> {
            let hit = |p: &[f64]| (p[0] - x).abs() < 1e-9;
            let c = d.coords().data.chunks(dim).enumerate();
            c.filter(|(_, p)| hit(p)).map(|(n, _)| n).collect()
        };
        let (root, tip) = (at(&d, 0.0), at(&d, l));
        for &n in &tip {
            let f = load / tip.len() as f64;
            d.field_mut(names::EXTERNAL_FORCE).unwrap().set(n, 1, f);
        }
        let (mut k, r) = cpu::assemble(&mut d, &p).unwrap();
        let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
        let bc: Vec<_> = (root.iter())
            .flat_map(|&n| (0..dim).map(move |c| (dim * n + c, 0.0)))
            .collect();
        solver::apply_dirichlet(&mut k, &mut rhs, &bc);
        let mut u = vec![0.0; d.num_dofs()];
        let stats = solver::amg_pcg(&k, &d, &rhs, &mut u, 1e-10, 200).unwrap();
        // the matrices of these are worse conditioned
        let limit = match *s {
            Shape::T15 => 110,
            Shape::W15 | Shape::P13 => 90,
            _ => 60,
        };
        assert!(stats.iterations < limit, "{s:?} {stats:?}");
        let tip_u = tip.iter().map(|n| u[dim * n + 1]).sum::<f64>() / tip.len() as f64;
        let em = if dim == 2 { E / (1.0 - NU * NU) } else { E };
        let g = E / (2.0 * (1.0 + NU));
        let beam = load * l * l * l / (3.0 * em / 12.0) + load * l / (5.0 / 6.0 * g);
        let ratio = tip_u / beam;
        println!(
            "{s:?}: {} iterations, {ratio:.4} x beam theory",
            stats.iterations
        );
        let expected = match *s {
            Shape::T4 => 0.3..0.95,
            Shape::H8 if s.1 == FULL => 0.8..0.95,
            Shape::W6 | Shape::P5 => 0.3..0.95,
            Shape::H8 if s.1 == BAR => 0.96..0.98,
            Shape::T10 if s.1 == MOD => 1.01..1.04,
            _ => 0.98..1.011,
        };
        assert!(expected.contains(&ratio), "{s:?}: {ratio}");
    }
}
