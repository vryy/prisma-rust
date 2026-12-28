//! T3, Q4, T4 and H8 with an embedded crack (SKON).
//!
//! The cracks here are given. The tracking that finds the path of a growing crack is part
//! of `examples/l_panel_crack.rs` and described there.

use prisma::elements::embedded_crack::{
    alignment, commit, faces, insert, onset, orient, principal,
};
use prisma::elements::{
    CahnHilliardPlugin, EmbeddedCrackPlugin, FlowPlugin, Shape, Solid, SolidPlugin,
};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::LinearElastic;
use prisma::*;

const E: f64 = 30_000.0;
const NU: f64 = 0.2;
const FT: f64 = 3.0;
const GF: f64 = 0.1;
const BETA: f64 = 0.8;
const SHAPES: [Shape; 4] = [Shape::T3, Shape::Q4, Shape::T4, Shape::H8];

type V3 = [f64; 3];

/// Deterministic pseudo random number in [-1, 1).
fn rnd(i: usize) -> f64 {
    let mut z = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn vector(v: &[f64]) -> V3 {
    std::array::from_fn(|i| v.get(i).copied().unwrap_or(0.0))
}

/// Body with a crack through all elements that a plane cuts.
struct Body {
    shape: Shape,
    data: GlobalData,
    plugins: PluginManager,
    n: V3,
    point: V3,
    inner: Vec<bool>,
}

/// Mesh of 40 x 40 x 20 mm, sheared for T3 and T4, distorted, with a crack of unit normal `n`.
fn body(shape: Shape, distortion: f64, n: V3) -> Body {
    let dim = shape.dim();
    let (cells, size) = ([4, 4, 2], [40.0, 40.0, 20.0]);
    let (mut coords, conn) = match shape {
        Shape::T3 => {
            let (coords, conn) = mesh_gen::box_mesh(Shape::Q4, cells, size);
            let halves = conn
                .chunks(4)
                .flat_map(|q| [q[0], q[1], q[3], q[1], q[2], q[3]]);
            (coords, halves.collect())
        }
        _ => mesh_gen::box_mesh(shape, cells, size),
    };
    let mut inner = Vec::new();
    for (a, x) in coords.chunks_mut(dim).enumerate() {
        let free: Vec<bool> = (0..dim)
            .map(|i| x[i] > 1e-9 && x[i] < size[i] - 1e-9)
            .collect();
        inner.push(free.iter().all(|&f| f));
        for i in 0..dim {
            if free[i] {
                x[i] += distortion * rnd(3 * a + i);
            }
        }
    }
    // The tetrahedra and triangles of a box have right angles, and the opening in them
    // need not be unique. This map makes the tetrahedra those of a body-centred cubic
    // lattice, and the triangles equilateral.
    let mapped = |x: V3| match shape {
        Shape::T3 => [x[0] + 0.5 * x[1], 0.75f64.sqrt() * x[1], 0.0],
        Shape::T4 => {
            let sum = x[0] + x[1] + x[2];
            x.map(|x| (sum - 2.0 * x) / 3f64.sqrt())
        }
        _ => x,
    };
    for x in coords.chunks_mut(dim) {
        let y = mapped(vector(x));
        x.copy_from_slice(&y[..dim]);
    }
    let mut data = GlobalData::new(dim, dim, coords).unwrap();
    let name = format!("{}_embedded_crack", shape.name());
    data.add_block("body", shape.num_nodes(), &conn, &[&name])
        .unwrap();
    let mut plugins = PluginManager::new();
    plugins
        .add(EmbeddedCrackPlugin::new(shape).unwrap())
        .unwrap();
    plugins.setup(&mut data).unwrap();
    for (name, v) in [
        ("youngs_modulus", E),
        ("poisson_ratio", NU),
        ("tensile_strength", FT),
        ("fracture_energy", GF),
        ("shear_ratio", BETA),
    ] {
        data.field_mut(name).unwrap().fill(v);
    }
    // a place where the crack fits all elements that it cuts
    let clean = data.clone();
    let point = (0..200)
        .map(|i| {
            let x = [21.7 + 6.0 * rnd(3 * i), 18.4 + 6.0 * rnd(3 * i + 1), 9.3];
            let z = if dim == 2 { 0.0 } else { x[2] };
            mapped([x[0], x[1], z])
        })
        .find(|point| {
            data = clean.clone();
            (0..data.num_elements()).all(|e| {
                insert(&mut data, shape, e, &point[..dim], &n[..dim]).unwrap();
                let fit = alignment(&data, shape, e).unwrap();
                let simplex = matches!(shape, Shape::T3 | Shape::T4);
                !simplex || fit.is_none_or(|fit| fit > NU + 0.1)
            })
        })
        .expect("a good place for the crack");
    let count = (data.field("crack_side").unwrap().data.iter())
        .filter(|&&s| s != 0.0)
        .count();
    assert!(count >= 8);
    Body {
        shape,
        data,
        plugins,
        n,
        point,
        inner,
    }
}

impl Body {
    fn x(&self, a: usize) -> V3 {
        vector(self.data.coords().entity(a))
    }
    fn positive(&self, a: usize) -> bool {
        let (x, p) = (self.x(a), self.point);
        dot([x[0] - p[0], x[1] - p[1], x[2] - p[2]], self.n) > 0.0
    }
    fn set(&mut self, u: impl Fn(V3, bool) -> V3) {
        for a in 0..self.data.num_nodes() {
            let v = u(self.x(a), self.positive(a));
            for (i, v) in v.iter().enumerate().take(self.shape.dim()) {
                self.data.field_mut("displacement").unwrap().set(a, i, *v);
            }
        }
    }
    fn assemble(&mut self) -> (CsrMatrix, Vec<f64>) {
        cpu::assemble(&mut self.data, &self.plugins).unwrap()
    }
    fn get(&self, name: &str, e: usize) -> Vec<f64> {
        self.data.field(name).unwrap().entity(e).to_vec()
    }
    fn cracked(&self) -> Vec<usize> {
        (0..self.data.num_elements())
            .filter(|&e| self.get("crack_normal", e).iter().any(|&n| n != 0.0))
            .collect()
    }
    /// Oblique normal.
    fn oblique(shape: Shape) -> V3 {
        match shape {
            Shape::T3 | Shape::Q4 => [0.28, 0.96, 0.0],
            // fits all tetrahedra of the lattice
            Shape::T4 => [0.6, 0.64, 0.48],
            _ => [0.2, 0.96, (1.0f64 - 0.04 - 0.9216).sqrt()],
        }
    }
}

#[test]
fn without_a_crack_it_is_the_linear_elastic_solid() {
    // there is no such T3; its stress is checked below
    for shape in [Shape::Q4, Shape::T4, Shape::H8] {
        let mut b = body(shape, 1.0, [0.0, 1.0, 0.0]);
        b.data.field_mut("crack_normal").unwrap().fill(0.0);
        b.set(|x, _| [0, 1, 2].map(|i| 1e-3 * rnd((x[0] * 91.0 + x[1] * 7.0 + x[2]) as usize + i)));
        let (k, r) = b.assemble();
        let solid = Solid::new(shape, LinearElastic);
        let solid = match shape.dim() {
            2 => solid.plane_stress().unwrap(),
            _ => solid,
        };
        let plugin = SolidPlugin::from(solid);
        let conn = b.data.connectivity.clone();
        let mut d =
            GlobalData::new(shape.dim(), shape.dim(), b.data.coords().data.clone()).unwrap();
        d.add_block("body", shape.num_nodes(), &conn, &[plugin.name()])
            .unwrap();
        let mut plugins = PluginManager::new();
        plugins.add(plugin).unwrap();
        plugins.setup(&mut d).unwrap();
        d.field_mut("youngs_modulus").unwrap().fill(E);
        d.field_mut("poisson_ratio").unwrap().fill(NU);
        d.field_mut("displacement").unwrap().data =
            b.data.field("displacement").unwrap().data.clone();
        let (k0, r0) = cpu::assemble(&mut d, &plugins).unwrap();
        close(&k.values, &k0.values, 1e-12, "K");
        close(&r, &r0, 1e-12, "R");
        let stress = |d: &GlobalData| d.field("stress").unwrap().data.clone();
        close(&stress(&b.data), &stress(&d), 1e-12, "stress");
    }
}

fn close(a: &[f64], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    for (a, b) in a.iter().zip(b) {
        assert!((a - b).abs() <= tol * scale, "{what}: {a} {b}, of {scale}");
    }
}

/// The two parts move apart under uniform stress, also sliding, and unload. This is
/// exact on any mesh.
#[test]
fn separation_of_a_distorted_mesh_is_exact() {
    for shape in SHAPES {
        for (n, shear) in [([0.0, 1.0, 0.0], 0.0), (Body::oblique(shape), 0.3)] {
            let mut b = body(shape, 0.8, n);
            let m = {
                let m = cross(n, [0.0, 0.0, 1.0]);
                let l = dot(m, m).sqrt();
                m.map(|v| v / l)
            };
            let mut k: f64 = 0.0;
            for wn in [0.001, 0.004, 0.015, 0.006, 0.03] {
                let w = [0, 1, 2].map(|i| wn * (n[i] + shear * m[i]));
                k = k.max(wn * (1.0 + (BETA * shear).powi(2)).sqrt());
                let secant = FT * (-FT * (k - onset(shape) * GF / FT) / GF).exp() / k;
                let t = [0, 1, 2].map(|i| secant * wn * (n[i] + BETA * BETA * shear * m[i]));
                // stress with this traction, and another one along the crack
                let along = 0.4;
                let tn = dot(t, n);
                let s = |i: usize, j: usize| {
                    t[i] * n[j] + n[i] * t[j] - tn * n[i] * n[j] + along * m[i] * m[j]
                };
                let trace = s(0, 0) + s(1, 1) + s(2, 2);
                let strain = |i: usize, j: usize| {
                    ((1.0 + NU) * s(i, j) - if i == j { NU * trace } else { 0.0 }) / E
                };
                b.set(|x, positive| {
                    [0, 1, 2].map(|i| {
                        let u: f64 = (0..3).map(|j| strain(i, j) * x[j]).sum();
                        u + if positive { w[i] } else { 0.0 }
                    })
                });
                let (_, r) = b.assemble();
                let dim = shape.dim();
                for e in 0..b.data.num_elements() {
                    let v = b.get("stress", e);
                    for (c, (i, j)) in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
                        .into_iter()
                        .enumerate()
                    {
                        let ok = (v[c] - s(i, j)).abs() < 1e-8 * FT;
                        assert!(ok, "{shape:?} {wn} {e}: {v:?} {} {i}{j}", s(i, j));
                    }
                }
                for e in b.cracked() {
                    let (v, t) = (b.get("crack_opening", e), b.get("crack_traction", e));
                    let sign = if dim == 2 { -1.0 } else { 1.0 };
                    assert!((v[0] - wn).abs() < 1e-10, "{v:?}");
                    assert!((v[1] - sign * shear * wn).abs() < 1e-10, "{v:?}");
                    assert!((t[0] - tn).abs() < 1e-8 * FT);
                    for v in b.get("crack_max_opening", e) {
                        assert!((v - k).abs() < 1e-10);
                    }
                    let f = faces(&b.data, shape, e, &b.point[..dim]).unwrap();
                    (0..dim).for_each(|i| assert!((f[1][i] - f[0][i] - w[i]).abs() < 1e-10));
                }
                for a in (0..b.data.num_nodes()).filter(|&a| b.inner[a]) {
                    (0..dim).for_each(|i| assert!(r[dim * a + i].abs() < 1e-7 * FT * 100.0));
                }
                commit(&mut b.data).unwrap();
            }
        }
    }
}

/// The parts also turn against each other, as at a hinge. Once the crack carries
/// nothing, neither part feels it. This needs the rotations: with translations only
/// there is a large stress.
#[test]
fn a_crack_opens_like_a_hinge_without_locking() {
    for shape in [Shape::Q4, Shape::H8] {
        for n in [[0.0, 1.0, 0.0], Body::oblique(shape)] {
            let largest = |b: &Body| {
                let s = &b.data.field("stress").unwrap().data;
                s.iter().fold(0.0, |m: f64, v| m.max(v.abs()))
            };
            let mut b = body(shape, 0.8, n);
            let axis = match shape.dim() {
                2 => [0.0, 0.0, 0.02],
                _ => [0.01, 0.005, 0.02],
            };
            b.set(|x, positive| match positive {
                true => {
                    let turn = cross(axis, x);
                    [0, 1, 2].map(|i| 3.0 * n[i] + turn[i])
                }
                false => [0.0; 3],
            });
            let (_, r) = b.assemble();
            for e in b.cracked() {
                assert!(b.get("crack_opening", e)[0] > 1.0);
            }
            assert!(largest(&b) < 1e-8, "{shape:?}: stress {}", largest(&b));
            assert!(r.iter().all(|r| r.abs() < 1e-6));
            b.data.field_mut("crack_rotation").unwrap().fill(0.0);
            b.assemble();
            assert!(largest(&b) > 10.0, "{}", largest(&b));
        }
    }
}

/// Oblique crack with an arbitrary displacement and history.
fn arbitrary(shape: Shape) -> Body {
    let n = Body::oblique(shape);
    let mut b = body(shape, 0.8, n);
    for a in 0..b.data.num_nodes() {
        let jump = if b.positive(a) { 0.02 } else { 0.0 };
        for i in 0..shape.dim() {
            let v = jump * [0.3, 1.0, 0.2][i] + 0.015 * rnd(3 * a + i);
            b.data.field_mut("displacement").unwrap().set(a, i, v);
        }
    }
    for (i, k) in (b.data.field_mut("crack_history").unwrap().data.iter_mut()).enumerate() {
        *k = (0.02 + 0.03 * rnd(i)).max(0.0);
    }
    b
}

#[test]
fn tangent_is_the_derivative_of_the_residual() {
    for shape in SHAPES {
        let mut b = arbitrary(shape);
        let (k, _) = b.assemble();
        let (mut loading, mut unloading, mut unsymmetric) = (0, 0, false);
        for e in b.cracked() {
            for (k, old) in b
                .get("crack_max_opening", e)
                .iter()
                .zip(b.get("crack_history", e))
            {
                loading += usize::from(*k > old);
                unloading += usize::from(*k == old);
            }
        }
        assert!(loading > 0 && unloading > 0, "{loading} {unloading}");
        let scale = k.values.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        for j in (0..b.data.num_dofs()).step_by(if shape.dim() == 2 { 1 } else { 5 }) {
            let h = 1e-8;
            let mut at = |s: f64| {
                b.data.field_mut("displacement").unwrap().data[j] += s;
                let r = b.assemble().1;
                b.data.field_mut("displacement").unwrap().data[j] -= s;
                r
            };
            let (hi, lo) = (at(h), at(-h));
            for i in 0..hi.len() {
                let fd = (hi[i] - lo[i]) / (2.0 * h);
                let kij = k.get(i, j);
                assert!(
                    (kij - fd).abs() < 1e-5 * scale,
                    "{shape:?} {i},{j}: {kij} {fd}"
                );
                unsymmetric |= (kij - k.get(j, i)).abs() > 1e-3 * scale;
            }
        }
        assert!(unsymmetric);
    }
}

/// Without lateral contraction a slab of H8, moved in its plane, is a Q4 in plane
/// stress, whatever the crack does.
#[test]
fn h8_slab_is_q4_in_plane_stress() {
    let n = [0.28, 0.96, 0.0];
    let depth = 7.0;
    let mut flat = arbitrary(Shape::Q4);
    flat.data.field_mut("poisson_ratio").unwrap().fill(0.0);
    flat.data.field_mut("thickness").unwrap().fill(depth);
    let (coords, conn) =
        mesh_gen::extrude_q4(&flat.data.coords().data, &flat.data.connectivity, 1, depth);
    let mut data = GlobalData::new(3, 3, coords).unwrap();
    data.add_block("slab", 8, &conn, &["h8_embedded_crack"])
        .unwrap();
    let mut plugins = PluginManager::new();
    plugins
        .add(EmbeddedCrackPlugin::new(Shape::H8).unwrap())
        .unwrap();
    plugins.setup(&mut data).unwrap();
    for (name, v) in [
        ("youngs_modulus", E),
        ("poisson_ratio", 0.0),
        ("tensile_strength", FT),
        ("fracture_energy", GF),
        ("shear_ratio", BETA),
    ] {
        data.field_mut(name).unwrap().fill(v);
    }
    let point = [flat.point[0], flat.point[1], 0.0];
    for e in 0..data.num_elements() {
        let cut = insert(&mut data, Shape::H8, e, &point, &n).unwrap();
        assert_eq!(cut, flat.cracked().contains(&e));
    }
    // the history of the flat elements is not carried over
    flat.data.field_mut("crack_history").unwrap().fill(0.0);
    let find = |x: &[f64]| {
        (0..flat.data.num_nodes())
            .find(|&a| {
                let y = flat.data.coords().entity(a);
                (x[0] - y[0]).hypot(x[1] - y[1]) < 1e-9
            })
            .unwrap()
    };
    let below: Vec<usize> = (0..data.num_nodes())
        .map(|a| find(data.coords().entity(a)))
        .collect();
    for (a, &b) in below.iter().enumerate() {
        for i in 0..2 {
            let v = flat.data.field("displacement").unwrap().get(b, i);
            data.field_mut("displacement").unwrap().set(a, i, v);
        }
    }
    let r2 = flat.assemble().1;
    let r3 = cpu::assemble(&mut data, &plugins).unwrap().1;
    let mut sum = vec![0.0; r2.len()];
    for (a, &b) in below.iter().enumerate() {
        (0..2).for_each(|i| sum[2 * b + i] += r3[3 * a + i]);
    }
    close(&sum, &r2, 1e-9, "R");
}

#[test]
fn insert_checks_its_input() {
    let mut b = body(Shape::Q4, 0.0, [0.0, 1.0, 0.0]);
    let before = b.get("crack_side", 0);
    // the plane misses the element
    assert!(!insert(&mut b.data, Shape::Q4, 0, &[100.0, 100.0], &[0.0, 1.0]).unwrap());
    assert_eq!(b.get("crack_side", 0), before);
    assert!(insert(&mut b.data, Shape::Q4, 0, &[5.0, 5.0], &[0.0, 0.0]).is_err());
    assert!(insert(&mut b.data, Shape::H8, 0, &[5.0; 3], &[1.0; 3]).is_err());
    assert!(EmbeddedCrackPlugin::new(Shape::Q8).is_err());
    // the normal need not have unit length
    assert!(insert(&mut b.data, Shape::Q4, 0, &[5.0, 5.0], &[0.0, 7.0]).unwrap());
    assert_eq!(b.get("crack_normal", 0), [0.0, 1.0]);
    assert_eq!(b.get("crack_side", 0), [0.0, 0.0, 1.0, 1.0]);
}

#[test]
fn gpu_matches_cpu() {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let mut precisions = vec![(Precision::F32, 1e-3)];
    if ctx.supports_f64() {
        precisions.push((Precision::F64, 1e-9));
    }
    for shape in SHAPES {
        let mut b = arbitrary(shape);
        let (k, r) = b.assemble();
        for &(precision, tol) in &precisions {
            let what = format!("{shape:?} {precision:?}");
            let mut d = b.data.clone();
            let asm = GpuAssembler::with_precision(&ctx, &d, &b.plugins, precision).unwrap();
            asm.assemble();
            let values = asm.download_stiffness().unwrap().values;
            close(&values, &k.values, tol, &what);
            close(&asm.download_residual().unwrap(), &r, tol, &what);
            for name in [
                "stress",
                "crack_modes",
                "crack_opening",
                "crack_traction",
                "crack_max_opening",
            ] {
                d.field_mut(name).unwrap().fill(0.0);
                asm.download_field(&mut d, name).unwrap();
                let expected = &b.data.field(name).unwrap().data;
                close(
                    &d.field(name).unwrap().data,
                    expected,
                    tol,
                    &format!("{what} {name}"),
                );
            }
        }
    }
}

#[test]
fn alignment_is_the_angle_between_normal_and_gradient() {
    let coords = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let shape = Shape::T4;
    let mut data = GlobalData::new(3, 3, coords).unwrap();
    data.add_block("one", 4, &[0, 1, 2, 3], &["t4_embedded_crack"])
        .unwrap();
    let mut plugins = PluginManager::new();
    plugins
        .add(EmbeddedCrackPlugin::new(shape).unwrap())
        .unwrap();
    plugins.setup(&mut data).unwrap();
    assert_eq!(alignment(&data, shape, 0).unwrap(), None);
    // cuts off node 3, whose shape function is z
    for angle in [0.0f64, 0.5, 1.0, 1.2] {
        let n = [angle.sin(), 0.0, angle.cos()];
        assert!(insert(&mut data, shape, 0, &[0.0, 0.0, 0.9], &n).unwrap());
        let side = data.field("crack_side").unwrap().entity(0).to_vec();
        if side == [0.0, 0.0, 0.0, 1.0] {
            let fit = alignment(&data, shape, 0).unwrap().unwrap();
            assert!((fit - angle.cos().powi(2)).abs() < 1e-12);
        } else {
            assert!(angle > 0.0);
        }
    }
}

#[test]
fn principal_values_and_directions() {
    for case in 0..20 {
        let s: Vec<f64> = (0..6).map(|i| 5.0 * rnd(6 * case + i)).collect();
        let a = [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]];
        let p = principal(&s);
        assert!(p[0].0 >= p[1].0 && p[1].0 >= p[2].0);
        for (value, v) in p {
            assert!((dot(v, v) - 1.0).abs() < 1e-12);
            for (i, row) in a.iter().enumerate() {
                assert!((dot(*row, v) - value * v[i]).abs() < 1e-12);
            }
        }
        assert!(dot(p[0].1, p[1].1).abs() < 1e-12);
    }
    assert_eq!(
        principal(&[1.0, 3.0, 2.0, 0.0, 0.0, 0.0])[0],
        (3.0, [0.0, 1.0, 0.0])
    );
}

/// `orient` takes the division of the nodes that fits best, and respects the sides that
/// are already decided.
#[test]
fn orient_chooses_the_sides() {
    let shape = Shape::T4;
    let mut b = body(shape, 0.0, Body::oblique(shape));
    let free = [None; 4];
    for n in [
        [0.48, 0.6, 0.64],
        [0.1, 0.7, 0.5f64.sqrt()],
        [0.6, -0.64, 0.48],
    ] {
        let best = orient(&mut b.data, 0, &n, free, 0.0).unwrap().unwrap();
        assert!((alignment(&b.data, shape, 0).unwrap().unwrap() - best).abs() < 1e-12);
        let side = b.get("crack_side", 0);
        // no cut by a plane fits better
        for i in 0..50 {
            let x = b.data.element_nodes(0).to_vec();
            let w = [0, 1, 2, 3].map(|a| rnd(4 * i + a).abs());
            let sum: f64 = w.iter().sum();
            let point: Vec<f64> = (0..3)
                .map(|c| (0..4).map(|a| w[a] / sum * b.x(x[a] as usize)[c]).sum())
                .collect();
            if insert(&mut b.data, shape, 0, &point, &n).unwrap() {
                assert!(alignment(&b.data, shape, 0).unwrap().unwrap() <= best + 1e-12);
            }
        }
        // the same from the other side
        let flipped = side.iter().map(|&s| 1.0 - s).collect::<Vec<_>>();
        let same = orient(&mut b.data, 0, &n.map(|n| -n), free, 0.0).unwrap();
        assert!((same.unwrap() - best).abs() < 1e-12);
        assert_eq!(b.get("crack_side", 0), flipped);
        // a node on the other side: a worse fit, or none
        let other = [Some(side[0] < 0.5), None, None, None];
        if let Some(fit) = orient(&mut b.data, 0, &n, other, 0.0).unwrap() {
            assert!(fit <= best);
            assert_ne!(b.get("crack_side", 0)[0], side[0]);
        }
    }
    // all nodes on one side: the crack does not pass here, and nothing changes
    let before = b.get("crack_normal", 0);
    let all = [Some(true); 4];
    assert_eq!(
        orient(&mut b.data, 0, &[1.0, 0.0, 0.0], all, 0.0).unwrap(),
        None
    );
    assert_eq!(b.get("crack_normal", 0), before);
    assert_eq!(
        orient(&mut b.data, 0, &[1.0, 0.0, 0.0], free, 1.1).unwrap(),
        None
    );
    assert!(orient(&mut b.data, 0, &[0.0; 3], free, 0.0).is_err());
}

/// Where the stress is constant, the traction is that of the stress at every opening,
/// and the cohesive law holds: `n . sigma = t(w)`. Closed cracks hardly overlap.
#[test]
fn traction_balances_the_stress_of_t3_and_t4() {
    for shape in [Shape::T3, Shape::T4] {
        let mut b = arbitrary(shape);
        // some cracks closed
        for (i, u) in (b.data.field_mut("displacement").unwrap().data.iter_mut()).enumerate() {
            *u += 0.02 * rnd(7 * i);
        }
        b.assemble();
        let (n, k0) = (b.n, onset(shape) * GF / FT);
        let (mut open, mut closed) = (0, 0);
        for e in b.cracked() {
            let (s, t, w) = (
                b.get("stress", e),
                b.get("crack_traction", e),
                b.get("crack_opening", e),
            );
            let a = [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]];
            let v = a.map(|row| dot(row, n));
            let tn = dot(v, n);
            let ts = (dot(v, v) - tn * tn).max(0.0).sqrt();
            let size = tn.abs().max(ts).max(FT);
            assert!((tn - t[0]).abs() < 1e-7 * size, "{shape:?}: {tn} {t:?}");
            assert!(
                (ts - t[1].abs()).abs() < 1e-7 * size,
                "{shape:?}: {ts} {t:?}"
            );
            let k = b.get("crack_max_opening", e)[0];
            if w[0] < 0.0 {
                closed += 1;
                assert!((w[0] - tn * k0 / FT).abs() < 1e-7 * k0 * size / FT);
            } else if k > b.get("crack_history", e)[0] {
                open += 1;
                assert!((w[0].hypot(BETA * w[1]) - k).abs() < 1e-10);
                let f = FT * (-FT * (k - k0) / GF).exp();
                assert!((t[0].hypot(t[1] / BETA) - f).abs() < 1e-7 * FT);
            }
        }
        assert!(open > 0 && closed > 0, "{shape:?}: {open} {closed}");
    }
}

/// T3 is there for cracks only.
#[test]
fn other_elements_reject_t3() {
    let elastic = Solid::with_kinematics(Shape::T3, SmallStrain, LinearElastic);
    assert!(elastic.is_err());
    assert!(CahnHilliardPlugin::new(Shape::T3).is_err());
    let flow = || FlowPlugin::new(Shape::T3, prisma::materials::Newtonian);
    assert!(std::panic::catch_unwind(flow).is_err());
}

#[test]
fn vtk_line_has_a_cell_for_each_segment() {
    let file = std::env::temp_dir().join(format!("prisma_line_{}.vtk", std::process::id()));
    let read = || std::fs::read_to_string(&file).unwrap();
    let points = [[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [2.0, 0.5, 0.0]];
    let heat = [("heat", 1, vec![5.0, 6.0, 7.0])];
    let opening = [("opening", 2, vec![1.0, 2.0, 3.0, 4.0])];
    io::write_vtk_line(&points, &heat, &opening, &file).unwrap();
    let text = read();
    assert!(text.contains("POINTS 3 double\n0 0 0\n1 0.5 0\n2 0.5 0\n"));
    assert!(text.contains("LINES 2 6\n2 0 1\n2 1 2\nPOINT_DATA 3\n"));
    assert!(text.contains("heat 1 3 double\n5e0\n6e0\n7e0\nCELL_DATA 2\n"));
    assert!(text.ends_with("opening 2 2 double\n1e0 2e0\n3e0 4e0\n"));
    // a crack that has not started
    io::write_vtk_line(&[], &[], &[("opening", 2, vec![])], &file).unwrap();
    assert!(read().contains("POINTS 0 double\nLINES 0 0\nPOINT_DATA 0\n"));
    // one value too few
    assert!(io::write_vtk_line(&points, &opening, &[], &file).is_err());
    assert!(io::write_vtk_line(&points, &[], &heat, &file).is_err());
    std::fs::remove_file(&file).unwrap();
}

/// ParaView warps a mesh only by a field with three components.
#[test]
fn vtk_displacement_in_2d_has_three_components() {
    let file = std::env::temp_dir().join(format!("prisma_2d_{}.vtk", std::process::id()));
    let mut data = body(Shape::T3, 0.0, [0.0, 1.0, 0.0]).data;
    data.field_mut("displacement").unwrap().set(0, 0, 0.25);
    data.field_mut("displacement").unwrap().set(0, 1, 0.5);
    io::write_vtk(&data, &file).unwrap();
    let text = std::fs::read_to_string(&file).unwrap();
    std::fs::remove_file(&file).unwrap();
    let n = data.num_nodes();
    assert!(text.contains(&format!(
        "POINT_DATA {n}\nVECTORS displacement double\n2.5e-1 5e-1 0e0\n"
    )));
    // not a vector in space
    assert!(text.contains(&format!("crack_opening 2 {} double\n", data.num_elements())));
}
