//! Plasticity with voids (Gurson, Tvergaard and Needleman), in small and finite strain.
#![allow(clippy::needless_range_loop)]

use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::*;
use prisma::newton::Criterion;
use prisma::statics::{Statics, StaticsOptions, solve_amg_gmres, solve_ilu_gmres};
use prisma::*;

const E: f64 = 200e3; // MPa
const NU: f64 = 0.3;
const K: f64 = E / (3.0 * (1.0 - 2.0 * NU));
const CURVE: [(f64, f64); 4] = [(250.0, 0.0), (300.0, 0.01), (380.0, 0.1), (400.0, 0.4)];
const HARDENING: IsotropicHardening = IsotropicHardening::table(CURVE.len());

const NO_VOIDS: GtnParameters = GtnParameters {
    q1: 1.5,
    q2: 1.0,
    q3: 2.25,
    initial_porosity: 0.0,
    nucleated_porosity: 0.0,
    nucleation_strain: 0.3,
    nucleation_deviation: 0.1,
    coalescence: None,
    residual_strength: 0.02,
};
/// Only growth.
const POROUS: GtnParameters = GtnParameters {
    initial_porosity: 0.05,
    ..NO_VOIDS
};
/// Everything at once, with many voids nucleating at small strain.
const ALL: GtnParameters = GtnParameters {
    q1: 1.6,
    q2: 0.9,
    q3: 2.4,
    initial_porosity: 0.01,
    nucleated_porosity: 0.04,
    nucleation_strain: 0.02,
    nucleation_deviation: 0.01,
    coalescence: Some((0.04, 0.2)),
    residual_strength: 0.02,
};
/// Already failed.
const FAILED: GtnParameters = GtnParameters {
    initial_porosity: 0.3,
    ..ALL
};

/// Deterministic pseudo-random numbers in [-1, 1].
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
fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    // `max` skips NaN
    assert!(a.iter().chain(b).all(|v| v.is_finite()), "not finite");
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    max_abs(&d) / max_abs(b)
}
#[track_caller]
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * b.abs(), "{a:e} != {b:e}");
}
/// The hardening curve, with zero slope at the end.
fn curve(p: f64) -> f64 {
    for c in CURVE.windows(2) {
        if p < c[1].1 {
            return c[0].0 + (c[1].0 - c[0].0) * (p - c[0].1) / (c[1].1 - c[0].1);
        }
    }
    CURVE[3].0
}

type Variant = fn(Solid) -> Solid;

/// A box of the element that `variant` makes from the full one. Kernel name in the third
/// place.
fn model_with(
    law: impl ConstitutiveLaw + 'static,
    finite: bool,
    shape: Shape,
    variant: Variant,
    n: [usize; 3],
    distort: f64,
) -> (GlobalData, PluginManager, String) {
    let element = variant(match finite {
        false => Solid::new(shape, law),
        true => Solid::with_kinematics(shape, UpdatedLagrangian, law).unwrap(),
    });
    let name = ElementKernel::name(&element).to_string();
    let (mut coords, conn) = mesh_gen::box_mesh(shape, n, [1.0, 1.0, 1.0]);
    for (i, x) in coords.iter_mut().enumerate() {
        *x += distort * rnd(i);
        if name.contains("_ax_") && i % 2 == 0 {
            *x += 0.5; // radius
        }
    }
    let mut data = GlobalData::new(shape.dim(), shape.dim(), coords).unwrap();
    let commit = format!("{name}_commit");
    let elems = (data.add_block("solid", shape.num_nodes(), &conn, &[&name, &commit])).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element)).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(E);
    data.field_mut("poisson_ratio").unwrap().fill(NU);
    HARDENING.set_curve(&mut data, elems, &CURVE).unwrap();
    (data, plugins, name)
}
fn gtn(finite: bool) -> Gtn {
    match finite {
        false => Gtn::small_strain(HARDENING),
        true => Gtn::finite_strain(HARDENING),
    }
}
fn model(
    shape: Shape,
    variant: Variant,
    n: [usize; 3],
    distort: f64,
    voids: GtnParameters,
    finite: bool,
) -> (GlobalData, PluginManager, String) {
    let (mut data, plugins, name) = model_with(gtn(finite), finite, shape, variant, n, distort);
    let elems = 0..data.num_elements();
    voids.apply(&mut data, elems).unwrap();
    (data, plugins, name)
}
fn cube(voids: GtnParameters, finite: bool) -> (GlobalData, PluginManager, String) {
    model(Shape::H8, |e| e, [1, 1, 1], 0.0, voids, finite)
}
fn add_random_displacement(data: &mut GlobalData, scale: f64, seed: usize) {
    let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
    (u.iter_mut().enumerate()).for_each(|(i, v)| *v += scale * rnd(i + seed));
}
/// `u = (F - I) x`
fn set_deformation(data: &mut GlobalData, f: [[f64; 3]; 3]) {
    let x = data.coords().data.clone();
    let u = x
        .chunks(3)
        .flat_map(|x| [0, 1, 2].map(|i| (0..3).map(|j| f[i][j] * x[j]).sum::<f64>() - x[i]));
    data.field_mut(names::DISPLACEMENT).unwrap().data = u.collect();
}
fn commit(data: &mut GlobalData, plugins: &PluginManager) {
    cpu::run_stage(data, plugins, COMMIT_STATE).unwrap();
}
/// Random displacement for an element. Incompatible modes and plane stress solve for some
/// strains locally, which fails for larger increments of a softening material.
fn strain_scale(name: &str) -> f64 {
    match name.starts_with("h8i") || name.contains("_ps_") {
        true => 0.001,
        false => 0.01,
    }
}
fn first(data: &GlobalData, field: &str) -> f64 {
    data.field(field).unwrap().get(0, 0)
}

/// Stress, tangent and history of one point in small strain.
fn evaluate(data: &GlobalData, strain: [f64; 6], state: &[f64]) -> MaterialPoint {
    let mut mp = MaterialPoint {
        elem: 0,
        qp: 0,
        strain,
        def_grad: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        stress: [0.0; 6],
        tangent: [[0.0; 6]; 6],
        state: state.to_vec(),
    };
    gtn(false).cpu().unwrap().evaluate(data, &mut mp);
    mp
}
/// Mean and von Mises stress.
fn invariants(s: &[f64]) -> (f64, f64) {
    let m = (s[0] + s[1] + s[2]) / 3.0;
    let d = (s[0] - m).powi(2) + (s[1] - m).powi(2) + (s[2] - m).powi(2);
    let t = s[3] * s[3] + s[4] * s[4] + s[5] * s[5];
    (m, (1.5 * d + 3.0 * t).sqrt())
}
/// `f*` from its definition.
fn effective(f: f64, v: &GtnParameters) -> f64 {
    let ultimate = (v.q1 - (v.q1 * v.q1 - v.q3).max(0.0).sqrt()) / v.q3;
    let x = match v.coalescence {
        Some((c, end)) if f > c => c + (ultimate - c) / (end - c) * (f - c),
        _ => f,
    };
    // the strength in shear, relative to the matrix, is not below the residual one
    let strength = 1.0 + v.q3 * x * x - 2.0 * v.q1 * x;
    if x < ultimate && strength > v.residual_strength.powi(2) {
        return x;
    }
    let (r, d) = (v.residual_strength, v.q1 * v.q1 - v.q3);
    (v.q1 - (d + v.q3 * r * r).max(0.0).sqrt()) / v.q3
}
fn yield_function(m: f64, q: f64, s: f64, f: f64, v: &GtnParameters) -> f64 {
    let x = effective(f, v);
    (q / s).powi(2) + 2.0 * v.q1 * x * (1.5 * v.q2 * m / s).cosh() - 1.0 - v.q3 * x * x
}
/// Porosity that nucleates between two plastic strains, by Simpson's rule.
fn nucleated(p0: f64, p1: f64, v: &GtnParameters) -> f64 {
    let density = |p: f64| {
        let z = (p - v.nucleation_strain) / v.nucleation_deviation;
        (-0.5 * z * z).exp() / (v.nucleation_deviation * (2.0 * std::f64::consts::PI).sqrt())
    };
    let n = 2000;
    let h = (p1 - p0) / n as f64;
    let weight = |i: usize| match i {
        0 => 1.0,
        i if i == n => 1.0,
        i => 2.0 + 2.0 * (i % 2) as f64,
    };
    let sum: f64 = (0..=n)
        .map(|i| weight(i) * density(p0 + h * i as f64))
        .sum();
    v.nucleated_porosity * sum * h / 3.0
}

// ------------------------------------------------------------ stress update ---

/// Random increments, from almost elastic to 3 % strain in one step, from histories with
/// and without voids. The equations are checked without reference to how they were
/// solved: yield, flow rule, plastic work and porosity.
#[test]
fn update_satisfies_the_model() {
    for voids in [NO_VOIDS, POROUS, ALL, FAILED, GtnParameters::default()] {
        let (data, ..) = cube(voids, false);
        let (mut plastic, mut closed, mut tangent) = (0, 0, 0.0f64);
        for i in 0..3000 {
            let size = 10f64.powf(-2.5 + rnd(100_000 + i));
            // up to several times the shear strain
            let volume = 0.4 * rnd(200_000 + i);
            let strain: [f64; 6] = std::array::from_fn(|k| {
                size * (rnd(10 * i + k) + if k < 3 { volume } else { 0.0 })
            });
            let p0 = [0.0, 0.015, 0.2][i % 3];
            let state = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, p0, 0.0];
            let mp = evaluate(&data, strain, &state);
            assert!(mp.stress[0].is_finite(), "{voids:?} {strain:?}");
            let (m, q) = invariants(&mp.stress);
            let (p, f) = (mp.state[6], mp.state[7]);
            if p == p0 {
                assert!(yield_function(m, q, curve(p), f, &voids) <= 1e-12);
                assert_eq!(f, voids.initial_porosity);
                continue;
            }
            plastic += 1;
            let s = curve(p);
            if 1.5 * voids.q2 * m / s <= -12.0 {
                closed += 1; // the pressure no longer matters
                continue;
            }
            let scale = 1.0 + 2.0 * voids.q1 * f * (1.5 * voids.q2 * m / s).cosh();
            let error = yield_function(m, q, s, f, &voids).abs();
            assert!(
                error < 1e-8 * scale,
                "{error:e} {voids:?} m/s {} q/s {} f {f:e} p {p:e} from {p0} size {size:e}",
                m / s,
                q / s
            );
            // the plastic strain is along the derivatives of the yield function
            let dep = &mp.state[..6];
            let trace = dep[0] + dep[1] + dep[2];
            let x = effective(f, &voids);
            let d_m = 3.0 * voids.q1 * voids.q2 * x * (1.5 * voids.q2 * m / s).sinh() / s;
            let normal: Vec<f64> = (0..6)
                .map(|k| match k {
                    0..3 => d_m / 3.0 + 3.0 * (mp.stress[k] - m) / (s * s),
                    _ => 6.0 * mp.stress[k] / (s * s),
                })
                .collect();
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
            let multiplier = dot(dep, &normal) / dot(&normal, &normal);
            let flow: Vec<f64> = normal.iter().map(|n| multiplier * n).collect();
            assert!(multiplier > 0.0);
            let error = (0..6).fold(0.0f64, |e, k| e.max((flow[k] - dep[k]).abs()));
            assert!(error < 1e-8 * size, "{error:e} {size:e}");
            // work and porosity
            let work = (1.0 - f) * s * (p - p0);
            assert!((dot(&mp.stress, dep) - work).abs() < 1e-8 * s * size);
            let mut expected = 1.0 - (1.0 - voids.initial_porosity) * (-trace).exp();
            if m > 0.0 {
                expected += nucleated(p0, p, &voids);
            }
            assert!((f - expected).abs() < 1e-9, "{f:e} {expected:e}");

            // tangent
            let h = 1e-6 * size;
            for j in 0..6 {
                let at = |d: f64| {
                    let mut e = strain;
                    e[j] += d;
                    evaluate(&data, e, &state)
                };
                let (a, b) = (at(h), at(-h));
                // not across a corner of the curves
                let segment = |mp: &MaterialPoint| {
                    let (p, f) = (mp.state[6], mp.state[7]);
                    let c = voids.coalescence.map_or(1.0, |c| c.0);
                    let limited = effective(f, &voids) == effective(0.9, &voids);
                    (p > p0, CURVE.map(|c| p < c.1), f > c, limited)
                };
                if segment(&a) == segment(&b) {
                    for r in 0..6 {
                        let d = (a.stress[r] - b.stress[r]) / (2.0 * h);
                        tangent = tangent.max((d - mp.tangent[r][j]).abs() / E);
                    }
                }
            }
        }
        assert!(plastic > 1500 && closed < 300, "{plastic} {closed}");
        assert!(tangent < 2e-5, "{voids:?}: {tangent:e}");
    }
}

/// Tension from all sides: only the voids let the material yield.
#[test]
fn hydrostatic_tension_follows_the_closed_form() {
    let (mut data, ..) = cube(POROUS, false);
    let perfect = [(250.0, 0.0)];
    HARDENING.set_curve(&mut data, 0..1, &perfect).unwrap();
    let mut state = vec![0.0; 8];
    let mut last = f64::INFINITY;
    for step in 1..=20 {
        let e = 1e-3 * step as f64;
        let mp = evaluate(&data, [e, e, e, 0.0, 0.0, 0.0], &state);
        let m = mp.stress[0];
        let f = mp.state[7];
        let c = (1.0 + 2.25 * f * f) / (3.0 * f);
        close(m, 250.0 / 1.5 * c.acosh(), 1e-10);
        // growth of the voids by the plastic volume strain
        let plastic = 3.0 * e - m / K;
        close(1.0 - f, 0.95 * (-plastic).exp(), 1e-12);
        assert!(m < last && max_abs(&mp.stress[3..]) < 1e-9);
        (last, state) = (m, mp.state);
    }
    assert!(state[7] > 0.09);
}

/// Without voids it is von Mises plasticity.
#[test]
fn without_voids_it_is_von_mises() {
    let variant: Variant = |e| e;
    let (mut a, pa, _) = model(Shape::H8, variant, [2, 1, 1], 0.05, NO_VOIDS, false);
    let law = MetalPlasticity::small_strain(HARDENING);
    let (mut b, pb, _) = model_with(law, false, Shape::H8, variant, [2, 1, 1], 0.05);
    for (scale, seed) in [(0.002, 1), (0.02, 200), (0.04, 500)] {
        for d in [&mut a, &mut b] {
            add_random_displacement(d, scale, seed);
        }
        let (ka, ra) = cpu::assemble(&mut a, &pa).unwrap();
        let (kb, rb) = cpu::assemble(&mut b, &pb).unwrap();
        let (k, r) = (rel_err(&ka.values, &kb.values), rel_err(&ra, &rb));
        assert!(k < 1e-9 && r < 1e-10, "{k:e} {r:e}");
        commit(&mut a, &pa);
        commit(&mut b, &pb);
    }
    close(
        first(&a, "equivalent_plastic_strain"),
        first(&b, "equivalent_plastic_strain"),
        1e-10,
    );
    assert_eq!(first(&a, "porosity"), 0.0);
}

/// Shear and compression open no voids, tension does, and never more than there are
/// particles, also in a single step.
#[test]
fn voids_nucleate_under_tension_only() {
    let voids = GtnParameters {
        initial_porosity: 0.0,
        coalescence: None,
        ..ALL
    };
    let (data, ..) = cube(voids, false);
    let run = |e: [f64; 6]| evaluate(&data, e, &[0.0; 8]).state;
    let shear = run([0.0, 0.0, 0.0, 0.5, 0.0, 0.0]);
    let compression = run([-0.2, 0.1, 0.1, 0.0, 0.0, 0.0].map(|e| e - 1e-4));
    assert!(shear[6] > 0.2 && compression[6] > 0.15);
    assert_eq!((shear[7], compression[7]), (0.0, 0.0));
    let tension = run([0.2, -0.0995, -0.0995, 0.0, 0.0, 0.0]);
    let trace: f64 = tension[..3].iter().sum();
    let nucleated = nucleated(0.0, tension[6], &voids);
    close(nucleated, 0.977 * 0.04, 1e-3); // the rest of the distribution is below zero
    close(tension[7], nucleated + 1.0 - (-trace).exp(), 1e-8);
}

/// Failed material keeps the residual strength, however far it is strained.
#[test]
fn failed_material_keeps_the_residual_strength() {
    let (data, ..) = cube(FAILED, false);
    let mut state = vec![0.0; 8];
    for step in 1..=10 {
        let mp = evaluate(&data, [0.0, 0.0, 0.0, 0.1 * step as f64, 0.0, 0.0], &state);
        close(invariants(&mp.stress).1, 0.02 * curve(mp.state[6]), 1e-8);
        state = mp.state;
    }
}

// ------------------------------------------------------------ finite strain ---

/// From a history with large strain: Cauchy stress on the yield surface, a porosity that
/// fits the plastic volume, and a rotation that rotates only the stress.
#[test]
fn finite_strain_is_objective() {
    type M = [[f64; 3]; 3];
    fn mul(a: M, b: M) -> M {
        [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
    }
    let (s, c) = 1.1f64.sin_cos();
    let (s2, c2) = 0.7f64.sin_cos();
    let q = mul(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, c2, -s2], [0.0, s2, c2]],
    );
    let step = |t: f64| {
        [
            [1.0 + 0.4 * t, 0.3 * t, 0.1 * t],
            [0.05 * t, 1.0 - 0.12 * t, 0.1 * t],
            [0.2 * t, -0.1 * t, 1.0 - 0.1 * t],
        ]
    };
    for voids in [POROUS, ALL] {
        let run = |rotation: Option<M>| {
            let (mut data, plugins, name) = cube(voids, true);
            assert_eq!(name, "h8_ul_gtn");
            for i in 1..=20 {
                let f = step(i as f64 / 20.0);
                // rotates in the course of the deformation
                let f = rotation.filter(|_| i > 8).map_or(f, |q| mul(q, f));
                set_deformation(&mut data, f);
                cpu::assemble(&mut data, &plugins).unwrap();
                commit(&mut data, &plugins);
            }
            let s = data.field("stress").unwrap().entity(0).to_vec();
            (
                s,
                data.field(&format!("{name}_state"))
                    .unwrap()
                    .entity(0)
                    .to_vec(),
            )
        };
        let ((s0, state0), (s1, state1)) = (run(None), run(Some(q)));
        let full = |s: &[f64]| [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]];
        let qt = [0, 1, 2].map(|i| [0, 1, 2].map(|j| q[j][i]));
        let expected = mul(mul(q, full(&s0)), qt);
        assert!(rel_err(full(&s1).as_flattened(), expected.as_flattened()) < 1e-9);
        assert!(rel_err(&state1, &state0) < 1e-9);

        let z = &state0[..8];
        let (m, q) = invariants(&s0);
        assert!(z[6] > 0.2 && z[7] > 1.5 * voids.initial_porosity);
        assert!(yield_function(m, q, curve(z[6]), z[7], &voids).abs() < 1e-9);
        if voids.nucleated_porosity == 0.0 {
            // det F_p = (1 - f0) / (1 - f), and det C_p^-1 is its inverse squared
            let c = [
                [1.0 + z[0], z[3], z[5]],
                [z[3], 1.0 + z[1], z[4]],
                [z[5], z[4], 1.0 + z[2]],
            ];
            let det = c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1])
                - c[0][1] * (c[1][0] * c[2][2] - c[1][2] * c[2][0])
                + c[0][2] * (c[1][0] * c[2][1] - c[1][1] * c[2][0]);
            close(det, ((1.0 - z[7]) / 0.95).powi(2), 1e-11);
        }
    }
}

/// The two formulations differ by a term of the order of the strain.
#[test]
fn finite_strain_reduces_to_small_strain() {
    let difference = |scale: f64| {
        let [small, finite] = [false, true].map(|finite| {
            let (mut data, plugins, _) = model(Shape::H8, |e| e, [2, 2, 1], 0.05, POROUS, finite);
            // yields at the same fraction of the load for every scale
            for y in &mut data.field_mut("yield_stress").unwrap().data {
                *y *= scale;
            }
            data.field_mut("hardening_strain").unwrap().fill(0.0);
            for seed in [1, 300] {
                add_random_displacement(&mut data, 0.01 * scale, seed);
                cpu::assemble(&mut data, &plugins).unwrap();
                commit(&mut data, &plugins);
            }
            assert!(first(&data, "equivalent_plastic_strain") > 1e-3 * scale);
            data.field("stress").unwrap().data.clone()
        });
        rel_err(&finite, &small)
    };
    let (coarse, fine) = (difference(1e-2), difference(1e-4));
    assert!(coarse < 2e-2 && fine < 2e-2 * coarse, "{coarse:e} {fine:e}");
}

// ----------------------------------------------------------------- elements ---

/// `K` against central differences of `R`; returns the relative error.
fn tangent_error(data: &GlobalData, plugins: &PluginManager, h: f64) -> f64 {
    let mut d = data.clone();
    let (k, _) = cpu::assemble(&mut d, plugins).unwrap();
    let mut err = 0.0f64;
    for j in 0..data.num_dofs() {
        let r = |s: f64| {
            let mut d = data.clone();
            d.field_mut(names::DISPLACEMENT).unwrap().data[j] += s * h;
            cpu::assemble(&mut d, plugins).unwrap().1
        };
        let (rp, rm) = (r(1.0), r(-1.0));
        for i in 0..data.num_dofs() {
            let kij = k.pattern.find(i, j).map_or(0.0, |s| k.values[s]);
            assert!(rp[i].is_finite() && rm[i].is_finite() && kij.is_finite());
            err = err.max(((rp[i] - rm[i]) / (2.0 * h) - kij).abs());
        }
    }
    err / max_abs(&k.values)
}

/// Every kind of element, from a state with plastic strain, further loading.
#[test]
fn tangent_is_consistent() {
    let full: Variant = |e| e;
    let variants: [(&str, Shape, Variant); 5] = [
        ("h8", Shape::H8, full),
        ("h8r", Shape::H8, |e| e.reduced().unwrap()),
        ("h8i", Shape::H8, |e| e.incompatible().unwrap()),
        ("q4_ps", Shape::Q4, |e| e.plane_stress().unwrap()),
        ("q8r_ax", Shape::Q8, |e| {
            e.reduced().unwrap().axisymmetric().unwrap()
        }),
    ];
    for voids in [POROUS, ALL] {
        for finite in [false, true] {
            for (prefix, shape, variant) in variants {
                let (mut data, plugins, name) =
                    model(shape, variant, [2, 1, 1], 0.05, voids, finite);
                assert!(name.starts_with(prefix) && name.ends_with("gtn"));
                for (step, seed) in [(1, 1), (2, 500)] {
                    add_random_displacement(&mut data, strain_scale(&name), seed);
                    let e = tangent_error(&data, &plugins, 1e-7);
                    assert!(e < 1e-5, "{name}, step {step}: {e:e}");
                    // not accumulated by repeated assembly
                    let state = |d: &mut GlobalData| {
                        cpu::assemble(d, &plugins).unwrap();
                        d.field(&format!("{name}_state")).unwrap().data.clone()
                    };
                    assert_eq!(state(&mut data), state(&mut data));
                    commit(&mut data, &plugins);
                    let p = first(&data, "equivalent_plastic_strain");
                    assert!(
                        p > 0.01 * strain_scale(&name),
                        "{name} does not yield: {p:e}"
                    );
                }
            }
        }
    }
}

/// A block between rigid plates pulled until it softens, with both linear solvers.
#[test]
fn newton_converges_quadratically() {
    for (finite, amg) in [(false, false), (true, false), (true, true)] {
        let variant: Variant = |e| e.reduced().unwrap();
        let (mut data, plugins, name) = model(Shape::H8, variant, [4, 3, 3], 0.0, POROUS, finite);
        for step in 1..=4 {
            let mut bc = Vec::new();
            for n in 0..data.num_nodes() {
                let x = data.coords().get(n, 0);
                if x == 0.0 || x == 1.0 {
                    let u = [0.005 * step as f64 * x, 0.0, 0.0];
                    bc.extend((0..3).map(|c| (data.dof(n, c), u[c])));
                }
            }
            let options = StaticsOptions {
                tol: 1e-9,
                criterion: Criterion::Residual,
                ..Default::default()
            };
            let mut solver = if amg {
                solve_amg_gmres
            } else {
                solve_ilu_gmres
            };
            let stats = Statics::new(&mut data, &plugins, &bc)
                .linear_solver(&mut solver)
                .solve(&options)
                .unwrap();
            commit(&mut data, &plugins);
            // How many iterations it takes to find where the strain concentrates depends on
            // round-off, because the block is symmetric. From there on the error is squared.
            let r = &stats.newton.residuals;
            let last: Vec<_> = r[1..].windows(2).filter(|r| r[0] < 1.0).collect();
            assert!(
                last.len() >= 2 && last.iter().all(|r| r[1] < 0.1 * r[0] * r[0] + 1e-11),
                "{name}, step {step}: {r:?}"
            );
        }
        let f = &data.field("porosity").unwrap().data;
        assert!(f.iter().all(|&f| f > 0.05), "{f:?}");
    }
}

/// Pull the box between rigid plates, or with sides that are free to contract, in steps of
/// 0.5 % to `end`, each starting from the motion of the last one. With a GPU assembler on the GPU. The host has the history as well.
fn pull(
    data: &mut GlobalData,
    plugins: &PluginManager,
    asm: Option<&GpuAssembler>,
    rigid: bool,
    end: f64,
) {
    let dim = data.dim;
    let steps = (end / 0.005).round() as usize;
    let mut last = vec![0.0; data.num_dofs()];
    for step in 1..=steps {
        let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
        let start = u.clone();
        u.iter_mut().zip(&last).for_each(|(u, d)| *u += d);
        let mut bc = Vec::new();
        for n in 0..data.num_nodes() {
            for c in 0..dim {
                let x = data.coords().get(n, c);
                let plate = data.coords().get(n, 0) == 0.0 || data.coords().get(n, 0) == 1.0;
                if c == 0 && plate {
                    bc.push((data.dof(n, c), end * x * step as f64 / steps as f64));
                } else if c > 0 && (if rigid { plate } else { x == 0.0 }) {
                    bc.push((data.dof(n, c), 0.0));
                }
            }
        }
        let options = StaticsOptions {
            tol: 1e-9,
            criterion: Criterion::Residual,
            ..Default::default()
        };
        Statics::new(data, plugins, &bc)
            .gpu(asm)
            .linear_solver(&mut solve_ilu_gmres)
            .solve(&options)
            .unwrap_or_else(|e| panic!("step {step} of {steps}: {e}"));
        let u = &data.field(names::DISPLACEMENT).unwrap().data;
        last = u.iter().zip(&start).map(|(u, s)| u - s).collect();
        cpu::assemble(data, plugins).unwrap();
        commit(data, plugins);
        if let Some(asm) = asm {
            asm.assemble();
            asm.run_stage(COMMIT_STATE);
        }
    }
}

/// The strain through the thickness is solved for locally, from zero every time, where this
/// law softens. Newton's method alone fails soon after yield.
#[test]
fn plane_stress_at_large_strain() {
    let sheet: Variant = |e| e.reduced().unwrap().plane_stress().unwrap();
    for finite in [false, true] {
        // uniaxial tension: the same as a cube with free sides
        let (mut thin, plugins, name) = model(Shape::Q8, sheet, [1, 1, 1], 0.0, POROUS, finite);
        pull(&mut thin, &plugins, None, false, 0.3);
        let (mut cube, plugins, _) = cube(POROUS, finite);
        pull(&mut cube, &plugins, None, false, 0.3);
        for field in ["stress", "equivalent_plastic_strain", "porosity"] {
            close(first(&thin, field), first(&cube, field), 1e-7);
        }
        assert!(first(&thin, "equivalent_plastic_strain") > 0.2, "{name}");

        // not homogeneous
        let (mut data, plugins, _) = model(Shape::Q8, sheet, [2, 2, 1], 0.0, POROUS, finite);
        pull(&mut data, &plugins, None, true, 0.3);
        // under further load, as the committed state is where loading and unloading meet
        let mut further = data.clone();
        let u = &mut further.field_mut(names::DISPLACEMENT).unwrap().data;
        u.iter_mut().for_each(|u| *u *= 1.01);
        let e = tangent_error(&further, &plugins, 1e-7);
        assert!(e < 1e-5, "{name}: {e:e}");

        let ctx = match GpuContext::new() {
            Ok(c) if c.supports_f64() => c,
            Ok(_) => {
                eprintln!("no f64 on this device");
                continue;
            }
            Err(e) => {
                eprintln!("skipping the GPU: {e}");
                continue;
            }
        };
        let (mut gpu, plugins, _) = model(Shape::Q8, sheet, [2, 2, 1], 0.0, POROUS, finite);
        let asm = GpuAssembler::with_precision(&ctx, &gpu, &plugins, Precision::F64).unwrap();
        pull(&mut gpu, &plugins, Some(&asm), true, 0.3);
        for field in ["stress", "equivalent_plastic_strain", "porosity"] {
            asm.download_field(&mut gpu, field).unwrap();
            let e = rel_err(
                &gpu.field(field).unwrap().data,
                &data.field(field).unwrap().data,
            );
            eprintln!("{name} {field}: GPU and CPU differ by {e:.1e}");
            assert!(e < 1e-6, "{name} {field}: {e:e}");
        }
    }
}

/// Until the voids have joined and only the residual strength is left. The committed state
/// must be in equilibrium: evaluated again without a new displacement it gives the same
/// stress, also where the point is elastic only in a tiny range.
#[test]
fn plane_stress_until_failure() {
    let sheet: Variant = |e| e.reduced().unwrap().plane_stress().unwrap();
    let voids = GtnParameters {
        initial_porosity: 0.01,
        ..Default::default()
    };
    for finite in [false, true] {
        // stretch in y for some of that in x, and shear
        for [side, shear] in [[0.0, 0.0], [0.5, 0.0], [-0.3, 0.2], [0.1, 0.4]] {
            let (mut data, plugins, name) = model(Shape::Q8, sheet, [1, 1, 1], 0.0, voids, finite);
            let x = data.coords().data.clone();
            for step in 1..=250 {
                let stretch = 0.01 * step as f64;
                let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
                for (u, x) in u.chunks_mut(2).zip(x.chunks(2)) {
                    u[0] = stretch * (side * x[0] + shear * x[1]);
                    u[1] = stretch * x[1];
                }
                cpu::assemble(&mut data, &plugins).unwrap();
                let stress = data.field("stress").unwrap().data.clone();
                commit(&mut data, &plugins);
                cpu::assemble(&mut data, &plugins).unwrap();
                let again = &data.field("stress").unwrap().data;
                for (a, b) in stress.iter().zip(again) {
                    assert!(
                        (a - b).abs() < 1e-3, // MPa
                        "{name} at {stretch:.2}, {side} {shear}: {stress:?} {again:?}"
                    );
                }
            }
            let f = first(&data, "porosity");
            eprintln!("{name}, {side} {shear}: porosity {f:.3}");
            // with shear or contraction the voids hardly grow
            assert!(f > 0.25 || side < 0.0 || shear > 0.0, "{name}: {f}");
        }
    }
}

#[test]
fn bad_parameters_are_rejected() {
    let (mut data, plugins, _) = cube(ALL, false);
    for bad in [
        GtnParameters { q1: 0.0, ..ALL },
        GtnParameters { q3: 3.0, ..ALL },
        GtnParameters {
            initial_porosity: -0.1,
            ..ALL
        },
        GtnParameters {
            nucleation_deviation: 0.0,
            ..ALL
        },
        GtnParameters {
            coalescence: Some((0.2, 0.1)),
            ..ALL
        },
        GtnParameters {
            residual_strength: 0.0,
            ..ALL
        },
        GtnParameters {
            q2: f64::NAN,
            ..ALL
        },
    ] {
        assert!(bad.apply(&mut data, 0..1).is_err(), "{bad:?}");
    }
    // not set at all
    data.field_mut("gtn").unwrap().fill(0.0);
    let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
    assert!(r.iter().any(|r| !r.is_finite()));
    // each form only with its kinematics
    assert!(Solid::with_kinematics(Shape::H8, UpdatedLagrangian, gtn(false)).is_err());
    assert!(Solid::with_kinematics(Shape::H8, SmallStrain, gtn(true)).is_err());
}

// --------------------------------------------------------------------- GPU ---

#[test]
fn gpu_matches_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    let variants: [(Shape, Variant); 3] = [
        (Shape::H8, |e| e),
        (Shape::H8, |e| e.incompatible().unwrap()),
        (Shape::Q8, |e| e.reduced().unwrap().axisymmetric().unwrap()),
    ];
    for (prec, tol) in [(Precision::F32, 1e-3), (Precision::F64, 1e-9)] {
        if prec == Precision::F64 && !ctx.supports_f64() {
            continue;
        }
        for voids in [NO_VOIDS, ALL, GtnParameters::default()] {
            for finite in [false, true] {
                for (shape, variant) in variants {
                    let (mut data, plugins, name) =
                        model(shape, variant, [2, 2, 2], 0.03, voids, finite);
                    let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, prec).unwrap();
                    // elastic, plastic, then plastic from a history
                    let large = strain_scale(&name);
                    for (scale, seed) in [(1e-4, 7), (large, 1), (large, 500)] {
                        add_random_displacement(&mut data, scale, seed);
                        asm.upload_field(&data, names::DISPLACEMENT).unwrap();
                        asm.assemble();
                        let (kc, rc) = cpu::assemble(&mut data, &plugins).unwrap();
                        let k = rel_err(&asm.download_stiffness().unwrap().values, &kc.values);
                        let r = rel_err(&asm.download_residual().unwrap(), &rc);
                        eprintln!("{prec:?} {name} {scale}: K {k:.1e}  R {r:.1e}");
                        assert!(k < tol && r < tol, "{prec:?} {name}: K {k:e} R {r:e}");
                        asm.run_stage(COMMIT_STATE);
                        commit(&mut data, &plugins);
                    }
                    for f in ["stress", "equivalent_plastic_strain", "porosity"] {
                        let mut g = data.clone();
                        asm.download_field(&mut g, f).unwrap();
                        let (g, c) = (&g.field(f).unwrap().data, &data.field(f).unwrap().data);
                        let e = match max_abs(c) == 0.0 {
                            true => max_abs(g),
                            false => rel_err(g, c),
                        };
                        assert!(e < 10.0 * tol, "{prec:?} {name} {f}: {e:e}");
                    }
                }
            }
        }
    }
}
