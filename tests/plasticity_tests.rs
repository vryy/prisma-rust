//! Metal plasticity: von Mises with isotropic hardening and Johnson-Cook, in
//! small and finite strain.
#![allow(clippy::needless_range_loop)]

use prisma::elements::{Hex8, Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::*;
use prisma::statics::{Statics, StaticsOptions};
use prisma::*;

const E: f64 = 200e3; // MPa
const NU: f64 = 0.3;
const G: f64 = E / (2.0 * (1.0 + NU));
const K: f64 = E / (3.0 * (1.0 - 2.0 * NU));
const CURVE: [(f64, f64); 4] = [(250.0, 0.0), (300.0, 0.01), (380.0, 0.1), (400.0, 0.4)];
/// 4340 steel, from the paper of Johnson and Cook; MPa, 1/s, K.
const STEEL_4340: JohnsonCookParameters = JohnsonCookParameters {
    a: 792.0,
    b: 510.0,
    n: 0.26,
    c: 0.014,
    rate0: 1.0,
    m: 1.03,
    reference_temperature: 293.0,
    melting_temperature: 1793.0,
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

#[derive(Clone, Copy, Debug, PartialEq)]
enum Flow {
    Mises,
    JohnsonCook,
}

type Variant = fn(Solid) -> Solid;

/// A box of the element that `variant` makes from the full one, with material
/// constants set. Kernel name in the third place.
fn model(
    shape: Shape,
    variant: Variant,
    n: [usize; 3],
    distort: f64,
    flow: Flow,
    finite: bool,
) -> (GlobalData, PluginManager, String) {
    fn build(shape: Shape, flow: impl FlowStress + 'static, finite: bool) -> Solid {
        match finite {
            false => Solid::new(shape, MetalPlasticity::small_strain(flow)),
            true => {
                let law = MetalPlasticity::finite_strain(flow);
                Solid::with_kinematics(shape, UpdatedLagrangian, law).unwrap()
            }
        }
    }
    let table = IsotropicHardening::table(CURVE.len());
    let element = variant(match flow {
        Flow::Mises => build(shape, table, finite),
        Flow::JohnsonCook => build(shape, JohnsonCook, finite),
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
    let kernels = [name.as_str(), &commit, "von_mises"];
    let elems = (data.add_block("solid", shape.num_nodes(), &conn, &kernels)).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element)).unwrap();
    plugins.add(plugins::VonMisesPlugin).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(E);
    data.field_mut("poisson_ratio").unwrap().fill(NU);
    match flow {
        Flow::Mises => table.set_curve(&mut data, elems, &CURVE).unwrap(),
        Flow::JohnsonCook => {
            STEEL_4340.apply(&mut data, elems).unwrap();
            for (name, v) in [
                ("temperature", 400.0),
                ("time_increment", 1e-4),
                ("density", 7.83e-9), // t / mm^3
                ("specific_heat", 477e6),
                ("inelastic_heat_fraction", 0.9),
            ] {
                data.field_mut(name).unwrap().fill(v);
            }
        }
    }
    (data, plugins, name)
}

fn cube(flow: Flow, finite: bool) -> (GlobalData, PluginManager, String) {
    model(Shape::H8, |e| e, [1, 1, 1], 0.0, flow, finite)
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

/// Pull the unit cube in x to the length `1 + u`, free sideways, and commit.
/// Returns the axial Cauchy stress.
fn stretch(data: &mut GlobalData, plugins: &PluginManager, u: f64) -> f64 {
    let mut bc = Vec::new();
    for n in 0..data.num_nodes() {
        let x = data.coords().entity(n).to_vec();
        bc.push((data.dof(n, 0), u * x[0]));
        bc.extend(
            (1..3)
                .filter(|&c| x[c] == 0.0)
                .map(|c| (data.dof(n, c), 0.0)),
        );
    }
    let options = StaticsOptions {
        tol: 1e-12,
        ..Default::default()
    };
    Statics::new(data, plugins, &bc).solve(&options).unwrap();
    commit(data, plugins);
    data.field("stress").unwrap().get(0, 0)
}
fn plastic_strain(data: &GlobalData) -> f64 {
    data.field("equivalent_plastic_strain").unwrap().get(0, 0)
}

// ------------------------------------------------------------ closed forms ---

/// Points on every segment of the curve, and unloading.
#[test]
fn uniaxial_tension_follows_the_hardening_curve() {
    let (mut data, plugins, name) = cube(Flow::Mises, false);
    assert_eq!(name, "hex8_mises");
    data.field_mut("hardening_modulus").unwrap().fill(1000.0);
    let points = [
        (200.0, 0.0),
        (275.0, 0.005),
        (340.0, 0.055),
        (390.0, 0.25),
        (500.0, 0.5),
    ];
    for (sigma, p) in points {
        close(stretch(&mut data, &plugins, sigma / E + p), sigma, 1e-10);
        assert!((plastic_strain(&data) - p).abs() < 1e-12);
    }
    let u = 500.0 / E + 0.5;
    close(
        stretch(&mut data, &plugins, u - 1e-3),
        500.0 - 1e-3 * E,
        1e-9,
    );
    close(plastic_strain(&data), 0.5, 1e-12);
    // no Bauschinger effect: yields again in compression at the same stress
    let s = stretch(&mut data, &plugins, 0.5 - 0.1 - 600.0 / E);
    close(s, -600.0, 1e-9);
    close(plastic_strain(&data), 0.6, 1e-10);
}

/// The same curve in terms of true stress and logarithmic strain, up to twice
/// the length and in few increments.
#[test]
fn finite_uniaxial_tension_follows_the_hardening_curve() {
    let (mut data, plugins, name) = cube(Flow::Mises, true);
    assert_eq!(name, "hex8_ul_mises");
    for (tau, p) in [
        (200.0f64, 0.0),
        (275.0, 0.005),
        (340.0, 0.055),
        (390.0, 0.25),
        (400.0, 0.7),
    ] {
        let length = (tau / E + p).exp();
        let j = (tau / (3.0 * K)).exp(); // volume
        close(stretch(&mut data, &plugins, length - 1.0), tau / j, 1e-9);
        assert!((plastic_strain(&data) - p).abs() < 1e-10);
        // the volume change is elastic
        let u = data.field(names::DISPLACEMENT).unwrap().entity(7);
        close((1.0 + u[0]) * (1.0 + u[1]) * (1.0 + u[2]), j, 1e-10);
    }
}

/// Rate and temperature of every increment, with heating.
#[test]
fn johnson_cook_uniaxial_tension() {
    for finite in [false, true] {
        let (mut data, plugins, name) = cube(Flow::JohnsonCook, finite);
        assert!(name.ends_with("johnson_cook"));
        let q = STEEL_4340;
        let (mut rise, mut p) = (0.0, 0.0f64);
        for (dp, dt) in [
            (1e-3, 1e-3),
            (0.02, 1e-5),
            (0.05, 1e3),
            (0.08, 0.0),
            (0.1, 1e-4),
        ] {
            p += dp;
            let t = (400.0 + rise - q.reference_temperature)
                / (q.melting_temperature - q.reference_temperature);
            let rate = if dt == 0.0 { 0.0 } else { dp / dt };
            let s =
                (q.a + q.b * p.powf(q.n)) * (1.0 + q.c * rate.max(1.0).ln()) * (1.0 - t.powf(q.m));
            rise += 0.9 * s * dp / (7.83e-9 * 477e6);
            let strain = s / E + p;
            let (u, sigma) = match finite {
                false => (strain, s),
                true => (strain.exp() - 1.0, s / (s / (3.0 * K)).exp()),
            };
            data.field_mut("time_increment").unwrap().fill(dt);
            close(stretch(&mut data, &plugins, u), sigma, 1e-8);
            close(plastic_strain(&data), p, 1e-8);
            close(
                data.field("temperature_rise").unwrap().get(0, 0),
                rise,
                1e-8,
            );
        }
        assert!(rise > 50.0);
    }
}

/// `p^n` has an infinite slope at zero, so the first plastic increments can be
/// smaller than the strain by any factor.
#[test]
fn johnson_cook_first_yield() {
    let (mut data, plugins, name) = cube(Flow::JohnsonCook, false);
    STEEL_4340.apply(&mut data, 0..1).unwrap();
    data.field_mut("time_increment").unwrap().fill(0.0);
    data.field_mut("temperature").unwrap().fill(0.0);
    for excess in [1e-12, 1e-9, 1e-6, 1e-3, 1e-1, 1.0, 100.0] {
        // simple shear, q = sqrt(3) G gamma
        let q = STEEL_4340.a * (1.0 + excess);
        let gamma = q / (3f64.sqrt() * G);
        set_deformation(
            &mut data,
            [[1.0, gamma, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        );
        cpu::assemble(&mut data, &plugins).unwrap();
        let p = data.field(&format!("{name}_state")).unwrap().get(0, 6);
        let sigma = 3f64.sqrt() * data.field("stress").unwrap().get(0, 3);
        if p > 1e-24 {
            let hardening = STEEL_4340.b * p.powf(STEEL_4340.n);
            assert!(
                (sigma - STEEL_4340.a - hardening).abs() < 1e-11 * q,
                "{excess:e}"
            );
        }
        assert!(p > 0.0 && (q - 3.0 * G * p - sigma).abs() < 1e-11 * q);
        // the strain is so small that the response is still nearly elastic
        if excess <= 1e-3 {
            assert!(tangent_error(&data, &plugins, 1e-9) < 1e-5, "{excess:e}");
        }
    }
}

#[test]
fn melted_material_has_no_strength() {
    for finite in [false, true] {
        let (mut data, plugins, _) = cube(Flow::JohnsonCook, finite);
        data.field_mut("temperature").unwrap().fill(1800.0);
        set_deformation(
            &mut data,
            [[1.01, 0.02, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        );
        cpu::assemble(&mut data, &plugins).unwrap();
        cpu::run_stage(&mut data, &plugins, Stage::PostProcess).unwrap();
        let s = data.field("stress").unwrap().entity(0);
        close(s[0], K * 0.01, 2e-2);
        assert!(data.field("von_mises").unwrap().get(0, 0) < 1e-6 * s[0]);
    }
}

// -------------------------------------------------------- general properties ---

/// Every kind of element, from a state with plastic strain, further loading.
#[test]
fn tangent_is_consistent() {
    let full: Variant = |e| e;
    let variants: [(&str, Shape, Variant); 7] = [
        ("hex8", Shape::H8, full),
        ("hex8r", Shape::H8, |e| e.reduced().unwrap()),
        ("h8i", Shape::H8, |e| e.incompatible().unwrap()),
        ("h8b", Shape::H8, |e| e.mean_dilatation().unwrap()),
        ("q4b_ax", Shape::Q4, |e| {
            e.mean_dilatation().unwrap().axisymmetric().unwrap()
        }),
        ("q4_ps", Shape::Q4, |e| e.plane_stress().unwrap()),
        ("q8r_ax", Shape::Q8, |e| {
            e.reduced().unwrap().axisymmetric().unwrap()
        }),
    ];
    for flow in [Flow::Mises, Flow::JohnsonCook] {
        for finite in [false, true] {
            for (prefix, shape, variant) in variants {
                let (mut data, plugins, name) =
                    model(shape, variant, [2, 1, 1], 0.05, flow, finite);
                assert!(name.starts_with(prefix));
                // incompatible modes do not converge for larger strain increments
                let scale = if finite && prefix != "h8i" {
                    0.04
                } else {
                    0.01
                };
                for (step, seed) in [(1, 1), (2, 500)] {
                    add_random_displacement(&mut data, scale, seed);
                    let e = tangent_error(&data, &plugins, 1e-7);
                    assert!(e < 1e-5, "{name}, step {step}: {e:e}");
                    // not accumulated by repeated assembly
                    cpu::assemble(&mut data, &plugins).unwrap();
                    let state = data.field(&format!("{name}_state")).unwrap().data.clone();
                    cpu::assemble(&mut data, &plugins).unwrap();
                    assert_eq!(state, data.field(&format!("{name}_state")).unwrap().data);
                    commit(&mut data, &plugins);
                    assert!(plastic_strain(&data) > 1e-3, "{name} does not yield");
                }
            }
        }
    }
}

/// A rotation after or during plastic flow rotates the stress and changes
/// nothing else.
#[test]
fn finite_strain_is_objective() {
    fn mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
    }
    let (s, c) = 1.1f64.sin_cos();
    let (s2, c2) = 0.7f64.sin_cos();
    let q = mul(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, c2, -s2], [0.0, s2, c2]],
    );
    let f1 = [[1.1, 0.2, 0.0], [0.05, 0.95, 0.1], [0.0, -0.1, 1.0]];
    let f2 = [[1.3, 0.5, 0.1], [0.05, 0.8, 0.1], [0.2, -0.1, 0.95]];
    let run = |rotation: Option<[[f64; 3]; 3]>| {
        let (mut data, plugins, name) = cube(Flow::JohnsonCook, true);
        for (f, rotated) in [(f1, false), (f2, true)] {
            let f = rotation.filter(|_| rotated).map_or(f, |q| mul(q, f));
            set_deformation(&mut data, f);
            cpu::assemble(&mut data, &plugins).unwrap();
            commit(&mut data, &plugins);
        }
        let s = data.field("stress").unwrap().entity(0).to_vec();
        let state = data.field(&format!("{name}_state")).unwrap().data.clone();
        (
            [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]],
            state,
        )
    };
    let ((s0, state0), (s1, state1)) = (run(None), run(Some(q)));
    let qt = [0, 1, 2].map(|i| [0, 1, 2].map(|j| q[j][i]));
    let expected = mul(mul(q, s0), qt);
    assert!(rel_err(s1.as_flattened(), expected.as_flattened()) < 1e-11);
    assert!(rel_err(&state1, &state0) < 1e-11);
    // plastic flow keeps the volume: det C_p^-1 = 1
    for z in state0.chunks(8) {
        let c = [
            [1.0 + z[0], z[3], z[5]],
            [z[3], 1.0 + z[1], z[4]],
            [z[5], z[4], 1.0 + z[2]],
        ];
        let det = c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1])
            - c[0][1] * (c[1][0] * c[2][2] - c[1][2] * c[2][0])
            + c[0][2] * (c[1][0] * c[2][1] - c[1][1] * c[2][0]);
        close(det, 1.0, 1e-12);
        assert!(z[6] > 0.1);
    }
}

/// The two formulations differ by a term of the order of the strain.
#[test]
fn finite_strain_reduces_to_small_strain() {
    let difference = |scale: f64| {
        let [small, finite] = [false, true].map(|finite| {
            let (mut data, plugins, _) =
                model(Shape::H8, |e| e, [2, 2, 1], 0.05, Flow::Mises, finite);
            for (seed, f) in [(1, 1.0), (300, 0.5)] {
                // yields at the same fraction of the load for every scale
                for y in &mut data.field_mut("yield_stress").unwrap().data {
                    *y *= if seed == 1 { scale } else { 1.0 };
                }
                data.field_mut("hardening_strain").unwrap().fill(0.0);
                add_random_displacement(&mut data, 0.01 * f * scale, seed);
                cpu::assemble(&mut data, &plugins).unwrap();
                commit(&mut data, &plugins);
            }
            assert!(plastic_strain(&data) > 1e-3 * scale);
            data.field("stress").unwrap().data.clone()
        });
        rel_err(&finite, &small)
    };
    let (coarse, fine) = (difference(1e-2), difference(1e-4));
    assert!(coarse < 1e-2 && fine < 2e-2 * coarse, "{coarse:e} {fine:e}");
}

/// Newton's method on a block between rigid plates, all plastic.
#[test]
fn newton_converges_quadratically() {
    for (flow, finite) in [(Flow::Mises, false), (Flow::JohnsonCook, true)] {
        let variant: Variant = |e| e.reduced().unwrap();
        let (mut data, plugins, name) = model(Shape::H8, variant, [4, 3, 3], 0.0, flow, finite);
        for step in 1..=3 {
            let mut bc = Vec::new();
            for n in 0..data.num_nodes() {
                let x = data.coords().get(n, 0);
                if x == 0.0 || x == 1.0 {
                    let u = [0.02 * step as f64 * x, 0.0, 0.0];
                    bc.extend((0..3).map(|c| (data.dof(n, c), u[c])));
                }
            }
            let options = StaticsOptions {
                tol: 1e-9,
                ..Default::default()
            };
            let stats = Statics::new(&mut data, &plugins, &bc)
                .solve(&options)
                .unwrap();
            commit(&mut data, &plugins);
            let r = &stats.newton.residuals;
            assert!(
                !stats.line_search && r.len() <= 9,
                "{name}, step {step}: {r:?}"
            );
        }
        let p = &data.field("equivalent_plastic_strain").unwrap().data;
        assert!(p.iter().all(|&p| p > 1e-3));
    }
}

#[test]
fn inverted_elements_are_not_finite() {
    let (mut data, plugins, _) = cube(Flow::Mises, true);
    set_deformation(
        &mut data,
        [[-0.1, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    );
    let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
    assert!(r.iter().any(|r| !r.is_finite()));
}

#[test]
fn bad_parameters_are_rejected() {
    let (mut data, ..) = cube(Flow::Mises, false);
    let h = IsotropicHardening::table(4);
    for curve in [
        &[][..],
        &[(250.0, 0.1)],
        &[(0.0, 0.0)],
        &[(250.0, 0.0), (260.0, 0.0)],
        &[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0), (1.0, 3.0), (1.0, 4.0)],
    ] {
        assert!(h.set_curve(&mut data, 0..1, curve).is_err(), "{curve:?}");
    }
    let (mut data, ..) = cube(Flow::JohnsonCook, false);
    for p in [
        JohnsonCookParameters {
            a: 0.0,
            ..STEEL_4340
        },
        JohnsonCookParameters {
            n: 0.0,
            ..STEEL_4340
        },
        JohnsonCookParameters {
            rate0: 0.0,
            ..STEEL_4340
        },
        JohnsonCookParameters {
            c: f64::NAN,
            ..STEEL_4340
        },
    ] {
        assert!(p.apply(&mut data, 0..1).is_err(), "{p:?}");
    }
    // each form only with its kinematics
    let small = MetalPlasticity::small_strain(JohnsonCook);
    assert!(Hex8::with_kinematics(UpdatedLagrangian, small).is_err());
    let finite = MetalPlasticity::finite_strain(JohnsonCook);
    assert!(Hex8::with_kinematics(SmallStrain, finite).is_err());
}

// --------------------------------------------------------------------- GPU ---

#[test]
fn gpu_matches_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    let full: Variant = |e| e;
    let variants: [(Shape, Variant); 4] = [
        (Shape::H8, full),
        (Shape::H8, |e| e.incompatible().unwrap()),
        (Shape::H8, |e| e.mean_dilatation().unwrap()),
        (Shape::Q8, |e| e.reduced().unwrap().plane_stress().unwrap()),
    ];
    for (prec, tol) in [(Precision::F32, 2e-4), (Precision::F64, 1e-10)] {
        if prec == Precision::F64 && !ctx.supports_f64() {
            continue;
        }
        for flow in [Flow::Mises, Flow::JohnsonCook] {
            for (finite, scale) in [(false, 0.01), (true, 0.05)] {
                for (shape, variant) in variants {
                    let (mut data, plugins, name) =
                        model(shape, variant, [2, 2, 2], 0.03, flow, finite);
                    let scale = if name.starts_with("h8i") { 0.01 } else { scale };
                    let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, prec).unwrap();
                    // elastic, plastic, then plastic from a history
                    for (scale, seed) in [(1e-4, 7), (scale, 1), (scale, 500)] {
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
                    let mut fields = vec!["stress".into(), format!("{name}_state_old")];
                    fields.push("equivalent_plastic_strain".into());
                    if flow == Flow::JohnsonCook {
                        fields.push("temperature_rise".into());
                    }
                    for f in fields {
                        let mut g = data.clone();
                        asm.download_field(&mut g, &f).unwrap();
                        let e = rel_err(&g.field(&f).unwrap().data, &data.field(&f).unwrap().data);
                        assert!(e < 10.0 * tol, "{prec:?} {name} {f}: {e:e}");
                    }
                }
            }
        }
    }
}
