//! Finite strain plasticity in the total Lagrangian formulation, with `PullBack`: the same
//! `K`, `R` and history as in the updated one, for every law and kind of element.

use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{
    FiniteMohrCoulomb, Gtn, GtnParameters, IsotropicHardening, JohnsonCook, JohnsonCookParameters,
    LinearElastic, MetalPlasticity, MohrCoulomb, MohrCoulombParameters, NeoHookean, PullBack,
};
use prisma::*;

const CURVE: [(f64, f64); 4] = [(250.0, 0.0), (300.0, 0.01), (380.0, 0.1), (400.0, 0.4)];
const TABLE: IsotropicHardening = IsotropicHardening::table(CURVE.len());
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
const SOIL: MohrCoulombParameters = MohrCoulombParameters {
    cohesion: 10.0,
    friction_angle: 30.0,
    dilation_angle: 10.0,
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Law {
    Mises,
    JohnsonCook,
    Gtn,
    MohrCoulomb,
}
const LAWS: [Law; 4] = [Law::Mises, Law::JohnsonCook, Law::Gtn, Law::MohrCoulomb];

type Variant = fn(Solid) -> Solid;
const VARIANTS: [(Shape, Variant); 7] = [
    (Shape::H8, |e| e),
    (Shape::H8, |e| e.reduced().unwrap()),
    (Shape::H8, |e| e.incompatible().unwrap()),
    (Shape::Q4, |e| e.plane_stress().unwrap()),
    (Shape::Q8, |e| e.reduced().unwrap()),
    (Shape::Q8, |e| e.reduced().unwrap().axisymmetric().unwrap()),
    (Shape::H8, |e| e.mean_dilatation().unwrap()),
];

/// Deterministic pseudo-random numbers in [-1, 1].
fn rnd(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x % 2_000_001) as f64 / 1_000_000.0 - 1.0
}
#[track_caller]
fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    // `max` skips NaN
    assert!(a.iter().chain(b).all(|v| v.is_finite()), "not finite");
    let max = |v: &mut dyn Iterator<Item = f64>| v.fold(0.0f64, |m, x| m.max(x.abs()));
    max(&mut a.iter().zip(b).map(|(x, y)| x - y)) / max(&mut b.iter().copied())
}

fn model(law: Law, total: bool, shape: Shape, variant: Variant) -> (GlobalData, PluginManager) {
    fn build(shape: Shape, total: bool, law: impl ConstitutiveLaw + 'static) -> Solid {
        match total {
            true => Solid::with_kinematics(shape, TotalLagrangian, PullBack(law)),
            false => Solid::with_kinematics(shape, UpdatedLagrangian, law),
        }
        .unwrap()
    }
    let element = variant(match law {
        Law::Mises => build(shape, total, MetalPlasticity::finite_strain(TABLE)),
        Law::JohnsonCook => build(shape, total, MetalPlasticity::finite_strain(JohnsonCook)),
        Law::Gtn => build(shape, total, Gtn::finite_strain(TABLE)),
        Law::MohrCoulomb => build(shape, total, FiniteMohrCoulomb),
    });
    let name = ElementKernel::name(&element).to_string();
    assert!(name.contains(if total { "_tl_" } else { "_ul_" }), "{name}");
    let (mut coords, conn) = mesh_gen::box_mesh(shape, [2, 1, 1], [1.0, 1.0, 1.0]);
    for (i, x) in coords.iter_mut().enumerate() {
        *x += 0.05 * rnd(i);
        if name.contains("_ax_") && i % 2 == 0 {
            *x += 0.5; // radius
        }
    }
    let mut data = GlobalData::new(shape.dim(), shape.dim(), coords).unwrap();
    let commit = format!("{name}_commit");
    let kernels = [name.as_str(), &commit];
    let elems = (data.add_block("solid", shape.num_nodes(), &conn, &kernels)).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element)).unwrap();
    plugins.setup(&mut data).unwrap();
    let mut fill = |field: &str, v: f64| data.field_mut(field).unwrap().fill(v);
    fill("poisson_ratio", 0.3);
    fill(
        "youngs_modulus",
        if law == Law::MohrCoulomb { 50e3 } else { 200e3 },
    );
    match law {
        Law::Mises => TABLE.set_curve(&mut data, elems, &CURVE).unwrap(),
        Law::JohnsonCook => {
            fill("temperature", 400.0);
            fill("time_increment", 1e-4);
            fill("density", 7.83e-9);
            fill("specific_heat", 477e6);
            fill("inelastic_heat_fraction", 0.9);
            STEEL_4340.apply(&mut data, elems).unwrap();
        }
        Law::Gtn => {
            TABLE.set_curve(&mut data, elems.clone(), &CURVE).unwrap();
            let voids = GtnParameters {
                initial_porosity: 0.01,
                ..Default::default()
            };
            voids.apply(&mut data, elems).unwrap();
        }
        Law::MohrCoulomb => SOIL.apply(&mut data, elems).unwrap(),
    }
    (data, plugins)
}
/// Random displacements and a compression, for metals only along x so that they yield. Small ones for elements that iterate
/// for some strain components, which can fail for soft material.
fn deform(data: &mut GlobalData, law: Law, variant: usize, seed: usize) {
    let iterates = variant == 2 || variant == 3;
    let (scale, compression) = match (law, iterates) {
        (Law::MohrCoulomb, false) => (0.03, 0.0),
        (Law::MohrCoulomb, true) => (0.01, 0.01),
        (_, false) => (0.03, 0.0),
        (_, true) => (0.001, 0.01),
    };
    let (dim, x) = (data.dim, data.coords().data.clone());
    let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
    for (i, u) in u.iter_mut().enumerate() {
        let along = law == Law::MohrCoulomb || i % dim == 0;
        *u += scale * rnd(i + seed) - if along { compression * x[i] } else { 0.0 };
    }
}
fn history(data: &GlobalData, plastic: bool) -> &[f64] {
    let name = &data.blocks[0].kernels[0];
    let field = match plastic {
        true => "equivalent_plastic_strain",
        false => &format!("{name}_state_old"),
    };
    &data.field(field).unwrap().data
}

/// Including steps that start from plastic strain.
#[test]
fn total_and_updated_lagrangian_agree() {
    for law in LAWS {
        for (v, (shape, variant)) in VARIANTS.into_iter().enumerate() {
            let (mut tl, tl_plugins) = model(law, true, shape, variant);
            let (mut ul, ul_plugins) = model(law, false, shape, variant);
            for seed in [1, 500, 900] {
                deform(&mut tl, law, v, seed);
                deform(&mut ul, law, v, seed);
                let (kt, rt) = cpu::assemble(&mut tl, &tl_plugins).unwrap();
                let (ku, ru) = cpu::assemble(&mut ul, &ul_plugins).unwrap();
                cpu::run_stage(&mut tl, &tl_plugins, COMMIT_STATE).unwrap();
                cpu::run_stage(&mut ul, &ul_plugins, COMMIT_STATE).unwrap();
                let k = rel_err(&kt.values, &ku.values);
                let r = rel_err(&rt, &ru);
                let h = rel_err(history(&tl, false), history(&ul, false));
                let name = &tl.blocks[0].kernels[0];
                eprintln!("{name}, {seed}: K {k:.1e}  R {r:.1e}  history {h:.1e}");
                assert!(
                    k < 1e-9 && r < 1e-9 && h < 1e-9,
                    "{name}: {k:e} {r:e} {h:e}"
                );
            }
            assert!(history(&tl, true).iter().any(|&p| p > 1e-4), "no yield");
        }
    }
}

/// `sigma = F S F^T / J` for a uniform deformation with plastic strain.
#[test]
fn stress_is_the_second_piola_kirchhoff_stress() {
    let f = [[1.1, 0.2, 0.0], [-0.1, 0.95, 0.1], [0.05, 0.0, 0.98]];
    let stress = |total: bool| {
        let (mut data, plugins) = model(Law::Mises, total, Shape::H8, |e| e);
        let x = data.coords().data.clone();
        let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
        for (u, x) in u.chunks_mut(3).zip(x.chunks(3)) {
            for i in 0..3 {
                u[i] = (0..3).map(|j| f[i][j] * x[j]).sum::<f64>() - x[i];
            }
        }
        cpu::assemble(&mut data, &plugins).unwrap();
        assert!(history(&data, true)[0] > 0.01);
        let s = &data.field("stress").unwrap().data;
        [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]]
    };
    let (s, sigma) = (stress(true), stress(false));
    let j: f64 = (0..3)
        .map(|i| {
            let (a, b) = ((i + 1) % 3, (i + 2) % 3);
            f[0][i] * (f[1][a] * f[2][b] - f[1][b] * f[2][a])
        })
        .sum();
    let pushed = [0, 1, 2].map(|i| {
        [0, 1, 2].map(|k| {
            let terms = (0..9).map(|n| f[i][n / 3] * s[n / 3][n % 3] * f[k][n % 3]);
            terms.sum::<f64>() / j
        })
    });
    assert!(rel_err(pushed.as_flattened(), sigma.as_flattened()) < 1e-12);
    assert!(rel_err(s.as_flattened(), sigma.as_flattened()) > 0.05);
}

/// Only laws for the updated Lagrangian formulation, and only in the total one.
#[test]
fn other_laws_and_kinematics_are_rejected() {
    let shape = Shape::H8;
    let law = PullBack(FiniteMohrCoulomb);
    assert!(Solid::with_kinematics(shape, UpdatedLagrangian, law).is_err());
    assert!(Solid::with_kinematics(shape, SmallStrain, law).is_err());
    assert!(Solid::with_kinematics(shape, TotalLagrangian, PullBack(LinearElastic)).is_err());
    assert!(Solid::with_kinematics(shape, TotalLagrangian, PullBack(MohrCoulomb)).is_err());
    let law = PullBack(NeoHookean::Material);
    assert!(Solid::with_kinematics(shape, TotalLagrangian, law).is_err());
}

#[test]
fn inverted_elements_are_not_finite() {
    let (mut data, plugins) = model(Law::Mises, true, Shape::H8, |e| e);
    let x = data.coords().data.clone();
    let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
    (u.iter_mut().zip(x).step_by(3)).for_each(|(u, x)| *u = -2.0 * x);
    let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
    assert!(r.iter().any(|r| !r.is_finite()));
}

#[test]
fn gpu_matches_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    for (prec, tol) in [(Precision::F32, 1e-3), (Precision::F64, 1e-9)] {
        if prec == Precision::F64 && !ctx.supports_f64() {
            continue;
        }
        for law in LAWS {
            for v in [0, 5] {
                let (shape, variant) = VARIANTS[v];
                let (mut data, plugins) = model(law, true, shape, variant);
                let name = data.blocks[0].kernels[0].clone();
                let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, prec).unwrap();
                // relative to the elastic K, because it can vanish at failure
                let elastic = cpu::assemble(&mut data, &plugins).unwrap().0.values;
                let elastic = elastic.iter().fold(0.0f64, |m, k| m.max(k.abs()));
                for seed in [1, 500] {
                    deform(&mut data, law, v, seed);
                    asm.upload_field(&data, names::DISPLACEMENT).unwrap();
                    asm.assemble();
                    let (kc, rc) = cpu::assemble(&mut data, &plugins).unwrap();
                    let kg = asm.download_stiffness().unwrap().values;
                    let k = (kg.iter().zip(&kc.values)).map(|(a, b)| (a - b).abs() / elastic);
                    let k = k.fold(0.0, |m, k| if k <= m { m } else { k }); // keeps NaN
                    let r = rel_err(&asm.download_residual().unwrap(), &rc);
                    eprintln!("{prec:?} {name}, {seed}: K {k:.1e}  R {r:.1e}");
                    assert!(k < tol && r < tol, "{prec:?} {name}: K {k:e} R {r:e}");
                    asm.run_stage(COMMIT_STATE);
                    cpu::run_stage(&mut data, &plugins, COMMIT_STATE).unwrap();
                }
                for f in ["stress", "equivalent_plastic_strain"] {
                    let mut g = data.clone();
                    asm.download_field(&mut g, f).unwrap();
                    let e = rel_err(&g.field(f).unwrap().data, &data.field(f).unwrap().data);
                    assert!(e < 10.0 * tol, "{prec:?} {name} {f}: {e:e}");
                }
            }
        }
    }
}
