//! The multithreaded host assembler against the serial reference.

use prisma::cpu::{self, CpuAssembler};
use prisma::elements::{Hex8Plugin, Shape, SolidPlugin};
use prisma::materials::NeoHookean;
use prisma::*;

/// A strip of hexahedra and tetrahedra (not connected to each other) in finite
/// strain, with different material in every element.
fn model() -> (GlobalData, PluginManager) {
    let l = [2.0, 1.0, 1.0];
    let (mut coords, hexes) = mesh_gen::box_mesh(Shape::H8, [9, 5, 4], l);
    let first = (coords.len() / 3) as u32;
    let (c, tets) = mesh_gen::box_mesh(Shape::T4, [6, 4, 3], l);
    coords.extend(c);
    let tets: Vec<u32> = tets.iter().map(|n| n + first).collect();

    let mut data = GlobalData::new(3, 3, coords).unwrap();
    let kernels = ["hex8_ul_neo_hooke", "von_mises"];
    data.add_block("hexes", 8, &hexes, &kernels).unwrap();
    let kernels = ["t4_ul_neo_hooke", "von_mises"];
    data.add_block("tets", 4, &tets, &kernels).unwrap();
    let mut plugins = PluginManager::new();
    let hex = Hex8Plugin::with_kinematics(UpdatedLagrangian, NeoHookean::Spatial).unwrap();
    let tet = SolidPlugin::with_kinematics(Shape::T4, UpdatedLagrangian, NeoHookean::Spatial);
    plugins.add(hex).unwrap().add(tet.unwrap()).unwrap();
    plugins.add(plugins::VonMisesPlugin).unwrap();
    plugins.setup(&mut data).unwrap();

    let wave = |i: usize| (i as f64 * 0.7).sin();
    let mut fill = |name: &str, mean: f64, amplitude: f64| {
        let f = &mut data.field_mut(name).unwrap().data;
        (f.iter_mut().enumerate()).for_each(|(i, v)| *v = mean + amplitude * wave(i));
    };
    fill("youngs_modulus", 1000.0, 300.0);
    fill("poisson_ratio", 0.3, 0.1);
    fill(names::DISPLACEMENT, 0.0, 0.01);
    fill(names::EXTERNAL_FORCE, 0.0, 5.0);
    (data, plugins)
}

fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let max = |m: f64, v: f64| {
        if v >= m {
            v
        } else if v < m {
            m
        } else {
            f64::NAN
        }
    };
    let err = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, max);
    err / b.iter().map(|b| b.abs()).fold(0.0, max)
}

/// K, R, stress and von Mises stress on the given number of threads; assembled
/// twice, because an assembler is meant to be reused.
fn run(threads: usize) -> [Vec<f64>; 4] {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
    pool.unwrap().install(|| {
        let (mut data, plugins) = model();
        let mut asm = CpuAssembler::new(&data);
        asm.assemble(&mut data, &plugins).unwrap();
        asm.assemble(&mut data, &plugins).unwrap();
        asm.run_stage(&mut data, &plugins, Stage::PostProcess)
            .unwrap();
        let field = |n: &str| data.field(n).unwrap().data.clone();
        let (stress, von_mises) = (field("stress"), field("von_mises"));
        [asm.stiffness().values, asm.residual(), stress, von_mises]
    })
}

#[test]
fn matches_serial_reference() {
    let (mut data, plugins) = model();
    let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
    cpu::run_stage(&mut data, &plugins, Stage::PostProcess).unwrap();
    let field = |n: &str| data.field(n).unwrap().data.clone();
    let reference = [k.values, r, field("stress"), field("von_mises")];
    for (a, b) in run(4).iter().zip(&reference) {
        assert!(b.iter().any(|b| *b != 0.0));
        let e = rel_err(a, b);
        assert!(e < 1e-13, "relative error {e:e}");
    }
}

#[test]
fn bit_identical_for_any_number_of_threads() {
    let one = run(1);
    assert!(one == run(3));
    assert!(one == run(8));
}

#[test]
fn changed_mesh_is_an_error() {
    let (mut data, plugins) = model();
    let mut asm = CpuAssembler::new(&data);
    let kernels = ["t4_ul_neo_hooke"];
    data.add_block("more", 4, &[0, 1, 2, 3], &kernels).unwrap();
    assert!(asm.assemble(&mut data, &plugins).is_err());
}
