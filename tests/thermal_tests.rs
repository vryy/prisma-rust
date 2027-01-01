//! Plasticity with a stiffness that depends on the temperature, and heat conduction with
//! heating by plastic flow and friction.

use prisma::contact::{Contact, ContactOptions, Surface};
use prisma::elements::{Shape, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::heat::{Heat, NODAL_TEMPERATURE};
use prisma::materials::*;
use prisma::statics::{Statics, StaticsOptions};
use prisma::*;

const E: f64 = 200e3;
const NU: f64 = 0.3;
const CURVE: [(f64, f64); 3] = [(20.0, 1.0), (600.0, 0.7), (1200.0, 0.3)];
const FLOW: JohnsonCookParameters = JohnsonCookParameters {
    a: 500.0,
    b: 600.0,
    n: 0.25,
    c: 0.013,
    rate0: 1.0,
    m: 1.0,
    reference_temperature: 20.0,
    melting_temperature: 1460.0,
};

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}
#[track_caller]
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * b.abs(), "{a:e} != {b:e}");
}
fn rnd(i: usize) -> f64 {
    let x = ((i as f64 + 1.0) * 12.9898).sin() * 43758.5453;
    2.0 * (x - x.floor()) - 1.0
}

/// A unit cube of `n` cells in each direction at one temperature.
fn cube(n: usize, finite: bool, temperature: f64) -> (GlobalData, PluginManager, String) {
    let law = match finite {
        true => MetalPlasticity::finite_strain(JohnsonCook),
        false => MetalPlasticity::small_strain(JohnsonCook),
    };
    let law = ThermalPlasticity::new(law, 4); // more points than the curve has
    let element = match finite {
        true => {
            elements::Solid::with_kinematics(Shape::H8, UpdatedLagrangian, law.clone()).unwrap()
        }
        false => elements::Solid::new(Shape::H8, law.clone()),
    };
    let name = ElementKernel::name(&element).to_string();
    let (coords, conn) = mesh_gen::box_mesh(Shape::H8, [n; 3], [1.0; 3]);
    let mut data = GlobalData::new(3, 3, coords).unwrap();
    let commit = format!("{name}_commit");
    let elems = data.add_block("cube", 8, &conn, &[&name, &commit]).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element)).unwrap();
    plugins.setup(&mut data).unwrap();
    for (field, v) in [
        ("youngs_modulus", E),
        ("poisson_ratio", NU),
        ("temperature", temperature),
        ("stress_free_temperature", 20.0),
        ("thermal_expansion", 1.2e-5),
        ("time_increment", 1e-3),
    ] {
        data.field_mut(field).unwrap().fill(v);
    }
    law.set_stiffness(&mut data, elems.clone(), &CURVE).unwrap();
    FLOW.apply(&mut data, elems).unwrap();
    (data, plugins, name)
}

/// Pull in x to the length `1 + u`, free sideways, and commit. Axial Cauchy stress.
fn stretch(data: &mut GlobalData, plugins: &PluginManager, u: f64) -> f64 {
    let mut bc = Vec::new();
    for n in 0..data.num_nodes() {
        let x = data.coords().entity(n).to_vec();
        bc.push((data.dof(n, 0), u * x[0]));
        for c in (1..3).filter(|&c| x[c] == 0.0) {
            bc.push((data.dof(n, c), 0.0));
        }
    }
    let options = StaticsOptions {
        tol: 1e-12,
        ..Default::default()
    };
    Statics::new(data, plugins, &bc).solve(&options).unwrap();
    cpu::run_stage(data, plugins, COMMIT_STATE).unwrap();
    data.field("stress").unwrap().get(0, 0)
}

#[test]
fn stiffness_and_yield_stress_follow_the_temperature() {
    // below, on, between and above the points of the curve
    for (t, factor) in [
        (-50.0, 1.0),
        (20.0, 1.0),
        (310.0, 0.85),
        (600.0, 0.7),
        (900.0, 0.5),
        (1300.0, 0.3),
    ] {
        for finite in [false, true] {
            let (mut data, plugins, name) = cube(1, finite, t);
            assert!(name.ends_with("johnson_cook_thermal"));
            let swell = 1.2e-5 * (t - 20.0);
            let length = |strain: f64| match finite {
                true => strain.exp_m1(),
                false => strain,
            };
            // Cauchy from Kirchhoff stress
            let j = |tau: f64| match finite {
                true => (tau * (1.0 - 2.0 * NU) / (E * factor) + 3.0 * swell).exp(),
                false => 1.0,
            };
            // elastic, on top of the thermal expansion
            let s = stretch(&mut data, &plugins, length(1e-5 + swell));
            close(s, E * factor * 1e-5 / j(E * factor * 1e-5), 1e-7);
            assert_eq!(data.field("plastic_work").unwrap().get(0, 0), 0.0);
            // plastic, with the rate dp / dt
            let p = 0.05f64;
            let hot = 1.0 - ((t - 20.0) / 1440.0).max(0.0);
            let tau = (FLOW.a + FLOW.b * p.powf(FLOW.n)) * (1.0 + FLOW.c * (p / 1e-3).ln()) * hot;
            let s = stretch(&mut data, &plugins, length(tau / (E * factor) + p + swell));
            close(s, tau / j(tau), 1e-8);
            close(data.field("plastic_work").unwrap().get(0, 0), tau * p, 1e-8);
        }
    }
}

#[test]
fn free_expansion_causes_no_stress() {
    for finite in [false, true] {
        let (mut data, plugins, _) = cube(2, finite, 800.0);
        let mut bc = Vec::new();
        for n in 0..data.num_nodes() {
            for c in (0..3).filter(|&c| data.coords().get(n, c) == 0.0) {
                bc.push((data.dof(n, c), 0.0));
            }
        }
        (Statics::new(&mut data, &plugins, &bc).solve(&StaticsOptions::default())).unwrap();
        assert!(max_abs(&data.field("stress").unwrap().data) < 1e-4);
        let swell: f64 = 1.2e-5 * 780.0;
        let u = if finite { swell.exp_m1() } else { swell };
        close(
            max_abs(&data.field(names::DISPLACEMENT).unwrap().data),
            u,
            1e-7,
        );
    }
}

#[test]
fn tangent_is_the_derivative_of_the_residual() {
    for finite in [false, true] {
        let (mut data, plugins, _) = cube(1, finite, 850.0);
        let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
        (u.iter_mut().enumerate()).for_each(|(i, u)| *u = 0.03 * rnd(i));
        let (k, _) = cpu::assemble(&mut data.clone(), &plugins).unwrap();
        let (h, mut error) = (1e-7, 0.0f64);
        for j in 0..data.num_dofs() {
            let [a, b] = [h, -h].map(|h| {
                let mut d = data.clone();
                d.field_mut(names::DISPLACEMENT).unwrap().data[j] += h;
                cpu::assemble(&mut d, &plugins).unwrap().1
            });
            for i in 0..data.num_dofs() {
                error = error.max(((a[i] - b[i]) / (2.0 * h) - k.get(i, j)).abs());
                assert!((k.get(i, j) - k.get(j, i)).abs() < 1e-10 * max_abs(&k.values));
            }
        }
        assert!(error < 1e-5 * max_abs(&k.values), "{error:e}");
    }
}

#[test]
fn gpu_matches_cpu() {
    let ctx = match GpuContext::new() {
        Ok(ctx) => ctx,
        Err(e) => {
            eprintln!("SKIPPED: {e}");
            return;
        }
    };
    for finite in [false, true] {
        for precision in [Precision::F32, Precision::F64] {
            if precision == Precision::F64 && !ctx.supports_f64() {
                eprintln!("SKIPPED: no f64");
                continue;
            }
            let (mut data, plugins, name) = cube(2, finite, 0.0);
            for e in 0..data.num_elements() {
                // on both sides of the curve, and in between
                let t = [-100.0, 20.0, 300.0, 600.0, 750.0, 1000.0, 1200.0, 1300.0][e];
                data.field_mut("temperature").unwrap().set(e, 0, t);
            }
            let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, precision).unwrap();
            let mut host = data.clone();
            for step in 0..2 {
                let moved = |i: usize| 0.02 * rnd(i + 100 * step);
                let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
                (u.iter_mut().enumerate()).for_each(|(i, u)| *u += moved(i));
                host.field_mut(names::DISPLACEMENT).unwrap().data =
                    data.field(names::DISPLACEMENT).unwrap().data.clone();
                asm.upload_field(&data, names::DISPLACEMENT).unwrap();
                asm.assemble();
                let (k, r) = cpu::assemble(&mut host, &plugins).unwrap();
                let tol = if precision == Precision::F32 {
                    2e-4
                } else {
                    1e-10
                };
                let compare = |a: &[f64], b: &[f64]| {
                    let d: Vec<f64> = a.iter().zip(b).map(|(a, b)| a - b).collect();
                    assert!(a.iter().all(|a| a.is_finite()));
                    let error = max_abs(&d) / max_abs(b);
                    assert!(error < tol, "{error:e}");
                };
                compare(&asm.download_stiffness().unwrap().values, &k.values);
                compare(&asm.download_residual().unwrap(), &r);
                asm.run_stage(COMMIT_STATE);
                cpu::run_stage(&mut host, &plugins, COMMIT_STATE).unwrap();
                for field in ["plastic_work".to_string(), format!("{name}_state")] {
                    asm.download_field(&mut data, &field).unwrap();
                    compare(
                        &data.field(&field).unwrap().data,
                        &host.field(&field).unwrap().data,
                    );
                }
                assert!(max_abs(&host.field("plastic_work").unwrap().data) > 1.0);
            }
        }
    }
}

#[test]
fn curves_that_make_no_sense_are_errors() {
    let (mut data, _, _) = cube(1, false, 0.0);
    let law = ThermalPlasticity::new(MetalPlasticity::small_strain(JohnsonCook), 4);
    for curve in [
        &[][..],
        &[(0.0, 1.0); 5],
        &[(0.0, 1.0), (0.0, 0.5)],
        &[(0.0, 0.0)],
        &[(f64::NAN, 1.0)],
    ] {
        assert!(law.set_stiffness(&mut data, 0..1, curve).is_err());
    }
}

// ------------------------------------------------------------------- heat ---

fn set_steel(data: &mut GlobalData, conductivity: f64) {
    for (name, v) in [
        ("density", 7.85e-9),
        ("specific_heat", 600e6),
        ("conductivity", conductivity),
        ("inelastic_heat_fraction", 0.9),
    ] {
        data.field_mut(name).unwrap().fill(v);
    }
}

/// A cosine keeps its shape in an insulated bar and decays exponentially.
#[test]
fn a_cosine_decays_as_in_theory() {
    for shape in [
        Shape::Q4,
        Shape::T3,
        Shape::T6,
        Shape::Q8,
        Shape::H8,
        Shape::T10,
    ] {
        let dim = shape.dim();
        let cells = if shape.is_quadratic() { 20 } else { 40 };
        let (coords, conn) = mesh_gen::box_mesh(shape, [cells, 1, 1], [10.0, 0.5, 0.5]);
        let mut data = GlobalData::new(dim, dim, coords).unwrap();
        (data.add_block("bar", shape.num_nodes(), &conn, &[])).unwrap();
        let mut heat = Heat::new(&mut data).unwrap();
        set_steel(&mut data, 30.0);
        let wave = std::f64::consts::PI / 10.0;
        for n in 0..data.num_nodes() {
            let t = 500.0 + 100.0 * (wave * data.coords().get(n, 0)).cos();
            data.field_mut(NODAL_TEMPERATURE).unwrap().set(n, 0, t);
        }
        let rate = 30.0 / (7.85e-9 * 600e6) * wave * wave;
        let steps = 200;
        for _ in 0..steps {
            let s = heat
                .step(&mut data, 1.0 / rate / steps as f64, None)
                .unwrap();
            assert!(s.stored.abs() < 1e-6);
        }
        let t = data.field(NODAL_TEMPERATURE).unwrap();
        for n in 0..data.num_nodes() {
            let cos = (wave * data.coords().get(n, 0)).cos();
            let exact = 500.0 + 100.0 * (-1.0f64).exp() * cos;
            let error = (t.get(n, 0) - exact).abs();
            assert!(error < 0.3, "{shape:?}: {error}");
        }
    }
}

/// Two blocks, the upper one pressed down and moved sideways. The lower one is wider.
fn two_blocks(
    mu: f64,
) -> (
    GlobalData,
    PluginManager,
    Vec<(usize, f64)>,
    Surface,
    Surface,
) {
    let (mut coords, lower) = mesh_gen::box_mesh(Shape::Q4, [12, 4, 0], [12.0, 2.0, 0.0]);
    let first = coords.len() / 2;
    let (above, upper) = mesh_gen::box_mesh(Shape::Q4, [7, 5, 0], [4.0, 2.0, 0.0]);
    coords.extend(above.chunks(2).flat_map(|x| [x[0] + 3.0, x[1] + 2.0]));
    let upper: Vec<u32> = upper.iter().map(|n| n + first as u32).collect();
    let mut data = GlobalData::new(2, 2, coords).unwrap();
    let lower = data.add_block("lower", 4, &lower, &["q4_elastic"]).unwrap();
    let upper = data.add_block("upper", 4, &upper, &["q4_elastic"]).unwrap();
    let mut plugins = PluginManager::new();
    (plugins.add(SolidPlugin::new(Shape::Q4, LinearElastic))).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(E);
    data.field_mut("poisson_ratio").unwrap().fill(NU);
    let master = Surface::boundary(&data, lower, |x| x[1] == 2.0).unwrap();
    let slave = Surface::boundary(&data, upper, |x| x[1] == 2.0).unwrap();
    let mut bc = Vec::new();
    for n in 0..data.num_nodes() {
        match data.coords().get(n, 1) {
            0.0 => bc.extend([0, 1].map(|c| (data.dof(n, c), 0.0))),
            4.0 => {
                let slide = if mu > 0.0 { 0.5 } else { 0.0 };
                bc.extend([(data.dof(n, 0), slide), (data.dof(n, 1), -0.001)]);
            }
            _ => {}
        }
    }
    (data, plugins, bc, slave, master)
}

/// Bodies that conduct well have one temperature each, and the difference decays as
/// `exp(-h A (1 / C1 + 1 / C2) t)`.
#[test]
fn heat_passes_through_the_contact() {
    let (mut data, plugins, bc, slave, master) = two_blocks(0.0);
    let mut heat = Heat::new(&mut data).unwrap();
    set_steel(&mut data, 1e7);
    heat.set_temperature(&mut data, 0..48, 100.0).unwrap();
    heat.set_temperature(&mut data, 48..83, 900.0).unwrap();
    let mut contact = Contact::new(&mut data, &slave, &master, &bc, 0.5).unwrap();
    (contact.solve(&mut data, &plugins, &bc, &ContactOptions::default())).unwrap();
    let (h, c) = (20.0, 7.85e-9 * 600e6);
    let rate = h * 4.0 * (1.0 / (24.0 * c) + 1.0 / (8.0 * c));
    let (steps, mut to_master) = (400, 0.0);
    for _ in 0..steps {
        let dt = 1.0 / rate / steps as f64;
        let s = heat.step(&mut data, dt, Some((&contact, h))).unwrap();
        assert!(s.stored.abs() < 1e-6 && s.friction == 0.0);
        to_master += s.to_master;
    }
    let lower = heat.mean_temperature(&data, 0..48).unwrap();
    let upper = heat.mean_temperature(&data, 48..83).unwrap();
    close(upper - lower, 800.0 * (-1.0f64).exp(), 2e-3);
    close(24.0 * lower + 8.0 * upper, 24.0 * 100.0 + 8.0 * 900.0, 1e-9);
    close(to_master, 24.0 * c * (lower - 100.0), 1e-8);
}

/// `mu P` times the slip, and all of it is stored.
#[test]
fn friction_heats_both_bodies() {
    let (mut data, plugins, bc, slave, master) = two_blocks(0.2);
    let mut heat = Heat::new(&mut data).unwrap();
    set_steel(&mut data, 30.0);
    heat.set_temperature(&mut data, 0..83, 20.0).unwrap();
    let mut contact = (Contact::new(&mut data, &slave, &master, &bc, 0.5).unwrap()).friction(0.2);
    let stats = (contact.solve(&mut data, &plugins, &bc, &ContactOptions::default())).unwrap();
    assert_eq!((stats.stick, stats.active > 0), (0, true));
    let sum: f64 = contact.friction_heat().iter().sum();
    close(sum, stats.dissipated, 1e-12);
    // the bodies give way by much less than the 0.5 mm of the slide
    close(sum, 0.2 * contact.force()[1].abs() * 0.5, 0.01);
    let s = heat.step(&mut data, 1e-3, Some((&contact, 20.0))).unwrap();
    close(s.friction, sum, 1e-12);
    close(s.stored, sum, 1e-9);
    for body in [0..48, 48..83] {
        assert!(heat.mean_temperature(&data, body).unwrap() > 20.0);
    }
    let coldest =
        (data.field(NODAL_TEMPERATURE).unwrap().data.iter()).fold(f64::MAX, |m, t| m.min(*t));
    let hottest = max_abs(&data.field(NODAL_TEMPERATURE).unwrap().data);
    println!("{coldest} {hottest}");
    assert!(20.0 - coldest < 0.05 * (hottest - 20.0));
}

/// The part `beta` of the plastic work, once.
#[test]
fn plastic_work_turns_into_heat() {
    let (mut data, plugins, _) = cube(2, true, 20.0);
    let mut heat = Heat::new(&mut data).unwrap();
    set_steel(&mut data, 30.0);
    heat.set_temperature(&mut data, 0..8, 20.0).unwrap();
    stretch(&mut data, &plugins, 0.1);
    let work = data.field("plastic_work").unwrap().get(0, 0);
    let s = heat.step(&mut data, 1e-3, None).unwrap();
    close(s.plastic, 0.9 * work, 1e-10);
    close(s.stored, s.plastic, 1e-9);
    let rise = 0.9 * work / (7.85e-9 * 600e6);
    for t in &data.field("temperature").unwrap().data {
        close(*t, 20.0 + rise, 1e-8);
    }
    assert_eq!(heat.step(&mut data, 1e-3, None).unwrap().plastic, 0.0);
}

#[test]
fn wrong_input_of_heat_is_an_error() {
    let (mut data, _, _) = cube(1, false, 0.0);
    let mut heat = Heat::new(&mut data).unwrap();
    assert!(heat.step(&mut data, 1.0, None).is_err()); // no heat capacity
    set_steel(&mut data, 30.0);
    assert!(heat.step(&mut data, 0.0, None).is_err());
    assert!(heat.set_temperature(&mut data, 0..1, f64::NAN).is_err());
    assert!(heat.step(&mut data, 1.0, None).is_ok());
}

// ----------------------------------------------------------- axisymmetry ---

/// A ring from `a` to `b` in a ring from `b - overlap` to `c`, both 3 high, with other meshes.
fn rings([a, b, c]: [f64; 3], overlap: f64) -> (GlobalData, PluginManager, [Surface; 2]) {
    let (mut coords, inner) = mesh_gen::box_mesh(Shape::Q4, [24, 6, 0], [b - a, 3.0, 0.0]);
    coords.chunks_mut(2).for_each(|x| x[0] += a);
    let first = coords.len() / 2;
    let start = b - overlap;
    let (more, outer) = mesh_gen::box_mesh(Shape::Q4, [30, 4, 0], [c - start, 3.0, 0.0]);
    coords.extend(more.chunks(2).flat_map(|x| [x[0] + start, x[1]]));
    let outer: Vec<u32> = outer.iter().map(|n| n + first as u32).collect();
    let mut data = GlobalData::new(2, 2, coords).unwrap();
    let element = elements::Solid::new(Shape::Q4, LinearElastic);
    let element = element.axisymmetric().unwrap();
    let name = ElementKernel::name(&element).to_string();
    let inner = data.add_block("inner", 4, &inner, &[&name]).unwrap();
    let outer = data.add_block("outer", 4, &outer, &[&name]).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element)).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(E);
    data.field_mut("poisson_ratio").unwrap().fill(NU);
    let slave = Surface::boundary(&data, inner, |x| (x[0] - b).abs() < 1e-9).unwrap();
    let master = Surface::boundary(&data, outer, |x| (x[0] - start).abs() < 1e-9).unwrap();
    (data, plugins, [slave, master])
}

/// The pressure in a press fit in plane strain, by the formulas of Lame.
#[test]
fn press_fit_has_the_pressure_of_theory() {
    let ([a, b, c], overlap) = ([5.0, 10.0, 18.0], 1e-3);
    let (mut data, plugins, [slave, master]) = rings([a, b, c], overlap);
    let bc: Vec<_> = (0..data.num_nodes())
        .map(|n| (data.dof(n, 1), 0.0))
        .collect();
    let mut contact = (Contact::new(&mut data, &slave, &master, &bc, 0.1).unwrap())
        .axisymmetric(&data)
        .unwrap();
    let area: f64 = contact.nodes().iter().map(|s| s.area).sum();
    close(area, std::f64::consts::TAU * b * 3.0, 1e-12);
    (contact.solve(&mut data, &plugins, &bc, &ContactOptions::default())).unwrap();
    // plane strain constants
    let (e, nu) = (E / (1.0 - NU * NU), NU / (1.0 - NU));
    let inner = (b * b + a * a) / (b * b - a * a) - nu;
    let outer = (c * c + b * b) / (c * c - b * b) + nu;
    let exact = overlap * e / (b * (inner + outer));
    for p in contact.pressure() {
        close(*p, exact, 2e-3);
    }
}

/// The radial mode `J0(k r)` of an insulated cylinder decays exponentially.
#[test]
fn heat_in_a_cylinder_decays_as_in_theory() {
    let bessel = |x: f64| {
        let term =
            |i: i32| (-0.25 * x * x).powi(i) / (1..=i).map(f64::from).product::<f64>().powi(2);
        (0..20).map(term).sum::<f64>()
    };
    let (coords, conn) = mesh_gen::box_mesh(Shape::Q4, [40, 2, 0], [10.0, 1.0, 0.0]);
    let mut data = GlobalData::new(2, 2, coords).unwrap();
    data.add_block("cylinder", 4, &conn, &[]).unwrap();
    let mut heat = Heat::new(&mut data).unwrap().axisymmetric(&data);
    set_steel(&mut data, 30.0);
    let k = 3.831_705_970_207_512 / 10.0; // zero of J1
    for n in 0..data.num_nodes() {
        let t = 500.0 + 100.0 * bessel(k * data.coords().get(n, 0));
        data.field_mut(NODAL_TEMPERATURE).unwrap().set(n, 0, t);
    }
    let rate = 30.0 / (7.85e-9 * 600e6) * k * k;
    for _ in 0..200 {
        let s = heat.step(&mut data, 1.0 / rate / 200.0, None).unwrap();
        assert!(s.stored.abs() < 1e-5);
    }
    let t = data.field(NODAL_TEMPERATURE).unwrap();
    for n in 0..data.num_nodes() {
        let exact = 500.0 + 100.0 * (-1.0f64).exp() * bessel(k * data.coords().get(n, 0));
        let error = (t.get(n, 0) - exact).abs();
        assert!(error < 0.3, "{error}");
    }
}

/// Between two rings that conduct well, with their real areas and volumes.
#[test]
fn heat_passes_between_rings() {
    let (mut data, plugins, [slave, master]) = rings([5.0, 10.0, 18.0], 1e-3);
    let bc: Vec<_> = (0..data.num_nodes())
        .map(|n| (data.dof(n, 1), 0.0))
        .collect();
    let mut heat = Heat::new(&mut data).unwrap().axisymmetric(&data);
    set_steel(&mut data, 1e7);
    heat.set_temperature(&mut data, 0..144, 900.0).unwrap();
    heat.set_temperature(&mut data, 144..264, 100.0).unwrap();
    let mut contact = (Contact::new(&mut data, &slave, &master, &bc, 0.1).unwrap())
        .axisymmetric(&data)
        .unwrap();
    (contact.solve(&mut data, &plugins, &bc, &ContactOptions::default())).unwrap();
    let pi = std::f64::consts::PI;
    let c = 7.85e-9 * 600e6 * pi * 3.0;
    let (inner, outer) = (c * 75.0, c * (324.0 - 100.0));
    let rate = 20.0 * 2.0 * pi * 10.0 * 3.0 * (1.0 / inner + 1.0 / outer);
    for _ in 0..400 {
        let s = heat
            .step(&mut data, 1.0 / rate / 400.0, Some((&contact, 20.0)))
            .unwrap();
        assert!(s.stored.abs() < 1e-6 * inner * 800.0);
    }
    let hot = heat.mean_temperature(&data, 0..144).unwrap();
    let cold = heat.mean_temperature(&data, 144..264).unwrap();
    close(hot - cold, 800.0 * (-1.0f64).exp(), 2e-3);
}
