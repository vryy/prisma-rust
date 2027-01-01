//! Navier-Stokes element and solver: liquids and gases, Newtonian or not, at low
//! and high Mach numbers.

use prisma::amg::schwarz::SchwarzPlan;
use prisma::elements::{FlowPlugin, Shape};
use prisma::flow::*;
use prisma::gpu::{GpuAssembler, GpuContext, GpuGmres, Precision};
use prisma::materials::{CarreauYasuda, HerschelBulkley, Newtonian, Sutherland, ViscosityLaw};
use prisma::mesh_gen::{CylinderInBox, box_mesh, ring_q4};
use prisma::*;

/// Deterministic pseudo random number in [-1, 1).
fn rnd(i: usize) -> f64 {
    let mut z = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

fn laws() -> [Box<dyn ViscosityLaw>; 4] {
    [
        Box::new(Newtonian),
        Box::new(Sutherland),
        Box::new(CarreauYasuda),
        Box::new(HerschelBulkley),
    ]
}

fn setup(
    shape: Shape,
    (coords, conn): (Vec<f64>, Vec<u32>),
    law: Box<dyn ViscosityLaw>,
    fields: &[(&str, f64)],
) -> (GlobalData, PluginManager) {
    let kernel = format!("{}_flow_{}", shape.name(), law.name());
    let mut data = GlobalData::new(shape.dim(), shape.dim() + 2, coords).unwrap();
    data.add_block("fluid", shape.num_nodes(), &conn, &[&kernel])
        .unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(FlowPlugin::from_box(shape, law)).unwrap();
    plugins.setup(&mut data).unwrap();
    for (name, v) in fields {
        data.field_mut(name).unwrap().fill(*v);
    }
    (data, plugins)
}
fn solver(
    shape: Shape,
    mesh: (Vec<f64>, Vec<u32>),
    law: impl ViscosityLaw + 'static,
    fields: &[(&str, f64)],
) -> NavierStokes<'static> {
    let (data, plugins) = setup(shape, mesh, Box::new(law), fields);
    NavierStokes::new(data, plugins, None).unwrap()
}

/// Distorted mesh, different material in every element, arbitrary state with a Mach
/// number of the order of 1 for a gas.
fn arbitrary(shape: Shape, law: Box<dyn ViscosityLaw>, gas: bool) -> (GlobalData, PluginManager) {
    let (mut data, plugins) = {
        // large elements need no second one: every pair of nodes is in one of them
        let n = if shape.dim() == 3 && shape.is_quadratic() {
            1
        } else {
            2
        };
        setup(shape, box_mesh(shape, [n; 3], [1.0; 3]), law, &[])
    };
    let x = &mut data.field_mut("coords").unwrap().data;
    // the nodes of a T15 are closer together
    let distort = if shape == Shape::T15 { 0.01 } else { 0.05 };
    (x.iter_mut().enumerate()).for_each(|(i, x)| *x += distort * rnd(i));
    let m = shape.dim() + 2;
    for (k, name) in ["displacement", "flow_old", "flow_old2", "flow_frozen"]
        .iter()
        .enumerate()
    {
        let y = &mut data.field_mut(name).unwrap().data;
        for (i, y) in y.iter_mut().enumerate() {
            let r = rnd(i + 1000 * k);
            *y = match i % m {
                0 => 0.3 * r,
                c if c == m - 1 => 1.0 + 0.2 * r,
                _ => 0.6 + r,
            };
        }
    }
    let mut random = |name: &str, mean: f64, seed: usize| {
        if let Ok(f) = data.field_mut(name) {
            (f.data.iter_mut().enumerate())
                .for_each(|(i, v)| *v = mean * (1.0 + 0.3 * rnd(i + seed)));
        }
    };
    for (i, (name, mean)) in [
        ("gas_constant", if gas { 0.7 } else { 0.0 }),
        ("density", 1.3),
        ("heat_capacity", 1.8),
        ("conductivity", if gas { 0.0 } else { 0.2 }),
        ("prandtl_number", 0.7),
        ("viscosity", 0.1),
        ("viscosity_infinite", 0.02),
        ("relaxation_time", 0.7),
        ("flow_index", 0.5),
        ("yasuda_exponent", 1.3),
        ("yield_stress", 0.3),
        ("consistency", 0.2),
        ("regularization_rate", 0.1),
        ("sutherland_reference", 0.8),
        ("sutherland_temperature", 0.4),
    ]
    .into_iter()
    .enumerate()
    {
        random(name, mean, 10_000 * (i + 1));
    }
    let f = data.field_mut("flow_viscous").unwrap();
    (f.data.iter_mut().enumerate()).for_each(|(i, v)| *v = 0.2 * rnd(i + 5000));
    data.field_mut("reference_pressure").unwrap().fill(1.0);
    data.field_mut("time_weights").unwrap().data = vec![3.0, -4.0, 1.0];
    (data, plugins)
}

#[test]
fn tangent_is_the_derivative_of_the_residual() {
    for shape in Shape::ALL {
        for (i, gas) in (0..4).flat_map(|i| [(i, false), (i, true)]) {
            let law = laws().into_iter().nth(i).unwrap();
            let what = format!("{shape:?} {} gas: {gas}", law.name());
            let (mut data, plugins) = arbitrary(shape, law, gas);
            let (k, _) = cpu::assemble(&mut data, &plugins).unwrap();
            let n = data.num_dofs();
            let scale = k.values.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
            for j in (0..n).step_by(1 + n / 40) {
                let h = 1e-5;
                let at = |s: f64| {
                    let mut d = data.clone();
                    d.field_mut("displacement").unwrap().data[j] += s;
                    cpu::assemble(&mut d, &plugins).unwrap().1
                };
                let (hi, lo) = (at(h), at(-h));
                for i in 0..n {
                    let (kij, fd) = (k.get(i, j), (hi[i] - lo[i]) / (2.0 * h));
                    assert!(
                        (kij - fd).abs() < 2e-8 * scale,
                        "{what} K[{i},{j}] {kij} {fd}"
                    );
                }
            }
        }
    }
}

#[test]
fn gpu_matches_cpu() {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let mut precisions = vec![(Precision::F32, 1e-4)];
    if ctx.supports_f64() {
        precisions.push((Precision::F64, 1e-12));
    }
    let close = |a: &[f64], b: &[f64], tol: f64, what: &str| {
        let scale = b.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() <= tol * scale, "{what}: {a} {b}");
        }
    };
    for shape in Shape::ALL {
        // every law once, and both fluids; compiling the shaders takes most of the time
        for (i, law) in laws().into_iter().enumerate() {
            let gas = i < 2;
            // one law is enough for the other shapes
            if !matches!(shape, Shape::Q4 | Shape::H8) && i != shape.num_nodes() % 4 {
                continue;
            }
            let name = law.name().to_string();
            let (mut data, plugins) = arbitrary(shape, law, gas);
            let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
            for &(precision, tol) in &precisions {
                let what = format!("{shape:?} {name} gas: {gas} {precision:?}");
                let mut d = data.clone();
                let asm = GpuAssembler::with_precision(&ctx, &d, &plugins, precision).unwrap();
                asm.assemble();
                let kg = asm.download_stiffness().unwrap();
                close(&kg.values, &k.values, tol, &what);
                close(&asm.download_residual().unwrap(), &r, tol, &what);
                for name in ["viscous_flux", "shear_rate", "apparent_viscosity"] {
                    d.field_mut(name).unwrap().fill(0.0);
                    asm.download_field(&mut d, name).unwrap();
                    let expected = &data.field(name).unwrap().data;
                    close(&d.field(name).unwrap().data, expected, tol, name);
                }
            }
        }
    }
}

/// Without walls a uniform flow must not notice the mesh.
#[test]
fn uniform_flow_is_preserved_on_a_distorted_mesh() {
    for (shape, gas) in Shape::ALL.into_iter().flat_map(|s| [(s, true), (s, false)]) {
        let (mut data, plugins) = arbitrary(shape, Box::new(CarreauYasuda), gas);
        let m = shape.dim() + 2;
        for name in ["displacement", "flow_old", "flow_old2", "flow_frozen"] {
            let y = &mut data.field_mut(name).unwrap().data;
            let state = [0.2, 0.9, -0.4, 0.3];
            (y.iter_mut().enumerate())
                .for_each(|(i, y)| *y = if i % m == m - 1 { 1.1 } else { state[i % m] });
        }
        data.field_mut("flow_viscous").unwrap().fill(0.7);
        // the same material everywhere
        for name in ["gas_constant", "density", "heat_capacity"] {
            let f = data.field_mut(name).unwrap();
            f.fill(f.get(0, 0));
        }
        data.field_mut("time_weights").unwrap().data = vec![1.5, -2.0, 0.5];
        let r = cpu::assemble(&mut data, &plugins).unwrap().1;
        assert!(r.iter().all(|r| r.abs() < 1e-14), "{shape:?} {r:?}");
    }
}

#[test]
fn ring_mesh_has_the_right_area() {
    let (x, conn) = ring_q4(40, 5, [1.0, 3.0], 1.3);
    let at = |n: u32| [x[2 * n as usize], x[2 * n as usize + 1]];
    let area: f64 = (conn.chunks(4))
        .map(|c| {
            let [a, b, c, d] = [0, 1, 2, 3].map(|i| at(c[i]));
            let twice = (c[0] - a[0]) * (d[1] - b[1]) - (d[0] - b[0]) * (c[1] - a[1]);
            assert!(twice > 0.0);
            0.5 * twice
        })
        .sum();
    // of a regular 40-gon relative to the circle
    let polygon = 20.0 * (std::f64::consts::TAU / 40.0).sin();
    assert!((area - 8.0 * polygon).abs() < 1e-12);
}

/// Prescribe the whole velocity.
fn velocity(ns: &mut NavierStokes, nodes: &[usize], u: impl Fn(&[f64]) -> [f64; 2]) {
    for c in 0..2 {
        ns.prescribe(nodes, Unknown::Velocity(c), |x| u(x)[c])
            .unwrap();
    }
}
fn at_rest(temperature: f64) -> impl Fn(&[f64]) -> FlowState {
    move |_| FlowState {
        temperature,
        ..Default::default()
    }
}

/// Exact solution of the steady Navier-Stokes equations (Kovasznay, 1948).
/// Kovasznay's exact flow behind a grid at Re = 40, on `n` x `2 n` cells, one deep in
/// 3-D: the errors of the velocity and the pressure.
fn kovasznay(shape: Shape, n: usize) -> [f64; 2] {
    let (re, pi2) = (40.0, 2.0 * std::f64::consts::PI);
    let l = 0.5 * re - (0.25 * re * re + pi2 * pi2).sqrt();
    let u = move |x: &[f64]| {
        let (s, c) = (pi2 * x[1]).sin_cos();
        let e = (l * x[0]).exp();
        [1.0 - e * c, l / pi2 * e * s]
    };
    let (dim, depth) = (shape.dim(), 1.0 / n as f64);
    let (mut coords, conn) = box_mesh(shape, [n, 2 * n, 1], [1.0, 2.0, depth]);
    for x in coords.chunks_mut(dim) {
        x[..2].iter_mut().for_each(|x| *x -= 0.5);
    }
    let mut ns = solver(shape, (coords, conn), Newtonian, &[("viscosity", 1.0 / re)]);
    ns.set_state(at_rest(1.0)).unwrap();
    let edge = |v: f64, a: f64, b: f64| (v - a).abs() < 1e-9 || (v - b).abs() < 1e-9;
    let rim = ns.nodes_where(|x| edge(x[0], -0.5, 0.5) || edge(x[1], -0.5, 1.5));
    velocity(&mut ns, &rim, u);
    if dim == 3 {
        let sides = ns.nodes_where(|x| edge(x[2], 0.0, depth));
        for nodes in [&rim, &sides] {
            ns.prescribe(nodes, Unknown::Velocity(2), |_| 0.0).unwrap();
        }
    }
    ns.prescribe(&rim, Unknown::Temperature, |_| 1.0).unwrap();
    ns.prescribe(&rim[..1], Unknown::Pressure, |_| 0.0).unwrap();
    ns.steady(&SteadyOptions::new(1.0)).unwrap();
    let p = |x: &[f64]| -0.5 * (2.0 * l * x[0]).exp();
    let (mut eu, mut ep) = (0.0, 0.0);
    let state = ns.state();
    // the pressure is unique up to a constant
    let x = || ns.data().coords().data.chunks(dim);
    let shift = (x().zip(&state).map(|(x, s)| s.pressure - p(x)).sum::<f64>()) / state.len() as f64;
    for (x, s) in x().zip(&state) {
        let e = u(x);
        eu += (s.velocity[0] - e[0]).powi(2) + (s.velocity[1] - e[1]).powi(2);
        ep += (s.pressure - p(x) - shift).powi(2);
    }
    [eu, ep].map(|e: f64| (e / state.len() as f64).sqrt())
}

#[test]
fn converges_with_the_order_of_the_shape() {
    for (shape, n, least, largest) in [
        (Shape::T3, 16, [1.8, 1.5], 3e-3),
        (Shape::T6, 8, [3.0, 2.5], 1.5e-4),
        (Shape::T15, 4, [4.5, 4.0], 2e-5),
        (Shape::Q4, 16, [1.9, 1.8], 1e-3),
        (Shape::Q8, 8, [3.0, 3.0], 1.5e-4),
        (Shape::Q9, 8, [3.0, 3.0], 1.5e-4),
        (Shape::T10, 4, [3.0, 3.0], 4e-3),
        (Shape::H20, 4, [3.0, 3.0], 3e-3),
        (Shape::W15, 4, [3.0, 3.0], 3e-3),
        (Shape::P13, 4, [3.0, 3.0], 3e-3),
    ] {
        let error = [n, 2 * n].map(|n| kovasznay(shape, n));
        let order = [0, 1].map(|i| (error[0][i] / error[1][i]).log2());
        eprintln!("{shape:?}: {error:?}, order {order:?}");
        assert!(order[0] > least[0], "{shape:?} velocity: {error:?}");
        assert!(order[1] > least[1], "{shape:?} pressure: {error:?}");
        assert!(error[1][0] < largest, "{shape:?} {error:?}");
    }
}

/// Benchmark 2D-1 of Schaefer and Turek (1996), in units of the diameter and the mean
/// speed: drag 5.5795, lift 0.0106.
#[test]
fn cylinder_in_a_channel_matches_the_benchmark() {
    for (shape, n, tol) in [
        (Shape::T3, [48, 8], 0.06),
        (Shape::T6, [24, 4], 0.03),
        (Shape::Q4, [48, 8], 0.04),
        (Shape::Q8, [24, 4], 0.03),
        (Shape::Q9, [24, 4], 0.03),
    ] {
        let mesh = CylinderInBox {
            radius: 0.5,
            half: 1.0,
            x: [-2.0, 20.0],
            y: [-2.0, 2.1],
            n_around: n[0],
            n_radial: n[1],
            growth: [1.05, 1.0],
        };
        let mesh = mesh.mesh(shape, 0, 0.0);
        let mut ns = solver(shape, mesh, Newtonian, &[("viscosity", 0.05)]);
        let at = |a: f64, b: f64| (a - b).abs() < 1e-9;
        let inflow = ns.nodes_where(|x| at(x[0], -2.0));
        let outflow = ns.nodes_where(|x| at(x[0], 20.0));
        let walls = ns.nodes_where(|x| at(x[1], -2.0) || at(x[1], 2.1));
        let body = ns.nodes_where(|x| at(x[0].hypot(x[1]), 0.5));
        assert_eq!(body.len(), 48);
        let speed = |x: &[f64]| 6.0 * (x[1] + 2.0) * (2.1 - x[1]) / 4.1f64.powi(2);
        ns.set_state(|x| FlowState {
            velocity: [speed(x), 0.0, 0.0],
            temperature: 1.0,
            ..Default::default()
        })
        .unwrap();
        velocity(&mut ns, &inflow, |x| [speed(x), 0.0]);
        velocity(&mut ns, &walls, |_| [0.0; 2]);
        velocity(&mut ns, &body, |_| [0.0; 2]);
        ns.prescribe(&inflow, Unknown::Temperature, |_| 1.0)
            .unwrap();
        ns.prescribe(&outflow, Unknown::Pressure, |_| 0.0).unwrap();
        ns.steady(&SteadyOptions::new(0.1)).unwrap();
        let [drag, lift, _] = ns.force(&body).map(|f| 2.0 * f);
        eprintln!("{shape:?}: drag {drag:.4}, lift {lift:.4}");
        assert!((drag - 5.5795).abs() < tol, "{shape:?} {drag}");
        assert!((lift - 0.0106).abs() < 2e-3, "{shape:?} {lift}");
    }
}

fn cavity(n: usize, re: f64, fields: &[(&str, f64)], temperature: f64) -> NavierStokes<'static> {
    let mut all = vec![("viscosity", 1.0 / re)];
    all.extend(fields);
    let mesh = box_mesh(Shape::Q4, [n, n, 0], [1.0; 3]);
    let mut ns = solver(Shape::Q4, mesh, Newtonian, &all);
    ns.set_state(at_rest(temperature)).unwrap();
    let rim = ns.nodes_where(|x| x.iter().any(|&x| x == 0.0 || x == 1.0));
    velocity(&mut ns, &rim, |x| {
        let lid = x[1] == 1.0 && x[0] > 0.0 && x[0] < 1.0; // no leaks at the corners
        [if lid { 1.0 } else { 0.0 }, 0.0]
    });
    ns.prescribe(&rim, Unknown::Temperature, |_| temperature)
        .unwrap();
    // fixes the pressure of a liquid; the gas is closed in, so its mass does that
    let gas = fields.iter().any(|f| f.0 == "gas_constant");
    if !gas {
        ns.prescribe(&[0], Unknown::Pressure, |_| 0.0).unwrap();
    }
    ns
}

/// `u(y)` on the vertical centre line, Ghia, Ghia and Shin (1982), table I.
#[test]
fn lid_driven_cavity_matches_the_literature() {
    let y = [
        0.0547, 0.1016, 0.1719, 0.2813, 0.4531, 0.6172, 0.7344, 0.8516, 0.9531,
    ];
    for (re, n, tol, u) in [
        (
            100.0,
            64,
            0.01,
            [
                -0.03717, -0.06434, -0.10150, -0.15662, -0.21090, -0.13641, 0.00332, 0.23151,
                0.68717,
            ],
        ),
        (
            1000.0,
            64,
            0.03,
            [
                -0.18109, -0.29730, -0.38289, -0.27805, -0.10648, 0.05702, 0.18719, 0.33304,
                0.46604,
            ],
        ),
    ] {
        let mut ns = cavity(n, re, &[], 1.0);
        ns.steady(&SteadyOptions::new(0.2)).unwrap();
        let state = ns.state();
        for (y, u) in y.iter().zip(u) {
            let j = (y * n as f64).floor();
            let f = y * n as f64 - j;
            let row = |j: usize| state[n / 2 + (n + 1) * j].velocity[0];
            let uh = (1.0 - f) * row(j as usize) + f * row(j as usize + 1);
            assert!(
                (uh - u).abs() < tol,
                "Re {re}, y = {y}: {uh} instead of {u}"
            );
        }
    }
}

/// A gas at Mach 10^-3 behaves like the liquid.
#[test]
fn low_mach_number_limit_is_the_incompressible_flow() {
    let mut liquid = cavity(24, 100.0, &[], 1.0);
    liquid.steady(&SteadyOptions::new(0.2)).unwrap();
    let mut last = f64::MAX;
    for mach in [1e-1, 1e-2, 1e-3] {
        let rt = 1.0 / (1.4 * mach * mach); // sound speed 1 / mach
        let gas = [
            ("gas_constant", rt),
            ("heat_capacity", 2.5 * rt),
            ("reference_pressure", rt),
            ("prandtl_number", 0.7),
        ];
        let mut ns = cavity(24, 100.0, &gas, 1.0);
        ns.steady(&SteadyOptions::new(0.2)).unwrap();
        let error = (ns.state().iter().zip(liquid.state())).fold(0.0, |m: f64, (a, b)| {
            m.max((a.velocity[0] - b.velocity[0]).abs())
        });
        assert!(error < 0.05 * last, "{mach}: {error:e}");
        last = error;
    }
    assert!(last < 1e-6);
}

/// Pressure-driven flow between plates.
#[test]
fn non_newtonian_channel_flow_matches_the_exact_profiles() {
    let (length, drop, n) = (2.0, 2.0, 32);
    let g = drop / length; // shear stress g |y|
    let power_law = |k: f64, m: f64| {
        let e = (m + 1.0) / m;
        move |y: f64| (g / k).powf(1.0 / m) / e * (0.5f64.powf(e) - y.abs().powf(e))
    };
    let (mu, yield_stress) = (0.05, 0.2);
    let bingham = move |y: f64| {
        let y = y.abs().max(yield_stress / g);
        (0.5 * g * (0.25 - y * y) - yield_stress * (0.5 - y)) / mu
    };
    let thinning = [("consistency", 0.1), ("flow_index", 0.5)];
    let thickening = [("consistency", 0.1), ("flow_index", 1.5)];
    let plastic = [
        ("consistency", mu),
        ("yield_stress", yield_stress),
        ("regularization_rate", 1e-3),
    ];
    type Case<'a> = (&'a str, &'a [(&'a str, f64)], Box<dyn Fn(f64) -> f64>);
    let cases: [Case; 3] = [
        ("n = 0.5", &thinning, Box::new(power_law(0.1, 0.5))),
        ("n = 1.5", &thickening, Box::new(power_law(0.1, 1.5))),
        ("Bingham", &plastic, Box::new(bingham)),
    ];
    for (name, fields, exact) in cases {
        let mesh = box_mesh(Shape::Q4, [8, n, 0], [length, 1.0, 0.0]);
        let mut ns = solver(Shape::Q4, mesh, HerschelBulkley, fields);
        ns.set_state(at_rest(1.0)).unwrap();
        let walls = ns.nodes_where(|x| x[1] == 0.0 || x[1] == 1.0);
        let (inlet, outlet) = (
            ns.nodes_where(|x| x[0] == 0.0),
            ns.nodes_where(|x| x[0] == length),
        );
        for ends in [&inlet, &outlet] {
            ns.prescribe(ends, Unknown::Velocity(1), |_| 0.0).unwrap();
        }
        velocity(&mut ns, &walls, |_| [0.0; 2]);
        ns.prescribe(&inlet, Unknown::Pressure, |_| drop).unwrap();
        ns.prescribe(&outlet, Unknown::Pressure, |_| 0.0).unwrap();
        ns.prescribe(&inlet, Unknown::Temperature, |_| 1.0).unwrap();
        ns.steady(&SteadyOptions::new(0.5)).unwrap();
        let top = exact(0.0);
        let error = (ns.data().coords().data.chunks(2).zip(ns.state()))
            .fold(0.0, |m: f64, (x, s)| {
                m.max((s.velocity[0] - exact(x[1] - 0.5)).abs() / top)
            });
        assert!(error < 5e-3, "{name}: {error}");
        // friction balances the pressure
        let friction = ns.force(&walls)[0];
        assert!((friction / drop - 1.0).abs() < 1e-3, "{name}: {friction}");
    }
}

/// Plates that slide past each other, with a gas heated by friction in between.
#[test]
fn compressible_couette_flow_matches_the_exact_solution() {
    let (speed, mu, k, n) = (0.8, 0.01, 0.005, 24);
    let fields = [
        ("viscosity", mu),
        ("conductivity", k),
        ("gas_constant", 1.0 / 1.4), // sound speed 1 at T = 1
        ("heat_capacity", 2.5 / 1.4),
        ("reference_pressure", 1.0 / 1.4),
    ];
    let mesh = box_mesh(Shape::Q4, [n, n, 0], [1.0; 3]);
    let mut ns = solver(Shape::Q4, mesh, Newtonian, &fields);
    let exact = |y: f64| 1.0 + mu * speed * speed / (2.0 * k) * y * (1.0 - y);
    ns.set_state(|x| FlowState {
        velocity: [speed * x[1], 0.0, 0.0],
        temperature: 1.0,
        ..Default::default()
    })
    .unwrap();
    let walls = ns.nodes_where(|x| x[1] == 0.0 || x[1] == 1.0);
    let inlet = ns.nodes_where(|x| x[0] == 0.0);
    let outlet = ns.nodes_where(|x| x[0] == 1.0);
    velocity(&mut ns, &walls, |x| [speed * x[1], 0.0]);
    velocity(&mut ns, &inlet, |x| [speed * x[1], 0.0]);
    ns.prescribe(&walls, Unknown::Temperature, |_| 1.0).unwrap();
    ns.prescribe(&inlet, Unknown::Temperature, |x| exact(x[1]))
        .unwrap();
    ns.prescribe(&outlet, Unknown::Pressure, |_| 0.0).unwrap();
    ns.prescribe(&outlet, Unknown::Velocity(1), |_| 0.0)
        .unwrap();
    ns.steady(&SteadyOptions::new(0.2)).unwrap();
    for (x, s) in ns.data().coords().data.chunks(2).zip(ns.state()) {
        assert!((s.velocity[0] - speed * x[1]).abs() < 1e-4, "{x:?} {s:?}");
        assert!((s.temperature - exact(x[1])).abs() < 1e-4, "{x:?} {s:?}");
    }
    let bottom = ns.nodes_where(|x| x[1] == 0.0);
    let (drag, heat) = (ns.force(&bottom)[0], ns.heat_flow(&bottom));
    assert!((drag / (mu * speed) - 1.0).abs() < 1e-4, "{drag}");
    // half of the power goes into each wall
    assert!(
        (heat / (-0.5 * mu * speed * speed) - 1.0).abs() < 1e-4,
        "{heat}"
    );
}

/// Exact density in Sod's shock tube at `xi = x / t`.
fn sod(xi: f64) -> f64 {
    let (g, a1) = (1.4f64, 1.4f64.sqrt());
    let (p, u, shock) = (0.303_130_178, 0.927_452_620, 1.752_155_732);
    let left = f64::powf(p, 1.0 / g); // isentropic
    let a_star = (g * p / left).sqrt();
    match xi {
        x if x < -a1 => 1.0,
        x if x < u - a_star => (2.0 / (g + 1.0) - (g - 1.0) / (g + 1.0) * x / a1).powf(5.0),
        x if x < u => left,
        x if x < shock => 0.265_573_712,
        _ => 0.125,
    }
}

#[test]
fn shock_tube_matches_the_exact_solution_and_conserves() {
    let error = [100, 200].map(|n| {
        let mesh = box_mesh(Shape::Q4, [n, 1, 0], [1.0, 1.0 / n as f64, 0.0]);
        let fields = [
            ("viscosity", 0.0),
            ("gas_constant", 1.0),
            ("heat_capacity", 2.5),
        ];
        let mut ns = solver(Shape::Q4, mesh, Newtonian, &fields);
        ns.set_state(|x| {
            let (rho, pressure) = if x[0] < 0.5 { (1.0, 1.0) } else { (0.125, 0.1) };
            FlowState {
                pressure,
                temperature: pressure / rho,
                ..Default::default()
            }
        })
        .unwrap();
        let all: Vec<usize> = (0..ns.data().num_nodes()).collect();
        let ends = ns.nodes_where(|x| x[0] == 0.0 || x[0] == 1.0);
        ns.prescribe(&all, Unknown::Velocity(1), |_| 0.0).unwrap();
        ns.prescribe(&ends, Unknown::Velocity(0), |_| 0.0).unwrap();
        ns.second_order = true;
        let mass = |ns: &NavierStokes| -> f64 {
            let rho = ns.density();
            let total: f64 = rho[..=n].iter().sum();
            total - 0.5 * (rho[0] + rho[n])
        };
        let before = mass(&ns);
        for _ in 0..n {
            ns.step(0.2 / n as f64).unwrap();
        }
        let rho = ns.density();
        let e: f64 = (0..=n)
            .map(|i| (rho[i] - sod((i as f64 / n as f64 - 0.5) / 0.2)).abs())
            .sum();
        let (lo, hi) = rho
            .iter()
            .fold((9.0, 0.0), |(l, h): (f64, f64), r| (l.min(*r), h.max(*r)));
        assert!((mass(&ns) / before - 1.0).abs() < 1e-8);
        assert!(lo > 0.12 && hi < 1.02, "overshoot: {lo} {hi}");
        e / n as f64
    });
    assert!(error[1] < 0.01 && error[1] < 0.75 * error[0], "{error:?}");
}

/// A supersonic stream turned by a wall. Angle and jump of the oblique shock follow
/// from the Rankine-Hugoniot conditions.
#[test]
fn oblique_shock_has_the_exact_angle_and_strength() {
    let (mach, turn, g) = (2.5f64, 15f64.to_radians(), 1.4);
    let shock = 36.944f64.to_radians();
    let normal = (mach * shock.sin()).powi(2);
    // tan(turn) = 2 cot(shock) (Mn^2 - 1) / (M^2 (g + cos(2 shock)) + 2)
    let check =
        2.0 / shock.tan() * (normal - 1.0) / (mach * mach * (g + (2.0 * shock).cos()) + 2.0);
    assert!((check - turn.tan()).abs() < 1e-4);
    let jump = 1.0 + 2.0 * g / (g + 1.0) * (normal - 1.0);
    let mesh = box_mesh(Shape::Q4, [60, 40, 0], [1.5, 1.0, 0.0]);
    let fields = [
        ("viscosity", 0.0),
        ("gas_constant", 1.0 / g),
        ("heat_capacity", 2.5 / g),
        ("reference_pressure", 1.0 / g),
    ];
    let mut ns = solver(Shape::Q4, mesh, Newtonian, &fields);
    let stream = FlowState {
        pressure: 0.0,
        velocity: [mach * turn.cos(), -mach * turn.sin(), 0.0],
        temperature: 1.0,
    };
    ns.set_state(|_| stream).unwrap();
    let wall = ns.nodes_where(|x| x[1] == 0.0);
    let inflow = ns.nodes_where(|x| x[0] == 0.0 || x[1] == 1.0);
    ns.prescribe(&wall, Unknown::Velocity(1), |_| 0.0).unwrap();
    velocity(&mut ns, &inflow, |_| {
        [stream.velocity[0], stream.velocity[1]]
    });
    ns.prescribe(&inflow, Unknown::Pressure, |_| 0.0).unwrap();
    ns.prescribe(&inflow, Unknown::Temperature, |_| 1.0)
        .unwrap();
    ns.steady(&SteadyOptions::new(0.02)).unwrap();
    let state = ns.state();
    let p = |i: usize, j: usize| (state[i + 61 * j].pressure + 1.0 / g) * g;
    // behind the shock
    let behind = p(50, 6);
    assert!(
        (behind / jump - 1.0).abs() < 1e-3,
        "{behind} instead of {jump}"
    );
    // where the pressure is halfway, at x = 1.25
    let half = 0.5 * (1.0 + jump);
    let j = (0..40).find(|&j| p(50, j + 1) < half).unwrap();
    let y = (j as f64 + (p(50, j) - half) / (p(50, j) - p(50, j + 1))) / 40.0;
    let angle = (y / 1.25).atan().to_degrees();
    let exact = (shock - turn).to_degrees();
    assert!((angle - exact).abs() < 0.3, "{angle} instead of {exact}");
}

/// The lid of a cavity speeds up and stops again. The error falls like the time step,
/// or its square. The steps must not be small compared with the diffusion through an
/// element, or the change of the stabilisation with the time step hides that.
#[test]
fn bdf2_is_of_second_order_in_time() {
    let run = |steps: usize, second_order: bool| {
        let mesh = box_mesh(Shape::Q4, [24, 24, 0], [1.0; 3]);
        let mut ns = solver(Shape::Q4, mesh, Newtonian, &[("viscosity", 0.1)]);
        ns.newton.tol = 1e-11;
        ns.second_order = second_order;
        ns.set_state(at_rest(1.0)).unwrap();
        let rim = ns.nodes_where(|x| x.iter().any(|&x| x == 0.0 || x == 1.0));
        let lid = ns.nodes_where(|x| x[1] == 1.0 && x[0] > 0.0 && x[0] < 1.0);
        ns.prescribe(&[0], Unknown::Pressure, |_| 0.0).unwrap();
        ns.prescribe(&rim, Unknown::Temperature, |_| 1.0).unwrap();
        velocity(&mut ns, &rim, |_| [0.0; 2]);
        for i in 1..=steps {
            let t = i as f64 / steps as f64;
            let u = (std::f64::consts::PI * t).sin().powi(2);
            velocity(&mut ns, &lid, |_| [u, 0.0]);
            ns.step(1.0 / steps as f64).unwrap();
        }
        assert!((ns.time() - 1.0).abs() < 1e-12);
        ns.state()[12 + 25 * 15].velocity[0]
    };
    for (second_order, order) in [(false, 1.0), (true, 2.0)] {
        let u = [10, 20, 40].map(|n| run(n, second_order));
        let observed = ((u[0] - u[1]) / (u[1] - u[2])).abs().log2();
        assert!(
            (observed - order).abs() < 0.35,
            "{observed} instead of {order}"
        );
    }
}

/// A supersonic flow that does not depend on z, with shocks, is the same in 3-D.
#[test]
fn three_dimensions_reproduce_two() {
    let run = |shape: Shape| {
        let fields = [
            ("viscosity", 0.02),
            ("gas_constant", 1.0 / 1.4),
            ("heat_capacity", 2.5 / 1.4),
            ("reference_pressure", 1.0 / 1.4),
        ];
        let mesh = box_mesh(shape, [12, 8, 2], [1.5, 1.0, 0.25]);
        let mut ns = solver(shape, mesh, Newtonian, &fields);
        let stream = [2.0, -0.4];
        ns.set_state(|_| FlowState {
            velocity: [stream[0], stream[1], 0.0],
            temperature: 1.0,
            ..Default::default()
        })
        .unwrap();
        let wall = ns.nodes_where(|x| x[1] == 0.0);
        let inflow = ns.nodes_where(|x| x[0] == 0.0 || x[1] == 1.0);
        // without friction, so that all of the outflow is supersonic
        ns.prescribe(&wall, Unknown::Velocity(1), |_| 0.0).unwrap();
        velocity(&mut ns, &inflow, |_| stream);
        ns.prescribe(&inflow, Unknown::Pressure, |_| 0.0).unwrap();
        ns.prescribe(&inflow, Unknown::Temperature, |_| 1.0)
            .unwrap();
        ns.prescribe(&wall, Unknown::Temperature, |_| 1.0).unwrap();
        if shape == Shape::H8 {
            let sides = ns.nodes_where(|x| x[2] == 0.0 || x[2] == 0.25);
            let still: Vec<usize> = inflow.iter().chain(&sides).copied().collect();
            ns.prescribe(&still, Unknown::Velocity(2), |_| 0.0).unwrap();
        }
        ns.newton.tol = 1e-11;
        ns.second_order = true;
        for _ in 0..10 {
            ns.step(0.05).unwrap();
        }
        let forces = (ns.force(&wall), ns.heat_flow(&wall));
        (ns.state(), forces)
    };
    let ((flat, (f2, q2)), (solid, (f3, q3))) = (run(Shape::Q4), run(Shape::H8));
    // not to round-off: the stabilisation depends on all sides of an element
    let close = |a: f64, b: f64, tol: f64| assert!((a - b).abs() < tol, "{a} {b}");
    for (i, s) in solid.iter().enumerate() {
        let (f, layer) = (flat[i % flat.len()], solid[i % flat.len()]);
        for (other, tol) in [(f, 0.02), (layer, 1e-9)] {
            close(s.pressure, other.pressure, tol);
            close(s.temperature, other.temperature, tol);
            (0..3).for_each(|c| close(s.velocity[c], other.velocity[c], tol));
        }
    }
    assert!(f2[1] < 0.0);
    (0..2).for_each(|i| close(f3[i], 0.25 * f2[i], 0.01 * f2[1].abs()));
    close(f3[2], 0.0, 1e-9);
    close(q3, 0.25 * q2, 0.02 * q2.abs());
}

/// The whole solver on the device; a Bingham gas at Mach 0.5 uses most of the element.
#[test]
fn time_steps_on_the_gpu_match_the_cpu() {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let run = |gpu| {
        let fields = [
            ("consistency", 0.02),
            ("yield_stress", 0.01),
            ("regularization_rate", 0.05),
            ("gas_constant", 4.0 / 1.4),
            ("heat_capacity", 10.0 / 1.4),
            ("reference_pressure", 4.0 / 1.4),
        ];
        let mesh = box_mesh(Shape::Q4, [12, 12, 0], [1.0; 3]);
        let (data, plugins) = setup(Shape::Q4, mesh, Box::new(HerschelBulkley), &fields);
        let mut ns = NavierStokes::new(data, plugins, gpu).unwrap();
        ns.set_state(at_rest(1.0)).unwrap();
        let rim = ns.nodes_where(|x| x.iter().any(|&x| x == 0.0 || x == 1.0));
        let lid = ns.nodes_where(|x| x[1] == 1.0 && x[0] > 0.0 && x[0] < 1.0);
        velocity(&mut ns, &rim, |_| [0.0; 2]);
        velocity(&mut ns, &lid, |_| [1.0, 0.0]);
        ns.prescribe(&rim, Unknown::Temperature, |_| 1.0).unwrap();
        ns.second_order = true;
        for _ in 0..6 {
            ns.step(0.1).unwrap();
        }
        let drag = ns.force(&lid)[0];
        (ns.state(), drag)
    };
    let (expected, drag) = run(None);
    let mut precisions = vec![(Precision::F32, 1e-3)];
    if ctx.supports_f64() {
        precisions.push((Precision::F64, 1e-6));
    }
    for (p, tol) in precisions {
        let (state, d) = run(Some((&ctx, p)));
        for (a, b) in state.iter().zip(&expected) {
            assert!(
                (a.velocity[0] - b.velocity[0]).abs() < tol,
                "{p:?} {a:?} {b:?}"
            );
            assert!((a.pressure - b.pressure).abs() < tol, "{p:?} {a:?} {b:?}");
            assert!(
                (a.temperature - b.temperature).abs() < tol,
                "{p:?} {a:?} {b:?}"
            );
        }
        assert!((d / drag - 1.0).abs() < tol, "{p:?} {d} {drag}");
    }
}

#[test]
fn failed_step_leaves_the_state_unchanged() {
    let mut ns = cavity(8, 100.0, &[], 1.0);
    ns.step(0.1).unwrap();
    let before = (ns.state(), ns.time());
    ns.newton.max_iter = 1;
    ns.newton.tol = 1e-14;
    assert!(ns.step(0.1).is_err());
    assert_eq!(before, (ns.state(), ns.time()));
    assert!(ns.step(0.0).is_err());
    assert!(ns.step(f64::NAN).is_err());
}

#[test]
fn unsuitable_models_are_rejected() {
    let mesh = || box_mesh(Shape::Q4, [2, 2, 0], [1.0; 3]);
    for (name, v) in [
        ("density", 0.0),
        ("heat_capacity", -1.0),
        ("prandtl_number", 0.0),
    ] {
        let (data, plugins) = setup(Shape::Q4, mesh(), Box::new(Newtonian), &[(name, v)]);
        assert!(NavierStokes::new(data, plugins, None).is_err(), "{name}");
    }
    let mut ns = cavity(2, 1.0, &[], 1.0);
    assert!(ns.prescribe(&[0], Unknown::Velocity(2), |_| 0.0).is_err());
    assert!(ns.prescribe(&[9], Unknown::Pressure, |_| 0.0).is_err());
    // three dofs per node
    let (coords, conn) = mesh();
    let mut data = GlobalData::new(2, 3, coords).unwrap();
    data.add_block("fluid", 4, &conn, &["q4_flow_newtonian"])
        .unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(FlowPlugin::new(Shape::Q4, Newtonian)).unwrap();
    assert!(plugins.setup(&mut data).is_err());
}

/// Tangent and residual of a step with prescribed values, as the solver sees them.
fn linear_system(shape: Shape, n: usize) -> (CsrMatrix, Vec<f64>) {
    let dim = shape.dim();
    let mesh = box_mesh(shape, [n; 3], [1.0; 3]);
    let (mut data, plugins) = setup(shape, mesh, Box::new(Newtonian), &[("viscosity", 0.01)]);
    let m = dim + 2;
    let mut fixed = vec![(0, 0.0)];
    let x = data.coords().data.clone();
    for (i, x) in x.chunks(dim).enumerate() {
        let lid = x[1] == 1.0 && x[0] > 0.0 && x[0] < 1.0;
        let state = |c: usize| match c {
            1 if lid => 1.0,
            c if c == m - 1 => 1.0,
            _ => 0.0,
        };
        for name in ["displacement", "flow_old", "flow_old2", "flow_frozen"] {
            let y = data.field_mut(name).unwrap().entity_mut(i);
            (0..m).for_each(|c| y[c] = state(c));
        }
        if x.iter().any(|&x| x == 0.0 || x == 1.0) {
            fixed.extend((1..m).map(|c| (i * m + c, 0.0)));
        }
    }
    data.field_mut("time_weights").unwrap().data = vec![0.1, -0.1, 0.0];
    let (mut k, mut b) = cpu::assemble(&mut data, &plugins).unwrap();
    solver::apply_dirichlet(&mut k, &mut b, &fixed);
    (k, b)
}

#[test]
fn multigrid_plan_covers_every_node_once() {
    for (shape, n) in [(Shape::Q4, 20), (Shape::H8, 7)] {
        let (k, _) = linear_system(shape, n);
        let plan = SchwarzPlan::new(&k, shape.dim() + 2);
        assert!(plan.levels.len() > 1 && plan.levels.last().unwrap().coarser.is_none());
        for (l, level) in plan.levels.iter().enumerate() {
            let nodes = level.nodes();
            let mut updated = vec![0; nodes];
            for q in 0..level.patches.len() {
                let patch = level.patches.get(q);
                let own = level.owned[q] as usize;
                patch[..own].iter().for_each(|&i| updated[i as usize] += 1);
                let mut unique = patch.to_vec();
                unique.sort_unstable();
                unique.dedup();
                assert_eq!(unique.len(), patch.len(), "a node is twice in a patch");
            }
            assert!(updated.iter().all(|u| *u == 1));
            if let Some(c) = &level.coarser {
                assert_eq!(c.members.len(), plan.levels[l + 1].nodes());
                assert!(c.members.len() * 2 < nodes);
                for (i, &g) in c.aggregate.iter().enumerate() {
                    assert!(c.members.get(g as usize).contains(&(i as u32)));
                }
                // each fine block goes to one coarse block
                assert_eq!(c.blocks.idx.len(), 2 * level.pattern.idx.len());
            }
        }
    }
}

/// The residual is checked in f64 on the host. The iterations hardly grow with the
/// mesh, which is what multigrid is for.
#[test]
fn gpu_multigrid_solves_with_few_iterations_on_any_mesh() {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let mut precisions = vec![(Precision::F32, 1e-3)];
    if ctx.supports_f64() {
        precisions.push((Precision::F64, 1e-8));
    }
    for (precision, rtol) in precisions {
        for (shape, sizes) in [
            (Shape::T3, [16, 32, 64]),
            (Shape::T6, [8, 16, 32]),
            (Shape::Q4, [16, 32, 64]),
            (Shape::Q8, [8, 16, 32]),
            (Shape::Q9, [8, 16, 32]),
            (Shape::H8, [4, 6, 8]),
            (Shape::T4, [4, 6, 8]),
            (Shape::T10, [2, 3, 4]),
            (Shape::H20, [2, 3, 4]),
            (Shape::H27, [2, 3, 4]),
        ] {
            let iterations = sizes.map(|n| {
                let (k, b) = linear_system(shape, n);
                let m = shape.dim() + 2;
                let plan = match shape {
                    Shape::H20 => SchwarzPlan::wide(&k, m),
                    _ => SchwarzPlan::new(&k, m),
                };
                let g = GpuGmres::new(&ctx, &k.pattern, &plan, None, precision).unwrap();
                g.upload_matrix(&k.values).unwrap();
                // any scaling gives the solution of the same system
                let equations: Vec<f64> = (0..m).map(|c| 1.0 + c as f64).collect();
                let unknowns: Vec<f64> = (0..m).map(|c| 3.0 - 0.5 * c as f64).collect();
                g.load(&equations, &unknowns, std::iter::empty());
                g.factorise();
                let mut x = vec![0.0; b.len()];
                let s = g
                    .solve(&equations, &unknowns, &b, &mut x, rtol, 100, 8)
                    .unwrap();
                assert!(s.converged, "{precision:?} {shape:?} {n}: {s:?}");
                let mut r = vec![0.0; b.len()];
                k.spmv(&x, &mut r);
                let norm = |v: &mut dyn Iterator<Item = f64>| {
                    v.enumerate()
                        .map(|(i, v)| (v * equations[i % m]).powi(2))
                        .sum::<f64>()
                        .sqrt()
                };
                let error = norm(&mut r.iter().zip(&b).map(|(r, b)| r - b));
                let relative = error / norm(&mut b.iter().copied());
                assert!(
                    relative < 1.1 * rtol,
                    "{precision:?} {shape:?} {n}: {relative:e}"
                );
                // the guess is used: nothing is left to do
                let again = g.solve(&equations, &unknowns, &b, &mut x, 2.0 * rtol, 100, 8);
                assert_eq!(again.unwrap().iterations, 0);
                s.iterations
            });
            eprintln!("{precision:?} {shape:?} {sizes:?}: {iterations:?} iterations");
            // aggregates are less suited to elements without a node in the middle
            let (growth, most) = if shape == Shape::Q8 {
                (3, 100)
            } else {
                (2, 60)
            };
            assert!(
                iterations[2] < growth * iterations[0] + 5,
                "{shape:?} {iterations:?}"
            );
            assert!(iterations[2] < most, "{shape:?} {iterations:?}");
        }
    }
}

/// Steady flow in 2-D and 3-D, with both linear solvers.
#[test]
fn gpu_multigrid_and_ilu_give_the_same_flow() {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    for (shape, n) in [(Shape::Q4, 24), (Shape::H8, 6)] {
        let run = |gpu, linear| {
            let mesh = box_mesh(shape, [n; 3], [1.0; 3]);
            let fields = [("viscosity", 0.02)];
            let (data, plugins) = setup(shape, mesh, Box::new(Newtonian), &fields);
            let mut ns = NavierStokes::new(data, plugins, gpu).unwrap();
            ns.linear_solver = linear;
            ns.set_state(at_rest(1.0)).unwrap();
            let edge = |x: f64| x == 0.0 || x == 1.0;
            let rim = ns.nodes_where(|x| x.iter().any(|x| edge(*x)));
            let lid = ns
                .nodes_where(|x| x[1] == 1.0 && !edge(x[0]) && !x.get(2).is_some_and(|z| edge(*z)));
            for c in 0..shape.dim() {
                ns.prescribe(&rim, Unknown::Velocity(c), |_| 0.0).unwrap();
            }
            ns.prescribe(&lid, Unknown::Velocity(0), |_| 1.0).unwrap();
            ns.prescribe(&rim, Unknown::Temperature, |_| 1.0).unwrap();
            ns.prescribe(&[0], Unknown::Pressure, |_| 0.0).unwrap();
            ns.steady(&SteadyOptions::new(0.2)).unwrap();
            let stats = ns.linear_stats().clone();
            (ns.state(), stats)
        };
        let (a, multigrid) = run(Some((&ctx, Precision::F32)), LinearSolver::Multigrid);
        let (b, ilu) = run(Some((&ctx, Precision::F32)), LinearSolver::Ilu);
        let (c, cpu) = run(None, LinearSolver::Multigrid);
        assert!(multigrid.setups > 0 && multigrid.setups < multigrid.solves);
        assert!(multigrid.fallbacks == 0 && multigrid.unavailable.is_none());
        assert!(ilu.setups == 0 && cpu.setups == 0);
        assert!(!multigrid.hierarchy.is_empty() && multigrid.setup_seconds > 0.0);
        for (a, other) in a.iter().zip(&b).chain(a.iter().zip(&c)) {
            assert!((0..3).all(|i| (a.velocity[i] - other.velocity[i]).abs() < 2e-3));
            assert!(
                (a.pressure - other.pressure).abs() < 5e-3,
                "{a:?} {other:?}"
            );
        }
    }
}

#[test]
fn solver_reports_its_work_and_memory() {
    let mut ns = cavity(8, 10.0, &[], 1.0);
    ns.steady(&SteadyOptions::new(0.5)).unwrap();
    let l = ns.linear_stats();
    assert!(l.solves > 0 && l.assemblies > l.solves && l.hierarchy.is_empty());
    assert!(l.assembly_seconds > 0.0 && l.setup_seconds > 0.0 && l.iteration_seconds > 0.0);
    assert!(ns.assembler().is_none() && ns.gpu_solver_memory().is_none());
    // each node is coupled to those of the elements around it
    let nnz = (3 * 8 + 1) * (3 * 8 + 1) * 16;
    let m = ns.solver_memory();
    let of = |name: &str| m.items.iter().find(|i| i.name == name).unwrap().bytes;
    assert_eq!(of("K"), 12 * nnz + 4 * (9 * 9 * 4 + 1));
    // the ILU has at least the entries of K
    assert!(of("ILU factors") >= 8 * nnz && of("GMRES vectors") > 0);
}

/// A stream of a Bingham fluid that suddenly meets a cylinder. Newton's method needs
/// its line search and more iterations than for other fluids, or shorter steps.
#[test]
fn bingham_flow_needs_line_search_or_divided_steps() {
    let run = |limit: usize| {
        let mesh = CylinderInBox {
            radius: 0.5,
            half: 1.0,
            x: [-3.0, 6.0],
            y: [-3.0, 3.0],
            n_around: 32,
            n_radial: 6,
            growth: [1.1, 1.2],
        };
        let fields = [
            ("consistency", 0.01),
            ("yield_stress", 0.01),
            ("regularization_rate", 1e-2),
        ];
        let mut ns = solver(
            Shape::Q4,
            mesh.mesh(Shape::Q4, 0, 0.0),
            HerschelBulkley,
            &fields,
        );
        ns.second_order = true;
        ns.set_state(|_| FlowState {
            velocity: [1.0, 0.0, 0.0],
            temperature: 1.0,
            ..Default::default()
        })
        .unwrap();
        let at = |a: f64, b: f64| (a - b).abs() < 1e-9;
        let inflow = ns.nodes_where(|x| at(x[0], -3.0));
        let outflow = ns.nodes_where(|x| at(x[0], 6.0));
        let sides = ns.nodes_where(|x| at(x[1].abs(), 3.0));
        let body = ns.nodes_where(|x| at(x[0].hypot(x[1]), 0.5));
        velocity(&mut ns, &inflow, |_| [1.0, 0.0]);
        velocity(&mut ns, &body, |_| [0.0; 2]);
        ns.prescribe(&sides, Unknown::Velocity(1), |_| 0.0).unwrap();
        ns.prescribe(&inflow, Unknown::Temperature, |_| 1.0)
            .unwrap();
        ns.prescribe(&outflow, Unknown::Pressure, |_| 0.0).unwrap();
        let mut backtracks = 0;
        let mut parts = Vec::new();
        for _ in 0..10 {
            let (n, s) = ns.advance(0.2).unwrap();
            parts.push(n);
            // not in the first step: the jump at its start is the same for any size
            ns.newton.max_iter = limit;
            backtracks += s.newton.backtracks;
        }
        assert!((ns.time() - 2.0).abs() < 1e-12);
        let drag = 2.0 * ns.force(&body)[0];
        eprintln!("limit {limit}: {parts:?} parts, {backtracks} backtracks, drag {drag}");
        (parts, backtracks, drag)
    };
    let (parts, backtracks, a) = run(40);
    assert!(parts == [1; 10] && backtracks > 0);
    let (parts, _, b) = run(5);
    assert!(parts.iter().any(|n| *n > 1), "{parts:?}");
    assert!((a / b - 1.0).abs() < 0.01, "{a} {b}");
}
