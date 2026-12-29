//! Time integration of consolidation with adaptive steps, and soil that is placed in stages.

use prisma::dynamics::{Consolidation, ConsolidationOptions, ConsolidationStats, Until};
use prisma::elements::pore_water::pressure_dof;
use prisma::elements::{
    PoreWater, PoreWaterParameters, PoreWaterPlugin, Shape, Solid, SolidPlugin,
};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{HardeningSoil, HardeningSoilParameters, LinearElastic};
use prisma::newton::Criterion;
use prisma::statics::StaticsOptions;
use prisma::*;
use std::f64::consts::PI;

/// Column of elastic soil, 1 m high, with `Eoed = 1000` and `cv = 1`, drained at the top. A load of 1
/// gives the pressure 1 at first.
const EOED: f64 = 1000.0;
const N: usize = 20;

struct Column {
    data: GlobalData,
    plugins: PluginManager,
    bc: Vec<(usize, f64)>,
    base: usize,
    top: usize,
}

impl Column {
    fn new() -> Self {
        let element = Solid::new(Shape::Q8, LinearElastic).reduced().unwrap();
        let water = PoreWater::new(Shape::Q8).unwrap();
        let (coords, conn) = mesh_gen::box_mesh(Shape::Q8, [1, N, 1], [0.05, 1.0, 1.0]);
        let mut data = GlobalData::new(2, 3, coords).unwrap();
        let kernels = [
            ElementKernel::name(&element).to_string(),
            water.name().into(),
        ];
        let elems =
            (data.add_block("soil", 8, &conn, &kernels.each_ref().map(String::as_str))).unwrap();
        let mut plugins = PluginManager::new();
        plugins.add(SolidPlugin::from(element)).unwrap();
        plugins.add(PoreWaterPlugin::from(water)).unwrap();
        plugins.setup(&mut data).unwrap();
        data.field_mut("youngs_modulus").unwrap().fill(EOED);
        data.field_mut("poisson_ratio").unwrap().fill(0.0);
        (PoreWaterParameters::new(1e-3, 1.0).apply(&mut data, elems)).unwrap();
        let (mut bc, mut base, mut top) = (Vec::new(), 0, 0);
        for i in 0..data.num_nodes() {
            let (x, y) = (data.coords().get(i, 0), data.coords().get(i, 1));
            bc.push((data.dof(i, 0), 0.0));
            if y == 0.0 {
                bc.push((data.dof(i, 1), 0.0));
                base = if x == 0.0 { i } else { base };
            }
            if (y - 1.0).abs() < 1e-9 {
                bc.push((pressure_dof(&data, i), 0.0));
                top = if x == 0.0 { i } else { top };
                // Simpson's rule on the quadratic edge
                let part = if x == 0.0 || x == 0.05 { 1.0 } else { 4.0 };
                let d = data.dof(i, 1);
                data.field_mut(names::EXTERNAL_FORCE).unwrap().data[d] = -0.05 * part / 6.0;
            }
        }
        Self {
            data,
            plugins,
            bc,
            base,
            top,
        }
    }
    /// Pressure at the base and degree of consolidation.
    fn state(data: &GlobalData, base: usize, top: usize) -> (f64, f64) {
        let u = data.field(names::DISPLACEMENT).unwrap();
        (u.get(base, 2), -u.get(top, 1) * EOED)
    }
}

fn options(until: Until, pressure_change: f64) -> ConsolidationOptions {
    let h = 1.0 / N as f64;
    ConsolidationOptions {
        until,
        first_step: h * h / 6.0,
        min_step: h * h / 6.0,
        max_step: 1.0,
        pressure_change,
        growth: 1.5,
        statics: StaticsOptions {
            tol: 1e-9,
            criterion: Criterion::Residual,
            ..Default::default()
        },
    }
}

/// Terzaghi's solution at the base, and the degree of consolidation.
fn terzaghi(t: f64) -> (f64, f64) {
    let m = |i: i32| PI * (f64::from(i) + 0.5);
    let sum = |f: &dyn Fn(f64) -> f64| {
        (0..200)
            .map(|i| f(m(i)) * (-m(i) * m(i) * t).exp())
            .sum::<f64>()
    };
    (sum(&|m| 2.0 / m * m.sin()), 1.0 - sum(&|m| 2.0 / (m * m)))
}

/// Largest errors of the pressure at the base and of the degree of consolidation.
fn errors(pressure_change: f64, gpu: Option<&GpuContext>) -> (f64, f64, ConsolidationStats) {
    let mut c = Column::new();
    let asm =
        gpu.map(|g| GpuAssembler::with_precision(g, &c.data, &c.plugins, Precision::F64).unwrap());
    let mut worst = (0.0f64, 0.0f64);
    let (base, top) = (c.base, c.top);
    let mut last = 0.0;
    let stats = Consolidation::new(&mut c.data, &c.plugins, &c.bc)
        .gpu(asm.as_ref())
        .solve(&options(Until::Time(1.0), pressure_change), |s, data| {
            let ((p, u), (pe, ue)) = (Column::state(data, base, top), terzaghi(s.time));
            worst = (worst.0.max((p - pe).abs()), worst.1.max((u - ue).abs()));
            assert!((s.time - last - s.step).abs() < 1e-12, "time {}", s.time);
            last = s.time;
            Ok(())
        })
        .unwrap();
    assert_eq!(stats.time, 1.0);
    (worst.0, worst.1, stats)
}

#[test]
fn adaptive_steps_follow_terzaghi() {
    let (p1, u1, s1) = errors(0.1, None);
    let (p2, u2, s2) = errors(0.025, None);
    println!(
        "{p1:.4} {u1:.4} {} | {p2:.4} {u2:.4} {}",
        s1.steps, s2.steps
    );
    assert!(p1 < 0.05 && u1 < 0.04);
    assert!(
        p2 < 0.4 * p1 && u2 < 0.6 * u1,
        "first order in the size of the steps"
    );
    assert!(s2.steps > 2 * s1.steps && s2.steps < 200);
    if let Ok(ctx) = GpuContext::new()
        && ctx.supports_f64()
    {
        let (p, u, s) = errors(0.1, Some(&ctx));
        assert!((p - p1).abs() < 1e-8 && (u - u1).abs() < 1e-8 && s.steps == s1.steps);
    } else {
        println!("skipping GPU test: no adapter with f64");
    }
}

#[test]
fn steps_respect_the_limit_of_the_pressure() {
    let mut c = Column::new();
    let o = options(Until::Time(1.0), 0.05);
    (Consolidation::new(&mut c.data, &c.plugins, &c.bc))
        .solve(&o, |s, _| {
            assert!(s.pressure_change <= 1.2 * 0.05 || s.step <= o.min_step * 1.001);
            Ok(())
        })
        .unwrap();
}

#[test]
fn stops_at_the_pressure() {
    let mut c = Column::new();
    let until = |pressure, limit| Until::Pressure { pressure, limit };
    let stats = (Consolidation::new(&mut c.data, &c.plugins, &c.bc))
        .solve(&options(until(0.1, 10.0), 0.02), |_, _| Ok(()))
        .unwrap();
    let p = Column::state(&c.data, c.base, c.top).0;
    assert!(p <= 0.1 && p > 0.07, "{p}");
    // 4 / pi exp(-pi^2 T / 4) = 0.1
    let exact = 4.0 / (PI * PI) * (40.0 / PI).ln();
    assert!(
        (stats.time / exact - 1.0).abs() < 0.12,
        "{} {exact}",
        stats.time
    );

    let mut c = Column::new();
    let e = (Consolidation::new(&mut c.data, &c.plugins, &c.bc))
        .solve(&options(until(0.1, 0.2), 0.1), |_, _| Ok(()));
    assert!(e.unwrap_err().to_string().contains("still above"));
}

/// A load that grows over a time in which almost no water leaves is carried by the water,
/// and one that grows slowly by the soil. Afterwards the load is the full one.
#[test]
fn load_grows_with_time() {
    for (time, carried) in [(1e-3, 1.0), (1e3, 0.0)] {
        let mut c = Column::new();
        let full = c.data.field(names::EXTERNAL_FORCE).unwrap().data.clone();
        let mut o = options(Until::Time(time), 0.1);
        (o.first_step, o.min_step, o.max_step) = (time / 10.0, time / 1000.0, time);
        let (base, top) = (c.base, c.top);
        (Consolidation::new(&mut c.data, &c.plugins, &c.bc))
            .load_from(vec![0.0; full.len()])
            .solve(&o, |s, data| {
                // what both carry together at the base
                let (p, _) = Column::state(data, base, top);
                assert!(
                    (p - carried * s.time / time).abs() < 2e-3,
                    "{p} at {}",
                    s.time
                );
                Ok(())
            })
            .unwrap();
        assert_eq!(c.data.field(names::EXTERNAL_FORCE).unwrap().data, full);
    }
}

#[test]
fn wrong_input_is_an_error() {
    let mut c = Column::new();
    let mut o = options(Until::Time(1.0), 0.1);
    o.min_step = 2.0 * o.first_step;
    let mut solve = |o: &ConsolidationOptions, load: Option<usize>| {
        let mut s = Consolidation::new(&mut c.data, &c.plugins, &c.bc);
        if let Some(n) = load {
            s = s.load_from(vec![0.0; n]);
        }
        s.solve(o, |_, _| Ok(())).unwrap_err().to_string()
    };
    assert!(solve(&o, None).contains("min_step"));
    let o = options(Until::Time(1.0), 0.1);
    assert!(solve(&o, Some(3)).contains("another model"));
    let until = Until::Pressure {
        pressure: 0.1,
        limit: 1.0,
    };
    let n = 3 * (3 * N * 2 / 2 + 2 * N + 3); // corners and midside nodes of the column
    let message = solve(&options(until, 0.1), Some(n));
    assert!(message.contains("given time"), "{message}");
}

/// Soil placed on ground that has moved has no stress, and then responds as if that
/// displacement were its natural state.
#[test]
fn placed_soil_has_no_stress() {
    let soil = HardeningSoilParameters::new(5.0, 30.0, 0.0, 20e3);
    let run = |moved: bool| {
        let element = Solid::new(Shape::Q8, HardeningSoil).reduced().unwrap();
        let (coords, conn) = mesh_gen::box_mesh(Shape::Q8, [2, 2, 1], [2.0, 1.0, 1.0]);
        let mut data = GlobalData::new(2, 2, coords.clone()).unwrap();
        let mut kernels = vec![ElementKernel::name(&element).to_string()];
        kernels.extend(element.required_kernels());
        let names: Vec<&str> = kernels.iter().map(String::as_str).collect();
        let elems = data.add_block("fill", 8, &conn, &names).unwrap();
        let mut plugins = PluginManager::new();
        plugins.add(SolidPlugin::from(element.clone())).unwrap();
        plugins.setup(&mut data).unwrap();
        soil.apply(&mut data, elems.clone()).unwrap();
        let u = |f: &dyn Fn(f64, f64) -> [f64; 2]| -> Vec<f64> {
            coords.chunks(2).flat_map(|x| f(x[0], x[1])).collect()
        };
        // not homogeneous
        let ground = u(&|x, y| [0.05 * x * y, -0.2 * (1.0 - 0.1 * x * x) * (1.0 - y)]);
        let base = if moved {
            ground
        } else {
            vec![0.0; coords.len()]
        };
        data.field_mut(names::DISPLACEMENT).unwrap().data = base.clone();
        soil.place(&mut data, &element, elems.clone()).unwrap();
        let r0 = cpu::assemble(&mut data, &plugins).unwrap().1;
        assert!(r0.iter().all(|r| r.abs() < 1e-8), "{r0:?}");
        let load = u(&|x, y| [1e-4 * x * y, -1e-3 * y - 1e-4 * x]);
        let sum = base.iter().zip(&load).map(|(a, b)| a + b).collect();
        data.field_mut(names::DISPLACEMENT).unwrap().data = sum;
        cpu::assemble(&mut data, &plugins).unwrap().1
    };
    let (a, b) = (run(true), run(false));
    let scale = b.iter().fold(0.0f64, |m, r| m.max(r.abs()));
    assert!(scale > 1.0);
    assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-8 * scale));
}
