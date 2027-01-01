//! Arc-length method on solids: `statics::LoadPath`, and the solvers for indefinite `K`.

use prisma::amg::{Amg, AmgOptions};
use prisma::arc_length::{ArcLengthOptions, PathStep};
use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::StVenantKirchhoff;
use prisma::statics::{self, LoadPath, PathSolver, Statics, StaticsOptions};
use prisma::*;
use std::sync::Mutex;

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

struct Body {
    data: GlobalData,
    plugins: PluginManager,
    fixed: Vec<(usize, f64)>,
    /// Dof of the load.
    load: usize,
}

/// Mesh of one row of Q8 along `length`, bent by `map` of the position along the axis
/// and the distance from it.
fn strip(n: usize, [length, height]: [f64; 2], map: impl Fn(f64, f64) -> [f64; 2]) -> GlobalData {
    let (mut coords, conn) = mesh_gen::box_mesh(Shape::Q8, [n, 1, 0], [length, height, 0.0]);
    for x in coords.chunks_mut(2) {
        x.copy_from_slice(&map(x[0], x[1] - height / 2.0));
    }
    let mut data = GlobalData::new(2, 2, coords).unwrap();
    data.add_block("body", 8, &conn, &["q8_ps_tl_svk"]).unwrap();
    data
}
fn find(data: &GlobalData, x: [f64; 2]) -> usize {
    let at = |&n: &usize| {
        let c = data.coords().entity(n);
        (c[0] - x[0]).hypot(c[1] - x[1]) < 1e-9
    };
    (0..data.num_nodes()).find(at).expect("a node there")
}
fn body(mut data: GlobalData, fixed: Vec<usize>, load: usize, force: f64) -> Body {
    let solid = Solid::with_kinematics(Shape::Q8, TotalLagrangian, StVenantKirchhoff::Material);
    let mut plugins = PluginManager::new();
    let plugin = SolidPlugin::from(solid.unwrap().plane_stress().unwrap());
    plugins.add(plugin).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(720.0);
    data.field_mut("poisson_ratio").unwrap().fill(0.3);
    data.field_mut(names::EXTERNAL_FORCE).unwrap().data[load] = force;
    Body {
        data,
        plugins,
        fixed: fixed.into_iter().map(|d| (d, 0.0)).collect(),
        load,
    }
}

const ARCH_LOAD: f64 = 0.1;
/// Half of a shallow clamped arch, with its crown at x = 0 and the load there.
fn arch() -> Body {
    let (radius, angle, height) = (100.0, 0.2, 0.6);
    let data = strip(10, [angle, height], |a, d| {
        [(radius + d) * a.sin(), (radius + d) * a.cos() - radius]
    });
    let end = radius * angle.sin() - height;
    let fixed = (0..data.num_nodes()).flat_map(|n| {
        let x = data.coords().get(n, 0);
        // the end is a radial section
        let clamped = x > end && (x / (data.coords().get(n, 1) + radius)).atan() > angle - 1e-9;
        match (clamped, x < 1e-9) {
            (true, _) => vec![2 * n, 2 * n + 1],
            (_, true) => vec![2 * n],
            _ => vec![],
        }
    });
    let fixed = fixed.collect();
    let load = 2 * find(&data, [0.0, 0.0]) + 1;
    body(data, fixed, load, -ARCH_LOAD)
}

/// Lee's frame, as in `examples/snap_back.rs`, with a unit load.
fn frame(n: usize) -> Body {
    let len = 120.0;
    let data = strip(2 * n, [2.0 * len, 2.0], |s, d| {
        let scale = (len + d) / len;
        match s < len {
            true => [-d, s * scale],
            false => [(s - len) * scale - d, len + d],
        }
    });
    let hinges = [[0.0, 0.0], [len, len]].map(|x| find(&data, x));
    let load = 2 * find(&data, [24.0, len]) + 1;
    let fixed = hinges.iter().flat_map(|&n| [2 * n, 2 * n + 1]).collect();
    let mut b = body(data, fixed, load, -1.0);
    b.data.field_mut("thickness").unwrap().fill(3.0);
    b
}

/// Williams' toggle, as in `examples/snap_through.rs`, with a unit load.
fn toggle(n: usize, rise: f64) -> Body {
    let (span, height) = (12.943, 0.243);
    let slope = rise / span;
    let data = strip(2 * n, [2.0 * span, height], |s, d| {
        [s, rise - slope * (s - span).abs() + d * slope.hypot(1.0)]
    });
    let ends =
        (0..data.num_nodes()).filter(|&n| (data.coords().get(n, 0) - span).abs() > span - 1e-9);
    let fixed = ends.flat_map(|n| [2 * n, 2 * n + 1]).collect();
    let load = 2 * find(&data, [span, rise]) + 1;
    let mut b = body(data, fixed, load, -1.0);
    b.data.field_mut("youngs_modulus").unwrap().fill(1.03e7);
    b.data.field_mut("thickness").unwrap().fill(0.753);
    b
}

type Path = Vec<(PathStep, Vec<f64>)>;

impl Body {
    /// All points until the load factor is `end`, with the displacement.
    fn follow(
        &mut self,
        end: f64,
        opts: &ArcLengthOptions,
        gpu: Option<&GpuAssembler>,
        solver: &mut PathSolver,
    ) -> Path {
        let mut points = Path::new();
        let mut path = LoadPath::new(&mut self.data, &self.plugins, &self.fixed)
            .unwrap()
            .gpu(gpu)
            .linear_solver(solver);
        while path.load() < end {
            let s = path.step(opts).unwrap();
            assert_eq!(s.load, path.load());
            let u = path.data().field(names::DISPLACEMENT).unwrap().data.clone();
            points.push((s, u));
            assert!(points.len() < 500, "stuck at {s:?}");
        }
        points
    }
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}
fn difference(a: &[f64], b: &[f64]) -> f64 {
    let d: Vec<f64> = a.iter().zip(b).map(|(a, b)| a - b).collect();
    max_abs(&d) / max_abs(b)
}
fn limits(path: &Path) -> Vec<f64> {
    path.iter().filter_map(|p| p.0.limit).collect()
}
fn steps(first_load: f64, max_step: f64) -> ArcLengthOptions {
    ArcLengthOptions {
        first_load,
        max_step,
        ..Default::default()
    }
}

/// Snap-back. The limit loads of a geometrically exact beam are 1.8557 and -0.9414, from
/// an independent integration of its differential equations. The displacement of the
/// load turns back at 61.00 and 50.75.
#[test]
fn frame_matches_beam_theory() {
    let mut b = frame(40);
    let path = b.follow(2.0, &steps(0.1, 20.0), None, &mut statics::solve_direct);
    let l = limits(&path);
    assert_eq!(l.len(), 2, "{l:?}");
    assert!((l[0] / 1.8557 - 1.0).abs() < 0.01, "{l:?}");
    assert!((l[1] / -0.9414 - 1.0).abs() < 0.025, "{l:?}");
    let u: Vec<f64> = path.iter().map(|p| -p.1[b.load]).collect();
    let turns: Vec<f64> = (u.windows(3))
        .filter(|u| (u[1] - u[0]) * (u[2] - u[1]) < 0.0)
        .map(|u| u[1])
        .collect();
    assert_eq!(turns.len(), 2, "{turns:?}");
    assert!((turns[0] - 61.0).abs() < 0.5 && (turns[1] - 50.75).abs() < 0.2);
    // unstable exactly where the load falls, and no steps wasted
    for (s, _) in &path {
        assert_eq!(s.negative, Some(usize::from(s.load_rate < 0.0)), "{s:?}");
        assert!(s.iterations <= 6 && s.cuts == 0, "{s:?}");
    }
    // every point is an equilibrium for the serial reference assembly
    for (s, u) in path.iter().step_by(10) {
        b.data.field_mut(names::DISPLACEMENT).unwrap().data = u.clone();
        let f = &mut b.data.field_mut(names::EXTERNAL_FORCE).unwrap().data;
        f[b.load] = -s.load;
        let (_, mut r) = cpu::assemble(&mut b.data, &b.plugins).unwrap();
        b.fixed.iter().for_each(|f| r[f.0] = 0.0);
        assert!(max_abs(&r) < 1e-7, "{:e} at {}", max_abs(&r), s.load);
    }
}

/// Snap-through of a slender frame. The limit loads of a geometrically exact beam, from
/// an independent integration, are 54.33 and 30.69. With a rise of 0.6 the frame buckles
/// sideways first, which shows in the eigenvalues before the load falls.
#[test]
fn toggle_matches_beam_theory() {
    let follow = |rise, end| {
        toggle(20, rise).follow(end, &steps(4.0, 4.0), None, &mut statics::solve_direct)
    };
    let path = follow(0.5, 100.0);
    let l = limits(&path);
    assert_eq!(l.len(), 2, "{l:?}");
    assert!(
        (l[0] / 54.33 - 1.0).abs() < 0.01 && (l[1] / 30.69 - 1.0).abs() < 0.01,
        "{l:?}"
    );
    for (s, _) in &path {
        assert_eq!(s.negative, Some(usize::from(s.load_rate < 0.0)), "{s:?}");
    }
    let path = follow(0.6, 80.0);
    let last = &path.last().unwrap().0;
    assert!(limits(&path).is_empty() && last.load_rate > 0.0 && last.negative == Some(1));
}

/// Snap-through. The displacement under the load only grows, so `Statics` finds the same
/// states with that displacement prescribed, by another solver, and the reaction is the
/// load. A path in which the prescribed displacement grows gives them too.
#[test]
fn arch_matches_displacement_control() {
    let mut b = arch();
    let path = b.follow(1.0, &steps(0.05, 4.0), None, &mut statics::solve_direct);
    let l = limits(&path);
    assert!(l.len() == 2 && l[1] < 0.7 * l[0], "{l:?}");
    assert!(path.iter().any(|p| p.0.negative == Some(1)));

    let mut c = arch();
    c.data.field_mut(names::EXTERNAL_FORCE).unwrap().fill(0.0);
    for (s, u) in &path {
        let mut bc = c.fixed.clone();
        bc.push((c.load, u[c.load]));
        Statics::new(&mut c.data, &c.plugins, &bc)
            .solve(&StaticsOptions::default())
            .unwrap();
        let v = &c.data.field(names::DISPLACEMENT).unwrap().data;
        assert!(difference(v, u) < 1e-6, "{:e}", difference(v, u));
        let (_, r) = cpu::assemble(&mut c.data, &c.plugins).unwrap();
        assert!((r[c.load] + s.load * ARCH_LOAD).abs() < 1e-5 * ARCH_LOAD);
    }

    // the last displacement is the load factor 1
    let mut d = arch();
    d.data.field_mut(names::EXTERNAL_FORCE).unwrap().fill(0.0);
    d.fixed.push((d.load, path.last().unwrap().1[d.load]));
    let driven = d.follow(0.999, &steps(0.05, 1.0), None, &mut statics::solve_direct);
    for (s, u) in &driven {
        assert_eq!(s.negative, Some(0));
        assert!(s.iterations <= 5, "{s:?}");
        assert_eq!(s.limit, None);
        let mut bc = c.fixed.clone();
        bc.push((c.load, u[c.load]));
        assert!((u[c.load] / d.fixed.last().unwrap().1 - s.load).abs() < 1e-9);
        c.data.field_mut(names::DISPLACEMENT).unwrap().data = u.clone();
        let stats = Statics::new(&mut c.data, &c.plugins, &bc).solve(&StaticsOptions::default());
        assert_eq!(stats.unwrap().newton.iterations, 1);
    }
}

/// The step length does not change the path, and the iterative solver finds the same.
#[test]
fn limit_loads_do_not_depend_on_steps_and_solver() {
    let reference =
        limits(&arch().follow(1.0, &steps(0.02, 2.0), None, &mut statics::solve_direct));
    let mut iterations = 0;
    let mut minres = |k: &CsrMatrix, d: &GlobalData, b: &[Vec<f64>], x: &mut [Vec<f64>]| {
        let s = statics::solve_amg_minres(k, d, b, x)?;
        iterations += s.iterations;
        Ok(s)
    };
    let weighted = ArcLengthOptions {
        load_weight: 1.0,
        ..steps(0.05, 4.0)
    };
    for l in [
        limits(&arch().follow(1.0, &steps(0.1, 4.0), None, &mut statics::solve_direct)),
        limits(&arch().follow(1.0, &weighted, None, &mut statics::solve_direct)),
        limits(&arch().follow(1.0, &steps(0.05, 4.0), None, &mut minres)),
    ] {
        assert_eq!(l.len(), 2);
        assert!(difference(&l, &reference) < 2e-3, "{l:?} {reference:?}");
    }
    assert!(iterations > 0);
}

#[test]
fn arch_on_the_gpu() {
    let _guard = GPU_TEST_LOCK.lock().unwrap();
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    let host = arch().follow(1.0, &steps(0.05, 4.0), None, &mut statics::solve_direct);
    for (precision, tol, max_error) in [(Precision::F32, 1e-4, 2e-2), (Precision::F64, 1e-8, 1e-7)]
    {
        if precision == Precision::F64 && !ctx.supports_f64() {
            continue;
        }
        let mut b = arch();
        let asm = GpuAssembler::with_precision(&ctx, &b.data, &b.plugins, precision).unwrap();
        let opts = ArcLengthOptions {
            tol,
            ..steps(0.05, 4.0)
        };
        let path = b.follow(1.0, &opts, Some(&asm), &mut statics::solve_direct);
        let e = difference(&limits(&path), &limits(&host));
        eprintln!("{precision:?}: {} steps, {e:.1e}", path.len());
        assert!(e < max_error, "{precision:?}: {e:e}");
        if precision == Precision::F64 {
            // the linear solver on the GPU too
            let mut minres = statics::solve_amg_minres_gpu(&ctx, precision);
            let path = arch().follow(1.0, &opts, Some(&asm), &mut minres);
            assert!(path.iter().all(|p| p.0.linear_iterations > 0));
            let e = difference(&limits(&path), &limits(&host));
            eprintln!("MINRES on the GPU: {} steps, {e:.1e}", path.len());
            assert!(e < 1e-5, "{e:e}");
        }
    }
}

/// Start from an equilibrium found with load control.
#[test]
fn continues_from_a_given_state() {
    let whole = arch().follow(1.0, &steps(0.02, 2.0), None, &mut statics::solve_direct);
    let mut b = arch();
    let start = 0.5 * limits(&whole)[0];
    let force = &mut b.data.field_mut(names::EXTERNAL_FORCE).unwrap().data;
    let full = force.clone();
    force.iter_mut().for_each(|f| *f *= start);
    Statics::new(&mut b.data, &b.plugins, &b.fixed)
        .solve(&StaticsOptions::default())
        .unwrap();
    b.data.field_mut(names::EXTERNAL_FORCE).unwrap().data = full;
    let mut path = LoadPath::new(&mut b.data, &b.plugins, &b.fixed)
        .unwrap()
        .start_at(start);
    let mut limit = None;
    while limit.is_none() {
        let s = path.step(&steps(0.02, 2.0)).unwrap();
        assert!(s.load > start);
        limit = s.limit;
    }
    assert!((limit.unwrap() / limits(&whole)[0] - 1.0).abs() < 1e-3);
}

/// Every part of the memory is counted, for each solver and assembler.
#[test]
fn memory_report_has_all_parts() {
    let _guard = GPU_TEST_LOCK.lock().unwrap();
    use prisma::memory::MemSpace;
    let ctx = GpuContext::new().ok().filter(|c| c.supports_f64());
    let run = |gpu: Option<&GpuAssembler>, solver: &mut PathSolver| {
        let mut b = arch();
        let mut path = LoadPath::new(&mut b.data, &b.plugins, &b.fixed)
            .unwrap()
            .gpu(gpu)
            .linear_solver(solver);
        let s = path.step(&steps(0.05, 1.0)).unwrap();
        // the first step also needs the tangent at the start
        assert_eq!(
            (s.solves, s.systems),
            (s.iterations + 2, 2 * s.iterations + 2)
        );
        // one for each matrix, if there is one
        if let Some((count, seconds, report)) = path.preconditioner_report() {
            assert!(count == s.solves && seconds > 0.0 && report.contains("SA-AMG"));
        }
        assert_eq!(
            path.preconditioner_report().is_some(),
            s.linear_iterations > 0
        );
        let m = path.memory_report();
        assert!(m.items.iter().all(|i| i.bytes > 0), "{m}");
        (
            m.items.len(),
            m.total(MemSpace::Host),
            m.total(MemSpace::Device),
        )
    };
    let (items, direct, device) = run(None, &mut statics::solve_direct);
    assert_eq!((items, device), (5, 0));
    let n = arch().data.num_dofs();
    // K and its symmetric part alone
    assert!(direct > 2 * 8 * n * 10);
    assert_eq!(run(None, &mut statics::solve_amg_minres).0, 5);
    if let Some(ctx) = &ctx {
        let b = arch();
        let asm = GpuAssembler::with_precision(ctx, &b.data, &b.plugins, Precision::F64).unwrap();
        let mut minres = statics::solve_amg_minres_gpu(ctx, Precision::F64);
        let (items, _, device) = run(Some(&asm), &mut minres);
        assert!(items == 8 && device > asm.device_bytes());
    }
}

/// After an error the model is at the last point.
#[test]
fn failure_restores_the_state() {
    let mut b = arch();
    let mut path = LoadPath::new(&mut b.data, &b.plugins, &b.fixed).unwrap();
    path.step(&steps(0.05, 1.0)).unwrap();
    let state = |p: &LoadPath| {
        let f = |name| p.data().field(name).unwrap().data.clone();
        (p.load(), f(names::DISPLACEMENT), f(names::EXTERNAL_FORCE))
    };
    let before = state(&path);
    let impossible = ArcLengthOptions {
        max_iter: 0,
        ..steps(0.05, 1.0)
    };
    assert!(path.step(&impossible).is_err());
    assert_eq!(state(&path), before);
    path.step(&steps(0.05, 1.0)).unwrap();
    assert!(path.load() > before.0);
}

/// MINRES against the direct solver, and against conjugate gradients, which give up.
#[test]
fn minres_solves_indefinite_systems() {
    let (coords, conn) = mesh_gen::box_hex8(12, 4, 4, 3.0, 1.0, 1.0);
    let mut data = GlobalData::new(3, 3, coords).unwrap();
    data.add_block("bar", 8, &conn, &["h8_elastic"]).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(elements::ElasticityPlugin).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(1.0);
    data.field_mut("poisson_ratio").unwrap().fill(0.3);
    let (k0, _) = cpu::assemble(&mut data, &plugins).unwrap();
    for (shift, negative) in [(0.0, false), (2e-3, true)] {
        let mut k = k0.clone();
        for i in 0..k.nrows() {
            let s = k.pattern.find(i, i).unwrap();
            k.values[s] -= shift;
        }
        let clamp: Vec<_> = (0..data.num_nodes())
            .filter(|&n| data.coords().get(n, 0) < 1e-9)
            .flat_map(|n| [0, 1, 2].map(|c| (3 * n + c, 0.0)))
            .collect();
        let mut b: Vec<f64> = (0..k.nrows()).map(|i| (i as f64).sin()).collect();
        solver::apply_dirichlet(&mut k, &mut b, &clamp);
        let f = ldl::SparseLdl::new(&k, 3).unwrap();
        assert_eq!(f.negative() > 0, negative);
        let mut exact = vec![0.0; b.len()];
        f.solve_refined(&k, &b, &mut exact).unwrap();
        let options = AmgOptions {
            indefinite: true,
            ..Default::default()
        };
        let mut amg = Amg::for_model(&k, &data, &options).unwrap();
        let run = |threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
            let mut amg = Amg::for_model(&k, &data, &options).unwrap();
            let mut x = vec![0.0; b.len()];
            let solve = || solver::minres_with(&k, &b, &mut x, &mut amg, 1e-10, 500);
            let stats = pool.build().unwrap().install(solve).unwrap();
            (stats, x)
        };
        let (stats, x) = run(1);
        eprintln!("{} negative, {} iterations", f.negative(), stats.iterations);
        assert!(stats.rel_residual <= 1e-10 && stats.iterations < 150);
        assert!(difference(&x, &exact) < 1e-7);
        assert!(run(3).1 == x, "depends on the number of threads");
        let mut x = vec![0.0; b.len()];
        let cg = solver::pcg_with(&k, &b, &mut x, &mut amg, 1e-10, 500);
        assert_eq!(cg.is_err(), negative);
    }
}
