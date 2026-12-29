//! Modified Cam Clay: undrained and drained triaxial and oedometer tests on a point against closed forms,
//! stress update, tangent, elements with pore water, GPU.
#![allow(clippy::needless_range_loop)]

use prisma::elements::pore_water::{begin_step, idle_dofs, pressure_dof};
use prisma::elements::{
    PoreWater, PoreWaterParameters, PoreWaterPlugin, Shape, Solid, SolidPlugin,
};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::modified_cam_clay::critical_state_ratio;
use prisma::materials::{ModifiedCamClay, ModifiedCamClayParameters};
use prisma::newton::Criterion;
use prisma::statics::{Statics, StaticsOptions, solve_ilu_gmres};
use prisma::*;

const STATE: usize = 13;
const PC: usize = 12;

fn soft() -> ModifiedCamClayParameters {
    ModifiedCamClayParameters::new(1.0, 0.2, 0.04, 1.0)
}
fn stiff() -> ModifiedCamClayParameters {
    ModifiedCamClayParameters {
        poisson: 0.2,
        ..ModifiedCamClayParameters::new(1.3, 0.09, 0.02, 0.7)
    }
}
fn clays() -> [ModifiedCamClayParameters; 2] {
    [soft(), stiff()]
}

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
    assert!(a.iter().chain(b).all(|v| v.is_finite()), "not finite");
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    max_abs(&d) / max_abs(b)
}
#[track_caller]
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * b.abs(), "{a:e} != {b:e}");
}

fn model(
    element: Solid,
    n: [usize; 3],
    distort: f64,
    clay: ModifiedCamClayParameters,
) -> (GlobalData, PluginManager, String) {
    let shape = element.shape();
    let name = ElementKernel::name(&element).to_string();
    let (mut coords, conn) = mesh_gen::box_mesh(shape, n, [1.0; 3]);
    (coords.iter_mut().enumerate()).for_each(|(i, x)| *x += distort * rnd(i));
    if name.contains("_ax_") {
        coords.iter_mut().step_by(2).for_each(|x| *x += 0.5);
    }
    let mut data = GlobalData::new(shape.dim(), shape.dim(), coords).unwrap();
    let commit = format!("{name}_commit");
    let elems = (data.add_block("clay", shape.num_nodes(), &conn, &[&name, &commit])).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element)).unwrap();
    plugins.setup(&mut data).unwrap();
    clay.apply(&mut data, elems).unwrap();
    (data, plugins, name)
}
fn cube(clay: ModifiedCamClayParameters) -> GlobalData {
    model(Solid::new(Shape::H8, ModifiedCamClay), [1; 3], 0.0, clay).0
}
fn commit(data: &mut GlobalData, plugins: &PluginManager) {
    cpu::run_stage(data, plugins, COMMIT_STATE).unwrap();
}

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
    ModifiedCamClay.cpu().unwrap().evaluate(data, &mut mp);
    mp
}
/// History under the pressures `side` (x, y) and `axial` (z).
fn initial(clay: ModifiedCamClayParameters, side: f64, axial: f64, ocr: f64) -> Vec<f64> {
    let element = Solid::new(Shape::H8, ModifiedCamClay);
    let (mut data, _, name) = model(element.clone(), [1; 3], 0.0, clay);
    let s = [-side, -side, -axial, 0.0, 0.0, 0.0];
    (clay.set_initial_stress(&mut data, &element, 0..1, ocr, |_| s)).unwrap();
    data.field(&format!("{name}_state_old")).unwrap().entity(0)[..STATE].to_vec()
}
/// Mean pressure and von Mises stress.
fn invariants(s: &[f64]) -> (f64, f64) {
    let p = -(s[0] + s[1] + s[2]) / 3.0;
    let j = 0.5 * ((s[0] + p).powi(2) + (s[1] + p).powi(2) + (s[2] + p).powi(2))
        + s[3] * s[3]
        + s[4] * s[4]
        + s[5] * s[5];
    (p, (3.0 * j).sqrt())
}
/// `lambda*`, `kappa*` and `G / K`.
fn constants(c: ModifiedCamClayParameters) -> (f64, f64, f64) {
    let v = 1.0 + c.void_ratio;
    let r = 1.5 * (1.0 - 2.0 * c.poisson) / (1.0 + c.poisson);
    (c.lambda / v, c.kappa / v, r)
}

// ---------------------------------------------------------------- laboratory ---

/// Undrained triaxial test: the stress path for steps of any size, the strain for small ones, and the
/// strength at the critical state.
#[test]
fn undrained_triaxial_test() {
    for clay in clays() {
        let data = cube(clay);
        let (_, ks, r) = constants(clay);
        let (m, big) = (clay.m, 1.0 - clay.kappa / clay.lambda);
        for ocr in [1.0, 1.5, 4.0, 10.0] {
            let p0 = 100.0;
            // the elastic part ends at eta0
            let eta0 = m * f64::sqrt(ocr - 1.0);
            let path = |eta: f64| p0 * ((m * m + eta0 * eta0) / (m * m + eta * eta)).powf(big);
            // strain from eta0 to eta: sum of the flow and of the elastic part
            let strain = |eta: f64| {
                let plastic = |x: f64| {
                    let log = ((m + x) / (m - x)).abs().ln();
                    ks * big * (log - 2.0 * (x / m).atan()) / m
                };
                let elastic = |x: f64| ks / (3.0 * r) * (x - 2.0 * big * (x - m * (x / m).atan()));
                ks / (3.0 * r) * eta0 + plastic(eta) - plastic(eta0) + elastic(eta) - elastic(eta0)
            };
            let run = |n: usize| {
                let mut state = initial(clay, p0, p0, ocr);
                let mut worst = 0.0f64;
                for i in 1..=n {
                    let z = 0.4 * i as f64 / n as f64;
                    let mp = evaluate(&data, [0.5 * z, 0.5 * z, -z, 0.0, 0.0, 0.0], &state);
                    let (p, q) = invariants(&mp.stress);
                    let eta = q / p;
                    // The increment that begins elastic and ends plastic is exact as well.
                    if mp.state[PC] == ocr * p0 {
                        close(p, p0, 1e-12);
                        close(q, 3.0 * r * p0 / ks * z, 1e-9);
                    } else {
                        close(p, path(eta), 1e-9);
                        if (eta - m).abs() > 0.02 * m {
                            worst = worst.max((strain(eta) / z - 1.0).abs());
                        }
                    }
                    state = mp.state;
                }
                (worst, invariants(&state))
            };
            let (coarse, _) = run(500);
            let (fine, (p, q)) = run(4000);
            eprintln!("ocr {ocr}: error of the strain {coarse:.1e}, {fine:.1e}");
            assert!(fine < 0.03 && fine < 0.3 * coarse, "{coarse} {fine}");
            close(q, m * p, 1e-3);
            close(q, m * p0 * (0.5 * ocr).powf(big), 1e-3);
            // a few large steps end at the same strength
            close(run(4).1.1, m * p0 * (0.5 * ocr).powf(big), 0.03);
        }
    }
}

/// Drained triaxial test: at the critical state `q = M p` on the path `q = 3 (p - p0)`, and the
/// void ratio is the one that the critical state line has there.
#[test]
fn drained_triaxial_test_ends_at_the_critical_state() {
    for clay in clays() {
        let data = cube(clay);
        let (ls, ks, _) = constants(clay);
        let p0 = 100.0;
        for ocr in [1.0, 4.0, 8.0] {
            let mut state = initial(clay, p0, p0, ocr);
            for i in 1..=600 {
                let z = -1.5 * i as f64 / 600.0;
                let (mut lo, mut hi) = (state[6] - 0.1, state[6] + 0.1);
                for _ in 0..70 {
                    let side = 0.5 * (lo + hi);
                    let mp = evaluate(&data, [side, side, z, 0.0, 0.0, 0.0], &state);
                    if mp.stress[0] > -p0 {
                        hi = side
                    } else {
                        lo = side
                    }
                }
                state = evaluate(&data, [lo, lo, z, 0.0, 0.0, 0.0], &state).state;
            }
            let (p, q) = invariants(&state);
            close(p, 3.0 * p0 / (3.0 - clay.m), 2e-3);
            close(q, clay.m * p, 2e-3);
            let volume = -(state[6] + state[7] + state[8]);
            let exact = ks * (p / p0).ln() + (ls - ks) * (2.0 * p / (ocr * p0)).ln();
            assert!((volume - exact).abs() < 1e-3, "{volume} {exact}");
            // loose clay contracts, dense clay dilates
            assert!(ocr != 1.0 || volume > 0.02, "{volume}");
            assert!(ocr != 8.0 || volume < -0.02, "{volume}");
        }
    }
}

/// Ratio `q / p` of normally consolidated soil that cannot move sideways.
fn eta_k0(clay: ModifiedCamClayParameters) -> f64 {
    let (ls, ks, r) = constants(clay);
    let (mut lo, mut hi) = (0.0, clay.m);
    for _ in 0..200 {
        let eta = 0.5 * (lo + hi);
        let flow = 2.0 * eta / (clay.m * clay.m - eta * eta) * (ls - ks);
        if flow + eta * ks / (3.0 * r) < 2.0 / 3.0 * ls {
            lo = eta
        } else {
            hi = eta
        }
    }
    lo
}

/// Oedometer: first loading along `lambda` with a constant ratio of the pressures, unloading
/// and reloading along `kappa`, for steps of any size.
#[test]
fn oedometer_test() {
    for clay in clays() {
        let data = cube(clay);
        let (ls, ks, r) = constants(clay);
        let eta = eta_k0(clay);
        let (side, axial) = (1.0 - eta / 3.0, 1.0 + 2.0 * eta / 3.0);
        for n in [1, 7, 50] {
            let mut state = initial(clay, 100.0 * side, 100.0 * axial, 1.0);
            let mut follow = |from: f64, to: f64, exact: &dyn Fn(f64) -> (f64, f64)| {
                for i in 1..=n {
                    let v = from + (to - from) * i as f64 / n as f64;
                    let mp = evaluate(&data, [0.0, 0.0, -v, 0.0, 0.0, 0.0], &state);
                    let (p, q) = exact(v);
                    close(-mp.stress[0], p - q / 3.0, 1e-9);
                    close(-mp.stress[2], p + 2.0 * q / 3.0, 1e-9);
                    state = mp.state;
                }
            };
            // to four times the pressure, back to twice the one at the start, and on
            let v1 = ls * 4f64.ln();
            let v2 = v1 - ks * 2f64.ln();
            let first = |v: f64| {
                let p = 100.0 * (v / ls).exp();
                (p, eta * p)
            };
            let elastic = |v: f64| {
                let p = 400.0 * ((v - v1) / ks).exp();
                (p, 400.0 * eta + 2.0 * r * (p - 400.0))
            };
            follow(0.0, v1, &first);
            follow(v1, v2, &elastic);
            follow(v2, v1, &elastic);
            follow(v1, 1.5 * v1, &first);
        }
    }
}

// ------------------------------------------------------------- stress update ---

/// Random steps from random states. `f(clay, data, state, strain)`.
fn paths(mut f: impl FnMut(ModifiedCamClayParameters, &GlobalData, &[f64], [f64; 6])) {
    for clay in clays() {
        let data = cube(clay);
        for i in 0..1500 {
            let p = 100.0 * 10f64.powf(rnd(7 * i));
            let k = 0.75 + 0.25 * rnd(7 * i + 1);
            let s = [-k * p, -k * p, -p, 0.0, 0.0, 0.0];
            let (pm, q) = invariants(&s);
            let mut state = [s, [0.0; 6]].concat();
            state.push(clay.yield_size(pm, q) * 6f64.powf(rnd(7 * i + 2).powi(2)));
            for step in 0..3 {
                let seed = 100_000 + 40 * i + 10 * step;
                let size = 10f64.powf(-3.0 + 1.5 * rnd(seed + 9));
                let volume = 0.5 * rnd(seed + 8);
                let strain: [f64; 6] = std::array::from_fn(|c| {
                    state[6 + c] + size * (rnd(seed + c) + if c < 3 { volume } else { 0.0 })
                });
                f(clay, &data, &state, strain);
                state = evaluate(&data, strain, &state).state;
            }
        }
    }
}

/// Yield condition, flow rule, hardening and elastic law, from the stress and `pc` alone.
#[test]
fn update_satisfies_the_equations() {
    let mut count = [0; 3]; // elastic, contracting, dilating
    paths(|clay, data, state, strain| {
        let mp = evaluate(data, strain, state);
        let (ls, ks, r) = constants(clay);
        let ((p0, _), (p, q)) = (invariants(state), invariants(&mp.stress));
        let (pc0, pc) = (state[PC], mp.state[PC]);
        assert!(p > 0.0 && pc > 0.0);
        let f = (q / clay.m).powi(2) + p * (p - pc);
        let elastic = pc == pc0;
        assert!(f <= 1e-10 * p.max(pc).powi(2), "outside: {f:e}");
        assert!(elastic || f.abs() < 1e-10 * p.max(pc).powi(2), "{f:e}");
        // volume: elastic and plastic part
        let de: Vec<f64> = (0..6).map(|i| strain[i] - state[6 + i]).collect();
        let v = -(de[0] + de[1] + de[2]);
        let (ve, vp) = (ks * (p / p0).ln(), (ls - ks) * (pc / pc0).ln());
        assert!((ve + vp - v).abs() < 1e-11, "{:e}", ve + vp - v);
        // deviator: what the elastic law leaves is parallel to the stress, in the ratio of the flow
        let g = r * if ve.abs() < 1e-9 {
            p / ks
        } else {
            (p - p0) / ve
        };
        let size = max_abs(&de).max(1e-6);
        let phi = if elastic { 0.0 } else { vp / (2.0 * p - pc) };
        if (2.0 * p - pc).abs() > 1e-3 * pc {
            assert!(phi >= 0.0);
            for i in 0..6 {
                let normal = i < 3;
                let dev = |s: &[f64], p: f64| s[i] + if normal { p } else { 0.0 };
                let (s, s0) = (dev(&mp.stress, p), dev(state, p0));
                let e = if normal { de[i] + v / 3.0 } else { 0.5 * de[i] };
                let plastic = e - (s - s0) / (2.0 * g);
                let expected = phi * 3.0 * s / clay.m.powi(2);
                assert!(
                    (plastic - expected).abs() < 1e-6 * size,
                    "{plastic:e} {expected:e}"
                );
            }
        }
        count[if elastic {
            0
        } else {
            1 + usize::from(vp < 0.0)
        }] += 1;
    });
    assert!(count.iter().all(|&n| n > 500), "{count:?}");
}

#[test]
fn tangent_is_the_derivative_of_the_stress() {
    let mut worst = 0.0f64;
    let mut skipped = 0;
    paths(|_, data, state, strain| {
        let mp = evaluate(data, strain, state);
        let size = mp
            .tangent
            .as_flattened()
            .iter()
            .fold(0.0f64, |m, t| m.max(t.abs()));
        let yields = mp.state[PC] != state[PC];
        let h = 1e-8;
        let mut same = true;
        let mut err = 0.0f64;
        for j in 0..6 {
            let at = |s: f64| {
                let mut e = strain;
                e[j] += s * h;
                evaluate(data, e, state)
            };
            let (a, b) = (at(1.0), at(-1.0));
            same &= [&a, &b]
                .iter()
                .all(|m| (m.state[PC] != state[PC]) == yields);
            for i in 0..6 {
                let d = (a.stress[i] - b.stress[i]) / (2.0 * h);
                err = err.max((d - mp.tangent[i][j]).abs() / size);
            }
        }
        match same {
            true => worst = worst.max(err),
            false => skipped += 1, // begins to yield within the difference
        }
    });
    eprintln!("worst {worst:.1e}, {skipped} skipped");
    assert!(worst < 1e-5 && skipped < 20, "{worst:e} {skipped}");
}

// ------------------------------------------------------------------ elements ---

fn elements() -> [Solid; 6] {
    let e = |s| Solid::new(s, ModifiedCamClay);
    [
        e(Shape::Q4),
        e(Shape::Q8).reduced().unwrap(),
        e(Shape::Q8).axisymmetric().unwrap().reduced().unwrap(),
        e(Shape::H8),
        e(Shape::T10),
        e(Shape::H20).reduced().unwrap(),
    ]
}
fn start(data: &mut GlobalData, e: &Solid, clay: ModifiedCamClayParameters) {
    let all = 0..data.num_elements();
    let s = [-80.0, -100.0, -80.0, 0.0, 0.0, 0.0];
    (clay.set_initial_stress(data, e, all, 1.05, |_| s)).unwrap();
}
fn deform(data: &mut GlobalData, scale: f64, seed: usize) {
    let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
    (u.iter_mut().enumerate()).for_each(|(i, u)| *u += scale * rnd(i + seed));
}

#[test]
fn stiffness_is_consistent() {
    for element in elements() {
        let (mut data, plugins, name) = model(element.clone(), [2, 1, 1], 0.03, soft());
        start(&mut data, &element, soft());
        let pc = 1.05 * soft().yield_size(260.0 / 3.0, 20.0);
        for seed in [1, 500] {
            deform(&mut data, 2e-3, seed);
            let (k, _) = cpu::assemble(&mut data, &plugins).unwrap();
            let h = 1e-8;
            let mut err = 0.0f64;
            for j in 0..data.num_dofs() {
                let r = |s: f64| {
                    let mut d = data.clone();
                    d.field_mut(names::DISPLACEMENT).unwrap().data[j] += s * h;
                    cpu::assemble(&mut d, &plugins).unwrap().1
                };
                let (p, m) = (r(1.0), r(-1.0));
                for i in 0..data.num_dofs() {
                    let kij = k.pattern.find(i, j).map_or(0.0, |s| k.values[s]);
                    err = err.max(((p[i] - m[i]) / (2.0 * h) - kij).abs());
                }
            }
            err /= max_abs(&k.values);
            eprintln!("{name}: {err:.1e}");
            assert!(err < 1e-5, "{name}: {err:e}");
            commit(&mut data, &plugins);
        }
        let f = &data.field("preconsolidation_pressure").unwrap().data;
        assert!(f.iter().any(|f| (f / pc - 1.0).abs() > 1e-4), "{name}");
    }
}

/// The whole chain with pore water: a cylinder in the undrained triaxial test. The stress path and
/// the pressure of the water against the closed form.
#[test]
fn undrained_cylinder_with_pore_water() {
    let clay = soft();
    let (p0, m, big) = (100.0, clay.m, 1.0 - clay.kappa / clay.lambda);
    for shape in [Shape::Q8, Shape::Q9] {
        let element = Solid::new(shape, ModifiedCamClay);
        let element = element.axisymmetric().unwrap().reduced().unwrap();
        let name = ElementKernel::name(&element).to_string();
        let water = PoreWater::new(shape).unwrap().axisymmetric().unwrap();
        let (coords, conn) = mesh_gen::box_mesh(shape, [2, 2, 1], [1.0; 3]);
        let mut data = GlobalData::new(2, 3, coords).unwrap();
        let commit_name = format!("{name}_commit");
        let kernels = [name.as_str(), commit_name.as_str(), water.name()];
        let elems = (data.add_block("clay", shape.num_nodes(), &conn, &kernels)).unwrap();
        let mut plugins = PluginManager::new();
        plugins.add(SolidPlugin::from(element.clone())).unwrap();
        plugins.add(PoreWaterPlugin::from(water)).unwrap();
        plugins.setup(&mut data).unwrap();
        clay.apply(&mut data, elems.clone()).unwrap();
        let w = PoreWaterParameters::new(1e-9, 9.81);
        w.apply(&mut data, elems.clone()).unwrap();
        let s = [-p0, -p0, -p0, 0.0, 0.0, 0.0];
        (clay.set_initial_stress(&mut data, &element, elems, 1.0, |_| s)).unwrap();

        let mut fixed = idle_dofs(&data);
        let mut top = Vec::new();
        for i in 0..data.num_nodes() {
            let (r, z) = (data.coords().get(i, 0), data.coords().get(i, 1));
            if r < 1e-9 {
                fixed.push((data.dof(i, 0), 0.0));
            }
            if z < 1e-9 {
                fixed.push((data.dof(i, 1), 0.0));
            }
            if z > 1.0 - 1e-9 {
                top.push(data.dof(i, 1));
            }
        }
        // the cell pressure holds the initial stress
        let mut load = cpu::assemble(&mut data, &plugins).unwrap().1;
        let held = fixed.iter().map(|b| b.0).chain(top.iter().copied());
        held.for_each(|d| load[d] = 0.0);
        data.field_mut(names::EXTERNAL_FORCE).unwrap().data = load;
        let steps = 40;
        for i in 1..=steps {
            begin_step(&mut data, None, 0.0).unwrap();
            let mut bc = fixed.clone();
            bc.extend(top.iter().map(|&d| (d, -0.2 * i as f64 / steps as f64)));
            let options = StaticsOptions {
                criterion: Criterion::Residual,
                residual_tol: 1e-9 * p0,
                ..Default::default()
            };
            Statics::new(&mut data, &plugins, &bc)
                .linear_solver(&mut solve_ilu_gmres)
                .solve(&options)
                .unwrap();
            cpu::assemble(&mut data, &plugins).unwrap();
            commit(&mut data, &plugins);
            for e in 0..data.num_elements() {
                let (p, q) = invariants(data.field("stress").unwrap().entity(e));
                let eta = q / p;
                close(p, p0 * (m * m / (m * m + eta * eta)).powf(big), 1e-6);
                // the total pressure rises by q / 3
                let u = data.field("pore_pressure").unwrap().get(e, 0);
                close(u, q / 3.0 + p0 - p, 1e-6);
            }
            let u = data.field(names::DISPLACEMENT).unwrap().data[pressure_dof(&data, 0)];
            close(u, data.field("pore_pressure").unwrap().get(0, 0), 1e-6);
        }
        let (_, q) = invariants(data.field("stress").unwrap().entity(0));
        close(q, m * p0 * 0.5f64.powf(big), 0.01);
    }
}

#[test]
fn bad_parameters_are_rejected() {
    let element = Solid::new(Shape::H8, ModifiedCamClay);
    let (mut data, plugins, _) = model(element.clone(), [1; 3], 0.0, soft());
    let s = soft();
    type P = ModifiedCamClayParameters;
    for bad in [
        P { m: 0.0, ..s },
        P { m: f64::NAN, ..s },
        P { kappa: 0.0, ..s },
        P { kappa: 0.2, ..s },
        P {
            void_ratio: 0.0,
            ..s
        },
        P { poisson: 0.5, ..s },
        P { poisson: -0.1, ..s },
    ] {
        assert!(bad.apply(&mut data, 0..1).is_err(), "{bad:?}");
    }
    // without an initial stress
    let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
    assert!(r.iter().any(|r| !r.is_finite()));
    let mut set = |p: f64, ocr| {
        let s = [-p, -p, -p, 0.0, 0.0, 0.0];
        soft().set_initial_stress(&mut data, &element, 0..1, ocr, |_| s)
    };
    assert!(set(0.0, 1.0).is_err());
    assert!(set(-5.0, 1.0).is_err());
    assert!(set(5.0, 0.9).is_err());
    assert!(set(5.0, 1.0).is_ok());
    let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
    assert!(r.iter().all(|r| r.is_finite()));
    // 30 degrees
    close(critical_state_ratio(30.0), 1.2, 1e-12);
}

#[test]
fn gpu_matches_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    for (prec, tol) in [(Precision::F32, 5e-3), (Precision::F64, 1e-9)] {
        if prec == Precision::F64 && !ctx.supports_f64() {
            continue;
        }
        for clay in clays() {
            for element in elements() {
                let (mut data, plugins, name) = model(element.clone(), [2, 2, 2], 0.0, clay);
                start(&mut data, &element, clay);
                let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, prec).unwrap();
                for (scale, seed) in [(1e-5, 7), (3e-3, 1), (3e-3, 500)] {
                    deform(&mut data, scale, seed);
                    asm.upload_field(&data, names::DISPLACEMENT).unwrap();
                    asm.assemble();
                    let (kc, rc) = cpu::assemble(&mut data, &plugins).unwrap();
                    let kg = asm.download_stiffness().unwrap().values;
                    let d: f64 = kg.iter().zip(&kc.values).map(|(a, b)| (a - b).abs()).sum();
                    let k = d / kc.values.iter().map(|k| k.abs()).sum::<f64>();
                    let r = rel_err(&asm.download_residual().unwrap(), &rc);
                    eprintln!("{prec:?} {name} {scale}: K {k:.1e}  R {r:.1e}");
                    assert!(k < tol && r < tol, "{prec:?} {name}: K {k:e} R {r:e}");
                    asm.run_stage(COMMIT_STATE);
                    commit(&mut data, &plugins);
                }
                for f in ["stress", "preconsolidation_pressure"] {
                    let mut g = data.clone();
                    asm.download_field(&mut g, f).unwrap();
                    let e = rel_err(&g.field(f).unwrap().data, &data.field(f).unwrap().data);
                    assert!(e < tol, "{prec:?} {name} {f}: {e:e}");
                }
            }
        }
    }
}
