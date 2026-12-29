//! CASM, the Clay And Sand Model: undrained and drained triaxial and oedometer tests on a point against
//! closed forms, stress update, tangent, elements, GPU.
#![allow(clippy::needless_range_loop)]

use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{Casm, CasmFlow, CasmParameters};
use prisma::*;

const STATE: usize = 13;
const PC: usize = 12;

/// The parameters of the example, K0 = 1 - sin(phi) = 4 / 7.
fn clay() -> CasmParameters {
    CasmParameters::new(1.0, 0.2, 0.04, 1.0, 4.5, 2.7)
}
fn rowe() -> CasmParameters {
    CasmParameters {
        flow: CasmFlow::Rowe,
        ..clay()
    }
}
/// Tip of the yield surface also for the general flow rule: that of the original Cam Clay.
fn original() -> CasmParameters {
    CasmParameters {
        poisson: 0.2,
        flow: CasmFlow::General(1.0),
        ..CasmParameters::new(0.9, 0.09, 0.025, 0.7, 1.0, std::f64::consts::E)
    }
}
fn sand() -> CasmParameters {
    CasmParameters {
        flow: CasmFlow::Rowe,
        ..CasmParameters::new(1.2, 0.0135, 0.005, 0.7, 4.0, 1000.0)
    }
}
fn soils() -> [CasmParameters; 4] {
    [clay(), rowe(), original(), sand()]
}
/// Plastic volume over plastic shear strain for `eta`, from the equations.
fn dilatancy(c: CasmParameters, eta: f64) -> f64 {
    match c.flow {
        CasmFlow::Rowe if eta < 3.0 => 9.0 * (c.m - eta) / (9.0 + 3.0 * c.m - 2.0 * c.m * eta),
        CasmFlow::Rowe => -3.0,
        CasmFlow::General(_) | CasmFlow::K0(_) => {
            let m = c.flow_coefficient().unwrap().unwrap();
            let z = eta / c.m;
            c.m * (1.0 - z.powf(c.n)) / (m * z.powf(c.n - 1.0))
        }
    }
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
    clay: CasmParameters,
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
fn cube(clay: CasmParameters) -> GlobalData {
    model(Solid::new(Shape::H8, Casm), [1; 3], 0.0, clay).0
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
    Casm.cpu().unwrap().evaluate(data, &mut mp);
    mp
}
/// History under the pressures `side` (x, y) and `axial` (z).
fn initial(clay: CasmParameters, side: f64, axial: f64, ocr: f64) -> Vec<f64> {
    let element = Solid::new(Shape::H8, Casm);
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
fn constants(c: CasmParameters) -> (f64, f64, f64) {
    let v = 1.0 + c.void_ratio;
    let r = 1.5 * (1.0 - 2.0 * c.poisson) / (1.0 + c.poisson);
    (c.lambda / v, c.kappa / v, r)
}

// ---------------------------------------------------------------- laboratory ---

/// Undrained triaxial test: the stress path and the strength for steps of any size, and the strain
/// for small ones against the rate equations.
#[test]
fn undrained_triaxial_test() {
    for soil in soils() {
        let data = cube(soil);
        let (_, ks, r) = constants(soil);
        let (m, n, big) = (soil.m, soil.n, 1.0 - soil.kappa / soil.lambda);
        for ocr in [1.0, 1.5, 4.0, 10.0] {
            let p0 = 100.0;
            // ln(pc / p) = z^n ln(r) on the yield surface, z = eta / M
            let z0 = (f64::ln(ocr) / soil.r.ln()).powf(1.0 / n);
            let path = |z: f64| p0 * (ocr / soil.r.powf(z.powf(n))).powf(big);
            // The strain from z0 to z is that of the flow and the elastic one, dq / 3 G
            let strain = |z: f64| {
                let parts = 20_000;
                let h = (z - z0) / parts as f64;
                let rate = |z: f64| {
                    let volume = ks * big * soil.r.ln() * n * z.powf(n - 1.0); // plastic, by z
                    let elastic = m * (1.0 - z * n * z.powf(n - 1.0) * big * soil.r.ln());
                    volume / dilatancy(soil, m * z) + elastic * ks / (3.0 * r)
                };
                let sum: f64 = (0..parts).map(|i| rate(z0 + (i as f64 + 0.5) * h)).sum();
                m * z0 * ks / (3.0 * r) + sum * h
            };
            let run = |steps: usize, end: f64| {
                let mut state = initial(soil, p0, p0, ocr);
                let (mut worst, mut top) = (0.0f64, 0.0f64);
                for i in 1..=steps {
                    let e = end * i as f64 / steps as f64;
                    let mp = evaluate(&data, [0.5 * e, 0.5 * e, -e, 0.0, 0.0, 0.0], &state);
                    let (p, q) = invariants(&mp.stress);
                    let z = q / p / m;
                    if mp.state[PC] == initial(soil, p0, p0, ocr)[PC] {
                        close(p, p0, 1e-12);
                        close(q, 3.0 * r * p0 / ks * e, 1e-9);
                    } else {
                        close(p, path(z), 1e-9);
                        if (z - 1.0).abs() > 0.02 && i % (steps / 100).max(1) == 0 {
                            worst = worst.max((strain(z) - e).abs());
                        }
                    }
                    top = top.max(q);
                    state = mp.state;
                }
                (worst, invariants(&state), top)
            };
            let (coarse, _, _) = run(1000, 0.4);
            let (fine, _, _) = run(8000, 0.4);
            eprintln!("{soil:?} ocr {ocr}: error of the strain {coarse:.1e}, {fine:.1e}");
            assert!(fine < 3e-4 && fine < 0.3 * coarse + 1e-6, "{coarse} {fine}");
            // the way to the critical state takes more strain
            let (_, (p, q), top) = run(8000, 1.6);
            let strength = m * p0 * (ocr / soil.r).powf(big);
            close(q, m * p, 0.01);
            close(q, strength, 0.01);
            close(run(4, 1.6).1.1, strength, 0.03);
            // loose sand loses nearly all of its strength after a peak
            assert!(soil != sand() || ocr > 1.0 || top > 10.0 * q, "{top} {q}");
        }
    }
}

/// Drained triaxial test: at the critical state `q = M p` on the path `q = 3 (p - p0)`, and the
/// void ratio is the one that the critical state line has there.
#[test]
fn drained_triaxial_test_ends_at_the_critical_state() {
    for soil in soils() {
        let data = cube(soil);
        let p0 = 100.0;
        // dense, and normally consolidated
        let states = [-0.3 * soil.reference_state(), soil.reference_state()];
        for xi in states {
            let ocr = soil.ocr_for_state(xi, p0, 0.0).max(1.0);
            let mut state = initial(soil, p0, p0, ocr);
            for i in 1..=3000 {
                let z = -3.0 * i as f64 / 3000.0;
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
            close(p, 3.0 * p0 / (3.0 - soil.m), 5e-3);
            close(q, soil.m * p, 5e-3);
            // void ratio at the start less that at the end: xi, and the way along the critical state line
            let volume = -(state[6] + state[7] + state[8]);
            let exact = (xi + soil.lambda * (p / p0).ln()) / (1.0 + soil.void_ratio);
            assert!((volume - exact).abs() < 1e-3, "{volume} {exact}");
        }
    }
}

fn with_k0(c: CasmParameters, k0: f64) -> CasmParameters {
    CasmParameters {
        flow: CasmFlow::K0(k0),
        ..c
    }
}

/// Oedometer: first loading along `lambda` with a constant ratio of the pressures, unloading
/// and reloading along `kappa`, for steps of any size. `K0` is 1 with the flow rule of Rowe.
#[test]
fn oedometer_test() {
    for (soil, k0) in [
        (rowe(), 1.0),
        (sand(), 1.0),
        (clay(), 4.0 / 7.0),
        (with_k0(sand(), 0.45), 0.45),
        (with_k0(original(), 0.7), 0.7),
    ] {
        let data = cube(soil);
        let (ls, ks, r) = constants(soil);
        let eta = 3.0 * (1.0 - k0) / (1.0 + 2.0 * k0);
        let (side, axial) = (1.0 - eta / 3.0, 1.0 + 2.0 * eta / 3.0);
        for n in [1, 7, 50] {
            let mut state = initial(soil, 100.0 * side, 100.0 * axial, 1.0);
            let mut follow = |from: f64, to: f64, exact: &dyn Fn(f64) -> (f64, f64)| {
                for i in 1..=n {
                    let v = from + (to - from) * i as f64 / n as f64;
                    let mp = evaluate(&data, [0.0, 0.0, -v, 0.0, 0.0, 0.0], &state);
                    let (p, q) = exact(v);
                    close(-mp.stress[0], p - q / 3.0, 1e-8);
                    close(-mp.stress[2], p + 2.0 * q / 3.0, 1e-8);
                    state = mp.state;
                }
            };
            // to four times the pressure, back to three quarters of that, and on
            let v1 = ls * 4f64.ln();
            let v2 = v1 - ks * (4.0f64 / 3.0).ln();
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
fn paths(mut f: impl FnMut(CasmParameters, &GlobalData, &[f64], [f64; 6])) {
    for clay in soils() {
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
    let mut count = [0; 4]; // elastic, contracting, dilating, at the tip
    paths(|soil, data, state, strain| {
        let mp = evaluate(data, strain, state);
        let (ls, ks, r) = constants(soil);
        let ((p0, _), (p, q)) = (invariants(state), invariants(&mp.stress));
        let (pc0, pc) = (state[PC], mp.state[PC]);
        assert!(p > 0.0 && pc > 0.0);
        let f = (q / p / soil.m).powf(soil.n) + (p / pc).ln() / soil.r.ln();
        let elastic = pc == pc0;
        assert!(f <= 1e-9, "outside: {f:e}");
        assert!(elastic || f.abs() < 1e-9, "{f:e}");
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
        let plastic: [f64; 6] = std::array::from_fn(|i| {
            let normal = i < 3;
            let dev = |s: &[f64], p: f64| s[i] + if normal { p } else { 0.0 };
            let e = if normal { de[i] + v / 3.0 } else { 0.5 * de[i] };
            e - (dev(&mp.stress, p) - dev(state, p0)) / (2.0 * g)
        });
        let square: f64 = (0..6)
            .map(|i| plastic[i] * plastic[i] * if i < 3 { 1.0 } else { 2.0 })
            .sum();
        let shear = (2.0 / 3.0 * square).sqrt();
        let kind = if elastic {
            assert!(shear < 1e-6 * size, "{shear:e}");
            0
        } else if q < 1e-9 * p {
            // any shear strain up to that of the flow
            assert!(
                shear * dilatancy(soil, 0.0) <= vp * (1.0 + 1e-9),
                "{shear:e} {vp:e}"
            );
            3
        } else {
            let eta = q / p;
            assert!((vp - dilatancy(soil, eta) * shear).abs() < 1e-6 * size.max(shear));
            for i in 0..6 {
                let s = mp.stress[i] + if i < 3 { p } else { 0.0 };
                assert!((plastic[i] - 1.5 * shear * s / q).abs() < 1e-6 * size);
            }
            1 + usize::from(vp < 0.0)
        };
        count[kind] += 1;
    });
    eprintln!("{count:?}");
    assert!(count.iter().all(|&n| n > 100), "{count:?}");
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
        // elastic, on the yield surface, or at its tip, where the tangent has some shear stiffness on purpose
        let part = |m: &MaterialPoint| {
            let (p, q) = invariants(&m.stress);
            (m.state[PC] != state[PC], q < 1e-9 * p)
        };
        let here = part(&mp);
        // twice the shear stiffness that is there
        let tip = if here == (true, true) {
            2.0 * mp.tangent[3][3] / size
        } else {
            0.0
        };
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
            same &= [&a, &b].iter().all(|m| part(m) == here);
            for i in 0..6 {
                let d = (a.stress[i] - b.stress[i]) / (2.0 * h);
                err = err.max(((d - mp.tangent[i][j]).abs() / size - 1.001 * tip).max(0.0));
            }
        }
        match same {
            true => worst = worst.max(err),
            false => skipped += 1, // changes within the difference
        }
    });
    eprintln!("worst {worst:.1e}, {skipped} skipped");
    assert!(worst < 1e-5 && skipped < 20, "{worst:e} {skipped}");
}

// ------------------------------------------------------------------ elements ---

fn elements() -> [Solid; 6] {
    let e = |s| Solid::new(s, Casm);
    [
        e(Shape::Q4),
        e(Shape::Q8).reduced().unwrap(),
        e(Shape::Q8).axisymmetric().unwrap().reduced().unwrap(),
        e(Shape::H8),
        e(Shape::T10),
        e(Shape::H20).reduced().unwrap(),
    ]
}
fn start(data: &mut GlobalData, e: &Solid, clay: CasmParameters) {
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
    // not the flow rule of Rowe: some points then reach the tip, where the tangent is not exact on purpose
    let soil = clay();
    for element in elements() {
        let (mut data, plugins, name) = model(element.clone(), [2, 1, 1], 0.03, soil);
        start(&mut data, &element, soil);
        let pc = 1.05 * soil.yield_size(260.0 / 3.0, 20.0);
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

#[test]
fn bad_parameters_are_rejected() {
    let element = Solid::new(Shape::H8, Casm);
    let (mut data, plugins, _) = model(element.clone(), [1; 3], 0.0, clay());
    let s = clay();
    type P = CasmParameters;
    for bad in [
        P { m: 0.0, ..s },
        P { m: 3.0, ..rowe() },
        P { kappa: 0.0, ..s },
        P { kappa: 0.2, ..s },
        P {
            void_ratio: 0.0,
            ..s
        },
        P { poisson: 0.5, ..s },
        P { n: 0.9, ..s },
        P { n: f64::NAN, ..s },
        P { r: 1.0, ..s },
        P {
            flow: CasmFlow::General(0.0),
            ..s
        },
    ] {
        assert!(bad.apply(&mut data, 0..1).is_err(), "{bad:?}");
    }
    // K0 of the critical state is 0.4
    for (k0, valid) in [(1.0, false), (0.39, false), (0.41, true), (0.9, true)] {
        assert_eq!(with_k0(s, k0).apply(&mut data, 0..1).is_ok(), valid, "{k0}");
    }
    s.apply(&mut data, 0..1).unwrap();
    // without an initial stress
    let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
    assert!(r.iter().any(|r| !r.is_finite()));
    let mut set = |p: f64, ocr| {
        let s = [-p, -p, -p, 0.0, 0.0, 0.0];
        clay().set_initial_stress(&mut data, &element, 0..1, ocr, |_| s)
    };
    assert!(set(0.0, 1.0).is_err());
    assert!(set(-5.0, 1.0).is_err());
    assert!(set(5.0, 0.9).is_err());
    assert!(set(5.0, 1.0).is_ok());
    let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
    assert!(r.iter().all(|r| r.is_finite()));
    // normally consolidated, and at the critical state with and without shear stress
    close(s.ocr_for_state(s.reference_state(), 50.0, 0.0), 1.0, 1e-12);
    close(s.ocr_for_state(0.0, 50.0, 0.0), 2.7, 1e-12);
    close(s.ocr_for_state(0.0, 50.0, 50.0), 1.0, 1e-12);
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
        for clay in soils() {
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
