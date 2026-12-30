//! Hardening soil: triaxial and oedometer tests on a point against closed forms, the
//! tangent, elements, initial stress, GPU.
#![allow(clippy::needless_range_loop)]

use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{FiniteHardeningSoil, HardeningSoil, HardeningSoilParameters, PullBack};
use prisma::newton::Criterion;
use prisma::statics::{Statics, StaticsOptions, solve_ilu_gmres};
use prisma::*;

const STATE: usize = 14;
const GAMMA: usize = 12;
const PP: usize = 13;

/// kPa and degrees
fn sand() -> HardeningSoilParameters {
    HardeningSoilParameters::new(1.0, 35.0, 5.0, 30e3)
}
fn clay() -> HardeningSoilParameters {
    HardeningSoilParameters {
        power: 1.0,
        eoed: 4e3,
        eur: 20e3,
        ..HardeningSoilParameters::new(10.0, 25.0, 0.0, 5e3)
    }
}
fn footing_soil() -> HardeningSoilParameters {
    HardeningSoilParameters::new(10.0, 20.0, 10.0, 15e3)
}
fn soils() -> [HardeningSoilParameters; 3] {
    [sand(), clay(), footing_soil()]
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
    soil: HardeningSoilParameters,
) -> (GlobalData, PluginManager, String) {
    let shape = element.shape();
    let name = ElementKernel::name(&element).to_string();
    let (mut coords, conn) = mesh_gen::box_mesh(shape, n, [1.0; 3]);
    (coords.iter_mut().enumerate()).for_each(|(i, x)| *x += distort * rnd(i));
    let mut data = GlobalData::new(shape.dim(), shape.dim(), coords).unwrap();
    let commit = format!("{name}_commit");
    let elems = (data.add_block("soil", shape.num_nodes(), &conn, &[&name, &commit])).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element)).unwrap();
    plugins.setup(&mut data).unwrap();
    soil.apply(&mut data, elems).unwrap();
    (data, plugins, name)
}
fn cube(soil: HardeningSoilParameters) -> GlobalData {
    model(Solid::new(Shape::H8, HardeningSoil), [1; 3], 0.0, soil).0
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
    HardeningSoil.cpu().unwrap().evaluate(data, &mut mp);
    mp
}
/// History of soil under the pressures `side` (x, y) and `axial` (z).
fn initial(soil: HardeningSoilParameters, side: f64, axial: f64, ocr: f64) -> Vec<f64> {
    let element = Solid::new(Shape::H8, HardeningSoil);
    let (mut data, _, name) = model(element.clone(), [1; 3], 0.0, soil);
    let s = [-side, -side, -axial, 0.0, 0.0, 0.0];
    (soil.set_initial_stress(&mut data, &element, 0..1, ocr, |_| s)).unwrap();
    data.field(&format!("{name}_state_old")).unwrap().entity(0)[..STATE].to_vec()
}
/// Principal pressures, the smallest first, by the trigonometric formula.
fn pressures(v: &[f64]) -> [f64; 3] {
    let m = (v[0] + v[1] + v[2]) / 3.0;
    let (a, b, c, d, e, f) = (v[0] - m, v[1] - m, v[2] - m, v[3], v[4], v[5]);
    let p = ((a * a + b * b + c * c + 2.0 * (d * d + e * e + f * f)) / 6.0).sqrt();
    let det = a * (b * c - e * e) - d * (d * c - e * f) + f * (d * e - b * f);
    let r = if p > 0.0 {
        det / (2.0 * p.powi(3))
    } else {
        0.0
    };
    let angle = r.clamp(-1.0, 1.0).acos() / 3.0;
    let third = 2.0 * std::f64::consts::FRAC_PI_3;
    [0.0, -third, third].map(|t| -(m + 2.0 * p * (angle + t).cos()))
}

struct Constants {
    a: f64,
    n: f64,
    ei: f64,
    pref: f64,
    alpha: f64,
    h: f64,
}
/// Written down again from the documentation, apart from the cap.
fn constants(p: HardeningSoilParameters) -> Constants {
    let phi = p.friction_angle.to_radians();
    let a = p.cohesion / phi.tan();
    let (alpha, h) = p.cap().unwrap();
    Constants {
        a,
        n: 2.0 * phi.sin() / (1.0 - phi.sin()),
        ei: 2.0 * p.e50 / (2.0 - p.failure_ratio),
        pref: p.reference_pressure + a,
        alpha,
        h,
    }
}
/// Plastic shear strain for which the pressures are on the cone, and the size of the cap
/// through them.
fn surfaces(p: HardeningSoilParameters, x: [f64; 3]) -> (f64, f64, f64) {
    let c = constants(p);
    let x = x.map(|x| x + c.a);
    let q = x[2] - x[0];
    let (qf, h) = (c.n * x[0], (x[0] / c.pref).powf(p.power));
    let gamma = 2.0 * q / h * (1.0 / c.ei / (1.0 - p.failure_ratio * q / qf) - 1.0 / p.eur);
    let m = (x[0] + x[1] + x[2]) / 3.0;
    let j = x.iter().map(|x| (x - m).powi(2)).sum::<f64>();
    let cap = (1.5 * j / c.alpha.powi(2) + m * m).sqrt() - c.a;
    (gamma, cap, q / qf)
}

/// Side strain that keeps the side pressure at `p`, for the axial strain `z`.
fn at_side_pressure(data: &GlobalData, state: &[f64], z: f64, p: f64) -> MaterialPoint {
    let (mut lo, mut hi) = (state[6] - 0.1, state[6] + 0.1);
    for _ in 0..100 {
        let side = 0.5 * (lo + hi);
        let mp = evaluate(data, [side, side, z, 0.0, 0.0, 0.0], state);
        if mp.stress[0] > -p {
            hi = side
        } else {
            lo = side
        }
    }
    evaluate(data, [lo, lo, z, 0.0, 0.0, 0.0], state)
}

// ---------------------------------------------------------------- laboratory ---

/// Drained triaxial compression of soil that was compressed strongly before, so that the cap
/// plays no part, against the hyperbola of Kondner and Duncan-Chang. Also for a cell
/// pressure other than the reference pressure.
#[test]
fn triaxial_test_follows_the_hyperbola() {
    // The plastic volume of the cone changes the axial strain; without dilation it is zero.
    for soil in soils() {
        let soil = HardeningSoilParameters {
            dilation_angle: 0.0,
            ..soil
        };
        let data = cube(soil);
        let c = constants(soil);
        for p in [100.0, 30.0, 400.0] {
            let e = ((p + c.a) / c.pref).powf(soil.power);
            let qf = c.n * (p + c.a);
            let qa = qf / soil.failure_ratio;
            // ocr only to move the cap away: isotropic, so gamma has to be reset
            let mut state = initial(soil, p, p, 50.0);
            state[GAMMA] = 0.0;
            let failure = qf / (c.ei * e) / (1.0 - soil.failure_ratio);
            let steps = 100;
            let mut last = 0.0;
            for i in 1..=steps {
                let z = -1.3 * failure * i as f64 / steps as f64;
                let mp = at_side_pressure(&data, &state, z, p);
                close(mp.stress[0], -p, 1e-9);
                let q = mp.stress[0] - mp.stress[2];
                // strain z = q / Ei / (1 - q / qa) solved for q
                let hyperbola = -z / (1.0 / (c.ei * e) - z / qa);
                close(q, hyperbola.min(qf), 1e-6);
                last = q;
                state = mp.state;
            }
            close(last, qf, 1e-6);
            // the strength is that of Mohr and Coulomb
            let phi = soil.friction_angle.to_radians();
            let (n, t) = ((1.0 + phi.sin()) / (1.0 - phi.sin()), soil.cohesion);
            close(p + last, n * p + 2.0 * t * n.sqrt(), 1e-6);
        }
        // the definition of E50
        let q50 = 0.5 * c.n * c.pref;
        let strain = q50 / c.ei / (1.0 - 0.5 * soil.failure_ratio);
        close(q50 / strain, soil.e50, 1e-12);
    }
}

/// Dilation at failure is given by `psi`; before it is less.
#[test]
fn dilation_grows_to_its_final_value() {
    let soil = sand();
    let data = cube(soil);
    let p = 100.0;
    let mut state = initial(soil, p, p, 50.0);
    state[GAMMA] = 0.0;
    let mut ratios = Vec::new();
    for i in 1..=60 {
        let z = -1e-3 * i as f64;
        let mp = at_side_pressure(&data, &state, z, p);
        let volume = 2.0 * (mp.strain[0] - state[6]) + mp.strain[2] - state[8];
        ratios.push(volume / (mp.state[GAMMA] - state[GAMMA]));
        state = mp.state;
    }
    assert!(
        ratios[0] < 0.0 && ratios.is_sorted_by(|a, b| *b > a - 1e-6),
        "{ratios:?}"
    );
    close(ratios[59], soil.dilation_angle.to_radians().sin(), 1e-6);
}

/// Normally consolidated soil in the oedometer has the stiffness and the side pressure that
/// were asked for. The parameters of the cap come from rates; this follows the path.
#[test]
fn oedometer_test_gives_eoed_and_k0() {
    for soil in soils() {
        let data = cube(soil);
        let pref = soil.reference_pressure;
        let mut state = initial(soil, soil.k0_nc * pref, pref, 1.0);
        let dz = -0.001 * pref / soil.eoed;
        for i in 1..=10 {
            let mp = evaluate(&data, [0.0, 0.0, dz * i as f64, 0.0, 0.0, 0.0], &state);
            let (side, axial) = (mp.stress[0] - state[0], mp.stress[2] - state[2]);
            close(axial / dz, soil.eoed, 0.01);
            close(side / axial, soil.k0_nc, 0.01);
            assert!(mp.state[PP] > state[PP] && mp.state[GAMMA] >= state[GAMMA]);
            state = mp.state;
        }
        // the stiffness grows with the pressure
        let c = constants(soil);
        while state[2] > -4.0 * pref {
            let z = state[8] + 5.0 * dz;
            state = evaluate(&data, [0.0, 0.0, z, 0.0, 0.0, 0.0], &state).state;
        }
        let mp = evaluate(&data, [0.0, 0.0, state[8] + dz, 0.0, 0.0, 0.0], &state);
        let e = (mp.stress[2] - state[2]) / dz;
        close(
            e,
            soil.eoed * ((4.0 * pref + c.a) / c.pref).powf(soil.power),
            0.05,
        );
        close(mp.stress[0] / mp.stress[2], soil.k0_nc, 0.05);
        // unloading is elastic, with the stiffness for the smallest pressure
        let up = evaluate(&data, [0.0, 0.0, state[8] - dz, 0.0, 0.0, 0.0], &state);
        let e = soil.eur * ((-state[0] + c.a) / c.pref).powf(soil.power);
        let nu = soil.poisson_ur;
        let expected = e * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
        close((up.stress[2] - state[2]) / -dz, expected, 1e-9);
        assert_eq!(up.state[GAMMA], state[GAMMA]);
        close(up.state[PP], state[PP], 1e-12);
    }
}

/// Unloading and reloading in the triaxial test returns to the hyperbola.
#[test]
fn unloading_is_elastic() {
    let soil = footing_soil();
    let data = cube(soil);
    let mut state = initial(soil, 50.0, 50.0, 1.0);
    for i in 1..=20 {
        state = at_side_pressure(&data, &state, -5e-4 * i as f64, 50.0).state;
    }
    let up = at_side_pressure(&data, &state, -9.8e-3, 50.0);
    let c = constants(soil);
    let e = soil.eur * ((50.0 + c.a) / c.pref).powf(soil.power);
    close((up.stress[2] - state[2]) / 2e-4, e, 1e-6);
    let down = at_side_pressure(&data, &up.state, -0.01, 50.0);
    close(down.stress[2], state[2], 1e-9);
}

// ------------------------------------------------------------- stress update ---

/// Random states and random steps from them, of all sizes. `f(soil, data, state, strain)`.
fn paths(mut f: impl FnMut(HardeningSoilParameters, &GlobalData, &[f64], [f64; 6])) {
    for soil in soils() {
        let data = cube(soil);
        for i in 0..1500 {
            let p = 100.0 * 10f64.powf(rnd(7 * i));
            let k = soil.k0_nc + (1.0 - soil.k0_nc) * 0.5 * (1.0 + rnd(7 * i + 1));
            let mut state = initial_fast(soil, k * p, p, 1.0 + (1.0 + rnd(7 * i + 2)));
            for step in 0..3 {
                let seed = 100_000 + 40 * i + 10 * step;
                let size = 10f64.powf(-3.5 + 1.5 * rnd(seed + 9));
                let volume = 0.5 * rnd(seed + 8) - 0.3;
                let strain: [f64; 6] = std::array::from_fn(|c| {
                    state[6 + c] + size * (rnd(seed + c) + if c < 3 { volume } else { 0.0 })
                });
                f(soil, &data, &state, strain);
                state = evaluate(&data, strain, &state).state;
            }
        }
    }
}
/// As [`initial`], without a model.
fn initial_fast(soil: HardeningSoilParameters, side: f64, axial: f64, ocr: f64) -> Vec<f64> {
    let now = surfaces(soil, [side, side, axial]);
    let past = surfaces(
        soil,
        [
            soil.k0_nc * axial * ocr,
            soil.k0_nc * axial * ocr,
            axial * ocr,
        ],
    );
    let mut s = vec![0.0; STATE];
    s[..3].copy_from_slice(&[-side, -side, -axial]);
    s[GAMMA] = now.0.max(past.0);
    s[PP] = now.1.max(past.1);
    let expected = if soil == sand() && ocr < 1.02 {
        initial(soil, side, axial, ocr)
    } else {
        s.clone()
    };
    assert!(rel_err(&s, &expected) < 1e-9);
    s
}

/// The conditions that define the solution, without reference to how it was found.
#[test]
fn update_satisfies_the_yield_conditions() {
    let (mut cone, mut cap, mut both, mut failure, mut apex, mut elastic) = (0, 0, 0, 0, 0, 0);
    paths(|soil, data, state, strain| {
        let mp = evaluate(data, strain, state);
        let c = constants(soil);
        let x = pressures(&mp.stress);
        let (dg, dp) = (mp.state[GAMMA] - state[GAMMA], mp.state[PP] - state[PP]);
        assert!(dg >= 0.0 && dp >= -1e-9 * c.pref);
        if x[2] + c.a < 1e-6 * c.pref {
            apex += 1;
            return;
        }
        let (gamma, size, mobilised) = surfaces(soil, x);
        assert!(mobilised < 1.0 + 1e-6, "{mobilised}");
        assert!(
            size - mp.state[PP] < 1e-6 * (size + c.a),
            "{size} {:?}",
            mp.state
        );
        let failed = mobilised > 1.0 - 1e-6;
        assert!(failed || gamma - mp.state[GAMMA] < 1e-6 * gamma + 1e-10);
        // consistency
        let (s, v) = (dg > 1e-12, dp > 1e-6 * c.pref);
        if s {
            assert!(failed || (gamma - mp.state[GAMMA]).abs() < 1e-6 * gamma + 1e-10);
        }
        if v {
            close(size + c.a, mp.state[PP] + c.a, 1e-7);
        }
        failure += usize::from(failed);
        cone += usize::from(s && !v);
        cap += usize::from(v && !s);
        both += usize::from(s && v);
        elastic += usize::from(!s && !v);
        // volume: elastic, cone and cap together make up the strain
        let start = pressures(state)[0] + c.a;
        let e = soil.eur * (start / c.pref).max(0.01).powf(soil.power);
        let bulk = e / (3.0 * (1.0 - 2.0 * soil.poisson_ur));
        let trace = |v: &[f64]| v[0] + v[1] + v[2];
        let volume = -(trace(&strain) - trace(&state[6..]));
        let recovered = -(trace(&mp.stress) - trace(state)) / (3.0 * bulk);
        // closed form of the hardening law, integrated numerically
        let (z0, z1) = (state[PP] + c.a, mp.state[PP] + c.a);
        let n = 200;
        let cap_volume: f64 = (0..n)
            .map(|i| {
                let z = z0 + (z1 - z0) * (i as f64 + 0.5) / n as f64;
                (z1 - z0) / n as f64 / (c.h * (z / c.pref).powf(soil.power))
            })
            .sum();
        let cone_volume = -(volume - recovered - cap_volume);
        let sin_psi = soil.dilation_angle.to_radians().sin();
        let tol = 1e-3 * cap_volume + 1e-7 * max_abs(&strain) + 1e-12;
        assert!(
            cone_volume >= -tol && cone_volume <= sin_psi * dg + tol,
            "{cone_volume:e}"
        );
    });
    eprintln!("cone {cone} cap {cap} both {both} elastic {elastic} failure {failure} apex {apex}");
    assert!(
        [cone, cap, both, elastic, failure, apex]
            .iter()
            .all(|&n| n > 50)
    );
}

/// Against central differences. Where a step of the difference crosses between two parts of
/// the yield surface the derivative does not exist, so few may be off.
#[test]
fn tangent_is_the_derivative_of_the_stress() {
    let mut errors = Vec::new();
    paths(|soil, data, state, strain| {
        let mp = evaluate(data, strain, state);
        let d: Vec<f64> = (0..6).map(|c| strain[c] - state[6 + c]).collect();
        let h = 1e-6 * max_abs(&d);
        let mut error = 0.0f64;
        for j in 0..6 {
            let [p, m] = [1.0, -1.0].map(|s| {
                let mut e = strain;
                e[j] += s * h;
                evaluate(data, e, state).stress
            });
            for i in 0..6 {
                let fd = (p[i] - m[i]) / (2.0 * h);
                error = error.max((fd - mp.tangent[i][j]).abs());
            }
        }
        let c = constants(soil);
        let start = (pressures(state)[0] + c.a) / c.pref;
        errors.push(error / (soil.eur * start.max(0.01).powf(soil.power)));
    });
    errors.sort_by(f64::total_cmp);
    let off = errors.iter().filter(|e| **e > 1e-4).count();
    eprintln!(
        "{} states, median {:.1e}, {off} off",
        errors.len(),
        errors[errors.len() / 2]
    );
    assert!(
        errors[errors.len() / 2] < 1e-7 && off * 200 < errors.len(),
        "{off}"
    );
}

/// No jumps between the parts of the yield surface, for one long curved path of the strain.
#[test]
fn stress_is_continuous() {
    for soil in soils() {
        let data = cube(soil);
        let state = initial(soil, 50.0, 80.0, 1.2);
        let e = soil.eur * 2.0;
        let strain = |i: usize| {
            let t = 40.0 * i as f64 / 100_000.0;
            [t.sin(), (1.3 * t).cos(), (0.7 * t).sin(), 0.0, 0.0, 0.0].map(|e| 5e-3 * e)
        };
        let mut last = evaluate(&data, strain(0), &state);
        for i in 1..=100_000 {
            let mp = evaluate(&data, strain(i), &state);
            let step = (0..3)
                .map(|k| (mp.strain[k] - last.strain[k]).abs())
                .fold(0.0, f64::max);
            let jump = (0..3)
                .map(|k| (mp.stress[k] - last.stress[k]).abs())
                .fold(0.0, f64::max);
            assert!(jump < 10.0 * e * step, "{i}: {jump}");
            last = mp;
        }
    }
}

/// The error of an increment falls with its size: `Eur` and the dilatancy are those of its
/// start.
#[test]
fn update_converges_with_the_increments() {
    let soil = sand();
    let data = cube(soil);
    let end = [2e-3, -1e-3, -6e-3, 3e-3, 0.0, 0.0];
    let run = |n: usize| {
        let mut state = initial(soil, 50.0, 100.0, 1.0);
        for i in 1..=n {
            state = evaluate(&data, end.map(|e| e * i as f64 / n as f64), &state).state;
        }
        state[..6].to_vec()
    };
    let exact = run(20_000);
    let errors = [10, 20, 40, 80].map(|n| rel_err(&run(n), &exact));
    eprintln!("{errors:.5?}");
    assert!(
        errors[3] < 0.02 && errors.windows(2).all(|e| e[1] < 0.65 * e[0]),
        "{errors:?}"
    );
}

// --------------------------------------------------------------- in elements ---

fn updated(shape: Shape) -> Solid {
    Solid::with_kinematics(shape, UpdatedLagrangian, FiniteHardeningSoil).unwrap()
}
fn total(shape: Shape) -> Solid {
    Solid::with_kinematics(shape, TotalLagrangian, PullBack(FiniteHardeningSoil)).unwrap()
}
fn elements() -> [Solid; 8] {
    let solid = |shape| Solid::new(shape, HardeningSoil);
    [
        solid(Shape::H8),
        solid(Shape::H8).reduced().unwrap(),
        solid(Shape::T10),
        solid(Shape::Q8).reduced().unwrap(),
        solid(Shape::Q8).reduced().unwrap().axisymmetric().unwrap(),
        updated(Shape::H8),
        updated(Shape::Q8).reduced().unwrap(),
        total(Shape::Q8).reduced().unwrap(),
    ]
}
/// Isotropic, so that nothing depends on the orientation of the element.
fn start(data: &mut GlobalData, e: &Solid, soil: HardeningSoilParameters) {
    let all = 0..data.num_elements();
    (soil.set_initial_stress(data, e, all, 1.2, |_| [-60.0, -60.0, -60.0, 0.0, 0.0, 0.0])).unwrap();
}
fn deform(data: &mut GlobalData, scale: f64, seed: usize) {
    let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
    (u.iter_mut().enumerate()).for_each(|(i, u)| *u += scale * rnd(i + seed));
}

#[test]
fn stiffness_is_consistent() {
    for element in elements() {
        let (mut data, plugins, name) = model(element.clone(), [2, 1, 1], 0.03, sand());
        if name.contains("_ax_") {
            data.field_mut(names::COORDS)
                .unwrap()
                .data
                .iter_mut()
                .step_by(2)
                .for_each(|x| *x += 0.5);
        }
        start(&mut data, &element, sand());
        for seed in [1, 500] {
            deform(&mut data, 5e-4, seed);
            let (k, _) = cpu::assemble(&mut data, &plugins).unwrap();
            let h = 1e-9;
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
        let g = &data.field("plastic_shear_strain").unwrap().data;
        assert!(g.iter().any(|&g| g > 1e-5), "{name} does not yield");
    }
}

/// Own weight in equilibrium with the stress of a slope-free ground leaves it at rest, and
/// the positions of the points are right.
#[test]
fn initial_stress_is_in_equilibrium_with_the_weight() {
    let soil = sand();
    let axisymmetric = |e: &Solid| ElementKernel::name(e).contains("_ax_");
    for element in elements().into_iter().filter(|e| !axisymmetric(e)) {
        let shape = element.shape();
        let (dim, up) = (shape.dim(), shape.dim() - 1);
        let (mut data, plugins, name) = model(element.clone(), [2, 2, 2], 0.0, soil);
        let all = 0..data.num_elements();
        let weight = 18.0;
        soil.set_initial_stress(&mut data, &element, all, 1.0, |x| {
            let v = weight * (x[up] - 1.0);
            let mut s = [soil.k0_nc * v; 6];
            s[up] = v;
            s[3..].fill(0.0);
            s
        })
        .unwrap();
        let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
        // forces at the base carry the weight; free nodes above get theirs from the ground
        let total: f64 = (0..data.num_nodes())
            .filter(|&n| data.coords().get(n, up) > 1e-9)
            .map(|n| r[data.dof(n, up)])
            .sum();
        let base: f64 = (0..data.num_nodes())
            .filter(|&n| data.coords().get(n, up) <= 1e-9)
            .map(|n| r[data.dof(n, up)])
            .sum();
        assert!((total + base).abs() < 1e-10 * weight, "{name}");
        // the pressure at the base less the part of the lowest nodes' own weight
        assert!(base > 0.7 * weight && base < weight, "{name}: {base}");
        let points = element.integration_points(&data, 0);
        assert!(
            points
                .iter()
                .all(|x| x[..dim].iter().all(|x| *x > 0.0 && *x < 0.5))
        );
        // nothing yields: a second evaluation changes no history
        let g = data
            .field(&format!("{name}_state_old"))
            .unwrap()
            .data
            .clone();
        commit(&mut data, &plugins);
        let h = &data.field(&format!("{name}_state_old")).unwrap().data;
        assert!(rel_err(h, &g) < 1e-10, "{name}");
    }
}

#[test]
fn bad_parameters_are_rejected() {
    let element = Solid::new(Shape::H8, HardeningSoil);
    let (mut data, plugins, _) = model(element.clone(), [1; 3], 0.0, sand());
    let s = sand();
    for bad in [
        HardeningSoilParameters {
            cohesion: -1.0,
            ..s
        },
        HardeningSoilParameters {
            friction_angle: 0.0,
            ..s
        },
        HardeningSoilParameters {
            friction_angle: f64::NAN,
            ..s
        },
        HardeningSoilParameters {
            dilation_angle: 36.0,
            ..s
        },
        HardeningSoilParameters { e50: 0.0, ..s },
        HardeningSoilParameters { eur: 40e3, ..s },
        HardeningSoilParameters {
            poisson_ur: 0.5,
            ..s
        },
        HardeningSoilParameters { power: 1.1, ..s },
        HardeningSoilParameters {
            failure_ratio: 1.0,
            ..s
        },
        HardeningSoilParameters { k0_nc: 0.2, ..s }, // beyond failure
        HardeningSoilParameters { eoed: 200e3, ..s }, // stiffer than elastic
    ] {
        assert!(bad.apply(&mut data, 0..1).is_err(), "{bad:?}");
    }
    let mut set =
        |s: [f64; 6], ocr| sand().set_initial_stress(&mut data, &element, 0..1, ocr, |_| s);
    assert!(set([-10.0, -10.0, -100.0, 0.0, 0.0, 0.0], 1.0).is_err());
    assert!(set([5.0, 5.0, 5.0, 0.0, 0.0, 0.0], 1.0).is_err());
    assert!(set([-50.0, -50.0, -100.0, 0.0, 0.0, 0.0], 0.9).is_err());
    assert!(set([-50.0, -50.0, -100.0, 0.0, 0.0, 0.0], 1.0).is_ok());
    data.field_mut("hardening_soil").unwrap().fill(0.0);
    let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
    assert!(r.iter().any(|r| !r.is_finite()));
}

/// Compressing a block between rough plates. The load approaches its limit.
#[test]
fn newton_converges_quadratically() {
    let soil = footing_soil();
    let element = Solid::new(Shape::Q8, HardeningSoil).reduced().unwrap();
    let (mut data, plugins, _) = model(element, [6, 6, 0], 0.0, soil);
    let mut stresses = Vec::new();
    for step in 1..=10 {
        let mut bc = Vec::new();
        for n in 0..data.num_nodes() {
            let y = data.coords().get(n, 1);
            if y == 0.0 || y == 1.0 {
                bc.push((data.dof(n, 0), 0.0));
                bc.push((data.dof(n, 1), -2e-3 * step as f64 * y));
            }
        }
        let options = StaticsOptions {
            criterion: Criterion::Residual,
            ..Default::default()
        };
        let stats = Statics::new(&mut data, &plugins, &bc)
            .linear_solver(&mut solve_ilu_gmres)
            .solve(&options)
            .unwrap();
        commit(&mut data, &plugins);
        let r = &stats.newton.residuals;
        eprintln!("step {step}: {r:.1?}");
        assert!(!stats.line_search && r.len() <= 12, "step {step}: {r:?}");
        let s = &data.field("stress").unwrap().data;
        stresses.push(s.chunks(6).map(|s| s[1]).sum::<f64>() / 36.0);
    }
    let last = stresses[9] - stresses[8];
    assert!(last < 0.0 && last / stresses[0] < 0.5, "{stresses:?}");
}

// ----------------------------------------------------------- large deformation ---

/// Displacement for a deformation gradient (rows), added to nothing.
fn set_gradient(data: &mut GlobalData, f: [[f64; 3]; 3]) {
    let dim = data.ndof_per_node;
    for n in 0..data.num_nodes() {
        let x: Vec<f64> = (0..dim).map(|c| data.coords().get(n, c)).collect();
        for i in 0..dim {
            let y: f64 = (0..dim).map(|j| f[i][j] * x[j]).sum();
            let d = data.dof(n, i);
            data.field_mut(names::DISPLACEMENT).unwrap().data[d] = y - x[i];
        }
    }
}
fn stress(data: &GlobalData) -> Vec<f64> {
    data.field("stress").unwrap().entity(0).to_vec()
}
fn block(
    element: Solid,
    soil: HardeningSoilParameters,
    s: [f64; 6],
) -> (GlobalData, PluginManager) {
    let (mut data, plugins, _) = model(element.clone(), [1; 3], 0.0, soil);
    (soil.set_initial_stress(&mut data, &element, 0..1, 1.0, |_| s)).unwrap();
    (data, plugins)
}

/// For small strain the finite strain law is the other one, up to the strain and to the ratio of
/// initial stress to stiffness: volume and rotation change the stress that is there already.
#[test]
fn finite_strain_agrees_for_small_strain() {
    for soil in soils() {
        let k = soil.k0_nc;
        let s = [-80.0 * k, -80.0, -80.0 * k, 0.0, 0.0, 0.0];
        let mut errors = Vec::new();
        for scale in [1e-3, 1e-4, 1e-5] {
            let run = |element: Solid| {
                let (mut data, plugins) = block(element, soil, s);
                for i in 1..=5 {
                    let e = scale * i as f64;
                    let f = [
                        [1.0 + 0.4 * e, 0.3 * e, 0.0],
                        [0.5 * e, 1.0 - 1.5 * e, 0.0],
                        [0.0, 0.0, 1.0],
                    ];
                    set_gradient(&mut data, f);
                    cpu::assemble(&mut data, &plugins).unwrap();
                    commit(&mut data, &plugins);
                }
                stress(&data)
                    .iter()
                    .zip(s)
                    .map(|(a, b)| a - b)
                    .collect::<Vec<_>>()
            };
            let small = run(Solid::new(Shape::H8, HardeningSoil));
            errors.push(rel_err(&run(updated(Shape::H8)), &small));
        }
        eprintln!("{errors:?}");
        let limit = 80.0 / (soil.e50 * 0.5);
        assert!(errors[0] < 0.03 && errors[2] < limit, "{errors:?} {limit}");
    }
}

/// `K` against finite differences and both formulations against each other, for strains of
/// tens of percent in few increments, with rotation.
#[test]
fn large_deformation_is_consistent() {
    for soil in soils() {
        let mut results: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        for element in [updated(Shape::H8), total(Shape::H8)] {
            let (mut data, plugins, name) = model(element.clone(), [2, 1, 1], 0.05, soil);
            start(&mut data, &element, soil);
            for step in 1..=3 {
                let e = 0.12 * step as f64;
                let (s, c) = (2.0 * e).sin_cos();
                let (a, b) = (1.0 + 0.8 * e, 1.0 - e);
                set_gradient(
                    &mut data,
                    [
                        [c * a, -s * b, 0.2 * e],
                        [s * a, c * b, 0.0],
                        [0.0, 0.1 * e, 1.0],
                    ],
                );
                deform(&mut data, 0.02, 100 * step);
                let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
                let h = 1e-7;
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
                eprintln!("{name} {step}: {err:.1e}");
                assert!(err < 1e-5, "{name} {step}: {err:e}");
                results.push((k.values, r));
                commit(&mut data, &plugins);
            }
        }
        for i in 0..3 {
            let (u, t) = (&results[i], &results[3 + i]);
            assert!(rel_err(&t.0, &u.0) < 1e-9 && rel_err(&t.1, &u.1) < 1e-9);
        }
    }
}

/// A rotation turns the stress with it, whatever the increment, and nothing yields. Then the
/// material goes on as if it had not been turned.
#[test]
fn rotation_turns_the_stress() {
    let soil = sand();
    let s = [-50.0, -100.0, -55.0, 0.0, 0.0, 0.0];
    let turn = |s: &[f64], c: f64, n: f64| {
        // R s R^T about z
        let (a, b, t) = (s[0], s[1], s[3]);
        [
            c * c * a + n * n * b - 2.0 * c * n * t,
            n * n * a + c * c * b + 2.0 * c * n * t,
            s[2],
            c * n * (a - b) + (c * c - n * n) * t,
        ]
    };
    let stretch = [[1.02, 0.01, 0.0], [0.0, 0.97, 0.0], [0.0, 0.0, 1.0]];
    let (mut data, plugins) = block(updated(Shape::H8), soil, s);
    set_gradient(&mut data, stretch);
    cpu::assemble(&mut data, &plugins).unwrap();
    let straight = stress(&data);
    for increments in [1, 7] {
        let (mut data, plugins) = block(updated(Shape::H8), soil, s);
        let (n, c) = 1.1f64.sin_cos();
        for i in 1..=increments {
            let (n, c) = (1.1 * i as f64 / increments as f64).sin_cos();
            set_gradient(&mut data, [[c, -n, 0.0], [n, c, 0.0], [0.0, 0.0, 1.0]]);
            cpu::assemble(&mut data, &plugins).unwrap();
            assert!(rel_err(&stress(&data)[..4], &turn(&s, c, n)) < 1e-9);
            commit(&mut data, &plugins);
        }
        let f = |i: usize, j: usize| {
            let r = [[c, -n, 0.0], [n, c, 0.0], [0.0, 0.0, 1.0]];
            (0..3).map(|k| r[i][k] * stretch[k][j]).sum::<f64>()
        };
        set_gradient(&mut data, [0, 1, 2].map(|i| [0, 1, 2].map(|j| f(i, j))));
        cpu::assemble(&mut data, &plugins).unwrap();
        assert!(rel_err(&stress(&data)[..4], &turn(&straight, c, n)) < 1e-8);
    }
}

/// Triaxial test up to a third of the height: the true stress at failure is that of Mohr and
/// Coulomb, and the volume grows with the logarithmic plastic strain.
#[test]
fn triaxial_test_in_finite_strain() {
    for soil in soils() {
        let p = 100.0;
        let (mut data, plugins) = block(updated(Shape::H8), soil, [-p, -p, -p, 0.0, 0.0, 0.0]);
        let mut volumes = Vec::new();
        let n = 200;
        for i in 1..=n {
            let z = (-0.4 * i as f64 / n as f64).exp();
            // side stretch for a constant pressure
            let (mut lo, mut hi) = (0.8, 1.6);
            for _ in 0..60 {
                let side = 0.5 * (lo + hi);
                set_gradient(
                    &mut data,
                    [[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, z]],
                );
                cpu::assemble(&mut data, &plugins).unwrap();
                if stress(&data)[0] > -p {
                    hi = side
                } else {
                    lo = side
                }
            }
            commit(&mut data, &plugins);
            let gamma = data.field("plastic_shear_strain").unwrap().data[0];
            volumes.push((2.0 * lo.ln() + z.ln(), gamma));
        }
        let phi = soil.friction_angle.to_radians().sin();
        let m = (1.0 + phi) / (1.0 - phi);
        close(
            -stress(&data)[2],
            m * p + 2.0 * soil.cohesion * m.sqrt(),
            1e-6,
        );
        let (a, b) = (volumes[n - 20], volumes[n - 1]);
        let sin_psi = soil.dilation_angle.to_radians().sin();
        // the elastic volume changes a little, as it goes with the Kirchhoff stress
        let ratio = (b.0 - a.0) / (b.1 - a.1);
        assert!(
            (ratio - sin_psi).abs() < 2e-3 + 0.01 * sin_psi,
            "{ratio} {sin_psi}"
        );
    }
}

// --------------------------------------------------------------------- GPU ---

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
        for soil in soils() {
            for element in elements() {
                let (mut data, plugins, name) = model(element.clone(), [2, 2, 2], 0.0, soil);
                start(&mut data, &element, soil);
                let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, prec).unwrap();
                for (scale, seed) in [(1e-6, 7), (1e-3, 1), (1e-3, 500)] {
                    deform(&mut data, scale, seed);
                    asm.upload_field(&data, names::DISPLACEMENT).unwrap();
                    asm.assemble();
                    let (kc, rc) = cpu::assemble(&mut data, &plugins).unwrap();
                    let kg = asm.download_stiffness().unwrap().values;
                    // a point at the border of two parts of the yield surface may go either way
                    let d: f64 = kg.iter().zip(&kc.values).map(|(a, b)| (a - b).abs()).sum();
                    let k = d / kc.values.iter().map(|k| k.abs()).sum::<f64>();
                    let r = rel_err(&asm.download_residual().unwrap(), &rc);
                    eprintln!("{prec:?} {name} {scale}: K {k:.1e}  R {r:.1e}");
                    assert!(k < tol && r < tol, "{prec:?} {name}: K {k:e} R {r:e}");
                    asm.run_stage(COMMIT_STATE);
                    commit(&mut data, &plugins);
                }
                for f in [
                    "stress",
                    "plastic_shear_strain",
                    "preconsolidation_pressure",
                ] {
                    let mut g = data.clone();
                    asm.download_field(&mut g, f).unwrap();
                    let e = rel_err(&g.field(f).unwrap().data, &data.field(f).unwrap().data);
                    assert!(e < 10.0 * tol, "{prec:?} {name} {f}: {e:e}");
                }
            }
        }
    }
}

/// A wild iterate of Newton's method asks for the exponential of a huge number, for soil whose
/// stiffness is proportional to the stress. The loop in the shader must stay short then.
#[test]
fn gpu_returns_for_huge_strains() {
    let ctx = match GpuContext::new() {
        Ok(c) if c.supports_f64() => c,
        Ok(_) => return eprintln!("no f64 on this device"),
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    let soil = HardeningSoilParameters {
        power: 1.0,
        ..sand()
    };
    let element = Solid::new(Shape::Q8, HardeningSoil).reduced().unwrap();
    let (mut data, plugins, _) = model(element.clone(), [2, 2, 1], 0.0, soil);
    start(&mut data, &element, soil);
    let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, Precision::F64).unwrap();
    let begin = std::time::Instant::now();
    for scale in [1.0, 1e2, 1e4] {
        let x = data.coords().data.clone();
        let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
        (u.iter_mut().zip(&x)).for_each(|(u, x)| *u = -scale * x);
        asm.upload_field(&data, names::DISPLACEMENT).unwrap();
        asm.assemble();
        asm.download_residual().unwrap();
    }
    assert!(begin.elapsed().as_secs() < 20);
}
