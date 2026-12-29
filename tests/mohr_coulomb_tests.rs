//! Mohr-Coulomb plasticity with associated and nonassociated flow, in small and finite strain.
#![allow(clippy::needless_range_loop)]

use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{FiniteMohrCoulomb, MohrCoulomb, MohrCoulombParameters};
use prisma::newton::Criterion;
use prisma::statics::{Statics, StaticsOptions, solve_amg_gmres, solve_ilu_gmres};
use prisma::*;

/// kPa and degrees
const E: f64 = 50e3;
const NU: f64 = 0.3;
const SOIL: MohrCoulombParameters = MohrCoulombParameters {
    cohesion: 10.0,
    friction_angle: 30.0,
    dilation_angle: 10.0,
};
const ASSOCIATED: MohrCoulombParameters = MohrCoulombParameters {
    dilation_angle: 30.0,
    ..SOIL
};
const NO_DILATION: MohrCoulombParameters = MohrCoulombParameters {
    dilation_angle: 0.0,
    ..SOIL
};
const TRESCA: MohrCoulombParameters = MohrCoulombParameters {
    friction_angle: 0.0,
    dilation_angle: 0.0,
    ..SOIL
};
const COHESIONLESS: MohrCoulombParameters = MohrCoulombParameters {
    cohesion: 0.0,
    ..SOIL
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

/// The stress is there without displacement, on the CPU and the GPU, and soil fails at the
/// strength that belongs to it.
#[test]
fn initial_stress() {
    let element = Solid::new(Shape::H8, MohrCoulomb);
    let (mut data, plugins, _) = cube(SOIL);
    // not in the axes of the model
    let s = [-30.0, -50.0, -40.0, 10.0, 5.0, -5.0];
    SOIL.set_initial_stress(&mut data, &element, 0..1, |_| s)
        .unwrap();
    let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
    assert!(rel_err(&data.field("stress").unwrap().data, &s) < 1e-12);
    assert!(max_abs(&r) > 1.0);
    commit(&mut data, &plugins);
    let p = &data.field("equivalent_plastic_strain").unwrap().data;
    assert!(max_abs(p) < 1e-15, "{p:?}");
    if let Ok(ctx) = GpuContext::new() {
        let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, Precision::F32).unwrap();
        asm.assemble();
        assert!(rel_err(&asm.download_residual().unwrap(), &r) < 1e-4);
    }

    // sheared at constant volume from 100 kPa without dilation: q = M p + 6 c cos / (3 - sin)
    let start = [-100.0, -100.0, -100.0, 0.0, 0.0, 0.0];
    let (mut data, plugins, _) = cube(NO_DILATION);
    (NO_DILATION.set_initial_stress(&mut data, &element, 0..1, |_| start)).unwrap();
    let x = data.coords().data.clone();
    let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
    (u.iter_mut().enumerate()).for_each(|(i, u)| *u = x[i] * if i % 3 == 2 { -0.02 } else { 0.01 });
    cpu::assemble(&mut data, &plugins).unwrap();
    let s = data.field("stress").unwrap().entity(0);
    let (sin, cos) = 30f64.to_radians().sin_cos();
    close(
        s[0] - s[2],
        (6.0 * sin * 100.0 + 60.0 * cos) / (3.0 - sin),
        1e-10,
    );
    close(s[0] + s[1] + s[2], -300.0, 1e-10);

    let mut fails = |s| {
        SOIL.set_initial_stress(&mut data, &element, 0..1, |_| s)
            .is_err()
    };
    assert!(fails([-10.0, -10.0, -100.0, 0.0, 0.0, 0.0]));
    assert!(fails([20.0, 20.0, 20.0, 0.0, 0.0, 0.0]));
    assert!(fails([f64::NAN; 6]));
    let ul = finite(Shape::H8);
    assert!(
        SOIL.set_initial_stress(&mut data, &ul, 0..1, |_| start)
            .is_err()
    );
}

type Variant = fn(Solid) -> Solid;

/// The element for finite strain, for a [`Variant`] to start from.
fn finite(shape: Shape) -> Solid {
    Solid::with_kinematics(shape, UpdatedLagrangian, FiniteMohrCoulomb).unwrap()
}

/// Box of the element that `variant` makes from the full one. Kernel name in the third
/// place.
fn model(
    shape: Shape,
    variant: Variant,
    n: [usize; 3],
    distort: f64,
    soil: MohrCoulombParameters,
) -> (GlobalData, PluginManager, String) {
    let element = variant(Solid::new(shape, MohrCoulomb));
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
    let elems = (data.add_block("soil", shape.num_nodes(), &conn, &[&name, &commit])).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element)).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(E);
    data.field_mut("poisson_ratio").unwrap().fill(NU);
    soil.apply(&mut data, elems).unwrap();
    (data, plugins, name)
}
fn cube(soil: MohrCoulombParameters) -> (GlobalData, PluginManager, String) {
    model(Shape::H8, |e| e, [1, 1, 1], 0.0, soil)
}
fn commit(data: &mut GlobalData, plugins: &PluginManager) {
    cpu::run_stage(data, plugins, COMMIT_STATE).unwrap();
}
/// Add random displacements and a uniform compression.
fn deform(data: &mut GlobalData, scale: f64, compression: f64, seed: usize) {
    let x = data.coords().data.clone();
    let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
    for (i, u) in u.iter_mut().enumerate() {
        *u += scale * rnd(i + seed) - compression * x[i];
    }
}
/// Incompatible modes and plane stress iterate for some strain components. That fails at
/// the apex, where there is no stiffness, so they are compressed. Returns the random
/// displacement and the compression.
fn strain_scale(name: &str) -> (f64, f64) {
    let iterates = name.starts_with("h8i") || name.contains("_ps_");
    match (name.contains("_ul_"), iterates) {
        (false, false) => (1e-3, 0.0),
        (false, true) => (6e-4, 6e-4),
        (true, false) => (0.03, 0.0),
        (true, true) => (0.01, 0.01),
    }
}

/// Stress, tangent and history of one point. Voigt with engineering shear.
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
    MohrCoulomb.cpu().unwrap().evaluate(data, &mut mp);
    mp
}
/// Principal values of a symmetric matrix in Voigt order, the largest first; `shear`
/// is 0.5 for engineering strain and 1 for stress. By the trigonometric formula, unlike
/// the law itself.
fn principal(v: [f64; 6], shear: f64) -> [f64; 3] {
    let m = (v[0] + v[1] + v[2]) / 3.0;
    let (a, b, c) = (v[0] - m, v[1] - m, v[2] - m);
    let (d, e, f) = (shear * v[3], shear * v[4], shear * v[5]);
    let p = ((a * a + b * b + c * c + 2.0 * (d * d + e * e + f * f)) / 6.0).sqrt();
    let det = a * (b * c - e * e) - d * (d * c - e * f) + f * (d * e - b * f);
    let r = if p > 0.0 {
        det / (2.0 * p.powi(3))
    } else {
        0.0
    };
    let angle = r.clamp(-1.0, 1.0).acos() / 3.0;
    let third = 2.0 * std::f64::consts::FRAC_PI_3;
    [0.0, -third, third].map(|t| m + 2.0 * p * (angle + t).cos())
}
fn yield_function(s: [f64; 6], soil: MohrCoulombParameters) -> f64 {
    let s = principal(s, 1.0);
    let (sin, cos) = soil.friction_angle.to_radians().sin_cos();
    s[0] - s[2] + (s[0] + s[2]) * sin - 2.0 * soil.cohesion * cos
}

/// Which part of the yield surface a stress is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Part {
    Inside,
    Face,
    /// `s1 = s2` and `s2 = s3`.
    Edge12,
    Edge23,
    Apex,
}
fn part(mp: &MaterialPoint) -> Part {
    if mp.state[6] == 0.0 && max_abs(&mp.state[..6]) == 0.0 {
        return Part::Inside;
    }
    let s = principal(mp.stress, 1.0);
    let tol = 1e-6 * (max_abs(&s) + SOIL.cohesion);
    match (s[0] - s[1] < tol, s[1] - s[2] < tol) {
        (false, false) => Part::Face,
        (true, false) => Part::Edge12,
        (false, true) => Part::Edge23,
        (true, true) => Part::Apex,
    }
}

/// Trial strains all around the yield surface, from almost elastic to large.
fn strains() -> impl Iterator<Item = [f64; 6]> {
    (0..4000).map(|i| {
        let size = 10f64.powf(-3.0 + 1.5 * rnd(100_000 + i));
        let volume = 0.6 * rnd(200_000 + i) - 0.2;
        std::array::from_fn(|k| size * (rnd(10 * i + k) + if k < 3 { volume } else { 0.0 }))
    })
}

// ------------------------------------------------------------ stress update ---

/// The conditions that define the solution, checked without reference to how it was
/// found: yield, and a plastic strain that is a non-negative combination of the
/// potential's gradients of the active faces.
#[test]
fn return_satisfies_yield_and_flow_rule() {
    for soil in [SOIL, ASSOCIATED, NO_DILATION, TRESCA] {
        let (data, ..) = cube(soil);
        let sin_psi = soil.dilation_angle.to_radians().sin();
        let sin_phi = soil.friction_angle.to_radians().sin();
        let mut count = std::collections::HashMap::new();
        for strain in strains() {
            let mp = evaluate(&data, strain, &[0.0; 7]);
            let kind = part(&mp);
            *count.entry(kind).or_insert(0) += 1;
            let size = max_abs(&mp.stress) + soil.cohesion;
            let f = yield_function(mp.stress, soil);
            assert!(f <= 1e-7 * size, "{soil:?} {strain:?}: f = {f:e}");
            // additive split: stress = D (strain - plastic strain)
            let ee: [f64; 6] = std::array::from_fn(|k| strain[k] - mp.state[k]);
            let lame = E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU));
            let g = 0.5 * E / (1.0 + NU);
            for k in 0..6 {
                let s = match k < 3 {
                    true => lame * (ee[0] + ee[1] + ee[2]) + 2.0 * g * ee[k],
                    false => g * ee[k],
                };
                assert!((s - mp.stress[k]).abs() < 1e-9 * E * max_abs(&strain));
            }
            if kind == Part::Inside {
                continue;
            }
            assert!(f >= -1e-7 * size, "{soil:?} {strain:?}: f = {f:e}");
            // principal plastic strains; the principal axes are those of the stress
            let zp: [f64; 6] = std::array::from_fn(|k| mp.state[k]);
            let p = principal(zp, 0.5);
            let tol = 1e-6 * max_abs(&strain);
            let volume = p[0] + p[1] + p[2];
            // dilation: volume over the sum of the principal differences
            match kind {
                Part::Face => {
                    let gamma = p[0] / (1.0 + sin_psi);
                    assert!(gamma > 0.0 && p[1].abs() < tol);
                    assert!((p[2] - gamma * (sin_psi - 1.0)).abs() < tol);
                }
                Part::Edge12 => {
                    // both faces extend 1 and 2, only 3 is compressed
                    assert!(p[1] > -tol && p[2] < 0.0);
                    let gamma = p[2] / (sin_psi - 1.0);
                    assert!((p[0] + p[1] - gamma * (1.0 + sin_psi)).abs() < tol);
                }
                Part::Edge23 => {
                    assert!(p[0] > 0.0 && p[1] < tol);
                    let gamma = p[0] / (1.0 + sin_psi);
                    assert!((p[1] + p[2] - gamma * (sin_psi - 1.0)).abs() < tol);
                }
                Part::Apex => {
                    close(
                        mp.stress[0],
                        soil.cohesion * (1.0 - sin_phi * sin_phi).sqrt() / sin_phi,
                        1e-9,
                    );
                    assert!(volume > 0.0);
                }
                Part::Inside => unreachable!(),
            }
            let e = p.map(|p| p - volume / 3.0);
            let equivalent = (2.0 / 3.0 * e.iter().map(|e| e * e).sum::<f64>()).sqrt();
            assert!((mp.state[6] - equivalent).abs() < tol);
        }
        eprintln!("{soil:?}: {count:?}");
        for kind in [
            Part::Inside,
            Part::Face,
            Part::Edge12,
            Part::Edge23,
            Part::Apex,
        ] {
            let expected = kind != Part::Apex || soil.friction_angle > 0.0;
            assert_eq!(
                count.get(&kind).is_some_and(|&n| n > 20),
                expected,
                "{kind:?}"
            );
        }
    }
}

/// `f` and `g` differ, so the tangent is symmetric for associated flow only. It is the
/// derivative of the stress in every part of the yield surface.
#[test]
fn tangent_is_the_derivative_of_the_stress() {
    for soil in [SOIL, ASSOCIATED, NO_DILATION, TRESCA] {
        let (data, ..) = cube(soil);
        let mut worst = 0.0f64;
        let (mut checked, mut unsymmetric) = (0, 0.0f64);
        for strain in strains() {
            let mp = evaluate(&data, strain, &[0.0; 7]);
            let h = 1e-6 * max_abs(&strain);
            let mut difference = [[0.0; 6]; 6];
            let mut same = true; // not across the border between two parts
            for j in 0..6 {
                let [p, m] = [1.0, -1.0].map(|s| {
                    let mut e = strain;
                    e[j] += s * h;
                    evaluate(&data, e, &[0.0; 7])
                });
                same &= part(&p) == part(&mp) && part(&m) == part(&mp);
                for i in 0..6 {
                    difference[i][j] = (p.stress[i] - m.stress[i]) / (2.0 * h);
                }
            }
            if !same {
                continue;
            }
            checked += 1;
            for i in 0..6 {
                for j in 0..6 {
                    worst = worst.max((mp.tangent[i][j] - difference[i][j]).abs() / E);
                    unsymmetric = unsymmetric.max((mp.tangent[i][j] - mp.tangent[j][i]).abs() / E);
                }
            }
        }
        eprintln!("{soil:?}: {checked} checked, error {worst:.1e}, unsymmetric {unsymmetric:.1e}");
        assert!(
            checked > 3500 && worst < 1e-5,
            "{soil:?}: {checked} {worst:e}"
        );
        let associated = soil.dilation_angle == soil.friction_angle;
        assert_eq!(unsymmetric < 1e-9, associated, "{unsymmetric:e}");
    }
}

/// Nothing jumps from one part of the yield surface to the next, also for trial stresses
/// with equal principal values.
#[test]
fn stress_is_continuous() {
    let (data, ..) = cube(SOIL);
    let n = 200_000;
    let strain = |i: usize| {
        let t = 40.0 * i as f64 / n as f64;
        let e = [t.sin(), (1.3 * t).cos(), (0.7 * t).sin(), 0.0, 0.0, 0.0];
        e.map(|e| 2e-3 * e)
    };
    let mut parts = std::collections::HashSet::new();
    let mut last = evaluate(&data, strain(0), &[0.0; 7]);
    for i in 1..=n {
        let mp = evaluate(&data, strain(i), &[0.0; 7]);
        parts.insert(part(&mp));
        let step: Vec<f64> = (0..3).map(|k| strain(i)[k] - strain(i - 1)[k]).collect();
        let jump = (0..6)
            .map(|k| (mp.stress[k] - last.stress[k]).abs())
            .fold(0.0, f64::max);
        assert!(jump < 6.0 * E * max_abs(&step), "{i}: {jump}");
        last = mp;
    }
    assert_eq!(parts.len(), 5, "{parts:?}");
}

/// A rotated strain gives the rotated stress, also where principal values are equal.
#[test]
fn law_is_isotropic() {
    let (data, ..) = cube(SOIL);
    let (s, c) = 0.7f64.sin_cos();
    for e in [
        [2e-3, 2e-3, -4e-3],
        [3e-3, -1e-3, -1e-3],
        [4e-3, 0.0, -3e-3],
        [2e-3; 3],
    ] {
        let a = evaluate(&data, [e[0], e[1], e[2], 0.0, 0.0, 0.0], &[0.0; 7]);
        // rotation around z
        let rotate = |x: f64, y: f64| {
            (
                c * c * x + s * s * y,
                s * s * x + c * c * y,
                s * c * (x - y),
            )
        };
        let (x, y, xy) = rotate(e[0], e[1]);
        let b = evaluate(&data, [x, y, e[2], 2.0 * xy, 0.0, 0.0], &[0.0; 7]);
        let (x, y, xy) = rotate(a.stress[0], a.stress[1]);
        let expected = [x, y, a.stress[2], xy, 0.0, 0.0];
        assert!(rel_err(&b.stress, &expected) < 1e-9, "{e:?}");
    }
}

// ------------------------------------------------------- against closed forms ---

/// Triaxial test on one point under the cell pressure `p`, compressed or extended along z
/// with the pressure kept at the sides. Returns the axial stress and the plastic strains
/// (z, x) for every step.
fn triaxial(soil: MohrCoulombParameters, p: f64, direction: f64) -> Vec<(f64, f64, f64)> {
    let (data, ..) = cube(soil);
    let start = -p * (1.0 - 2.0 * NU) / E;
    let mut state = vec![0.0; 7];
    (1..=6)
        .map(|step| {
            let z = start + direction * 2e-3 * step as f64;
            let mut side = 0.0;
            // the pressure at the sides falls when they move out
            let mut range = [-0.1, 0.1];
            for _ in 0..70 {
                side = 0.5 * (range[0] + range[1]);
                let mp = evaluate(&data, [side, side, z, 0.0, 0.0, 0.0], &state);
                range[usize::from(mp.stress[0] > -p)] = side;
            }
            let mp = evaluate(&data, [side, side, z, 0.0, 0.0, 0.0], &state);
            close(mp.stress[0], -p, 1e-9);
            close(mp.stress[1], -p, 1e-9);
            state = mp.state;
            (mp.stress[2], state[2], state[0])
        })
        .collect()
}

/// `s1 = N s3 + 2 c sqrt(N)` with `N = tan(45 + phi/2)^2` (pressures), and the ratio of
/// the plastic strains given by the dilation angle.
#[test]
fn triaxial_strength_and_dilation() {
    for soil in [SOIL, ASSOCIATED, NO_DILATION] {
        let n = |angle: f64| (45.0 + 0.5 * angle).to_radians().tan().powi(2);
        let (nf, ng) = (n(soil.friction_angle), n(soil.dilation_angle));
        let p = 50.0;
        // compression along z: an edge of the yield surface, the sides are equal
        for (i, (s, z, x)) in triaxial(soil, p, -1.0).into_iter().enumerate() {
            let limit = nf * p + 2.0 * soil.cohesion * nf.sqrt();
            let elastic = p + E * 2e-3 * (i + 1) as f64;
            close(-s, limit.min(elastic), 1e-8);
            if elastic > limit {
                close(2.0 * x / z, -ng, 1e-7);
            } else {
                assert!(x == 0.0 && z == 0.0);
            }
        }
        // extension: the other edge
        for (i, (s, z, x)) in triaxial(soil, p, 1.0).into_iter().enumerate() {
            let limit = p / nf - 2.0 * soil.cohesion / nf.sqrt();
            let elastic = p - E * 2e-3 * (i + 1) as f64;
            close(-s, limit.max(elastic), 1e-7);
            if elastic < limit {
                close(z / (2.0 * x), -ng, 1e-7);
            }
        }
    }
}

// ------------------------------------------------------------ finite strain ---

type Mat = [[f64; 3]; 3];
fn mat(f: impl Fn(usize, usize) -> f64) -> Mat {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| f(i, j)))
}
fn mul(a: &Mat, b: &Mat) -> Mat {
    mat(|i, j| (0..3).map(|k| a[i][k] * b[k][j]).sum())
}
fn transpose(a: &Mat) -> Mat {
    mat(|i, j| a[j][i])
}
fn cofactor(m: &Mat) -> Mat {
    mat(|i, j| {
        let (a, b, c, d) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        m[a][c] * m[b][d] - m[a][d] * m[b][c]
    })
}
fn det(m: &Mat) -> f64 {
    let c = cofactor(m);
    (0..3).map(|j| m[0][j] * c[0][j]).sum()
}
fn diagonal(d: [f64; 3]) -> Mat {
    mat(|i, j| if i == j { d[i] } else { 0.0 })
}
/// Symmetric matrix of a stress in Voigt order.
fn matrix(s: [f64; 6]) -> Mat {
    [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]]
}
/// A rotation by large angles about two axes.
fn rotation() -> Mat {
    let ((s, c), (t, d)) = (1.1f64.sin_cos(), 2.3f64.sin_cos());
    mul(
        &[[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        &[[1.0, 0.0, 0.0], [0.0, d, -t], [0.0, t, d]],
    )
}

/// The law for finite strain at the deformation gradient `f`.
fn evaluate_finite(data: &GlobalData, f: Mat, state: &[f64]) -> MaterialPoint {
    // Almansi strain (I - F^-T F^-1) / 2
    let j = det(&f);
    let fit = cofactor(&f).map(|r| r.map(|v| v / j));
    let c = mul(&fit, &transpose(&fit));
    let e = mat(|i, k| 0.5 * (if i == k { 1.0 } else { 0.0 } - c[i][k]));
    let mut mp = MaterialPoint {
        elem: 0,
        qp: 0,
        strain: [
            e[0][0],
            e[1][1],
            e[2][2],
            2.0 * e[0][1],
            2.0 * e[1][2],
            2.0 * e[0][2],
        ],
        def_grad: f,
        stress: [0.0; 6],
        tangent: [[0.0; 6]; 6],
        state: state.to_vec(),
    };
    FiniteMohrCoulomb.cpu().unwrap().evaluate(data, &mut mp);
    mp
}

/// At small strain it is the small strain law; the difference falls with the strain.
#[test]
fn finite_strain_law_has_the_small_strain_limit() {
    // stiff soil with little cohesion, so that it yields at a strain of 1e-6 already
    let soil = MohrCoulombParameters {
        cohesion: 0.01,
        ..SOIL
    };
    let (data, ..) = cube(soil);
    for size in [1e-4, 1e-5, 1e-6] {
        let mut yielding = 0;
        for i in 0..500 {
            let h = mat(|r, c| size * (rnd(9 * i + 3 * r + c) - if r == c { 0.3 } else { 0.0 }));
            let strain = [
                h[0][0],
                h[1][1],
                h[2][2],
                h[0][1] + h[1][0],
                h[1][2] + h[2][1],
                h[0][2] + h[2][0],
            ];
            let small = evaluate(&data, strain, &[0.0; 7]);
            let f = mat(|r, c| h[r][c] + if r == c { 1.0 } else { 0.0 });
            let large = evaluate_finite(&data, f, &[0.0; 7]);
            for k in 0..6 {
                let d = (small.stress[k] - large.stress[k]).abs();
                assert!(d < 20.0 * E * size * size, "{size:e} {i}: {d:e}");
            }
            assert!((small.state[6] - large.state[6]).abs() < 20.0 * size * size);
            yielding += usize::from(large.state[6] > 0.0);
        }
        assert!(yielding > 200, "{yielding}");
    }
}

/// Large deformation from a history: the Cauchy stress is on the yield surface, and a
/// rotation of the deformed soil rotates the stress and changes nothing else.
#[test]
fn finite_strain_law_yields_and_rotates() {
    let q = rotation();
    for soil in [SOIL, ASSOCIATED, NO_DILATION, TRESCA] {
        let (data, ..) = cube(soil);
        let mut parts = std::collections::HashSet::new();
        let mut yielding = 0;
        for i in 0..1000 {
            let random = |scale: f64, seed: usize| {
                mat(|r, c| scale * rnd(18 * i + 3 * r + c + seed) + if r == c { 1.0 } else { 0.0 })
            };
            // a large deformation, then steps of all sizes
            let first = random(0.4, 0);
            let second = mul(&random(0.3 * 10f64.powi(-(i as i32 % 4)), 9), &first);
            if det(&first) < 0.2 || det(&second) < 0.2 {
                continue;
            }
            let state = evaluate_finite(&data, first, &[0.0; 7]).state;
            let mp = evaluate_finite(&data, second, &state);
            let size = max_abs(&mp.stress) + soil.cohesion;
            let f = yield_function(mp.stress, soil);
            assert!(f < 1e-7 * size, "{i}: {f:e}");
            if mp.state[6] > state[6] {
                assert!(f > -1e-7 * size, "{i}: {f:e}");
                parts.insert(part(&mp));
                yielding += 1;
            }
            let rotated = evaluate_finite(&data, mul(&q, &second), &state);
            let expected = mul(&mul(&q, &matrix(mp.stress)), &transpose(&q));
            let error = rel_err(
                matrix(rotated.stress).as_flattened(),
                expected.as_flattened(),
            );
            assert!(error < 1e-7, "{i}: {error:e}");
            for (a, b) in rotated.state.iter().zip(&mp.state) {
                assert!((a - b).abs() < 1e-7 * (1.0 + max_abs(&mp.state)), "{i}");
            }
        }
        assert!(yielding > 500, "{yielding}");
        assert!(parts.contains(&Part::Face), "{parts:?}");
        assert_eq!(parts.contains(&Part::Apex), soil.friction_angle > 0.0);
    }
}

/// Compress soil to 60 % of its height under a constant true pressure at the sides, while
/// it is rotated. The strength is that of the closed form in terms of true stress, and the
/// logarithmic plastic strains have the ratio given by the dilation angle.
#[test]
fn finite_triaxial_strength_and_dilation() {
    let q = rotation();
    for soil in [SOIL, ASSOCIATED, NO_DILATION] {
        let (data, ..) = cube(soil);
        let n = |angle: f64| (45.0 + 0.5 * angle).to_radians().tan().powi(2);
        let (nf, ng) = (n(soil.friction_angle), n(soil.dilation_angle));
        let p = 50.0;
        let limit = nf * p + 2.0 * soil.cohesion * nf.sqrt();
        let mut state = vec![0.0; 7];
        let steps = 10;
        for step in 1..=steps {
            let height = 0.6f64.powf(step as f64 / steps as f64);
            let mut width = 0.0;
            let mut range = [0.8, 4.0];
            for _ in 0..80 {
                width = 0.5 * (range[0] + range[1]);
                let mp = evaluate_finite(&data, diagonal([width, width, height]), &state);
                range[usize::from(mp.stress[0] > -p)] = width;
            }
            let f = diagonal([width, width, height]);
            let turned = if step % 2 == 0 { mul(&q, &f) } else { f };
            let mp = evaluate_finite(&data, turned, &state);
            let s = principal(mp.stress, 1.0);
            close(-s[0], p, 1e-7);
            close(-s[2], limit, 1e-7);
            state = mp.state;
            // plastic strains are what the elastic ones leave: tau = J sigma
            let j = width * width * height;
            let trace = -j * (2.0 * p + limit);
            let elastic = |s: f64| ((1.0 + NU) * -j * s - NU * trace) / E;
            let x = width.ln() - elastic(p);
            let z = height.ln() - elastic(limit);
            close(2.0 * x / z, -ng, 1e-6);
        }
    }
}

/// Every kinematics takes its own law only.
#[test]
fn laws_and_kinematics_must_match() {
    assert!(Solid::with_kinematics(Shape::H8, UpdatedLagrangian, MohrCoulomb).is_err());
    assert!(Solid::with_kinematics(Shape::H8, TotalLagrangian, FiniteMohrCoulomb).is_err());
    assert!(Solid::with_kinematics(Shape::H8, SmallStrain, FiniteMohrCoulomb).is_err());
}

// -------------------------------------------------------------- in elements ---

/// `K` against central differences of `R`; returns the relative error.
fn tangent_error(data: &GlobalData, plugins: &PluginManager, h: f64) -> f64 {
    let (k, _) = cpu::assemble(&mut data.clone(), plugins).unwrap();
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

/// From a history, for the kinds of elements that treat the tangent differently.
#[test]
fn stiffness_is_consistent() {
    let variants: [(&str, Shape, Variant); 14] = [
        ("h8", Shape::H8, |e| e),
        ("h8r", Shape::H8, |e| e.reduced().unwrap()),
        ("h8i", Shape::H8, |e| e.incompatible().unwrap()),
        ("h8b", Shape::H8, |e| e.mean_dilatation().unwrap()),
        ("q4b_ul", Shape::Q4, |_| {
            finite(Shape::Q4).mean_dilatation().unwrap()
        }),
        ("q4_ps", Shape::Q4, |e| e.plane_stress().unwrap()),
        ("q8r", Shape::Q8, |e| e.reduced().unwrap()),
        ("q8r_ax", Shape::Q8, |e| {
            e.reduced().unwrap().axisymmetric().unwrap()
        }),
        ("h8_ul", Shape::H8, |_| finite(Shape::H8)),
        ("h8r_ul", Shape::H8, |_| {
            finite(Shape::H8).reduced().unwrap()
        }),
        ("h8i_ul", Shape::H8, |_| {
            finite(Shape::H8).incompatible().unwrap()
        }),
        ("q4_ps_ul", Shape::Q4, |_| {
            finite(Shape::Q4).plane_stress().unwrap()
        }),
        ("q8r_ul", Shape::Q8, |_| {
            finite(Shape::Q8).reduced().unwrap()
        }),
        ("q8r_ax_ul", Shape::Q8, |_| {
            (finite(Shape::Q8).reduced().unwrap())
                .axisymmetric()
                .unwrap()
        }),
    ];
    for (prefix, shape, variant) in variants {
        let (mut data, plugins, name) = model(shape, variant, [2, 1, 1], 0.05, SOIL);
        assert!(name.starts_with(prefix));
        let (scale, compression) = strain_scale(&name);
        for (step, seed) in [(1, 1), (2, 500)] {
            deform(&mut data, scale, compression, seed);
            let h = if name.contains("_ul_") { 1e-8 } else { 1e-9 };
            let e = tangent_error(&data, &plugins, h);
            eprintln!("{name}, step {step}: {e:.1e}");
            assert!(e < 1e-5, "{name}, step {step}: {e:e}");
            cpu::assemble(&mut data, &plugins).unwrap();
            commit(&mut data, &plugins);
        }
        let p = data.field("equivalent_plastic_strain").unwrap();
        assert!(p.data.iter().any(|&p| p > 1e-5), "{name} does not yield");
    }
}

/// Impossible parameters, and none at all.
#[test]
fn bad_parameters_are_rejected() {
    let (mut data, plugins, _) = cube(SOIL);
    for (cohesion, friction_angle, dilation_angle) in [
        (-1.0, 30.0, 0.0),
        (f64::NAN, 30.0, 0.0),
        (1.0, 90.0, 0.0),
        (1.0, -5.0, 0.0),
        (1.0, 30.0, 31.0),
        (1.0, 30.0, -1.0),
        (1.0, f64::NAN, 0.0),
        (0.0, 0.0, 0.0),
    ] {
        let soil = MohrCoulombParameters {
            cohesion,
            friction_angle,
            dilation_angle,
        };
        assert!(soil.apply(&mut data, 0..1).is_err(), "{soil:?}");
    }
    data.field_mut("mohr_coulomb").unwrap().fill(0.0);
    let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
    assert!(r.iter().any(|r| !r.is_finite()));
}

/// Soil without cohesion carries no tension, but shear under pressure.
#[test]
fn cohesionless_soil() {
    let (data, ..) = cube(COHESIONLESS);
    let pulled = evaluate(&data, [1e-3, 2e-3, 5e-4, 1e-3, 0.0, 0.0], &[0.0; 7]);
    assert!(max_abs(&pulled.stress) < 1e-12 * E);
    // pushed back by the same strain: the plastic strain stays, so there is pressure
    let back = evaluate(&data, [0.0; 6], &pulled.state);
    assert!(principal(back.stress, 1.0)[0] < 0.0);
}

/// Pushing a rigid plate into a block of soil, up to failure of the block.
#[test]
fn newton_converges_quadratically() {
    let variant: Variant = |e| e.reduced().unwrap();
    let (mut data, plugins, _) = model(Shape::Q8, variant, [6, 6, 0], 0.0, SOIL);
    let mut stresses = Vec::new();
    for step in 1..=6 {
        let mut bc = Vec::new();
        for n in 0..data.num_nodes() {
            let y = data.coords().get(n, 1);
            if y == 0.0 || y == 1.0 {
                let u = [0.0, -4e-4 * step as f64 * y];
                bc.extend((0..2).map(|c| (data.dof(n, c), u[c])));
            }
        }
        let options = StaticsOptions {
            criterion: Criterion::Residual,
            ..Default::default()
        };
        let mut solver = if step % 2 == 0 {
            solve_amg_gmres
        } else {
            solve_ilu_gmres
        };
        let stats = Statics::new(&mut data, &plugins, &bc)
            .linear_solver(&mut solver)
            .solve(&options)
            .unwrap();
        commit(&mut data, &plugins);
        let r = &stats.newton.residuals;
        eprintln!("step {step}: {r:.1?}");
        assert!(!stats.line_search && r.len() <= 12, "step {step}: {r:?}");
        let s = &data.field("stress").unwrap().data;
        stresses.push(s.chunks(6).map(|s| s[1]).sum::<f64>() / 36.0);
    }
    // it fails: the last steps no longer raise the load
    assert!(
        (stresses[5] / stresses[4] - 1.0).abs() < 0.02,
        "{stresses:?}"
    );
}

// --------------------------------------------------------------------- GPU ---

#[test]
fn gpu_matches_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    let variants: [(Shape, Variant); 6] = [
        (Shape::H8, |e| e),
        (Shape::Q8, |e| e.reduced().unwrap()),
        (Shape::Q8, |e| e.reduced().unwrap().axisymmetric().unwrap()),
        (Shape::H8, |_| finite(Shape::H8)),
        (Shape::Q8, |_| finite(Shape::Q8).reduced().unwrap()),
        (Shape::Q8, |_| {
            (finite(Shape::Q8).reduced().unwrap())
                .axisymmetric()
                .unwrap()
        }),
    ];
    for (prec, tol) in [(Precision::F32, 1e-3), (Precision::F64, 1e-10)] {
        if prec == Precision::F64 && !ctx.supports_f64() {
            continue;
        }
        for soil in [SOIL, ASSOCIATED, NO_DILATION, TRESCA] {
            for (shape, variant) in variants {
                let (mut data, plugins, name) = model(shape, variant, [2, 2, 2], 0.03, soil);
                let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, prec).unwrap();
                // relative to the elastic K, because it can vanish at failure
                let stiffness = max_abs(&cpu::assemble(&mut data, &plugins).unwrap().0.values);
                // elastic, plastic, then plastic from a history
                let (large, compression) = strain_scale(&name);
                for (scale, compression, seed) in [
                    (1e-5, 0.0, 7),
                    (large, compression, 1),
                    (large, compression, 500),
                ] {
                    deform(&mut data, scale, compression, seed);
                    asm.upload_field(&data, names::DISPLACEMENT).unwrap();
                    asm.assemble();
                    let (kc, rc) = cpu::assemble(&mut data, &plugins).unwrap();
                    let kg = asm.download_stiffness().unwrap().values;
                    let k = kg
                        .iter()
                        .zip(&kc.values)
                        .map(|(a, b)| (a - b).abs())
                        .sum::<f64>()
                        / stiffness;
                    assert!(k.is_finite());
                    let r = rel_err(&asm.download_residual().unwrap(), &rc);
                    eprintln!("{prec:?} {name} {scale}: K {k:.1e}  R {r:.1e}");
                    assert!(k < tol && r < tol, "{prec:?} {name}: K {k:e} R {r:e}");
                    asm.run_stage(COMMIT_STATE);
                    commit(&mut data, &plugins);
                }
                for f in [
                    "stress",
                    "equivalent_plastic_strain",
                    &format!("{name}_state_old"),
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
