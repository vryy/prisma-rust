//! `Hex8` with user-defined constitutive laws: a general anisotropic law with
//! an unsymmetric tangent, and J2 plasticity (history + consistent tangent).
#![allow(clippy::needless_range_loop)]

use prisma::elements::Hex8Plugin;
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::*;

// ------------------------------------------------------------------ laws ---

/// `stress = C strain` with an arbitrary 6x6 matrix (field `c_matrix`).
struct Anisotropic;

impl ConstitutiveLaw for Anisotropic {
    fn name(&self) -> &str {
        "anisotropic"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![FieldSpec::global("c_matrix", 36)]
    }
    fn wgsl(&self) -> String {
        r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    for (var i = 0u; i < 6u; i++) {
        for (var j = 0u; j < 6u; j++) {
            let c = c_matrix_get(0u, 6u * i + j);
            (*mp).tangent[6u * i + j] = c;
            (*mp).stress[i] += c * (*mp).strain[j];
        }
    }
}"#
        .into()
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl CpuConstitutiveLaw for Anisotropic {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let c = data.field("c_matrix").unwrap();
        for i in 0..6 {
            for j in 0..6 {
                mp.tangent[i][j] = c.get(0, 6 * i + j);
                mp.stress[i] += mp.tangent[i][j] * mp.strain[j];
            }
        }
    }
}

/// Von Mises plasticity, linear isotropic hardening, radial return.
/// State: plastic strain (6, engineering shear), equivalent plastic strain.
struct J2;

impl ConstitutiveLaw for J2 {
    fn name(&self) -> &str {
        "j2"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            FieldSpec::element("youngs_modulus", 1),
            FieldSpec::element("poisson_ratio", 1),
            FieldSpec::element("yield_stress", 1),
            FieldSpec::element("hardening", 1),
        ]
    }
    fn num_state(&self) -> usize {
        7
    }
    fn wgsl(&self) -> String {
        r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let e = (*mp).elem;
    let E = youngs_modulus_get(e, 0u);
    let nu = poisson_ratio_get(e, 0u);
    let G = E / (2.0 * (1.0 + nu));
    let K = E / (3.0 * (1.0 - 2.0 * nu));
    let H = hardening_get(e, 0u);

    var ee: array<real, 6>;
    for (var i = 0u; i < 6u; i++) { ee[i] = (*mp).strain[i] - (*mp).state[i]; }
    let tr = ee[0] + ee[1] + ee[2];
    var s: array<real, 6>;
    for (var i = 0u; i < 3u; i++) {
        s[i] = 2.0 * G * (ee[i] - tr / 3.0);
        s[i + 3u] = G * ee[i + 3u];
    }
    let norm = sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]
                    + 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]));
    let q = sqrt(1.5 * norm * norm);
    let f = q - yield_stress_get(e, 0u) - H * (*mp).state[6];

    var theta = real(1.0);
    var theta_bar = real(0.0);
    var n: array<real, 6>;
    if (f > 0.0) {
        let dp = f / (3.0 * G + H);
        theta = 1.0 - 3.0 * G * dp / q;
        theta_bar = 3.0 * G / (3.0 * G + H) - (1.0 - theta);
        for (var i = 0u; i < 6u; i++) {
            n[i] = s[i] / norm;
            let shear = select(real(1.0), real(2.0), i >= 3u);
            (*mp).state[i] += shear * (q / norm) * dp * n[i];
        }
        (*mp).state[6] += dp;
    }
    for (var i = 0u; i < 6u; i++) {
        (*mp).stress[i] = theta * s[i];
        if (i < 3u) { (*mp).stress[i] += K * tr; }
        for (var j = 0u; j < 6u; j++) {
            var c = -2.0 * G * theta_bar * n[i] * n[j];
            if (i < 3u && j < 3u) { c += K - 2.0 * G * theta / 3.0; }
            if (i == j) { c += select(real(2.0), real(1.0), i >= 3u) * G * theta; }
            (*mp).tangent[6u * i + j] = c;
        }
    }
}"#
        .into()
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl CpuConstitutiveLaw for J2 {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let get = |n: &str| data.field(n).unwrap().get(mp.elem, 0);
        let (em, nu, h) = (
            get("youngs_modulus"),
            get("poisson_ratio"),
            get("hardening"),
        );
        let g = em / (2.0 * (1.0 + nu));
        let k = em / (3.0 * (1.0 - 2.0 * nu));
        let ee: [f64; 6] = std::array::from_fn(|i| mp.strain[i] - mp.state[i]);
        let tr = ee[0] + ee[1] + ee[2];
        let s: [f64; 6] = std::array::from_fn(|i| {
            if i < 3 {
                2.0 * g * (ee[i] - tr / 3.0)
            } else {
                g * ee[i]
            }
        });
        let norm = (0..6)
            .map(|i| if i < 3 { 1.0 } else { 2.0 } * s[i] * s[i])
            .sum::<f64>()
            .sqrt();
        let q = 1.5f64.sqrt() * norm;
        let f = q - get("yield_stress") - h * mp.state[6];
        let (mut theta, mut theta_bar, mut n) = (1.0, 0.0, [0.0; 6]);
        if f > 0.0 {
            let dp = f / (3.0 * g + h);
            theta = 1.0 - 3.0 * g * dp / q;
            theta_bar = 3.0 * g / (3.0 * g + h) - (1.0 - theta);
            for i in 0..6 {
                n[i] = s[i] / norm;
                mp.state[i] += if i < 3 { 1.0 } else { 2.0 } * 1.5f64.sqrt() * dp * n[i];
            }
            mp.state[6] += dp;
        }
        for i in 0..6 {
            mp.stress[i] = theta * s[i] + if i < 3 { k * tr } else { 0.0 };
            for j in 0..6 {
                let mut c = -2.0 * g * theta_bar * n[i] * n[j];
                if i < 3 && j < 3 {
                    c += k - 2.0 * g * theta / 3.0;
                }
                if i == j {
                    c += if i < 3 { 2.0 } else { 1.0 } * g * theta;
                }
                mp.tangent[i][j] = c;
            }
        }
    }
}

// --------------------------------------------------------------- helpers ---

const E: f64 = 1000.0;
const NU: f64 = 0.3;
const SY: f64 = 2.0;
const H: f64 = 50.0;

/// Deterministic pseudo-random numbers in [-1, 1].
fn rnd(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x % 2_000_001) as f64 / 1_000_000.0 - 1.0
}

fn mesh(n: [usize; 3], distort: f64, kernels: &[&str]) -> GlobalData {
    let (mut coords, conn) = mesh_gen::box_hex8(n[0], n[1], n[2], 1.0, 1.0, 1.0);
    for (i, x) in coords.iter_mut().enumerate() {
        *x += distort * rnd(i);
    }
    let mut data = GlobalData::new(3, 3, coords).unwrap();
    data.add_block("solid", 8, &conn, kernels).unwrap();
    data
}

fn anisotropic_model() -> (GlobalData, PluginManager) {
    let mut data = mesh([3, 2, 2], 0.05, &["hex8_anisotropic"]);
    let mut p = PluginManager::new();
    p.add(Hex8Plugin::new(Anisotropic)).unwrap();
    p.setup(&mut data).unwrap();
    for (i, c) in data
        .field_mut("c_matrix")
        .unwrap()
        .data
        .iter_mut()
        .enumerate()
    {
        *c = 100.0 * rnd(i + 77);
    }
    (data, p)
}

fn j2_model(n: [usize; 3], distort: f64) -> (GlobalData, PluginManager) {
    let mut data = mesh(n, distort, &["hex8_j2", "hex8_j2_commit"]);
    let mut p = PluginManager::new();
    p.add(Hex8Plugin::new(J2)).unwrap();
    p.setup(&mut data).unwrap();
    for (name, v) in [
        ("youngs_modulus", E),
        ("poisson_ratio", NU),
        ("yield_stress", SY),
        ("hardening", H),
    ] {
        data.field_mut(name).unwrap().fill(v);
    }
    (data, p)
}

fn set_random_displacement(data: &mut GlobalData, scale: f64, seed: usize) {
    let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
    for (i, v) in u.iter_mut().enumerate() {
        *v = scale * rnd(i + seed);
    }
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}
fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    max_abs(&d) / max_abs(b)
}

/// `K` against central differences of `R`; returns the relative error.
fn tangent_error(data: &GlobalData, plugins: &PluginManager, h: f64) -> f64 {
    let mut d = data.clone();
    let (k, _) = cpu::assemble(&mut d, plugins).unwrap();
    let kmax = max_abs(&k.values);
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
            err = err.max(((rp[i] - rm[i]) / (2.0 * h) - kij).abs());
        }
    }
    err / kmax
}

// ----------------------------------------------------------------- tests ---

#[test]
fn unsymmetric_anisotropic_tangent_is_consistent() {
    let (mut data, plugins) = anisotropic_model();
    set_random_displacement(&mut data, 1e-2, 1);
    let e = tangent_error(&data, &plugins, 1e-3);
    assert!(e < 1e-10, "{e:e}");
}

#[test]
fn j2_tangent_is_consistent_and_state_is_not_accumulated() {
    let (mut data, plugins) = j2_model([2, 2, 2], 0.05);
    set_random_displacement(&mut data, 5e-3, 1);
    cpu::assemble(&mut data, &plugins).unwrap();
    let first = data.field("hex8_j2_state").unwrap().data.clone();
    assert!(first.chunks(7).any(|s| s[6] > 0.0), "nothing yields");
    // assembling again without a commit starts from the same history
    cpu::assemble(&mut data, &plugins).unwrap();
    assert_eq!(first, data.field("hex8_j2_state").unwrap().data);

    // second step, from a non-trivial history
    cpu::run_stage(&mut data, &plugins, COMMIT_STATE).unwrap();
    assert_eq!(first, data.field("hex8_j2_state_old").unwrap().data);
    set_random_displacement(&mut data, 7e-3, 500);
    let e = tangent_error(&data, &plugins, 1e-8);
    assert!(e < 1e-5, "{e:e}");
}

/// Simple shear of one element, loaded into the plastic range and unloaded.
#[test]
fn j2_shear_cycle_matches_closed_form() {
    let (mut data, plugins) = j2_model([1, 1, 1], 0.0);
    let g = E / (2.0 * (1.0 + NU));
    let s3 = 3f64.sqrt();
    let mut shear = |gamma: f64, commit: bool| {
        for n in 0..8 {
            let y = data.coords().get(n, 1);
            data.field_mut(names::DISPLACEMENT)
                .unwrap()
                .set(n, 0, gamma * y);
        }
        cpu::assemble(&mut data, &plugins).unwrap();
        if commit {
            cpu::run_stage(&mut data, &plugins, COMMIT_STATE).unwrap();
        }
        data.field("stress").unwrap().get(0, 3)
    };
    let gamma = 0.01;
    // sqrt(3) G (gamma - gamma_p) = SY + H gamma_p / sqrt(3)
    let gp = (s3 * g * gamma - SY) / (s3 * g + H / s3);
    assert!(gp > 0.0);
    assert!((shear(gamma, false) - g * (gamma - gp)).abs() < 1e-12);
    // not committed: unloading is elastic from the virgin state
    assert!(shear(0.0, false).abs() < 1e-12);
    // committed: small elastic unloading leaves the plastic strain behind
    shear(gamma, true);
    let back = 0.8 * gamma;
    assert!((shear(back, false) - g * (back - gp)).abs() < 1e-12);
}

/// Newton with the consistent tangent converges quadratically over several
/// plastic load steps.
#[test]
fn j2_newton_converges_quadratically() {
    let (mut data, plugins) = j2_model([4, 2, 2], 0.0);
    let mut bc_nodes = Vec::new();
    for n in 0..data.num_nodes() {
        let x = data.coords().get(n, 0);
        if !(1e-12..=1.0 - 1e-12).contains(&x) {
            bc_nodes.push((n, x));
        }
    }
    for step in 1..=3 {
        let stretch = 3e-3 * step as f64;
        let mut history = Vec::new();
        for it in 0..10 {
            let (mut k, r) = cpu::assemble(&mut data, &plugins).unwrap();
            let mut rhs: Vec<f64> = r.iter().map(|v| -v).collect();
            let u = data.field(names::DISPLACEMENT).unwrap();
            let bc: Vec<(usize, f64)> = bc_nodes
                .iter()
                .flat_map(|&(n, x)| {
                    [stretch * x, 0.0, 0.0]
                        .into_iter()
                        .enumerate()
                        .map(move |(c, t)| (n, c, t))
                })
                .map(|(n, c, t)| (data.dof(n, c), t - u.get(n, c)))
                .collect();
            if it > 0 {
                let mut free = r.clone();
                bc.iter().for_each(|&(i, _)| free[i] = 0.0);
                history.push(max_abs(&free) / max_abs(&r));
                if *history.last().unwrap() < 1e-11 {
                    break;
                }
            }
            solver::apply_dirichlet(&mut k, &mut rhs, &bc);
            let mut du = vec![0.0; data.num_dofs()];
            solver::pcg(&k, &rhs, &mut du, 1e-13, 5000).unwrap();
            let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
            u.iter_mut().zip(&du).for_each(|(u, d)| *u += d);
        }
        eprintln!("step {step}: {history:?}");
        assert!(*history.last().unwrap() < 1e-11, "{history:?}");
        assert!(history.len() <= 7, "slow convergence: {history:?}");
        cpu::run_stage(&mut data, &plugins, COMMIT_STATE).unwrap();
    }
    let s = &data.field("hex8_j2_state_old").unwrap().data;
    assert!(s.chunks(7).all(|s| s[6] > 0.0), "expected full yielding");
}

#[test]
fn law_with_history_requires_its_commit_kernel() {
    let mut data = mesh([1, 1, 1], 0.0, &["hex8_j2"]);
    let mut p = PluginManager::new();
    p.add(Hex8Plugin::new(J2)).unwrap();
    let e = p.setup(&mut data).unwrap_err().to_string();
    assert!(e.contains("hex8_j2_commit"), "{e}");
}

/// One Gauss point per element: history has its size, and in a uniform strain
/// state the result is that of full integration.
#[test]
fn j2_history_with_reduced_integration() {
    let (mut full, pf) = j2_model([2, 2, 2], 0.0);
    let mut red = mesh([2, 2, 2], 0.0, &["hex8r_j2", "hex8r_j2_commit"]);
    let mut pr = PluginManager::new();
    let j2r = prisma::elements::Hex8::new(J2).reduced();
    pr.add(Hex8Plugin::from(j2r)).unwrap();
    pr.setup(&mut red).unwrap();
    for f in ["youngs_modulus", "poisson_ratio", "yield_stress", "hardening"] {
        red.field_mut(f).unwrap().data = full.field(f).unwrap().data.clone();
    }
    for shear in [0.01, -0.005, 0.02] {
        for (d, p) in [(&mut full, &pf), (&mut red, &pr)] {
            let u = d.coords().data.chunks(3).flat_map(|x| [shear * x[1], 0.0, 0.0]).collect();
            d.field_mut(names::DISPLACEMENT).unwrap().data = u;
            cpu::assemble(d, p).unwrap();
            cpu::run_stage(d, p, COMMIT_STATE).unwrap();
        }
        let s = |d: &GlobalData| d.field("stress").unwrap().data.clone();
        assert!(rel_err(&s(&red), &s(&full)) < 1e-12);
    }
    let state = |d: &GlobalData, n: &str| d.field(n).unwrap().entity(0).to_vec();
    let (sf, sr) = (state(&full, "hex8_j2_state_old"), state(&red, "hex8r_j2_state_old"));
    assert_eq!(sf.len(), 8 * sr.len());
    assert!(max_abs(&sr) > 0.0);
    assert!(rel_err(&sr, &sf[..sr.len()]) < 1e-12);
}

#[test]
fn gpu_matches_cpu_for_custom_laws() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    for (prec, tol) in [(Precision::F32, 2e-5), (Precision::F64, 1e-11)] {
        if prec == Precision::F64 && !ctx.supports_f64() {
            continue;
        }
        let check = |data: &mut GlobalData, plugins: &PluginManager, asm: &GpuAssembler| {
            asm.upload_field(data, names::DISPLACEMENT).unwrap();
            asm.assemble();
            let (kc, rc) = cpu::assemble(data, plugins).unwrap();
            let k = rel_err(&asm.download_stiffness().unwrap().values, &kc.values);
            let r = rel_err(&asm.download_residual().unwrap(), &rc);
            eprintln!("{prec:?}: K {k:.1e}  R {r:.1e}");
            assert!(k < tol && r < tol, "K {k:e} R {r:e}");
        };
        let same_field = |data: &GlobalData, asm: &GpuAssembler, name: &str| {
            let mut g = data.clone();
            asm.download_field(&mut g, name).unwrap();
            let e = rel_err(
                &g.field(name).unwrap().data,
                &data.field(name).unwrap().data,
            );
            assert!(e < 10.0 * tol, "{name}: {e:e}");
        };

        let (mut data, plugins) = anisotropic_model();
        let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, prec).unwrap();
        set_random_displacement(&mut data, 1e-2, 1);
        check(&mut data, &plugins, &asm);

        // two plastic steps with a commit in between, on both sides
        let (mut data, plugins) = j2_model([3, 3, 2], 0.03);
        let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, prec).unwrap();
        for (scale, seed) in [(5e-3, 1), (7e-3, 500)] {
            set_random_displacement(&mut data, scale, seed);
            check(&mut data, &plugins, &asm);
            same_field(&data, &asm, "stress");
            same_field(&data, &asm, "hex8_j2_state");
            asm.run_stage(COMMIT_STATE);
            cpu::run_stage(&mut data, &plugins, COMMIT_STATE).unwrap();
            same_field(&data, &asm, "hex8_j2_state_old");
        }
    }
}
