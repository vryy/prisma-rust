//! Finite strain: the built-in total and updated Lagrangian kinematics with
//! the neo-Hookean material, checked against an independent incremental
//! formulation defined here through the public API, closed-form stresses and
//! the elastica.
#![allow(clippy::needless_range_loop)]

use prisma::elements::{Hex8, Hex8Plugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{LinearElastic, NeoHookean};
use prisma::*;

type Mat = [[f64; 3]; 3];
const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)];

fn mat(f: impl Fn(usize, usize) -> f64) -> Mat {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| f(i, j)))
}
fn mul(a: &Mat, b: &Mat) -> Mat {
    mat(|i, j| (0..3).map(|k| a[i][k] * b[k][j]).sum())
}
fn transpose(a: &Mat) -> Mat {
    mat(|i, j| a[j][i])
}
fn det(m: &Mat) -> f64 {
    (0..3)
        .map(|i| {
            m[0][i]
                * (m[1][(i + 1) % 3] * m[2][(i + 2) % 3] - m[1][(i + 2) % 3] * m[2][(i + 1) % 3])
        })
        .sum()
}
fn inverse(m: &Mat) -> Mat {
    let d = det(m);
    mat(|i, j| {
        let (a, b, c, e) = ((j + 1) % 3, (j + 2) % 3, (i + 1) % 3, (i + 2) % 3);
        (m[a][c] * m[b][e] - m[a][e] * m[b][c]) / d
    })
}
/// Voigt strain of the symmetric part of `m`.
fn voigt_strain(m: &Mat) -> [f64; 6] {
    PAIRS.map(|(i, j)| if i == j { m[i][i] } else { m[i][j] + m[j][i] })
}

// ------------------------------------------------------------ kinematics ---

/// Integrates over the current configuration. Keeps the committed `grad_u` as
/// history and passes the strain increment since then to the law.
struct Incremental;

impl Kinematics for Incremental {
    fn name(&self) -> &str {
        "inc"
    }
    fn strain_measure(&self) -> StrainMeasure {
        StrainMeasure::SpatialIncrement
    }
    fn terms(&self) -> KinematicTerms {
        KinematicTerms {
            grad_map: true,
            geometric: true,
            ..Default::default()
        }
    }
    fn num_state(&self) -> usize {
        9
    }
    fn wgsl(&self) -> String {
        r#"
fn kinematics(kp: ptr<function, KinematicPoint>) {
    let f = (*kp).def_grad;
    let j = dot(f[0], cross(f[1], f[2]));
    let fit = mat3x3<real>(cross(f[1], f[2]), cross(f[2], f[0]), cross(f[0], f[1])) * (1.0 / j);
    var dh = (*kp).grad_u;
    for (var c = 0u; c < 3u; c++) {
        for (var r = 0u; r < 3u; r++) {
            dh[c][r] -= (*kp).state[3u * r + c];
            (*kp).state[3u * r + c] = (*kp).grad_u[c][r];
        }
    }
    let d = dh * transpose(fit);
    (*kp).strain = array<real, 6>(d[0][0], d[1][1], d[2][2], d[1][0] + d[0][1], d[2][1] + d[1][2], d[2][0] + d[0][2]);
    (*kp).grad_map = fit;
    (*kp).vol = j;
}"#
        .into()
    }
    fn cpu(&self) -> Option<&dyn CpuKinematics> {
        Some(self)
    }
}

impl CpuKinematics for Incremental {
    fn evaluate(&self, _: &GlobalData, kp: &mut KinematicPoint) {
        let fi = inverse(&kp.def_grad);
        let dh = mat(|i, j| kp.grad_u[i][j] - kp.state[3 * i + j]);
        kp.strain = voigt_strain(&mul(&dh, &fi));
        kp.grad_map = transpose(&fi);
        kp.vol = det(&kp.def_grad);
        kp.state = kp.grad_u.concat();
    }
}

// ------------------------------------------------------------------ laws ---

const LAM: f64 = 120.0;
const MU: f64 = 80.0;

/// `log` for `real`: Vulkan's built-in has no f64 version, so use the atanh series, which is ample for the J of these tests.
const LOG_WGSL: &str = r#"
fn nh_log(x: real) -> real {
    let y = (x - 1.0) / (x + 1.0);
    var t = y;
    var s = y;
    for (var k = 3u; k < 60u; k += 2u) { t *= y * y; s += t / real(k); }
    return 2.0 * s;
}"#;

/// Compressible neo-Hookean material written directly in terms of F,
/// `sigma = (mu (F F^T - I) + lam ln J I) / J`.
struct NeoHookeCauchy;

impl ConstitutiveLaw for NeoHookeCauchy {
    fn name(&self) -> &str {
        "neo_hooke"
    }
    fn accepts(&self, m: StrainMeasure) -> bool {
        m == StrainMeasure::SpatialIncrement
    }
    fn fields(&self) -> Vec<FieldSpec> {
        Vec::new()
    }
    fn wgsl(&self) -> String {
        format!(
            "const NH_LAM: real = {LAM:?};\nconst NH_MU: real = {MU:?};\n{}",
            r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let f = (*mp).def_grad;
    let j = dot(f[0], cross(f[1], f[2]));
    let b = f * transpose(f);
    let p = NH_LAM * nh_log(j);
    (*mp).stress = array<real, 6>(
        (NH_MU * (b[0][0] - 1.0) + p) / j, (NH_MU * (b[1][1] - 1.0) + p) / j,
        (NH_MU * (b[2][2] - 1.0) + p) / j,
        NH_MU * b[1][0] / j, NH_MU * b[2][1] / j, NH_MU * b[2][0] / j);
    for (var i = 0u; i < 3u; i++) {
        for (var k = 0u; k < 3u; k++) { (*mp).tangent[6u * i + k] = NH_LAM / j; }
        (*mp).tangent[7u * i] += 2.0 * (NH_MU - p) / j;
        (*mp).tangent[7u * (i + 3u)] = (NH_MU - p) / j;
    }
}
"#
        ) + LOG_WGSL
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl CpuConstitutiveLaw for NeoHookeCauchy {
    fn evaluate(&self, _: &GlobalData, mp: &mut MaterialPoint) {
        let j = det(&mp.def_grad);
        let b = mul(&mp.def_grad, &transpose(&mp.def_grad));
        let p = LAM * j.ln();
        for (a, (i, k)) in PAIRS.into_iter().enumerate() {
            mp.stress[a] = (MU * b[i][k] + if i == k { p - MU } else { 0.0 }) / j;
        }
        for i in 0..3 {
            for k in 0..3 {
                mp.tangent[i][k] = LAM / j;
            }
            mp.tangent[i][i] += 2.0 * (MU - p) / j;
            mp.tangent[i + 3][i + 3] = (MU - p) / j;
        }
    }
}

/// Rate form `sigma += C d_eps` without rotation terms (host only; valid for
/// the pure stretch it is tested with).
struct Hypoelastic;

impl ConstitutiveLaw for Hypoelastic {
    fn name(&self) -> &str {
        "hypo"
    }
    fn accepts(&self, m: StrainMeasure) -> bool {
        m == StrainMeasure::SpatialIncrement
    }
    fn fields(&self) -> Vec<FieldSpec> {
        Vec::new()
    }
    fn num_state(&self) -> usize {
        6
    }
    fn wgsl(&self) -> String {
        String::new()
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl CpuConstitutiveLaw for Hypoelastic {
    fn evaluate(&self, _: &GlobalData, mp: &mut MaterialPoint) {
        let tr = mp.strain[0] + mp.strain[1] + mp.strain[2];
        for i in 0..3 {
            mp.state[i] += LAM * tr + 2.0 * MU * mp.strain[i];
            mp.state[i + 3] += MU * mp.strain[i + 3];
        }
        mp.stress.copy_from_slice(&mp.state);
    }
}

// --------------------------------------------------------------- helpers ---

/// Deterministic pseudo-random numbers in [-1, 1].
fn rnd(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x % 2_000_001) as f64 / 1_000_000.0 - 1.0
}

fn model(n: usize, distort: f64, plugin: Hex8Plugin) -> (GlobalData, PluginManager) {
    let (mut coords, conn) = mesh_gen::box_hex8(n, n, n, 1.0, 1.0, 1.0);
    for (i, x) in coords.iter_mut().enumerate() {
        *x += distort * rnd(i);
    }
    let kernels: Vec<String> = plugin
        .kernels()
        .iter()
        .map(|k| k.name().to_string())
        .collect();
    let kernels: Vec<&str> = kernels.iter().map(String::as_str).collect();
    let mut data = GlobalData::new(3, 3, coords).unwrap();
    data.add_block("solid", 8, &conn, &kernels).unwrap();
    let mut p = PluginManager::new();
    p.add(plugin).unwrap();
    p.setup(&mut data).unwrap();
    (data, p)
}

/// Built-in formulation with the constants `LAM`, `MU`.
fn builtin(n: usize, distort: f64, plugin: Hex8Plugin) -> (GlobalData, PluginManager) {
    let (mut data, p) = model(n, distort, plugin);
    let e = MU * (3.0 * LAM + 2.0 * MU) / (LAM + MU);
    data.field_mut("youngs_modulus").unwrap().data.fill(e);
    let nu = LAM / (2.0 * (LAM + MU));
    data.field_mut("poisson_ratio").unwrap().data.fill(nu);
    (data, p)
}
fn tl_plugin() -> Hex8Plugin {
    Hex8Plugin::with_kinematics(TotalLagrangian, NeoHookean::Material).unwrap()
}
fn ul_plugin() -> Hex8Plugin {
    Hex8Plugin::with_kinematics(UpdatedLagrangian, NeoHookean::Spatial).unwrap()
}
fn tl(n: usize) -> (GlobalData, PluginManager) {
    builtin(n, 0.04, tl_plugin())
}
fn ul(n: usize) -> (GlobalData, PluginManager) {
    builtin(n, 0.04, ul_plugin())
}
fn incremental(n: usize) -> (GlobalData, PluginManager) {
    let p = Hex8Plugin::with_kinematics(Incremental, NeoHookeCauchy).unwrap();
    model(n, 0.04, p)
}

/// `x -> f x` plus a random perturbation.
fn deform(data: &mut GlobalData, f: &Mat, noise: f64, seed: usize) {
    for n in 0..data.num_nodes() {
        let x = data.coords().entity(n).to_vec();
        for c in 0..3 {
            let v = (0..3).map(|j| f[c][j] * x[j]).sum::<f64>() - x[c];
            data.field_mut(names::DISPLACEMENT).unwrap().set(
                n,
                c,
                v + noise * rnd(3 * n + c + seed),
            );
        }
    }
}

const STRETCH: Mat = [[1.2, 0.3, 0.0], [-0.1, 0.9, 0.2], [0.1, 0.0, 1.1]];

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}
fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    max_abs(&d) / max_abs(b)
}

// ----------------------------------------------------------------- tests ---

#[test]
fn finite_strain_tangents_are_consistent() {
    for (mut data, plugins) in [tl(2), ul(2), incremental(2)] {
        deform(&mut data, &STRETCH, 0.03, 1);
        let (k, _) = cpu::assemble(&mut data.clone(), &plugins).unwrap();
        let h = 1e-5;
        let mut err = 0.0f64;
        for j in 0..data.num_dofs() {
            let r = |s: f64| {
                let mut d = data.clone();
                d.field_mut(names::DISPLACEMENT).unwrap().data[j] += s * h;
                cpu::assemble(&mut d, &plugins).unwrap().1
            };
            let (rp, rm) = (r(1.0), r(-1.0));
            for i in 0..data.num_dofs() {
                let kij = k.pattern.find(i, j).map_or(0.0, |s| k.values[s]);
                err = err.max(((rp[i] - rm[i]) / (2.0 * h) - kij).abs());
            }
        }
        let e = err / max_abs(&k.values);
        assert!(e < 1e-7, "{:?}: {e:e}", plugins.plugin_names());
    }
}

/// All formulations of one material must give the same residual and tangent.
#[test]
fn formulations_agree() {
    let assemble = |(mut data, plugins): (GlobalData, PluginManager)| {
        deform(&mut data, &STRETCH, 0.03, 1);
        cpu::assemble(&mut data, &plugins).unwrap()
    };
    let (k, r) = assemble(incremental(3));
    for m in [tl(3), ul(3)] {
        let (kb, rb) = assemble(m);
        let (k, r) = (rel_err(&kb.values, &k.values), rel_err(&rb, &r));
        assert!(k < 1e-12 && r < 1e-12, "K {k:e}  R {r:e}");
    }
}

#[test]
fn rigid_rotation_is_stress_free() {
    let (s, c) = 1.0f64.sin_cos();
    let rot = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
    for (mut data, plugins) in [tl(2), ul(2), incremental(2)] {
        deform(&mut data, &rot, 0.0, 0);
        let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
        assert!(max_abs(&r) < 1e-12 * MU, "{:e}", max_abs(&r));
    }
}

/// Kinematic and material history together: integrating the rate form over a
/// uniaxial stretch converges to `(lam + 2 mu) ln(stretch)`.
#[test]
fn incremental_history_integrates_the_log_strain() {
    let exact = (LAM + 2.0 * MU) * 1.5f64.ln();
    let run = |steps: usize| {
        let p = Hex8Plugin::with_kinematics(Incremental, Hypoelastic).unwrap();
        let (mut data, plugins) = model(1, 0.0, p);
        for i in 1..=steps {
            let l = 1.0 + 0.5 * i as f64 / steps as f64;
            let f = [[l, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            deform(&mut data, &f, 0.0, 0);
            // an extra iteration must not add another increment
            cpu::assemble(&mut data, &plugins).unwrap();
            cpu::assemble(&mut data, &plugins).unwrap();
            cpu::run_stage(&mut data, &plugins, COMMIT_STATE).unwrap();
        }
        (data.field("stress").unwrap().get(0, 0) - exact).abs() / exact
    };
    let (coarse, fine) = (run(50), run(500));
    assert!(fine < 1e-3, "{fine:e}");
    assert!((coarse / fine - 10.0).abs() < 0.5, "not first order");
}

#[test]
fn incompatible_law_and_kinematics_are_rejected() {
    // small-strain law on finite kinematics, and PK2 law on Cauchy kinematics
    assert!(Hex8::with_kinematics(TotalLagrangian, LinearElastic).is_err());
    assert!(Hex8::with_kinematics(TotalLagrangian, NeoHookean::Spatial).is_err());
    let e = Hex8::with_kinematics(UpdatedLagrangian, NeoHookean::Material)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("Almansi"), "{e}");
    assert!(Hex8::with_kinematics(SmallStrain, LinearElastic).is_ok());
}

#[test]
fn gpu_matches_cpu_for_finite_strain() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    for (prec, tol) in [(Precision::F32, 5e-6), (Precision::F64, 1e-12)] {
        if prec == Precision::F64 && !ctx.supports_f64() {
            continue;
        }
        for (mut data, plugins) in [tl(3), ul(3), incremental(3)] {
            let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, prec).unwrap();
            for seed in [1, 100] {
                deform(&mut data, &STRETCH, 0.03, seed);
                asm.upload_field(&data, names::DISPLACEMENT).unwrap();
                asm.assemble();
                asm.run_stage(COMMIT_STATE);
                let (kc, rc) = cpu::assemble(&mut data, &plugins).unwrap();
                cpu::run_stage(&mut data, &plugins, COMMIT_STATE).unwrap();
                let k = rel_err(&asm.download_stiffness().unwrap().values, &kc.values);
                let r = rel_err(&asm.download_residual().unwrap(), &rc);
                eprintln!("{prec:?} {:?}: K {k:.1e} R {r:.1e}", plugins.plugin_names());
                assert!(k < tol && r < tol, "K {k:e} R {r:e}");
                if data.fields.contains("hex8_inc_neo_hooke_state_old") {
                    let mut g = data.clone();
                    let name = "hex8_inc_neo_hooke_state_old";
                    asm.download_field(&mut g, name).unwrap();
                    let (a, b) = (g.field(name).unwrap(), data.field(name).unwrap());
                    assert!(rel_err(&a.data, &b.data) < tol);
                }
            }
        }
    }
}

/// `stress` of a uniform deformation against the closed form in F, including
/// large volume changes, on the host and on the device.
#[test]
fn stress_matches_closed_form() {
    let ctx = GpuContext::new().ok();
    let diag = |d: [f64; 3]| mat(|i, j| if i == j { d[i] } else { 0.0 });
    for f in [
        STRETCH,
        diag([3.0, 2.0, 4.0]),
        diag([0.3, 0.5, 0.4]),
        diag([1.0, 1.0, 0.8]),
    ] {
        let j = det(&f);
        let p = LAM * j.ln();
        let b = mul(&f, &transpose(&f));
        let fi = inverse(&f);
        let ci = mul(&fi, &transpose(&fi));
        let id = |i, k| if i == k { 1.0 } else { 0.0 };
        let cauchy = PAIRS.map(|(i, k)| (MU * (b[i][k] - id(i, k)) + p * id(i, k)) / j);
        let pk2 = PAIRS.map(|(i, k)| MU * (id(i, k) - ci[i][k]) + p * ci[i][k]);
        for (plugin, exact, j2) in [
            (tl_plugin(), pk2, j * j),
            (ul_plugin(), cauchy, 1.0 / (j * j)),
        ] {
            let (mut data, plugins) = builtin(2, 0.04, plugin);
            deform(&mut data, &f, 0.0, 0);
            cpu::assemble(&mut data, &plugins).unwrap();
            let s = data.field("stress").unwrap().entity(3);
            assert!(rel_err(s, &exact) < 1e-12, "{s:?} vs {exact:?}");
            let Some(ctx) = &ctx else { continue };
            // The kernels use 1 + d = j2, which is J^2 in the total and 1 / J^2
            // in the updated Lagrangian form. It loses digits where j2 is small:
            // one f32 rounding of d is an error of eps / (2 j2). Allow four.
            let tol32 = (2.0 * f32::EPSILON as f64 / j2).max(1e-5);
            for (prec, tol) in [(Precision::F32, tol32), (Precision::F64, 1e-12)] {
                if prec == Precision::F64 && !ctx.supports_f64() {
                    continue;
                }
                let asm = GpuAssembler::with_precision(ctx, &data, &plugins, prec).unwrap();
                asm.assemble();
                asm.download_field(&mut data, "stress").unwrap();
                let s = data.field("stress").unwrap().entity(3);
                assert!(rel_err(s, &exact) < tol, "{prec:?} {s:?} vs {exact:?}");
            }
        }
    }
}

/// At `u = 0` the stiffness is that of linear elasticity.
#[test]
fn small_strain_limit() {
    let (mut lin, pl) = builtin(3, 0.04, Hex8Plugin::new(LinearElastic));
    let k0 = cpu::assemble(&mut lin, &pl).unwrap().0;
    for (mut data, plugins) in [tl(3), ul(3)] {
        let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
        assert!(rel_err(&k.values, &k0.values) < 1e-14);
        assert_eq!(max_abs(&r), 0.0);
    }
}

/// `C - I` computed from F would lose nearly all digits here in f32.
#[test]
fn f32_keeps_small_strains() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    let f = mat(|i, j| STRETCH[i][j] * 1e-6 + if i == j { 1.0 - 1e-6 } else { 0.0 });
    for (mut data, plugins) in [tl(3), ul(3)] {
        deform(&mut data, &f, 0.0, 0);
        let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, Precision::F32).unwrap();
        asm.assemble();
        let r = asm.download_residual().unwrap();
        let e = rel_err(&r, &cpu::assemble(&mut data, &plugins).unwrap().1);
        eprintln!("{:?}: R {e:.1e}", plugins.plugin_names());
        assert!(e < 1e-4, "{e:e}");
    }
}

/// An inverted element must not pass as a valid state.
#[test]
fn inverted_elements_are_not_finite() {
    let ctx = GpuContext::new().ok();
    let bad = |r: &[f64]| r.iter().any(|v| !v.is_finite());
    let flip = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -0.9]];
    for (mut data, plugins) in [tl(1), ul(1)] {
        deform(&mut data, &flip, 0.0, 0);
        assert!(bad(&cpu::assemble(&mut data, &plugins).unwrap().1));
        let Some(ctx) = &ctx else { continue };
        for prec in [Precision::F32, Precision::F64] {
            if prec == Precision::F64 && !ctx.supports_f64() {
                continue;
            }
            let asm = GpuAssembler::with_precision(ctx, &data, &plugins, prec).unwrap();
            asm.assemble();
            assert!(bad(&asm.download_residual().unwrap()), "{prec:?}");
        }
    }
}

/// Slender cantilever under a dead tip load `P = 2 EI / L^2`, solved with
/// Newton's method. Tip displacements of the inextensible elastica:
/// 0.49346 L down and 0.16064 L back.
#[test]
fn large_deflection_matches_elastica() {
    let (nx, l, e) = (80, 10.0, 1200.0);
    let load = 2.0 * (e / 12.0) / (l * l);
    let mut tips = Vec::new();
    for plugin in [tl_plugin(), ul_plugin()] {
        let (coords, conn) = mesh_gen::box_hex8(nx, 2, 2, l, 1.0, 1.0);
        let mut data = GlobalData::new(3, 3, coords).unwrap();
        let name = plugin.name().to_string();
        data.add_block("beam", 8, &conn, &[&name]).unwrap();
        let mut plugins = PluginManager::new();
        plugins.add(plugin).unwrap();
        plugins.setup(&mut data).unwrap();
        data.field_mut("youngs_modulus").unwrap().data.fill(e);
        data.field_mut("poisson_ratio").unwrap().data.fill(0.0);

        let node = |i, j, k| i + (nx + 1) * (j + 3 * k);
        let mut bc = Vec::new();
        for (j, k) in (0..9).map(|n| (n % 3, n / 3)) {
            bc.extend((0..3).map(|c| (data.dof(node(0, j, k), c), 0.0)));
        }
        let steps = 4;
        let mut norms = Vec::new();
        for step in 1..=steps {
            for (j, k) in (0..9).map(|n| (n % 3, n / 3)) {
                let w = [0.25, 0.5, 0.25]; // consistent face load
                let p = -load * w[j] * w[k] * step as f64 / steps as f64;
                let f = data.field_mut(names::EXTERNAL_FORCE).unwrap();
                f.set(node(nx, j, k), 2, p);
            }
            norms.clear();
            loop {
                let (mut k, r) = cpu::assemble(&mut data, &plugins).unwrap();
                let mut rhs: Vec<f64> = r.iter().map(|v| -v).collect();
                solver::apply_dirichlet(&mut k, &mut rhs, &bc);
                norms.push(max_abs(&rhs) / load);
                if norms[norms.len() - 1] < 1e-8 {
                    break;
                }
                assert!(norms.len() < 15, "no convergence: {norms:?}");
                let mut du = vec![0.0; rhs.len()];
                let cg = solver::amg_pcg(&k, &data, &rhs, &mut du, 1e-10, 2000).unwrap();
                eprintln!(
                    "{name} step {step}: |R| {:.1e}, {} CG",
                    norms[norms.len() - 1],
                    cg.iterations
                );
                let u = data.field_mut(names::DISPLACEMENT).unwrap();
                u.data.iter_mut().zip(&du).for_each(|(u, d)| *u += d);
            }
        }
        let u = data.field(names::DISPLACEMENT).unwrap();
        let tip = u.entity(node(nx, 1, 1)).to_vec();
        eprintln!("{name}: tip {tip:?}  residuals {norms:?}");
        assert!((tip[2] / l + 0.49346).abs() < 0.01 * 0.49346, "{tip:?}");
        assert!((tip[0] / l + 0.16064).abs() < 0.02 * 0.16064, "{tip:?}");
        tips.push(tip);
    }
    assert!(rel_err(&tips[0], &tips[1]) < 1e-8);
}
