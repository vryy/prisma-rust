//! Checks that the `Kinematics` interface carries finite strain: total and
//! updated Lagrangian formulations, defined here through the public API only.
#![allow(clippy::needless_range_loop)]

use prisma::elements::{Hex8, Hex8Plugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::LinearElastic;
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

struct TotalLagrangian;

impl Kinematics for TotalLagrangian {
    fn name(&self) -> &str {
        "tl"
    }
    fn strain_measure(&self) -> StrainMeasure {
        StrainMeasure::GreenLagrange
    }
    fn terms(&self) -> KinematicTerms {
        KinematicTerms {
            disp_map: true,
            geometric: true,
            ..Default::default()
        }
    }
    fn wgsl(&self) -> String {
        r#"
fn kinematics(kp: ptr<function, KinematicPoint>) {
    let h = (*kp).grad_u;
    let e = 0.5 * (h + transpose(h) + transpose(h) * h);
    (*kp).strain = array<real, 6>(e[0][0], e[1][1], e[2][2], 2.0 * e[1][0], 2.0 * e[2][1], 2.0 * e[2][0]);
    (*kp).disp_map = (*kp).def_grad;
}"#
        .into()
    }
    fn cpu(&self) -> Option<&dyn CpuKinematics> {
        Some(self)
    }
}

impl CpuKinematics for TotalLagrangian {
    fn evaluate(&self, _: &GlobalData, kp: &mut KinematicPoint) {
        let h = kp.grad_u;
        let hth = mul(&transpose(&h), &h);
        kp.strain = voigt_strain(&mat(|i, j| h[i][j] + 0.5 * hth[i][j]));
        kp.disp_map = kp.def_grad;
    }
}

/// Integrates over the current configuration. Keeps the committed `grad_u` as
/// history and passes the strain increment since then to the law.
struct UpdatedLagrangian;

impl Kinematics for UpdatedLagrangian {
    fn name(&self) -> &str {
        "ul"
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

impl CpuKinematics for UpdatedLagrangian {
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

/// Compressible neo-Hookean, `S = mu (I - C^-1) + lam ln J C^-1`.
struct NeoHookePk2;

impl ConstitutiveLaw for NeoHookePk2 {
    fn name(&self) -> &str {
        "neo_hooke"
    }
    fn accepts(&self, m: StrainMeasure) -> bool {
        m == StrainMeasure::GreenLagrange
    }
    fn fields(&self) -> Vec<FieldSpec> {
        Vec::new()
    }
    fn wgsl(&self) -> String {
        format!(
            "const NH_LAM: real = {LAM:?};\nconst NH_MU: real = {MU:?};\n{}",
            r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    var rows = array<u32, 6>(0u, 1u, 2u, 0u, 1u, 0u);
    var cols = array<u32, 6>(0u, 1u, 2u, 1u, 2u, 2u);
    let f = (*mp).def_grad;
    let j = dot(f[0], cross(f[1], f[2]));
    let fit = mat3x3<real>(cross(f[1], f[2]), cross(f[2], f[0]), cross(f[0], f[1])) * (1.0 / j);
    var ci = transpose(fit) * fit;
    let p = NH_LAM * nh_log(j);
    for (var a = 0u; a < 6u; a++) {
        let i = rows[a]; let k = cols[a];
        (*mp).stress[a] = (p - NH_MU) * ci[k][i];
        if (a < 3u) { (*mp).stress[a] += NH_MU; }
        for (var b = 0u; b < 6u; b++) {
            let m = rows[b]; let n = cols[b];
            (*mp).tangent[6u * a + b] = NH_LAM * ci[k][i] * ci[n][m]
                + (NH_MU - p) * (ci[m][i] * ci[n][k] + ci[n][i] * ci[m][k]);
        }
    }
}
"#,
        ) + LOG_WGSL
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

/// `log` for `real`: Vulkan's built-in has no f64 version, so use the atanh series, which is ample for the J of these tests.
const LOG_WGSL: &str = r#"
fn nh_log(x: real) -> real {
    let y = (x - 1.0) / (x + 1.0);
    var t = y;
    var s = y;
    for (var k = 3u; k < 60u; k += 2u) { t *= y * y; s += t / real(k); }
    return 2.0 * s;
}"#;

impl CpuConstitutiveLaw for NeoHookePk2 {
    fn evaluate(&self, _: &GlobalData, mp: &mut MaterialPoint) {
        let fi = inverse(&mp.def_grad);
        let ci = mul(&fi, &transpose(&fi));
        let p = LAM * det(&mp.def_grad).ln();
        for (a, (i, k)) in PAIRS.into_iter().enumerate() {
            mp.stress[a] = (p - MU) * ci[i][k] + if i == k { MU } else { 0.0 };
            for (b, (m, n)) in PAIRS.into_iter().enumerate() {
                mp.tangent[a][b] = LAM * ci[i][k] * ci[m][n]
                    + (MU - p) * (ci[i][m] * ci[k][n] + ci[i][n] * ci[k][m]);
            }
        }
    }
}

/// The same material in spatial form,
/// `sigma = (mu (F F^T - I) + lam ln J I) / J`.
struct NeoHookeCauchy;

impl ConstitutiveLaw for NeoHookeCauchy {
    fn name(&self) -> &str {
        "neo_hooke"
    }
    fn accepts(&self, m: StrainMeasure) -> bool {
        matches!(m, StrainMeasure::Almansi | StrainMeasure::SpatialIncrement)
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

fn tl(n: usize) -> (GlobalData, PluginManager) {
    let p = Hex8Plugin::with_kinematics(TotalLagrangian, NeoHookePk2).unwrap();
    model(n, 0.04, p)
}
fn ul(n: usize) -> (GlobalData, PluginManager) {
    let p = Hex8Plugin::with_kinematics(UpdatedLagrangian, NeoHookeCauchy).unwrap();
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
    for (mut data, plugins) in [tl(2), ul(2)] {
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

/// Two formulations of one material must give the same residual and tangent.
#[test]
fn total_and_updated_lagrangian_agree() {
    let ((mut dt, pt), (mut du, pu)) = (tl(3), ul(3));
    for d in [&mut dt, &mut du] {
        deform(d, &STRETCH, 0.03, 1);
    }
    let (kt, rt) = cpu::assemble(&mut dt, &pt).unwrap();
    let (ku, ru) = cpu::assemble(&mut du, &pu).unwrap();
    let (k, r) = (rel_err(&ku.values, &kt.values), rel_err(&ru, &rt));
    assert!(k < 1e-12 && r < 1e-12, "K {k:e}  R {r:e}");
}

#[test]
fn rigid_rotation_is_stress_free() {
    let (s, c) = 1.0f64.sin_cos();
    let rot = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
    for (mut data, plugins) in [tl(2), ul(2)] {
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
        let p = Hex8Plugin::with_kinematics(UpdatedLagrangian, Hypoelastic).unwrap();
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
    let e = Hex8::with_kinematics(UpdatedLagrangian, NeoHookePk2)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("SpatialIncrement"), "{e}");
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
        for (mut data, plugins) in [tl(3), ul(3)] {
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
                if data.fields.contains("hex8_ul_neo_hooke_state_old") {
                    let mut g = data.clone();
                    let name = "hex8_ul_neo_hooke_state_old";
                    asm.download_field(&mut g, name).unwrap();
                    let (a, b) = (g.field(name).unwrap(), data.field(name).unwrap());
                    assert!(rel_err(&a.data, &b.data) < tol);
                }
            }
        }
    }
}
