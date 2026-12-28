//! Triangle with an embedded crack (SKON).
//!
//! The cracks here are given. The tracking that finds the path of a growing crack is part
//! of `examples/l_panel_crack.rs` and described there.

use prisma::elements::EmbeddedCrackPlugin;
use prisma::elements::embedded_crack::commit;
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::*;

const E: f64 = 30_000.0;
const FT: f64 = 3.0;
const GF: f64 = 0.1;
const THICKNESS: f64 = 10.0;
const LENGTH: f64 = 100.0;
const HEIGHT: f64 = 60.0;
const NX: usize = 10;
const NY: usize = 7;

/// Deterministic pseudo random number in [-1, 1).
fn rnd(i: usize) -> f64 {
    let mut z = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// Distorted mesh of nearly equilateral triangles and a straight crack through
/// `(LENGTH/2, HEIGHT/2)` with the unit normal `n`.
fn strip(nu: f64, n: [f64; 2]) -> (GlobalData, PluginManager) {
    let mut coords = Vec::new();
    for j in 0..=NY {
        for i in 0..=NX {
            let (x, id) = (i as f64 + 0.5 * (j % 2) as f64, coords.len());
            coords.push(LENGTH / NX as f64 * (x + 0.08 * rnd(id)));
            coords.push(HEIGHT / NY as f64 * (j as f64 + 0.08 * rnd(id + 1)));
        }
    }
    let mut conn = Vec::new();
    for j in 0..NY {
        for i in 0..NX {
            let a = (j * (NX + 1) + i) as u32;
            let (b, c, d) = (a + 1, a + NX as u32 + 2, a + NX as u32 + 1);
            conn.extend(match j % 2 {
                0 => [a, b, d, b, c, d],
                _ => [a, b, c, a, c, d],
            });
        }
    }
    let mut data = GlobalData::new(2, 2, coords).unwrap();
    data.add_block("strip", 3, &conn, &["t3_embedded_crack"])
        .unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(EmbeddedCrackPlugin).unwrap();
    plugins.setup(&mut data).unwrap();
    for (name, v) in [
        ("youngs_modulus", E),
        ("poisson_ratio", nu),
        ("thickness", THICKNESS),
        ("tensile_strength", FT),
        ("fracture_energy", GF),
        ("shear_ratio", 0.8),
    ] {
        data.field_mut(name).unwrap().fill(v);
    }
    for e in 0..data.num_elements() {
        let side: Vec<f64> = (data.element_nodes(e).iter())
            .map(|&a| f64::from(u8::from(positive(&data, a as usize, n))))
            .collect();
        if side.contains(&0.0) && side.contains(&1.0) {
            data.field_mut("crack_side")
                .unwrap()
                .entity_mut(e)
                .copy_from_slice(&side);
            data.field_mut("crack_normal")
                .unwrap()
                .entity_mut(e)
                .copy_from_slice(&n);
        }
    }
    (data, plugins)
}
fn positive(data: &GlobalData, node: usize, n: [f64; 2]) -> bool {
    let x = data.coords().entity(node);
    (x[0] - 0.5 * LENGTH) * n[0] + (x[1] - 0.5 * HEIGHT) * n[1] > 0.0
}

/// The two parts of the strip move apart under uniform stress. SKON reproduces
/// this state exactly on any mesh: the parts are not strained by the opening, and
/// the stress balances the traction. Then the crack unloads to the origin.
#[test]
fn separation_of_a_distorted_mesh_is_exact() {
    let nu = 0.2;
    for (n, shear) in [([1.0, 0.0], 0.0), ([1.0, 0.0], 0.4), ([0.8, 0.6], 0.3)] {
        let (mut data, plugins) = strip(nu, n);
        let m = [-n[1], n[0]];
        let mut k = 0.0;
        for wn in [0.001, 0.01, 0.05, 0.02, 0.1] {
            let w: [f64; 2] = [wn, shear * wn];
            let size = w[0].hypot(0.8 * w[1]);
            k = size.max(k);
            let secant = FT * (-FT * k / GF).exp() / k;
            let t = [secant * w[0], 0.64 * secant * w[1]];
            // the stress along the crack is arbitrary
            let along = 0.5;
            let s = |i: usize, j: usize| {
                t[0] * n[i] * n[j] + t[1] * (n[i] * m[j] + m[i] * n[j]) + along * m[i] * m[j]
            };
            let (sx, sy, sxy) = (s(0, 0), s(1, 1), s(0, 1));
            let shear_strain = (1.0 + nu) * sxy / E;
            for a in 0..data.num_nodes() {
                let x = data.coords().entity(a).to_vec();
                let side = f64::from(u8::from(positive(&data, a, n)));
                let u = [
                    (sx - nu * sy) / E * x[0] + shear_strain * x[1],
                    shear_strain * x[0] + (sy - nu * sx) / E * x[1],
                ];
                for i in 0..2 {
                    let jump = side * (w[0] * n[i] + w[1] * m[i]);
                    data.field_mut("displacement")
                        .unwrap()
                        .set(a, i, u[i] + jump);
                }
            }
            let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
            for e in 0..data.num_elements() {
                let get = |name: &str| data.field(name).unwrap().entity(e).to_vec();
                let v = get("stress");
                for (a, b) in [(v[0], sx), (v[1], sy), (v[3], sxy)] {
                    assert!((a - b).abs() < 1e-9 * FT, "{n:?} {w:?}: {a} {b}");
                }
                if get("crack_normal") != [0.0; 2] {
                    let v = get("crack_opening");
                    assert!((v[0] - w[0]).hypot(v[1] - w[1]) < 1e-12, "{v:?} {w:?}");
                    assert!((get("crack_max_opening")[0] - k).abs() < 1e-12);
                }
            }
            for a in 0..data.num_nodes() {
                let (i, j) = (a % (NX + 1), a / (NX + 1));
                if (1..NX).contains(&i) && (1..NY).contains(&j) {
                    assert!(r[2 * a].hypot(r[2 * a + 1]) < 1e-9 * FT * THICKNESS * LENGTH);
                }
            }
            commit(&mut data).unwrap();
        }
    }
}

/// Inclined crack, arbitrary displacement and history: some cracks open, some
/// unload, some are closed.
fn arbitrary() -> (GlobalData, PluginManager) {
    let (mut data, plugins) = strip(0.2, [0.8, 0.6]);
    for n in 0..data.num_nodes() {
        let jump = if positive(&data, n, [0.8, 0.6]) {
            0.02
        } else {
            0.0
        };
        for c in 0..2 {
            let v = jump * [1.0, 0.5][c] + 0.02 * rnd(2 * n + c);
            data.field_mut("displacement").unwrap().set(n, c, v);
        }
    }
    for e in 0..data.num_elements() {
        if data.field("crack_normal").unwrap().get(e, 0) != 0.0 {
            let k = (0.02 + 0.03 * rnd(e)).max(0.0);
            data.field_mut("crack_history").unwrap().set(e, 0, k);
        }
    }
    (data, plugins)
}

#[test]
fn tangent_is_the_derivative_of_the_residual() {
    let (mut data, plugins) = arbitrary();
    let (k, _) = cpu::assemble(&mut data, &plugins).unwrap();
    let (mut loading, mut unloading, mut closed, mut unsymmetric) = (0, 0, 0, false);
    for e in 0..data.num_elements() {
        let get = |name: &str| data.field(name).unwrap().get(e, 0);
        if get("crack_normal") != 0.0 {
            let load = get("crack_max_opening") > get("crack_history");
            loading += usize::from(load);
            unloading += usize::from(!load && get("crack_opening") > 0.0);
            let slides = get("crack_max_opening") > 0.0;
            closed += usize::from(get("crack_opening") == 0.0 && slides);
            assert!(get("crack_opening") >= 0.0, "the crack overlaps");
        }
    }
    assert!(loading > 0 && unloading > 0 && closed > 0);
    let n = data.num_dofs();
    let scale = k.values.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    for j in 0..n {
        let h = 1e-8;
        let mut at = |s: f64| {
            data.field_mut("displacement").unwrap().data[j] += s;
            let r = cpu::assemble(&mut data, &plugins).unwrap().1;
            data.field_mut("displacement").unwrap().data[j] -= s;
            r
        };
        let (hi, lo) = (at(h), at(-h));
        for i in 0..n {
            let fd = (hi[i] - lo[i]) / (2.0 * h);
            let kij = k.get(i, j);
            assert!((kij - fd).abs() < 1e-6 * scale, "K[{i},{j}]: {kij} {fd}");
            unsymmetric |= (kij - k.get(j, i)).abs() > 1e-3 * scale;
        }
    }
    assert!(unsymmetric);
}

/// `n . sigma = t(w)`, the static condition of SKON, and the cohesive law.
#[test]
fn traction_balances_the_stress() {
    let (mut data, plugins) = arbitrary();
    cpu::assemble(&mut data, &plugins).unwrap();
    let n = [0.8, 0.6];
    for e in 0..data.num_elements() {
        let get = |name: &str| data.field(name).unwrap().entity(e).to_vec();
        if get("crack_normal")[0] == 0.0 {
            continue;
        }
        let (s, t, w) = (get("stress"), get("crack_traction"), get("crack_opening"));
        let v = [s[0] * n[0] + s[3] * n[1], s[3] * n[0] + s[1] * n[1]];
        assert!((v[0] * n[0] + v[1] * n[1] - t[0]).abs() < 1e-9);
        assert!((v[1] * n[0] - v[0] * n[1] - t[1]).abs() < 1e-9);
        let k = get("crack_max_opening")[0];
        if k > get("crack_history")[0] && w[0] > 0.0 {
            let size = |n: f64, s: f64| n.hypot(s);
            assert!((size(w[0], 0.8 * w[1]) - k).abs() < 1e-12);
            assert!((size(t[0], t[1] / 0.8) - FT * (-FT * k / GF).exp()).abs() < 1e-9);
        }
    }
}

#[test]
fn gpu_matches_cpu() {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let mut precisions = vec![(Precision::F32, 2e-4)];
    if ctx.supports_f64() {
        precisions.push((Precision::F64, 1e-11));
    }
    let close = |a: &[f64], b: &[f64], tol: f64, what: &str| {
        let scale = b.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() <= tol * scale, "{what}: {a} {b}");
        }
    };
    let (mut data, plugins) = arbitrary();
    let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
    for (precision, tol) in precisions {
        let what = format!("{precision:?}");
        let mut d = data.clone();
        let asm = GpuAssembler::with_precision(&ctx, &d, &plugins, precision).unwrap();
        asm.assemble();
        let values = asm.download_stiffness().unwrap().values;
        close(&values, &k.values, tol, &what);
        close(&asm.download_residual().unwrap(), &r, tol, &what);
        for name in [
            "stress",
            "crack_opening",
            "crack_traction",
            "crack_max_opening",
        ] {
            d.field_mut(name).unwrap().fill(0.0);
            asm.download_field(&mut d, name).unwrap();
            let expected = &data.field(name).unwrap().data;
            close(&d.field(name).unwrap().data, expected, tol, name);
        }
    }
}

#[test]
fn vtk_line_has_a_cell_for_each_segment() {
    let file = std::env::temp_dir().join(format!("prisma_line_{}.vtk", std::process::id()));
    let read = || std::fs::read_to_string(&file).unwrap();
    let points = [[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [2.0, 0.5, 0.0]];
    let heat = [("heat", 1, vec![5.0, 6.0, 7.0])];
    let opening = [("opening", 2, vec![1.0, 2.0, 3.0, 4.0])];
    io::write_vtk_line(&points, &heat, &opening, &file).unwrap();
    let text = read();
    assert!(text.contains("POINTS 3 double\n0 0 0\n1 0.5 0\n2 0.5 0\n"));
    assert!(text.contains("LINES 2 6\n2 0 1\n2 1 2\nPOINT_DATA 3\n"));
    assert!(text.contains("heat 1 3 double\n5e0\n6e0\n7e0\nCELL_DATA 2\n"));
    assert!(text.ends_with("opening 2 2 double\n1e0 2e0\n3e0 4e0\n"));
    // a crack that has not started
    io::write_vtk_line(&[], &[], &[("opening", 2, vec![])], &file).unwrap();
    assert!(read().contains("POINTS 0 double\nLINES 0 0\nPOINT_DATA 0\n"));
    // one value too few
    assert!(io::write_vtk_line(&points, &opening, &[], &file).is_err());
    assert!(io::write_vtk_line(&points, &[], &heat, &file).is_err());
    std::fs::remove_file(&file).unwrap();
}

/// ParaView warps a mesh only by a field with three components.
#[test]
fn vtk_displacement_in_2d_has_three_components() {
    let file = std::env::temp_dir().join(format!("prisma_2d_{}.vtk", std::process::id()));
    let (mut data, _) = strip(0.2, [1.0, 0.0]);
    data.field_mut("displacement").unwrap().set(0, 0, 0.25);
    data.field_mut("displacement").unwrap().set(0, 1, 0.5);
    io::write_vtk(&data, &file).unwrap();
    let text = std::fs::read_to_string(&file).unwrap();
    std::fs::remove_file(&file).unwrap();
    let n = data.num_nodes();
    assert!(text.contains(&format!(
        "POINT_DATA {n}\nVECTORS displacement double\n2.5e-1 5e-1 0e0\n"
    )));
    // not a vector in space
    assert!(text.contains(&format!("crack_opening 2 {} double\n", data.num_elements())));
}
