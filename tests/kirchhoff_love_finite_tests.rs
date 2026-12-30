//! Kirchhoff-Love shell in finite strain, total and updated Lagrangian, and with laws for
//! small strain.

use prisma::arc_length::ArcLengthOptions;
use prisma::elements::{KirchhoffLove, KirchhoffLovePlugin, Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{
    FiniteMohrCoulomb, Gtn, GtnParameters, IsotropicHardening, LinearElastic, MetalPlasticity,
    MohrCoulombParameters, NeoHookean, StVenantKirchhoff,
};
use prisma::nurbs::{NurbsMesh, Patch, arc};
use prisma::statics::{LoadPath, Statics, StaticsOptions};
use prisma::*;

type V3 = [f64; 3];
type M3 = [V3; 3];

/// Model with the element `shell` on all of the mesh.
fn model(mesh: &NurbsMesh, shell: &KirchhoffLove) -> (GlobalData, PluginManager) {
    let mut plugins = PluginManager::new();
    plugins
        .add(KirchhoffLovePlugin::from(shell.clone()))
        .unwrap();
    let mut data = GlobalData::new(3, 3, mesh.coords.clone()).unwrap();
    let elems = shell.add_block(&mut data, "shell", mesh).unwrap();
    plugins.setup(&mut data).unwrap();
    shell.init_block(&mut data, elems, mesh).unwrap();
    (data, plugins)
}
fn fill(data: &mut GlobalData, values: &[(&str, f64)]) {
    for (name, v) in values {
        data.field_mut(name).unwrap().fill(*v);
    }
}
const ELASTIC: [(&str, f64); 3] = [
    ("youngs_modulus", 200.0),
    ("poisson_ratio", 0.3),
    ("thickness", 0.1),
];
const PLASTIC: [(&str, f64); 2] = [("yield_stress", 2.0), ("hardening_modulus", 20.0)];
const SOIL: MohrCoulombParameters = MohrCoulombParameters {
    cohesion: 20.0,
    friction_angle: 30.0,
    dilation_angle: 5.0,
};

fn small_mises() -> MetalPlasticity<IsotropicHardening> {
    MetalPlasticity::small_strain(IsotropicHardening::linear())
}
fn mises() -> MetalPlasticity<IsotropicHardening> {
    MetalPlasticity::finite_strain(IsotropicHardening::linear())
}
fn finite(degree: usize, law: impl ConstitutiveLaw + 'static) -> KirchhoffLove {
    KirchhoffLove::finite_strain(degree, law).unwrap()
}

fn rnd(i: usize) -> f64 {
    let x = (i as f64 * 12.9898 + 4.1414).sin() * 43758.5453;
    2.0 * (x - x.floor()) - 1.0
}

/// Doubly curved, distorted, and rational.
fn curved(degree: usize) -> NurbsMesh {
    let u = arc(1.1);
    let patch = Patch::new([2, 2], |i, j| {
        let (s, w) = (0.5 * j as f64, 1.0 + 0.2 * rnd(3 * i + j).abs());
        let [x, y, q] = u[i];
        let r = 1.0 + 0.3 * s * s;
        [w * x * r, w * y * r + 0.1 * w * q * s, w * q * s, w * q]
    });
    patch.refine(degree, [2, 2]).unwrap()
}
fn plane(degree: usize, n: [usize; 2], size: [f64; 2]) -> NurbsMesh {
    let patch = Patch::new([1, 1], |i, j| {
        [size[0] * i as f64, size[1] * j as f64, 0.0, 1.0]
    });
    patch.refine(degree, n).unwrap()
}

fn mul(a: &M3, b: &M3) -> M3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
fn apply(a: &M3, v: &[f64]) -> V3 {
    a.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2])
}
/// About all three axes.
fn turn(angles: V3) -> M3 {
    let mut r = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (k, a) in angles.into_iter().enumerate() {
        let (i, j) = ((k + 1) % 3, (k + 2) % 3);
        let mut q = [[0.0; 3]; 3];
        q[k][k] = 1.0;
        (q[i][i], q[j][j], q[i][j], q[j][i]) = (a.cos(), a.cos(), -a.sin(), a.sin());
        r = mul(&q, &r);
    }
    r
}

fn norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m: f64, v| m.max(v.abs()))
}
fn close(a: &[f64], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len());
    let d: Vec<f64> = a.iter().zip(b).map(|(a, b)| a - b).collect();
    let error = norm(&d) / norm(b);
    println!("{what}: {error:.1e}");
    assert!(error < tol, "{what}: {error:e}");
}

/// A different displacement at every node, then a large rotation of the whole.
fn deform(data: &mut GlobalData, strain: f64, angles: V3) {
    let q = turn(angles);
    let x = data.coords().data.clone();
    let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
    for (a, (u, x)) in u.chunks_mut(3).zip(x.chunks(3)).enumerate() {
        let y = [0, 1, 2].map(|i| x[i] + strain * rnd(3 * a + i));
        let y = apply(&q, &y);
        (0..3).for_each(|i| u[i] = y[i] - x[i]);
    }
}
const FAR: V3 = [0.9, -2.1, 0.5];

fn set_soil_or_voids(name: &str, data: &mut GlobalData) {
    let elems = 0..data.num_elements();
    if name.contains("gtn") {
        let voids = GtnParameters {
            initial_porosity: 0.05,
            ..Default::default()
        };
        voids.apply(data, elems).unwrap();
    } else if name.contains("mohr") {
        SOIL.apply(data, elems).unwrap();
    }
    if data.field("yield_stress").is_ok() {
        fill(data, &PLASTIC);
    }
}

/// `K` is the derivative of `R` for every law, and for the symmetric ones it is symmetric.
#[test]
fn stiffness_matches_finite_differences() {
    let voids = Gtn::finite_strain(IsotropicHardening::linear());
    let cases = [
        (KirchhoffLove::with_law(2, small_mises()).unwrap(), true),
        (KirchhoffLove::new(3).unwrap().total_lagrangian(), true),
        (finite(2, StVenantKirchhoff::Material), true),
        (finite(3, NeoHookean::Spatial), true),
        (finite(4, StVenantKirchhoff::Material), true),
        (finite(2, mises()), true),
        (finite(3, mises()).updated_lagrangian(), true),
        (finite(2, voids), false),
        (finite(2, FiniteMohrCoulomb), false),
    ];
    for (shell, symmetric) in cases {
        let name = shell.name().to_string();
        let degree = shell.name()[2..3].parse().unwrap();
        let (mut data, plugins) = model(&curved(degree), &shell);
        fill(&mut data, &ELASTIC);
        set_soil_or_voids(&name, &mut data);
        let strain = if name.contains("mohr") { 0.05 } else { 0.015 };
        deform(
            &mut data,
            strain,
            if name == "kl2_mises" { [0.0; 3] } else { FAR },
        );
        let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
        assert!(r.iter().all(|r| r.is_finite()), "{name}");
        if let Ok(p) = data.field("equivalent_plastic_strain") {
            assert!(norm(&p.data) > 1e-3, "{name}: elastic");
        }
        let (size, n) = (norm(&k.values), data.num_dofs());
        let step = 1e-6;
        let mut worst: f64 = 0.0;
        for j in (0..n).step_by(4) {
            let mut at = |s: f64| {
                data.field_mut(names::DISPLACEMENT).unwrap().data[j] += s;
                let r = cpu::assemble(&mut data, &plugins).unwrap().1;
                data.field_mut(names::DISPLACEMENT).unwrap().data[j] -= s;
                r
            };
            let (p, m) = (at(step), at(-step));
            for i in 0..n {
                let v = k.pattern.find(i, j).map_or(0.0, |s| k.values[s]);
                let fd = (p[i] - m[i]) / (2.0 * step);
                worst = worst.max((v - fd).abs() / size);
                if symmetric {
                    let t = k.pattern.find(j, i).map_or(0.0, |s| k.values[s]);
                    assert!((v - t).abs() < 1e-12 * size, "{name}: not symmetric");
                }
            }
        }
        println!("{name}: {worst:.1e}");
        assert!(worst < 1e-6, "{name}: {worst:e}");
    }
}

/// Without displacement, `K` is that of small strain.
#[test]
fn starts_as_small_strain() {
    let mesh = curved(3);
    let stiffness = |shell: KirchhoffLove| {
        let (mut data, plugins) = model(&mesh, &shell);
        fill(&mut data, &ELASTIC);
        cpu::assemble(&mut data, &plugins).unwrap().0.values
    };
    let small = stiffness(KirchhoffLove::new(3).unwrap());
    for shell in [
        KirchhoffLove::new(3).unwrap().total_lagrangian(),
        finite(3, StVenantKirchhoff::Material),
        finite(3, NeoHookean::Material),
        finite(3, mises()),
    ] {
        close(&stiffness(shell), &small, 1e-12, "K");
    }
}

/// A rotation of the deformed shell turns the forces and the Cauchy stress with it and
/// leaves the second Piola-Kirchhoff stress and the history alone. The two formulations
/// differ in the stress only.
#[test]
fn rigid_rotation_changes_nothing() {
    let run = |shell: &KirchhoffLove, strain: f64, angles: V3| {
        let (mut data, plugins) = model(&curved(3), shell);
        fill(&mut data, &ELASTIC);
        fill(&mut data, &PLASTIC);
        deform(&mut data, strain, angles);
        let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
        let get = |f: &str| data.field(f).unwrap().data.clone();
        (
            k.values,
            r,
            get("stress_top"),
            get(&format!("{}_state", shell.name())),
        )
    };
    let q = turn(FAR);
    let total = finite(3, mises());
    let updated = total.clone().updated_lagrangian();
    let (_, r0, s0, h0) = run(&total, 0.02, [0.0; 3]);
    let (k1, r1, s1, h1) = run(&total, 0.02, FAR);
    close(&h1, &h0, 1e-10, "history");
    close(&s1, &s0, 1e-10, "second Piola-Kirchhoff stress");
    let expected: Vec<f64> = r0.chunks(3).flat_map(|f| apply(&q, f)).collect();
    close(&r1, &expected, 1e-10, "forces");

    let (_, _, c0, _) = run(&updated, 0.02, [0.0; 3]);
    let (k2, r2, c1, h2) = run(&updated, 0.02, FAR);
    assert!(k1 == k2 && r1 == r2 && h1 == h2);
    let expected: Vec<f64> = c0
        .chunks(6)
        .flat_map(|s| {
            let s = [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]];
            let q_s = mul(&q, &s);
            [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
                .map(|(i, j)| (0..3).map(|k| q_s[i][k] * q[j][k]).sum())
        })
        .collect();
    close(&c1, &expected, 1e-10, "Cauchy stress");

    let (_, r, s, _) = run(&updated, 0.0, FAR);
    assert!(norm(&r) < 1e-12 * 200.0 && norm(&s) < 1e-12 * 200.0);
}

/// St. Venant-Kirchhoff is the small strain law with the Green-Lagrange strain.
#[test]
fn st_venant_kirchhoff_is_linear_elasticity_for_large_rotation() {
    let run = |shell: KirchhoffLove| {
        let (mut data, plugins) = model(&curved(3), &shell);
        fill(&mut data, &ELASTIC);
        deform(&mut data, 0.02, FAR);
        let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
        (k.values, r)
    };
    let (k0, r0) = run(KirchhoffLove::new(3).unwrap().total_lagrangian());
    let (k1, r1) = run(finite(3, StVenantKirchhoff::Material));
    close(&k1, &k0, 1e-11, "K");
    close(&r1, &r0, 1e-11, "R");
}

/// Simple shear of a perfectly plastic sheet up to 4: the shear stress stays at
/// `yield / sqrt(3)` and the plastic strain grows as `shear / sqrt(3)`.
#[test]
fn shear_stress_stays_constant_in_large_shear() {
    let (e, yield_stress, steps) = (2e5, 400.0, 400);
    let mesh = plane(2, [1, 1], [1.0, 1.0]);
    let (mut data, plugins) = model(&mesh, &finite(2, mises()).updated_lagrangian());
    fill(
        &mut data,
        &[
            ("youngs_modulus", e),
            ("poisson_ratio", 0.3),
            ("thickness", 0.1),
            ("yield_stress", yield_stress),
        ],
    );
    let root = 3f64.sqrt();
    for step in 1..=steps {
        let shear = 4.0 * step as f64 / steps as f64;
        let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
        (u.chunks_mut(3).zip(mesh.coords.chunks(3))).for_each(|(u, x)| u[0] = shear * x[1]);
        let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
        cpu::run_stage(&mut data, &plugins, COMMIT_STATE).unwrap();
        if step % 100 == 0 {
            let s = data.field("stress_top").unwrap().data[3];
            let p = data.field("equivalent_plastic_strain").unwrap().data[0];
            // force on the upper edge, whose length and thickness do not change
            let edge = mesh.coords.chunks(3).zip(r.chunks(3));
            let force: f64 = edge.filter(|(x, _)| x[1] > 0.999).map(|(_, r)| r[0]).sum();
            println!("shear {shear}: stress {s:.3}, force {force:.3}, plastic strain {p:.4}");
            assert!((s * root / yield_stress - 1.0).abs() < 1e-3, "{s}");
            assert!(
                (force / 0.1 * root / yield_stress - 1.0).abs() < 1e-3,
                "{force}"
            );
            let elastic = yield_stress / root * 2.6 / e;
            assert!((p * root / (shear - elastic) - 1.0).abs() < 1e-3, "{p}");
        }
    }
}

fn direct(k: &CsrMatrix, data: &GlobalData, b: &[f64], x: &mut [f64]) -> Result<usize> {
    ldl::SparseLdl::new(k, data.ndof_per_node)?.solve_refined(k, b, x)?;
    Ok(0)
}

/// Dead load `P = 2 EI / L^2` at the tip of a thin strip: the inextensible elastica gives
/// 0.49346 L down and 0.16064 L back, as in `kinematics_tests.rs`.
#[test]
fn strip_bends_to_the_elastica() {
    let (e, h, l, b) = (1.2e9, 0.01, 1.0, 0.1);
    let mesh = plane(3, [10, 1], [l, b]);
    let (mut data, plugins) = model(&mesh, &finite(3, StVenantKirchhoff::Material));
    fill(
        &mut data,
        &[
            ("youngs_modulus", e),
            ("poisson_ratio", 0.0),
            ("thickness", h),
        ],
    );
    let [nu, nv] = mesh.size();
    let mut bc = Vec::new();
    for j in 0..nv {
        bc.extend([0, 1, 2].map(|c| (3 * mesh.node(0, j) + c, 0.0)));
        bc.push((3 * mesh.node(1, j) + 2, 0.0)); // the tangent stays horizontal
    }
    let load = 2.0 * e * b * h.powi(3) / 12.0 / (l * l);
    for step in 1..=4 {
        for j in 0..nv {
            let f = &mut data.field_mut(names::EXTERNAL_FORCE).unwrap().data;
            f[3 * mesh.node(nu - 1, j) + 2] = -load * f64::from(step) / 4.0 / nv as f64;
        }
        let options = StaticsOptions {
            max_iter: 40,
            tol: 1e-7,
            ..Default::default()
        };
        let mut solver = direct;
        let statics = Statics::new(&mut data, &plugins, &bc).linear_solver(&mut solver);
        statics.solve(&options).unwrap();
    }
    let u = data
        .field(names::DISPLACEMENT)
        .unwrap()
        .entity(mesh.node(nu - 1, 0));
    println!("{u:.5?}");
    close(&[u[0], u[2]], &[-0.16064 * l, -0.49346 * l], 1e-3, "tip");
}

/// Raise prescribed displacements in equal steps, with commits. Returns the sum of the
/// residual over `reaction` after every step.
fn push(
    data: &mut GlobalData,
    plugins: &PluginManager,
    bc: &[(usize, f64)],
    reaction: &[usize],
    steps: usize,
) -> Vec<f64> {
    (1..=steps)
        .map(|step| {
            let t = step as f64 / steps as f64;
            let now: Vec<_> = bc.iter().map(|&(d, v)| (d, t * v)).collect();
            let options = StaticsOptions {
                max_iter: 40,
                tol: 1e-7,
                ..Default::default()
            };
            let mut solver = direct;
            let statics = Statics::new(data, plugins, &now).linear_solver(&mut solver);
            statics.solve(&options).unwrap();
            let r = cpu::assemble(data, plugins).unwrap().1;
            cpu::run_stage(data, plugins, COMMIT_STATE).unwrap();
            reaction.iter().map(|&d| r[d]).sum()
        })
        .collect()
}

/// Half of a wide metal strip between two clamps, the middle pushed down by up to twelve
/// times the thickness: plastic bending, then stretching by up to 17 % in all of the strip.
/// The force is that of solids in plane strain.
#[test]
fn stretched_and_bent_strip_matches_solids() {
    let (l, h, w, steps) = (5.0, 0.25, 3.0, 60);
    let values = [
        ("youngs_modulus", 2e5),
        ("poisson_ratio", 0.3),
        ("thickness", h),
        ("yield_stress", 300.0),
        ("hardening_modulus", 1000.0),
    ];
    let shell = finite(3, mises()).thickness_points(7).unwrap();
    let mesh = plane(3, [20, 1], [l, 1.0]);
    let (mut data, plugins) = model(&mesh, &shell);
    fill(&mut data, &values);
    let [nu, nv] = mesh.size();
    let (mut bc, mut reaction) = (vec![], vec![]);
    for j in 0..nv {
        for i in 0..nu {
            let d = 3 * mesh.node(i, j);
            bc.push((d + 1, 0.0));
            // two rows keep the tangent horizontal
            if i < 2 {
                bc.push((d + 2, 0.0));
            } else if i + 2 >= nu {
                bc.push((d + 2, -w));
                reaction.push(d + 2);
            }
            if i == 0 || i == nu - 1 {
                bc.push((d, 0.0));
            }
        }
    }
    let shell: Vec<f64> = push(&mut data, &plugins, &bc, &reaction, steps);

    let (x, conn) = mesh_gen::box_mesh(Shape::Q8, [60, 4, 1], [l, h, 1.0]);
    let solid = Solid::with_kinematics(Shape::Q8, UpdatedLagrangian, mises()).unwrap();
    let solid = solid.reduced().unwrap();
    let mut kernels = vec![solid.name().to_string()];
    kernels.extend(solid.required_kernels());
    let kernels: Vec<&str> = kernels.iter().map(String::as_str).collect();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(solid)).unwrap();
    let mut data = GlobalData::new(2, 2, x.clone()).unwrap();
    data.add_block("strip", 8, &conn, &kernels).unwrap();
    plugins.setup(&mut data).unwrap();
    fill(&mut data, &values);
    fill(&mut data, &[("thickness", 1.0)]);
    let (mut bc, mut reaction) = (vec![], vec![]);
    for (a, x) in x.chunks(2).enumerate() {
        if x[0] < 1e-9 {
            bc.extend([(2 * a, 0.0), (2 * a + 1, 0.0)]);
        } else if x[0] > l - 1e-9 {
            bc.extend([(2 * a, 0.0), (2 * a + 1, -w)]);
            reaction.push(2 * a + 1);
        }
    }
    let solid = push(&mut data, &plugins, &bc, &reaction, steps);
    for i in (4..steps).step_by(5) {
        let depth = w * (i + 1) as f64 / steps as f64;
        println!(
            "w {depth:.2}: shell {:.2}, solid {:.2}",
            -shell[i], -solid[i]
        );
        let tol = if depth < 0.5 { 0.06 } else { 0.025 };
        assert!((shell[i] / solid[i] - 1.0).abs() < tol);
    }
}

/// The hinged cylindrical roof of `examples/cylindrical_roof.rs`, a quarter with tied dofs
/// in the planes of symmetry. The limit loads are those of that example on 16 x 16 solids
/// with the same material.
#[test]
fn hinged_roof_snaps_through() {
    let (radius, half_angle, half_length) = (2540.0, 0.1f64, 254.0);
    let v = arc(half_angle);
    let patch = Patch::new([2, 1], |i, j| {
        let [c, s, w] = v[i];
        [radius * s, half_length * j as f64 * w, radius * (c - w), w]
    });
    for degree in [2, 3] {
        let mesh = patch.refine(degree, [8, 8]).unwrap();
        for (h, limits) in [(12.7, [2200.0, 530.0]), (6.35, [583.0, -383.0])] {
            let [nu, nv] = mesh.size();
            let (mut bc, mut ties) = (vec![], vec![]);
            for i in 0..nv {
                let (a, next) = (3 * mesh.node(0, i), 3 * mesh.node(1, i));
                bc.push((a, 0.0));
                ties.extend([1, 2].map(|c| (a + c, next + c)));
                bc.extend([0, 1, 2].map(|c| (3 * mesh.node(nu - 1, i) + c, 0.0)));
            }
            for i in 0..nu {
                let (a, next) = (3 * mesh.node(i, 0), 3 * mesh.node(i, 1));
                bc.push((a + 1, 0.0));
                // the corner is tied to the other side already, and u_y = 0 there
                ties.extend([0, 2].map(|c| (a + c, next + c)));
            }
            for _ in 0..2 {
                for &(a, b) in &ties {
                    for (from, to) in [(a, b), (b, a)] {
                        if bc.contains(&(from, 0.0)) {
                            bc.push((to, 0.0));
                        }
                    }
                }
                bc.sort_by_key(|b| b.0);
                bc.dedup();
            }
            ties.sort();
            ties.dedup_by_key(|t| t.0);
            let shell = finite(degree, StVenantKirchhoff::Material);
            let (mut data, plugins) = model(&mesh, &shell);
            fill(
                &mut data,
                &[
                    ("youngs_modulus", 3102.75),
                    ("poisson_ratio", 0.3),
                    ("thickness", h),
                ],
            );
            let load = 3000.0;
            data.field_mut(names::EXTERNAL_FORCE).unwrap().data[2] = -load / 4.0;
            let options = ArcLengthOptions {
                first_load: 100.0 / load,
                max_step: 5.0,
                ..Default::default()
            };
            let mut path = LoadPath::new(&mut data, &plugins, &bc)
                .unwrap()
                .ties(&ties)
                .unwrap();
            let (mut found, mut steps, mut unstable) = (Vec::new(), 0, false);
            while path.load() < 0.5 || found.len() < 2 {
                let s = path.step(&options).unwrap();
                found.extend(s.limit.map(|l| l * load));
                unstable |= s.negative.unwrap() > 0;
                steps += 1;
                assert!(steps < 300, "{found:?}");
            }
            println!("degree {degree}, thickness {h}: {found:.1?} in {steps} steps");
            let u = &path.data().field(names::DISPLACEMENT).unwrap().data;
            assert!(unstable && u[2] < -20.0);
            assert!(ties.iter().all(|&(a, b)| u[a] == u[b]));
            for (f, l) in found.iter().zip(limits) {
                assert!((f - l).abs() < 0.03 * limits[0], "{f} instead of {l}");
            }
        }
    }
}

#[test]
fn ties_must_hold_at_the_start() {
    let (mut data, plugins) = model(&curved(2), &finite(2, StVenantKirchhoff::Material));
    data.field_mut(names::DISPLACEMENT).unwrap().data[0] = 0.1;
    let path = LoadPath::new(&mut data, &plugins, &[]).unwrap();
    assert!(path.ties(&[(0, 3)]).is_err());
}

#[test]
fn gpu_matches_cpu() {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let mut precisions = vec![(Precision::F32, 5e-3)];
    if ctx.supports_f64() {
        precisions.push((Precision::F64, 1e-10));
    }
    let voids = Gtn::finite_strain(IsotropicHardening::linear());
    let cases = [
        KirchhoffLove::with_law(3, small_mises()).unwrap(),
        finite(2, StVenantKirchhoff::Material),
        finite(3, NeoHookean::Spatial).updated_lagrangian(),
        finite(3, mises()).updated_lagrangian(),
        finite(2, voids),
        finite(2, FiniteMohrCoulomb),
    ];
    for shell in cases {
        let name = shell.name().to_string();
        let degree = name[2..3].parse().unwrap();
        let state = (!shell.required_kernels().is_empty()).then(|| format!("{name}_state"));
        let (mut data, plugins) = model(&curved(degree), &shell);
        fill(&mut data, &ELASTIC);
        set_soil_or_voids(&name, &mut data);
        for &(precision, tol) in &precisions {
            let (mut host, mut device) = (data.clone(), data.clone());
            let asm = GpuAssembler::with_precision(&ctx, &device, &plugins, precision).unwrap();
            // the second step starts from history
            let soil = name.contains("mohr");
            for strain in if soil { [0.04, 0.05] } else { [0.01, 0.015] } {
                let angles = if name == "kl3_mises" { [0.0; 3] } else { FAR };
                for d in [&mut host, &mut device] {
                    deform(d, strain, angles);
                }
                asm.upload_field(&device, names::DISPLACEMENT).unwrap();
                asm.assemble();
                let (k, r) = cpu::assemble(&mut host, &plugins).unwrap();
                assert!(r.iter().all(|r| r.is_finite()), "{name}");
                let what = format!("{name} {precision:?}");
                let on_device = asm.download_stiffness().unwrap().values;
                close(&on_device, &k.values, tol, &format!("{what} K"));
                close(
                    &asm.download_residual().unwrap(),
                    &r,
                    tol,
                    &format!("{what} R"),
                );
                let mut fields = vec!["stress_top", "stress_bottom"];
                fields.extend(state.as_deref());
                fields.extend(state.as_ref().map(|_| "equivalent_plastic_strain"));
                for f in fields {
                    asm.download_field(&mut device, f).unwrap();
                    let (a, b) = (&device.field(f).unwrap().data, &host.field(f).unwrap().data);
                    close(a, b, tol, &format!("{what} {f}"));
                }
                asm.run_stage(COMMIT_STATE);
                cpu::run_stage(&mut host, &plugins, COMMIT_STATE).unwrap();
            }
        }
    }
}

/// The names tell the kernels apart, and a law must fit the constructor.
#[test]
fn laws_and_names() {
    let small = || KirchhoffLove::with_law(3, small_mises()).unwrap();
    let names = [
        (KirchhoffLove::new(2).unwrap(), "kl2_elastic"),
        (small(), "kl3_mises"),
        (small().total_lagrangian(), "kl3_tl_small_mises"),
        (small().updated_lagrangian(), "kl3_ul_small_mises"),
        (finite(4, mises()), "kl4_tl_mises"),
        (finite(3, mises()).updated_lagrangian(), "kl3_ul_mises"),
    ];
    for (shell, name) in names {
        assert_eq!(shell.name(), name);
    }
    assert!(KirchhoffLove::finite_strain(3, LinearElastic).is_err());
    assert!(KirchhoffLove::with_law(3, mises()).is_err());
    assert!(KirchhoffLove::finite_strain(5, mises()).is_err());
    assert!(finite(3, mises()).thickness_points(1).is_err());
}

/// Uniaxial tension on one face, shear on the other: the larger von Mises stress counts.
#[test]
fn von_mises_of_both_faces() {
    let mut data = GlobalData::new(3, 3, vec![0.0; 12]).unwrap();
    (data.add_block("shell", 4, &[0, 1, 2, 3, 0, 1, 2, 3], &["none"])).unwrap();
    for (name, values) in [
        ("stress_top", [[5.0, 0., 0., 0., 0., 0.], [1.0; 6]]),
        ("stress_bottom", [[0., 0., 0., 0., 2.0, 0.], [0.0; 6]]),
    ] {
        data.register_field(FieldSpec::element(name, 6)).unwrap();
        data.field_mut(name).unwrap().data = values.concat();
    }
    prisma::elements::shell::add_von_mises(&mut data).unwrap();
    let v = &data.field("von_mises").unwrap().data;
    assert!(
        (v[0] - 5.0).abs() < 1e-14 && (v[1] - 3.0).abs() < 1e-14,
        "{v:?}"
    );
}
