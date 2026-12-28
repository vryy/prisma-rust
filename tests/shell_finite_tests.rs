//! Reissner-Mindlin shell with large rotations, total and updated Lagrangian, and with
//! laws for small strain.

use prisma::arc_length::ArcLengthOptions;
use prisma::elements::{Shape, Shell, ShellPlugin, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{
    Gtn, GtnParameters, IsotropicHardening, LinearElastic, MetalPlasticity, MohrCoulomb,
    MohrCoulombParameters, StVenantKirchhoff,
};
use prisma::mesh_gen::surface_q4;
use prisma::statics::{LoadPath, Statics, StaticsOptions};
use prisma::*;

type V3 = [f64; 3];
type M3 = [V3; 3];

/// Model with the element `shell` in all of the mesh.
fn model(coords: Vec<f64>, conn: &[u32], shell: Shell) -> (GlobalData, PluginManager) {
    let mut kernels = vec![shell.name().to_string()];
    kernels.extend(shell.required_kernels());
    let kernels: Vec<&str> = kernels.iter().map(String::as_str).collect();
    let mut plugins = PluginManager::new();
    plugins.add(ShellPlugin::from(shell)).unwrap();
    let mut data = GlobalData::new(3, 6, coords).unwrap();
    data.add_block("shell", 4, conn, &kernels).unwrap();
    plugins.setup(&mut data).unwrap();
    (data, plugins)
}

fn fill(data: &mut GlobalData, values: &[(&str, f64)]) {
    for (name, v) in values {
        data.field_mut(name).unwrap().fill(*v);
    }
}

const SOIL: MohrCoulombParameters = MohrCoulombParameters {
    cohesion: 20.0,
    friction_angle: 30.0,
    dilation_angle: 5.0,
};

fn rnd(i: usize) -> f64 {
    let x = (i as f64 * 12.9898 + 4.1414).sin() * 43758.5453;
    2.0 * (x - x.floor()) - 1.0
}

/// Curved, distorted and warped patch of 3 x 3 elements.
fn curved() -> (Vec<f64>, Vec<u32>) {
    let (mut x, conn) = surface_q4([3, 3], |u, v| [u, 1.2 * v, 0.3 * u * u - 0.2 * u * v]);
    for (i, x) in x.iter_mut().enumerate() {
        *x += 0.03 * rnd(i);
    }
    (x, conn)
}

fn mises() -> MetalPlasticity<IsotropicHardening> {
    MetalPlasticity::small_strain(IsotropicHardening::linear())
}

fn mul(a: &M3, b: &M3) -> M3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
fn apply(a: &M3, v: &[f64]) -> V3 {
    a.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2])
}
fn rotation(t: &[f64]) -> M3 {
    let x: f64 = t.iter().map(|t| t * t).sum();
    let phi = x.sqrt();
    let (a, b) = match phi {
        0.0 => (1.0, 0.5),
        _ => (phi.sin() / phi, (1.0 - phi.cos()) / x),
    };
    let s = [[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]];
    let ss = mul(&s, &s);
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| f64::from(u8::from(i == j)) + a * s[i][j] + b * ss[i][j]))
}
/// Rotation vector of a rotation by less than half a turn.
fn rotation_vector(r: &M3) -> V3 {
    let phi = ((r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0).acos();
    let f = phi / (2.0 * phi.sin());
    [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]].map(|v| f * v)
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

/// Large rotations with moderate strain, different at every node.
fn deform(data: &mut GlobalData, rotation: f64, strain: f64) {
    let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
    for (i, u) in u.iter_mut().enumerate() {
        *u = if i % 6 < 3 {
            strain * rnd(i)
        } else {
            rotation * [0.6, -0.5, 0.62][i % 3] + strain * rnd(i)
        };
    }
}

/// `K` is the derivative of `R` for every law, and for the symmetric ones it is symmetric.
#[test]
fn stiffness_matches_finite_differences() {
    let elastic = [
        ("youngs_modulus", 200.0),
        ("poisson_ratio", 0.3),
        ("thickness", 0.1),
    ];
    let mut cases = vec![
        ("small", Shell::new(LinearElastic), vec![], true),
        (
            "tl",
            Shell::new(LinearElastic).total_lagrangian(),
            vec![],
            true,
        ),
        (
            "ul",
            Shell::new(LinearElastic).updated_lagrangian(),
            vec![],
            true,
        ),
        (
            "tl mises",
            Shell::new(mises()).total_lagrangian(),
            vec![("yield_stress", 2.0), ("hardening_modulus", 20.0)],
            true,
        ),
        (
            "small mises",
            Shell::new(mises()),
            vec![("yield_stress", 2.0), ("hardening_modulus", 20.0)],
            true,
        ),
    ];
    cases.push((
        "tl mohr-coulomb",
        Shell::new(MohrCoulomb).total_lagrangian(),
        vec![],
        false,
    ));
    let voids = Gtn::small_strain(IsotropicHardening::linear());
    let values = vec![("yield_stress", 2.0), ("hardening_modulus", 20.0)];
    cases.push((
        "tl gtn",
        Shell::new(voids).total_lagrangian(),
        values,
        false,
    ));
    for (name, shell, values, symmetric) in cases {
        let (x, conn) = curved();
        let (mut data, plugins) = model(x, &conn, shell);
        fill(&mut data, &elastic);
        fill(&mut data, &values);
        let elems = 0..data.num_elements();
        if name == "tl gtn" {
            let voids = GtnParameters {
                initial_porosity: 0.05,
                ..Default::default()
            };
            voids.apply(&mut data, elems).unwrap();
        } else if name == "tl mohr-coulomb" {
            SOIL.apply(&mut data, elems).unwrap();
        }
        // of the drilling term too
        fill(&mut data, &[("drilling_stiffness", 0.1)]);
        deform(&mut data, 2.0, 0.003);
        let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
        if name.len() > 5 {
            assert!(
                data.field("equivalent_plastic_strain")
                    .unwrap()
                    .data
                    .iter()
                    .any(|&p| p > 1e-3)
            );
        }
        assert!(r.iter().all(|r| r.is_finite()), "{name}");
        let (size, n) = (norm(&k.values), data.num_dofs());
        let step = 1e-6;
        for j in (0..n).step_by(5) {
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
                assert!(
                    (v - fd).abs() < 1e-6 * size,
                    "{name}: K[{i}, {j}] = {v}, not {fd}"
                );
                if symmetric {
                    let t = k.pattern.find(j, i).map_or(0.0, |s| k.values[s]);
                    assert!((v - t).abs() < 1e-12 * size, "{name}: not symmetric");
                }
            }
        }
    }
}

/// Without displacement, `K` is that of small strain.
#[test]
fn starts_as_small_strain() {
    let (x, conn) = curved();
    let stiffness = |shell| {
        let (mut data, plugins) = model(x.clone(), &conn, shell);
        fill(&mut data, &[("youngs_modulus", 200.0), ("thickness", 0.1)]);
        cpu::assemble(&mut data, &plugins).unwrap().0.values
    };
    let small = stiffness(Shell::new(LinearElastic));
    let large = stiffness(Shell::new(LinearElastic).total_lagrangian());
    close(&large, &small, 1e-14, "K");
}

/// A rotation of the deformed shell turns the forces with it, leaves the second
/// Piola-Kirchhoff stress and the history alone, and turns the Cauchy stress.
#[test]
fn rigid_rotation_changes_nothing() {
    let turn = rotation(&[0.9, -1.1, 0.5]);
    let shift = [3.0, -2.0, 5.0];
    for updated in [false, true] {
        let shell = Shell::new(mises()).total_lagrangian();
        let shell = if updated {
            shell.updated_lagrangian()
        } else {
            shell
        };
        let state = format!("{}_state", shell.name());
        let (x, conn) = curved();
        let (mut data, plugins) = model(x.clone(), &conn, shell);
        fill(
            &mut data,
            &[
                ("youngs_modulus", 200.0),
                ("thickness", 0.1),
                ("yield_stress", 2.0),
            ],
        );
        let run = |data: &mut GlobalData, strain: f64, turned: bool| {
            deform(data, 0.4, strain);
            if turned {
                let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
                for (u, x) in u.chunks_mut(6).zip(x.chunks(3)) {
                    let y = apply(&turn, &[x[0] + u[0], x[1] + u[1], x[2] + u[2]]);
                    let theta = rotation_vector(&mul(&turn, &rotation(&u[3..])));
                    for i in 0..3 {
                        u[i] = y[i] + shift[i] - x[i];
                        u[3 + i] = theta[i];
                    }
                }
            }
            let r = cpu::assemble(data, &plugins).unwrap().1;
            let get = |f: &str| data.field(f).unwrap().data.clone();
            (r, get("stress_top"), get(&state))
        };
        let (r, _, _) = run(&mut data, 0.0, false);
        assert!(norm(&r) > 0.0); // the nodes turn, the shell does not
        let (r0, s0, h0) = run(&mut data, 0.02, false);
        let (r1, s1, h1) = run(&mut data, 0.02, true);
        close(&h1, &h0, 1e-11, "history");
        let forces = |r: &[f64]| {
            r.chunks(6)
                .flat_map(|r| r[..3].to_vec())
                .collect::<Vec<_>>()
        };
        let expected: Vec<f64> = forces(&r0)
            .chunks(3)
            .flat_map(|f| apply(&turn, f))
            .collect();
        close(&forces(&r1), &expected, 1e-11, "forces");
        let expected = if updated {
            s0.chunks(6)
                .flat_map(|s| {
                    let s = [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]];
                    let q = mul(&turn, &s);
                    [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
                        .map(|(i, j)| (0..3).map(|k| q[i][k] * turn[j][k]).sum())
                })
                .collect()
        } else {
            s0
        };
        close(&s1, &expected, 1e-11, "stress");

        // and by itself it gives neither force nor stress
        fill(&mut data, &[(names::DISPLACEMENT, 0.0)]);
        let theta = rotation_vector(&turn);
        let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
        for (u, x) in u.chunks_mut(6).zip(x.chunks(3)) {
            let y = apply(&turn, x);
            (0..3).for_each(|i| (u[i], u[3 + i]) = (y[i] - x[i], theta[i]));
        }
        let (_, r) = cpu::assemble(&mut data, &plugins).unwrap();
        assert!(norm(&r) < 1e-12 * 200.0);
        assert!(norm(&data.field("stress_top").unwrap().data) < 1e-12 * 200.0);
    }
}

/// The formulations differ in the stress of the output only: for a strip stretched by
/// `l`, `S = E (l^2 - 1) / 2` and `sigma = l^2 S / J`.
#[test]
fn total_and_updated_differ_in_the_stress_only() {
    let run = |shell: Shell| {
        let (x, conn) = curved();
        let (mut data, plugins) = model(x, &conn, shell);
        fill(&mut data, &[("youngs_modulus", 200.0), ("thickness", 0.1)]);
        deform(&mut data, 2.0, 0.03);
        let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
        (k.values, r)
    };
    let total = run(Shell::new(LinearElastic).total_lagrangian());
    assert!(total == run(Shell::new(LinearElastic).updated_lagrangian()));

    let (e, nu, l) = (200.0, 0.3, 1.02f64);
    let axial = 0.5 * (l * l - 1.0);
    let side = (1.0 - 2.0 * nu * axial).sqrt(); // stretch of the width and the thickness
    for (shell, expected) in [
        (Shell::new(LinearElastic).total_lagrangian(), e * axial),
        (
            Shell::new(LinearElastic).updated_lagrangian(),
            e * axial * l / (side * side),
        ),
    ] {
        let (x, conn) = surface_q4([2, 2], |u, v| [u, v, 0.0]);
        let (mut data, plugins) = model(x.clone(), &conn, shell);
        fill(
            &mut data,
            &[
                ("youngs_modulus", e),
                ("poisson_ratio", nu),
                ("thickness", 0.1),
            ],
        );
        let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
        for (u, x) in u.chunks_mut(6).zip(x.chunks(3)) {
            (u[0], u[1]) = ((l - 1.0) * x[0], (side - 1.0) * x[1]);
        }
        cpu::assemble(&mut data, &plugins).unwrap();
        for s in data.field("stress_top").unwrap().data.chunks(6) {
            close(s, &[expected, 0.0, 0.0, 0.0, 0.0, 0.0], 1e-12, "stress");
        }
    }
}

/// Strip along x from 0 to `length`, clamped at x = 0.
struct Strip {
    data: GlobalData,
    plugins: PluginManager,
    bc: Vec<(usize, f64)>,
    /// Nodes at the free end.
    end: Vec<usize>,
}
fn strip(n: usize, length: f64, width: f64, shell: Shell) -> Strip {
    let (x, conn) = surface_q4([n, 1], |u, v| [length * u, width * v, 0.0]);
    let nodes = |at: f64| -> Vec<usize> {
        let near = |a: &usize| (x[3 * a] - at).abs() < 1e-9;
        (0..x.len() / 3).filter(near).collect()
    };
    let bc = nodes(0.0)
        .iter()
        .flat_map(|a| (0..6).map(move |c| (6 * a + c, 0.0)))
        .collect();
    let end = nodes(length);
    let (data, plugins) = model(x, &conn, shell);
    Strip {
        data,
        plugins,
        bc,
        end,
    }
}
impl Strip {
    /// Raise the force or moment `total` at the end in equal steps, with commits.
    fn load(&mut self, component: usize, total: f64, steps: usize) -> usize {
        let mut iterations = 0;
        for step in 1..=steps {
            for a in &self.end {
                let f = total * step as f64 / steps as f64 / self.end.len() as f64;
                self.data.field_mut(names::EXTERNAL_FORCE).unwrap().data[6 * a + component] = f;
            }
            let mut direct = |k: &CsrMatrix, data: &GlobalData, b: &[f64], x: &mut [f64]| {
                ldl::SparseLdl::new(k, data.ndof_per_node)?.solve_refined(k, b, x)?;
                Ok(0)
            };
            let options = StaticsOptions {
                max_iter: 40,
                tol: 1e-6, // round-off in a strip 450 times as long as thick
                ..Default::default()
            };
            iterations += Statics::new(&mut self.data, &self.plugins, &self.bc)
                .linear_solver(&mut direct)
                .solve(&options)
                .unwrap()
                .newton
                .iterations;
            cpu::assemble(&mut self.data, &self.plugins).unwrap();
            cpu::run_stage(&mut self.data, &self.plugins, COMMIT_STATE).unwrap();
        }
        iterations
    }
    fn tip(&self) -> Vec<f64> {
        self.data
            .field(names::DISPLACEMENT)
            .unwrap()
            .entity(self.end[0])
            .to_vec()
    }
}

/// An end moment bends a strip into an arc of a circle, here nine tenths of a full one.
#[test]
fn strip_rolls_up() {
    let (e, h, l, b) = (1.2e6, 0.1, 12.0, 1.0);
    let angle = 0.9 * std::f64::consts::TAU;
    let moment = angle / l * e * b * h * h * h / 12.0;
    let mut errors = Vec::new();
    for n in [16, 32] {
        let mut s = strip(n, l, b, Shell::new(LinearElastic).total_lagrangian());
        fill(
            &mut s.data,
            &[
                ("youngs_modulus", e),
                ("poisson_ratio", 0.0),
                ("thickness", h),
            ],
        );
        // a positive moment about y turns x towards -z
        let iterations = s.load(4, moment, 10);
        let u = s.tip();
        let r = l / angle;
        let exact = [
            r * angle.sin() - l,
            0.0,
            -r * (1.0 - angle.cos()),
            0.0,
            angle,
            0.0,
        ];
        println!("{n} elements: {u:.4?}, exact {exact:.4?}, {iterations} iterations");
        errors.push((0..5).map(|i| (u[i] - exact[i]).abs()).fold(0.0, f64::max));
    }
    println!("{errors:.4?}");
    assert!(errors[1] < 6e-3 * l && errors[1] < 0.3 * errors[0]);
}

/// Dead load `P = 2 EI / L^2` at the tip of a thin strip: the inextensible elastica gives
/// 0.49346 L down and 0.16064 L back, as in `kinematics_tests.rs`.
#[test]
fn strip_bends_to_the_elastica() {
    let (e, h, l) = (1.2e9, 0.01, 1.0);
    for shell in [
        Shell::new(LinearElastic).total_lagrangian(),
        Shell::new(LinearElastic).updated_lagrangian(),
    ] {
        let mut s = strip(20, l, 0.1, shell);
        fill(
            &mut s.data,
            &[
                ("youngs_modulus", e),
                ("poisson_ratio", 0.0),
                ("thickness", h),
            ],
        );
        let load = 2.0 * e * 0.1 * h * h * h / 12.0 / (l * l);
        let iterations = s.load(2, -load, 4);
        let u = s.tip();
        println!("{u:.5?}, {iterations} iterations");
        close(&[u[0], u[2]], &[-0.16064 * l, -0.49346 * l], 1.5e-3, "tip");
    }
}

/// Elastic, perfectly plastic strip under an end moment that turns the end by 52 degrees.
/// `M / My = 3/2 - (ky / k)^2 / 2` for the curvature `k` and `ky = 2 yield / (E h)`.
#[test]
fn plastic_strip_bends_as_beam_theory_says() {
    let (e, yield_stress, h, b) = (2e5, 200.0, 0.1, 0.5);
    let first = 2.0 * yield_stress / (e * h);
    let turn = 0.9;
    let l = turn / (first * 2.5f64.sqrt());
    let load = 1.3 * yield_stress * b * h * h / 6.0;
    for (points, tol) in [(5, 0.015), (12, 0.01)] {
        let shell = Shell::new(mises()).updated_lagrangian();
        let mut s = strip(20, l, b, shell.thickness_points(points).unwrap());
        // the clamped end must be free to contract; the strip stays flat across it
        s.bc.retain(|(d, _)| [0, 2, 4, 5].contains(&(d % 6)) || *d == 1);
        let values = [
            ("youngs_modulus", e),
            ("poisson_ratio", 0.3),
            ("thickness", h),
            ("yield_stress", yield_stress),
        ];
        fill(&mut s.data, &values);
        let iterations = s.load(4, load, 26);
        let angle = s.tip()[4];
        println!("{points} points: {angle:.4}, exact {turn}, {iterations} iterations");
        assert!((angle / turn - 1.0).abs() < tol);
        for face in ["stress_top", "stress_bottom"] {
            // both faces have yielded in the middle of the strip
            let s = s.data.field(face).unwrap().entity(10);
            let d = (s[0] - s[1]).powi(2) + (s[1] - s[2]).powi(2) + (s[2] - s[0]).powi(2);
            let mises = (0.5 * d + 3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])).sqrt();
            assert!((mises / yield_stress - 1.0).abs() < 0.01, "{face}: {mises}");
        }
        assert!(s.data.field("equivalent_plastic_strain").unwrap().data[10] > 1e-5);
    }
}
/// A shallow roof with clamped straight edges and a load at the centre, pushed in by about
/// five times its thickness with a stiffness that falls and rises again: the load at a
/// deflection is that of 27-node solids with the same material.
#[test]
fn clamped_roof_matches_solids() {
    let (radius, half_angle, half_length, h, n) = (2540.0, 0.1f64, 254.0, 6.35, 12);
    let marks = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0];
    let follow =
        |mut data: GlobalData, plugins: &PluginManager, mut bc: Vec<(usize, f64)>, dof: usize| {
            bc.sort_by_key(|b| b.0);
            bc.dedup();
            fill(
                &mut data,
                &[("youngs_modulus", 3102.75), ("poisson_ratio", 0.3)],
            );
            let load = 3000.0;
            data.field_mut(names::EXTERNAL_FORCE).unwrap().data[dof] = -load / 4.0;
            let options = ArcLengthOptions {
                first_load: 0.01,
                max_step: 6.0,
                ..Default::default()
            };
            let mut path = LoadPath::new(&mut data, plugins, &bc).unwrap();
            let mut points = vec![(0.0, 0.0)];
            while points[points.len() - 1].0 < 30.0 {
                path.step(&options).unwrap();
                points.push((
                    -path.data().field(names::DISPLACEMENT).unwrap().data[dof],
                    load * path.load(),
                ));
            }
            marks.map(|w| {
                let i = points.iter().position(|p| p.0 >= w).unwrap();
                let ((w0, p0), (w1, p1)) = (points[i - 1], points[i]);
                p0 + (p1 - p0) * (w - w0) / (w1 - w0)
            })
        };

    let (x, conn) = surface_q4([n, n], |u, v| {
        let (s, c) = (half_angle * u).sin_cos();
        [radius * s, half_length * v, radius * (c - 1.0)]
    });
    let mut bc = Vec::new();
    for i in 0..=n {
        let node = |i: usize, j: usize| i + j * (n + 1);
        bc.extend([0, 4, 5].map(|c| (6 * node(0, i) + c, 0.0)));
        bc.extend([1, 3, 5].map(|c| (6 * node(i, 0) + c, 0.0)));
        bc.extend((0..6).map(|c| (6 * node(n, i) + c, 0.0)));
    }
    let (mut data, plugins) = model(x, &conn, Shell::new(LinearElastic).total_lagrangian());
    fill(&mut data, &[("thickness", h)]);
    let shell = follow(data, &plugins, bc, 2);

    let (mut x, conn) = mesh_gen::box_mesh(Shape::H27, [n, n, 1], [half_angle, half_length, h]);
    let (mut bc, mut centre) = (Vec::new(), 0);
    for (i, x) in x.chunks_mut(3).enumerate() {
        let (angle, y, z) = (x[0], x[1], x[2] - h / 2.0);
        if angle < 1e-9 {
            bc.push((3 * i, 0.0));
        }
        if y < 1e-9 {
            bc.push((3 * i + 1, 0.0));
        }
        if angle > half_angle - 1e-9 {
            bc.extend([0, 1, 2].map(|c| (3 * i + c, 0.0)));
        }
        if angle < 1e-9 && y < 1e-9 && z.abs() < 1e-9 {
            centre = i;
        }
        x[0] = (radius + z) * angle.sin();
        x[2] = (radius + z) * angle.cos() - radius;
    }
    let law = StVenantKirchhoff::Material;
    let solid = SolidPlugin::with_kinematics(Shape::H27, TotalLagrangian, law).unwrap();
    let kernel = solid.name().to_string();
    let mut plugins = PluginManager::new();
    plugins.add(solid).unwrap();
    let mut data = GlobalData::new(3, 3, x).unwrap();
    data.add_block("roof", 27, &conn, &[&kernel]).unwrap();
    plugins.setup(&mut data).unwrap();
    let solid = follow(data, &plugins, bc, 3 * centre + 2);
    println!("shell {shell:.1?}\nsolid {solid:.1?}");
    for (a, b) in shell.iter().zip(solid) {
        assert!((a / b - 1.0).abs() < 0.025, "{a} {b}");
    }
}

/// The hinged cylindrical roof of `examples/cylindrical_roof.rs`. The limit loads are those
/// of that example on 16 x 16 solids with the same material.
#[test]
fn hinged_roof_snaps_through() {
    let (radius, half_angle, half_length) = (2540.0, 0.1f64, 254.0);
    for (h, limits) in [(12.7, [2200.0, 530.0]), (6.35, [583.0, -383.0])] {
        let n = 8;
        let (x, conn) = surface_q4([n, n], |u, v| {
            let (s, c) = (half_angle * u).sin_cos();
            [radius * s, half_length * v, radius * (c - 1.0)]
        });
        let mut bc = Vec::new();
        for i in 0..=n {
            let node = |i: usize, j: usize| i + j * (n + 1);
            bc.extend([0, 4, 5].map(|c| (6 * node(0, i) + c, 0.0)));
            bc.extend([1, 3, 5].map(|c| (6 * node(i, 0) + c, 0.0)));
            bc.extend([0, 1, 2].map(|c| (6 * node(n, i) + c, 0.0)));
        }
        bc.sort_by_key(|b| b.0);
        bc.dedup();
        let (mut data, plugins) = model(x, &conn, Shell::new(LinearElastic).total_lagrangian());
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
        let mut path = LoadPath::new(&mut data, &plugins, &bc).unwrap();
        let (mut found, mut steps, mut unstable) = (Vec::new(), 0, false);
        while path.load() < 0.5 || found.len() < 2 {
            let s = path.step(&options).unwrap();
            found.extend(s.limit.map(|l| l * load));
            unstable |= s.negative.unwrap() > 0;
            steps += 1;
            assert!(steps < 300, "{found:?}");
        }
        println!("thickness {h}: limit loads {found:.1?} in {steps} steps");
        assert!(unstable && path.data().field(names::DISPLACEMENT).unwrap().data[2] < -20.0);
        for (f, l) in found.iter().zip(limits) {
            assert!((f - l).abs() < 0.02 * limits[0], "{f} instead of {l}");
        }
    }
}

#[test]
fn gpu_matches_cpu() {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no adapter");
        return;
    };
    let mut precisions = vec![(Precision::F32, 2e-3)];
    if ctx.supports_f64() {
        precisions.push((Precision::F64, 1e-10));
    }
    let voids = || Gtn::small_strain(IsotropicHardening::linear());
    let cases = [
        ("tl", Shell::new(LinearElastic).total_lagrangian()),
        ("ul", Shell::new(LinearElastic).updated_lagrangian()),
        ("small mises", Shell::new(mises())),
        (
            "ul mises",
            Shell::new(mises())
                .updated_lagrangian()
                .thickness_points(3)
                .unwrap(),
        ),
        ("tl gtn", Shell::new(voids()).total_lagrangian()),
        (
            "tl mohr-coulomb",
            Shell::new(MohrCoulomb).total_lagrangian(),
        ),
    ];
    for (name, shell) in cases {
        let state =
            (!shell.required_kernels().is_empty()).then(|| format!("{}_state", shell.name()));
        let (x, conn) = curved();
        let (mut data, plugins) = model(x, &conn, shell);
        fill(
            &mut data,
            &[
                ("youngs_modulus", 200.0),
                ("poisson_ratio", 0.3),
                ("thickness", 0.1),
            ],
        );
        let elems = 0..data.num_elements();
        match name {
            "tl gtn" => GtnParameters {
                initial_porosity: 0.05,
                ..Default::default()
            }
            .apply(&mut data, elems)
            .unwrap(),
            "tl mohr-coulomb" => SOIL.apply(&mut data, elems).unwrap(),
            _ => {}
        }
        if data.field("yield_stress").is_ok() {
            fill(
                &mut data,
                &[("yield_stress", 2.0), ("hardening_modulus", 20.0)],
            );
        }
        for &(precision, tol) in &precisions {
            let mut host = data.clone();
            let mut device = data.clone();
            let asm = GpuAssembler::with_precision(&ctx, &device, &plugins, precision).unwrap();
            // the second step starts from history; the angles are on both sides of 1,
            // where the formulas for the rotation change
            for angle in [0.5, 4.0] {
                for d in [&mut host, &mut device] {
                    deform(d, angle, 0.003);
                }
                asm.upload_field(&device, names::DISPLACEMENT).unwrap();
                asm.assemble();
                let (k, r) = cpu::assemble(&mut host, &plugins).unwrap();
                assert!(r.iter().all(|r| r.is_finite()), "{name}");
                let what = format!("{name} {precision:?} {angle}");
                close(
                    &asm.download_stiffness().unwrap().values,
                    &k.values,
                    tol,
                    &format!("{what} K"),
                );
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

/// Laws for finite strain are not for this element, which has no change of thickness.
#[test]
#[should_panic(expected = "does not accept the strain measure")]
fn rejects_laws_for_finite_strain() {
    Shell::new(MetalPlasticity::finite_strain(IsotropicHardening::linear()));
}

#[test]
fn thickness_points_are_limited() {
    for (n, ok) in [(1, false), (2, true), (20, true), (21, false)] {
        assert_eq!(Shell::new(LinearElastic).thickness_points(n).is_ok(), ok);
    }
    // more points change nothing for a linear material
    let (x, conn) = curved();
    let mut k = [2, 7].map(|n| {
        let shell = Shell::new(LinearElastic).thickness_points(n).unwrap();
        let (mut data, plugins) = model(x.clone(), &conn, shell);
        fill(&mut data, &[("youngs_modulus", 200.0), ("thickness", 0.1)]);
        cpu::assemble(&mut data, &plugins).unwrap().0.values
    });
    let b = k[1].split_off(0);
    close(&k[0], &b, 1e-5, "K");
}
