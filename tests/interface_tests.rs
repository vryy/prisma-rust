//! Interface elements, the law for masonry joints, and cutting a mesh into bodies.
#![allow(clippy::needless_range_loop)]

use prisma::elements::interface::split;
use prisma::elements::*;
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::masonry_joint::set_tangent;
use prisma::materials::{LinearElastic, MasonryJoint, MasonryJointParameters};
use prisma::newton::Criterion;
use prisma::statics::{Statics, StaticsOptions, solve_ilu_gmres};
use prisma::*;

/// N, mm. Rather soft, so that the elastic part shows.
const JOINT: MasonryJointParameters = MasonryJointParameters {
    normal_stiffness: 82.0,
    shear_stiffness: 36.0,
    tensile_strength: 0.25,
    mode_1_energy: 0.018,
    cohesion: 0.35,
    mode_2_energy: 0.125,
    friction: 0.75,
    residual_friction: 0.6,
    dilatancy: 0.2,
};

/// Deterministic pseudo random number in [-1, 1).
fn rnd(i: usize) -> f64 {
    let mut z = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// One evaluation of the law from the history `state`, which is updated.
struct Point {
    data: GlobalData,
    state: Vec<f64>,
}
impl Point {
    fn new(p: &MasonryJointParameters) -> Self {
        let mut data = GlobalData::new(2, 2, vec![0.0; 8]).unwrap();
        data.add_block("joint", 4, &[0, 1, 2, 3], &[]).unwrap();
        for f in MasonryJoint.fields() {
            data.register_field(f).unwrap();
        }
        p.apply(&mut data, 0..1).unwrap();
        Self {
            data,
            state: vec![0.0; 4],
        }
    }
    fn trial(&self, jump: [f64; 3]) -> InterfacePoint {
        let mut ip = InterfacePoint {
            jump,
            state: self.state.clone(),
            ..Default::default()
        };
        MasonryJoint.cpu().unwrap().evaluate(&self.data, &mut ip);
        ip
    }
    fn step(&mut self, jump: [f64; 3]) -> InterfacePoint {
        let ip = self.trial(jump);
        self.state = ip.state.clone();
        ip
    }
}

#[test]
fn tension_follows_the_closed_form_and_takes_the_fracture_energy() {
    let mut p = Point::new(&JOINT);
    let (n, end) = (4000, 1.0);
    let (mut energy, mut last, mut peak) = (0.0, 0.0, 0.0f64);
    for i in 1..=n {
        let w = end * i as f64 / n as f64;
        let ip = p.step([w, 0.0, 0.0]);
        let t = ip.traction[0];
        if ip.state[3] > 0.0 {
            // the opening beyond the elastic one softens the joint
            let open = w - t / JOINT.normal_stiffness;
            let exact = 0.25 * (-0.25 / 0.018 * open).exp();
            assert!((t - exact).abs() < 1e-12, "{t} {exact}");
        }
        energy += 0.5 * (t + last) * end / n as f64;
        last = t;
        peak = peak.max(t);
    }
    assert!((peak - 0.25).abs() < 0.002, "{peak}");
    assert!((energy / 0.018 - 1.0).abs() < 1e-3, "{energy}");
    // the same in a single step
    let one = Point::new(&JOINT).step([end, 0.0, 0.0]);
    assert!((one.traction[0] - last).abs() < 1e-12);
}

#[test]
fn shear_under_compression_softens_to_friction() {
    let flat = MasonryJointParameters {
        dilatancy: 0.0,
        ..JOINT
    };
    for pressure in [0.0, 0.5, 2.0] {
        let mut p = Point::new(&flat);
        let (n, end) = (8000, 4.0);
        let (mut energy, mut last, mut peak) = (0.0, 0.0, 0.0f64);
        for i in 1..=n {
            let s = end * i as f64 / n as f64;
            // at an angle, so that both components matter
            let jump = [-pressure / 82.0, 0.6 * s, -0.8 * s];
            let t = p.step(jump).traction;
            assert!((t[0] + pressure).abs() < 1e-12);
            let size = t[1].hypot(t[2]);
            assert!((t[1] - 0.6 * size).abs() < 1e-12 && (t[2] + 0.8 * size).abs() < 1e-12);
            energy += 0.5 * (size + last) * end / n as f64;
            last = size;
            peak = peak.max(size);
        }
        assert!((peak - (0.35 + 0.75 * pressure)).abs() < 1e-3, "{peak}");
        assert!((last - 0.6 * pressure).abs() < 1e-4, "{last}");
        // the bond takes G_II and what the friction loses, the rest is residual friction
        let slip = end - last / 36.0;
        let bond = energy - 0.5 * last * last / 36.0 - 0.6 * pressure * slip;
        let exact = 0.125 * (1.0 + 0.15 * pressure / 0.35);
        assert!((bond / exact - 1.0).abs() < 2e-3, "{bond} {exact}");
    }
}

#[test]
fn dilatancy_ends_with_the_bond() {
    for steps in [1, 7, 500] {
        let mut p = Point::new(&JOINT);
        // the largest uplift is psi G_II / c; held, it raises the pressure
        let mut ip = InterfacePoint::default();
        for i in 1..=steps {
            ip = p.step([-1.0, 20.0 * i as f64 / steps as f64, 0.0]);
        }
        let most = 0.2 * 0.125 / 0.35;
        assert!((ip.state[0] - most).abs() < 1e-9, "{}", ip.state[0]);
        assert!((ip.traction[0] + 82.0 * (1.0 + most)).abs() < 1e-6);
        assert!((ip.traction[1] + 0.6 * ip.traction[0]).abs() < 1e-6);
    }
}

#[test]
fn dry_joint_has_only_friction() {
    let dry = MasonryJointParameters {
        tensile_strength: 0.0,
        mode_1_energy: 0.0,
        cohesion: 0.0,
        mode_2_energy: 0.0,
        ..JOINT
    };
    let mut p = Point::new(&dry);
    let t = p.step([-0.01, 1.0, 0.0]).traction;
    assert!((t[1] + 0.75 * t[0]).abs() < 1e-12 && t[1] > 0.0, "{t:?}");
    let open = p.step([3.0, 2.0, 1.0]);
    assert!(open.traction.iter().all(|t| t.abs() < 1e-12), "{open:?}");
}

/// Any path stays within the strength, and the tangent is the derivative of the traction.
#[test]
fn random_paths_are_admissible_with_the_exact_tangent() {
    let mut modes = [0; 4];
    for (case, scale) in [0.002, 0.02, 0.3].into_iter().enumerate() {
        for path in 0..40 {
            let mut p = Point::new(&JOINT);
            let mut w = [0.0; 3];
            for i in 0..25 {
                let seed = 3 * (i + 100 * (path + 100 * case));
                (0..3).for_each(|c| w[c] += scale * rnd(seed + c));
                let ip = p.trial(w);
                let (t, k) = (ip.traction, ip.state[3]);
                let s = (-k).exp();
                let (ft, c, mu) = (0.25 * s, 0.35 * s, 0.6 + 0.15 * s);
                let size = t[1].hypot(t[2]);
                let (f1, f2) = (t[0] - ft, size + mu * t[0] - c);
                let tol = 1e-11 * (1.0 + size + t[0].abs());
                assert!(f1 < tol && f2 < tol, "{f1:e} {f2:e}");
                assert!(k >= p.state[3]);
                if k > p.state[3] {
                    // whatever flows is on its surface
                    let on = (f1.abs() < tol, f2.abs() < tol);
                    assert!(on.0 || on.1, "{f1:e} {f2:e}");
                    modes[usize::from(on.0) + 2 * usize::from(on.1)] += 1;
                } else {
                    modes[0] += 1;
                }
                let h = 1e-7 * scale;
                for j in 0..3 {
                    let mut at = [w; 2];
                    at[0][j] -= h;
                    at[1][j] += h;
                    let [a, b] = at.map(|w| p.trial(w));
                    for r in 0..3 {
                        let fd = (b.traction[r] - a.traction[r]) / (2.0 * h);
                        let error = (fd - ip.tangent[r][j]).abs();
                        assert!(error < 1e-3, "d t{r} / d w{j}: {fd} {}", ip.tangent[r][j]);
                    }
                }
                p.state = ip.state;
            }
        }
    }
    assert!(modes.iter().all(|&m| m > 20), "{modes:?}");
}

/// Without softening the tangent is that of a joint whose strength stays what it is now.
#[test]
fn tangent_without_softening_changes_nothing_else() {
    let mut p = Point::new(&JOINT);
    for i in 0..200 {
        let w = [0, 1, 2].map(|c| 0.02 * rnd(3 * i + c));
        set_tangent(&mut p.data, 1.0).unwrap();
        let exact = p.trial(w);
        set_tangent(&mut p.data, 0.0).unwrap();
        let ip = p.step(w);
        assert_eq!((ip.traction, &ip.state), (exact.traction, &exact.state));
        // joints with nothing left but this strength have no negative stiffness
        assert!(ip.tangent[0][0] > -1e-9, "{:?}", ip.tangent);
    }
    let open = Point::new(&JOINT);
    assert!(open.trial([0.05, 0.0, 0.0]).tangent[0][0] < -1.0);
    assert!(set_tangent(&mut p.data, 1.5).is_err());
}

/// Two blocks are pulled apart and slide apart: the work is the fracture energy.
#[test]
fn separating_two_blocks_costs_the_fracture_energy() {
    for shape in [Shape::T3, Shape::Q4, Shape::Q8, Shape::H8] {
        let dim = shape.dim();
        let (coords, conn) = mesh_gen::box_mesh(shape, [2, 2, 2], [20.0, 20.0, 20.0]);
        let body: Vec<u32> = (conn.chunks(shape.num_nodes()))
            .map(|e| {
                let y = |&a: &u32| coords[a as usize * dim + dim - 1];
                u32::from(e.iter().map(y).sum::<f64>() / e.len() as f64 > 10.0)
            })
            .collect();
        let m = split(shape, &coords, &conn, &body).unwrap();
        let mut data = GlobalData::new(dim, dim, m.coords).unwrap();
        let solid = Solid::new(shape, LinearElastic);
        let kernel = solid.name().to_string();
        data.add_block("solids", shape.num_nodes(), &m.conn, &[&kernel])
            .unwrap();
        let joint = format!("{}_masonry_joint", m.shape.name());
        let commit = format!("{joint}_commit");
        let joints = data
            .add_block("joint", m.shape.num_nodes(), &m.faces, &[&joint, &commit])
            .unwrap();
        let mut plugins = PluginManager::new();
        plugins.add(SolidPlugin::from(solid)).unwrap();
        plugins
            .add(InterfacePlugin::new(m.shape, MasonryJoint))
            .unwrap();
        plugins.setup(&mut data).unwrap();
        data.field_mut("youngs_modulus").unwrap().fill(1000.0);
        data.field_mut("poisson_ratio").unwrap().fill(0.0);
        JOINT.apply(&mut data, joints).unwrap();
        let ends = |top: bool| -> Vec<usize> {
            (0..data.num_nodes())
                .filter(|&n| {
                    (data.coords().get(n, dim - 1) - if top { 20.0 } else { 0.0 }).abs() < 1e-9
                })
                .collect()
        };
        let (lower, upper) = (ends(false), ends(true));
        let (steps, end) = (100, 1.0);
        let (mut work, mut last) = (0.0, 0.0);
        for i in 1..=steps {
            // finer at first, where the traction changes most
            let at = |i: usize| end * (i as f64 / steps as f64).powi(2);
            let mut bc = Vec::new();
            for c in 0..dim {
                bc.extend(lower.iter().map(|&n| (dim * n + c, 0.0)));
                let u = if c == dim - 1 { at(i) } else { 0.0 };
                bc.extend(upper.iter().map(|&n| (dim * n + c, u)));
            }
            Statics::new(&mut data, &plugins, &bc)
                .linear_solver(&mut solve_ilu_gmres)
                .solve(&StaticsOptions {
                    criterion: Criterion::Residual,
                    ..Default::default()
                })
                .unwrap();
            let r = cpu::assemble(&mut data, &plugins).unwrap().1;
            cpu::run_stage(&mut data, &plugins, COMMIT_STATE).unwrap();
            let force: f64 = upper.iter().map(|&n| r[dim * n + dim - 1]).sum();
            work += 0.5 * (force + last) * (at(i) - at(i - 1));
            last = force;
        }
        let exact = 0.018 * 20.0 * if dim == 2 { 1.0 } else { 20.0 };
        assert!(
            (work / exact - 1.0).abs() < 5e-3,
            "{shape:?} {work} {exact}"
        );
    }
}

#[test]
fn parameters_are_checked() {
    let mut p = Point::new(&JOINT);
    for (bad, why) in [
        (
            MasonryJointParameters {
                normal_stiffness: 1.0,
                ..JOINT
            },
            "snap",
        ),
        (
            MasonryJointParameters {
                tensile_strength: 0.5,
                ..JOINT
            },
            "cohesion / friction",
        ),
        (
            MasonryJointParameters {
                mode_1_energy: 0.0,
                ..JOINT
            },
            "mode_1_energy",
        ),
        (
            MasonryJointParameters {
                dilatancy: 0.8,
                ..JOINT
            },
            "dilatancy",
        ),
        (
            MasonryJointParameters {
                cohesion: f64::NAN,
                ..JOINT
            },
            "finite",
        ),
    ] {
        let e = bad.apply(&mut p.data, 0..1).unwrap_err().to_string();
        assert!(e.contains(why), "{e}");
    }
}

/// One element of area `area`, turned in space, with its kernel.
fn single(shape: InterfaceShape, gauss: bool) -> (GlobalData, PluginManager) {
    let dim = shape.dim();
    // bottom face in the plane x, y or on the line x
    let face: Vec<[f64; 2]> = match shape {
        InterfaceShape::Line2 => vec![[0.0, 0.0], [30.0, 0.0]],
        InterfaceShape::Line3 => vec![[0.0, 0.0], [30.0, 0.0], [15.0, 0.0]],
        InterfaceShape::Tri3 => vec![[0.0, 0.0], [30.0, 4.0], [7.0, 25.0]],
        InterfaceShape::Quad4 => vec![[0.0, 0.0], [30.0, 4.0], [33.0, 28.0], [-2.0, 21.0]],
    };
    let turned = |p: [f64; 2]| match dim {
        2 => vec![0.8 * p[0], 0.6 * p[0]],
        _ => vec![0.8 * p[0], 0.6 * p[0], p[1]],
    };
    let mut coords: Vec<f64> = face.iter().flat_map(|&p| turned(p)).collect();
    coords.extend(coords.clone());
    let conn: &[u32] = match shape {
        InterfaceShape::Line2 => &[0, 1, 3, 2],
        InterfaceShape::Line3 => &[0, 1, 4, 3, 2, 5],
        InterfaceShape::Tri3 => &[0, 1, 2, 3, 4, 5],
        InterfaceShape::Quad4 => &[0, 1, 2, 3, 4, 5, 6, 7],
    };
    let mut data = GlobalData::new(dim, dim, coords).unwrap();
    let element = Interface::new(shape, MasonryJoint);
    let element = if gauss { element.gauss() } else { element };
    let name = element.name().to_string();
    let commit = format!("{name}_commit");
    data.add_block("joint", shape.num_nodes(), conn, &[&name, &commit])
        .unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(InterfacePlugin::from(element)).unwrap();
    plugins.setup(&mut data).unwrap();
    JOINT.apply(&mut data, 0..1).unwrap();
    if dim == 2 {
        data.field_mut("thickness").unwrap().fill(3.0);
    }
    (data, plugins)
}

fn all_elements() -> impl Iterator<Item = (InterfaceShape, bool)> {
    (InterfaceShape::ALL.into_iter()).flat_map(|s| [(s, false), (s, true)])
}

#[test]
fn element_forces_match_area_and_axes() {
    for (shape, gauss) in all_elements() {
        let (mut data, plugins) = single(shape, gauss);
        let (dim, half) = (shape.dim(), shape.num_nodes() / 2);
        // the normal of the turned plane; 3-D turns the line into a plane with y -> z
        let (n, area) = match shape {
            InterfaceShape::Line2 | InterfaceShape::Line3 => ([-0.6, 0.8, 0.0], 90.0),
            InterfaceShape::Tri3 => ([0.6, -0.8, 0.0], 0.5 * (30.0 * 25.0 - 4.0 * 7.0)),
            InterfaceShape::Quad4 => (
                [0.6, -0.8, 0.0],
                0.5 * (33.0 * 21.0 + 2.0 * 28.0 + 30.0 * 28.0 - 33.0 * 4.0),
            ),
        };
        let u = data.field_mut("displacement").unwrap();
        for a in half..2 * half {
            (0..dim).for_each(|i| u.entity_mut(a)[i] = 1e-3 * n[i]);
        }
        let r = cpu::assemble(&mut data, &plugins).unwrap().1;
        for i in 0..dim {
            let sum = |nodes: std::ops::Range<usize>| nodes.map(|a| r[dim * a + i]).sum::<f64>();
            let force = 82.0 * 1e-3 * area * n[i];
            // Gauss points are exact, and those at the nodes too as the sum is of the area only
            assert!((sum(half..2 * half) - force).abs() < 1e-10, "{shape:?}");
            assert!((sum(0..half) + force).abs() < 1e-10);
        }
        let jump = data.field("interface_jump").unwrap().entity(0);
        assert!((jump[0] - 1e-3).abs() < 1e-15 && jump[1].abs() < 1e-15);
    }
}

/// A random step of every node, the `i`-th one.
fn shake(data: &mut GlobalData, i: usize, size: f64) {
    let u = &mut data.field_mut("displacement").unwrap().data;
    for (d, u) in u.iter_mut().enumerate() {
        *u += size * rnd(1000 * i + d);
    }
}

#[test]
fn stiffness_is_the_derivative_of_the_residual() {
    for (shape, gauss) in all_elements() {
        let (mut data, plugins) = single(shape, gauss);
        for i in 0..4 {
            shake(&mut data, i, 0.08);
            let k = cpu::assemble(&mut data, &plugins).unwrap().0;
            let clean = data.clone();
            for j in 0..data.num_dofs() {
                let h = 1e-8;
                let [a, b] = [-h, h].map(|h| {
                    let mut d = clean.clone();
                    d.field_mut("displacement").unwrap().data[j] += h;
                    cpu::assemble(&mut d, &plugins).unwrap().1
                });
                for r in 0..data.num_dofs() {
                    let fd = (b[r] - a[r]) / (2.0 * h);
                    let exact = k.values[k.pattern.find(r, j).unwrap()];
                    assert!((fd - exact).abs() < 0.05, "{shape:?} {fd} {exact}");
                }
            }
            data = clean;
            cpu::run_stage(&mut data, &plugins, COMMIT_STATE).unwrap();
        }
        let damage = data.field("interface_damage").unwrap().get(0, 0);
        // not more everywhere: joints that the random steps compress hardly slip
        assert!(damage > 0.05, "{damage}");
    }
}

#[test]
fn gpu_matches_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    for precision in [Precision::F32, Precision::F64] {
        if precision == Precision::F64 && !ctx.supports_f64() {
            continue;
        }
        let tol = if precision == Precision::F32 {
            2e-4
        } else {
            1e-10
        };
        for (shape, gauss) in all_elements() {
            let (mut data, plugins) = single(shape, gauss);
            let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, precision).unwrap();
            for i in 0..6 {
                shake(&mut data, i, 0.03);
                set_tangent(&mut data, if i % 3 == 2 { 0.0 } else { 1.0 }).unwrap();
                asm.upload_field(&data, "masonry_joint_tangent").unwrap();
                asm.upload_field(&data, "displacement").unwrap();
                asm.assemble();
                let (kg, rg) = (
                    asm.download_stiffness().unwrap(),
                    asm.download_residual().unwrap(),
                );
                let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
                let compare = |a: &[f64], b: &[f64], what: &str| {
                    let size = b.iter().fold(1e-12f64, |m, v| m.max(v.abs()));
                    for (a, b) in a.iter().zip(b) {
                        let e = (a - b).abs() / size;
                        assert!(e < tol, "{shape:?} {precision:?} {what} {i}: {a} {b}");
                    }
                };
                compare(&rg, &r, "R");
                compare(&kg.values, &k.values, "K");
                let mut copy = data.clone();
                let state = format!("{}_state", data.blocks[0].kernels[0]);
                for f in [
                    &state[..],
                    "interface_jump",
                    "interface_traction",
                    "interface_damage",
                ] {
                    asm.download_field(&mut copy, f).unwrap();
                    compare(
                        &copy.field(f).unwrap().data,
                        &data.field(f).unwrap().data,
                        f,
                    );
                }
                asm.run_stage(COMMIT_STATE);
                cpu::run_stage(&mut data, &plugins, COMMIT_STATE).unwrap();
            }
        }
    }
}

const SOLIDS: [Shape; 6] = [
    Shape::T3,
    Shape::Q4,
    Shape::Q8,
    Shape::Q9,
    Shape::T4,
    Shape::H8,
];

/// Cells of a box in three layers, and body numbers: the layers along the last axis, the upper
/// ones halved along x.
fn wall(shape: Shape) -> (Vec<f64>, Vec<u32>, Vec<u32>) {
    let dim = shape.dim();
    let (n, l) = match dim {
        2 => ([4, 3, 0], [40.0, 30.0, 0.0]),
        _ => ([4, 2, 3], [40.0, 20.0, 30.0]),
    };
    let (coords, conn) = mesh_gen::box_mesh(shape, n, l);
    let body = (conn.chunks(shape.num_nodes()))
        .map(|e| {
            let corners = &e[..shape.corners().num_nodes()];
            let mean = |i: usize| {
                let x = corners.iter().map(|&a| coords[a as usize * dim + i]);
                x.sum::<f64>() / corners.len() as f64
            };
            let layer = (mean(dim - 1) / 10.0) as u32;
            2 * layer + u32::from(layer > 0 && mean(0) > 20.0)
        })
        .collect();
    (coords, conn, body)
}

#[test]
fn split_cuts_along_the_borders() {
    for shape in SOLIDS {
        let (coords, conn, body) = wall(shape);
        let dim = shape.dim();
        let m = split(shape, &coords, &conn, &body).unwrap();
        // no body shares a node with another one, and nothing moved
        let mut owner = vec![None; m.origin.len()];
        for (e, nodes) in m.conn.chunks(shape.num_nodes()).enumerate() {
            for (a, &n) in nodes.iter().enumerate() {
                assert_eq!(*owner[n as usize].get_or_insert(body[e]), body[e]);
                assert_eq!(m.origin[n as usize], conn[e * shape.num_nodes() + a]);
            }
        }
        let x = |n: u32| &m.coords[n as usize * dim..(n as usize + 1) * dim];
        assert!((0..m.origin.len() as u32).all(|n| {
            let o = m.origin[n as usize] as usize;
            x(n) == &coords[o * dim..(o + 1) * dim]
        }));
        // two horizontal joints, and vertical ones in two layers
        let area = if dim == 2 {
            2.0 * 40.0 + 20.0
        } else {
            20.0 * (2.0 * 40.0 + 20.0)
        };
        let mut data = GlobalData::new(dim, dim, m.coords.clone()).unwrap();
        let names = [
            format!("{}_masonry_joint", m.shape.name()),
            format!("{}_masonry_joint_commit", m.shape.name()),
        ];
        data.add_block(
            "joints",
            m.shape.num_nodes(),
            &m.faces,
            &names.each_ref().map(|n| &n[..]),
        )
        .unwrap();
        let mut plugins = PluginManager::new();
        plugins
            .add(InterfacePlugin::new(m.shape, MasonryJoint))
            .unwrap();
        plugins.setup(&mut data).unwrap();
        let count = data.num_elements();
        JOINT.apply(&mut data, 0..count).unwrap();
        assert_eq!(m.bodies.len(), count);
        // bodies move apart in proportion to their number: every interface opens, so its normal
        // points from the lower to the higher number
        for (n, o) in owner.iter().enumerate() {
            let Some(b) = *o else { continue };
            let u = data.field_mut("displacement").unwrap().entity_mut(n);
            u[dim - 1] = 1e-4 * f64::from(b / 2);
            u[0] = 1e-4 * f64::from(b % 2);
        }
        let r = cpu::assemble(&mut data, &plugins).unwrap().1;
        let jump = data.field("interface_jump").unwrap();
        for e in 0..count {
            assert!(jump.get(e, 0) > 0.99e-4, "{shape:?} {:?}", m.bodies[e]);
            assert!(m.bodies[e][0] < m.bodies[e][1]);
        }
        // power of the residual: stiffness times jump squared times area; half of the upper
        // horizontal joints also slide
        let u = &data.field("displacement").unwrap().data;
        let work: f64 = r.iter().zip(u).map(|(r, u)| r * u).sum();
        let slide = 0.5 * 40.0 * if dim == 2 { 1.0 } else { 20.0 };
        let exact = 1e-8 * (82.0 * area + 36.0 * slide);
        assert!(
            (work / exact - 1.0).abs() < 1e-9,
            "{shape:?} {work} {exact}"
        );
    }
    assert!(split(Shape::H20, &[], &[], &[]).is_err());
}

/// Uniform tension passes through the joints of a wall: strain of the solids plus openings.
#[test]
fn patch_test_across_joints() {
    const E: f64 = 1000.0;
    for shape in SOLIDS {
        let (coords, conn, body) = wall(shape);
        let dim = shape.dim();
        // only horizontal joints
        let layers: Vec<u32> = body.iter().map(|b| b / 2).collect();
        let m = split(shape, &coords, &conn, &layers).unwrap();
        let mut data = GlobalData::new(dim, dim, m.coords).unwrap();
        let solid = Solid::new(shape, LinearElastic);
        let solid = if dim == 2 {
            solid.plane_stress().unwrap()
        } else {
            solid
        };
        let kernel = solid.name().to_string();
        data.add_block("solids", shape.num_nodes(), &m.conn, &[&kernel])
            .unwrap();
        let joint = format!("{}_masonry_joint", m.shape.name());
        let commit = format!("{joint}_commit");
        let joints = data
            .add_block("joints", m.shape.num_nodes(), &m.faces, &[&joint, &commit])
            .unwrap();
        let mut plugins = PluginManager::new();
        plugins.add(SolidPlugin::from(solid)).unwrap();
        plugins
            .add(InterfacePlugin::new(m.shape, MasonryJoint))
            .unwrap();
        plugins.setup(&mut data).unwrap();
        data.field_mut("youngs_modulus").unwrap().fill(E);
        data.field_mut("poisson_ratio").unwrap().fill(0.2);
        JOINT.apply(&mut data, joints.clone()).unwrap();

        // rollers on three planes, the top is pulled
        let stress = 0.2;
        let top = 30.0 * stress / E + 2.0 * stress / 82.0;
        let mut bc = Vec::new();
        for n in 0..data.num_nodes() {
            let x = data.coords().entity(n).to_vec();
            for i in 0..dim {
                if x[i] < 1e-9 {
                    bc.push((data.dof(n, i), 0.0));
                }
            }
            if x[dim - 1] > 30.0 - 1e-9 {
                bc.push((data.dof(n, dim - 1), top));
            }
        }
        Statics::new(&mut data, &plugins, &bc)
            .linear_solver(&mut solve_ilu_gmres)
            .solve(&StaticsOptions {
                criterion: Criterion::Residual,
                ..Default::default()
            })
            .unwrap();
        for e in joints {
            let t = data.field("interface_traction").unwrap().entity(e);
            assert!(
                (t[0] - stress).abs() < 1e-9 && t[1].abs() + t[2].abs() < 1e-9,
                "{shape:?} {t:?}"
            );
        }
        for n in 0..data.num_nodes() {
            let (x, u) = (
                data.coords().entity(n),
                data.field("displacement").unwrap().entity(n),
            );
            assert!((u[0] + 0.2 * stress / E * x[0]).abs() < 1e-9, "{shape:?}");
        }
    }
}
