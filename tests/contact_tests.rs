//! Mortar contact: patch tests, a gap that closes, separation, Hertz, friction, GPU.

use prisma::contact::{
    Contact, ContactOptions, ContactStats, FRICTION, GAP, PRESSURE, STATUS, Status, Surface,
};
use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{IsotropicHardening, LinearElastic, MetalPlasticity, NeoHookean};
use prisma::statics::LineSearch;
use prisma::*;

const NU: f64 = 0.3;

/// The quadratic ones are modified.
fn elastic(shape: Shape) -> SolidPlugin {
    let solid = Solid::new(shape, LinearElastic);
    SolidPlugin::from(match shape.is_quadratic() {
        true => solid.modified().unwrap(),
        false => solid,
    })
}

/// Two bodies, the first below the second. The vertical direction is the last one.
struct Pair {
    data: GlobalData,
    plugins: PluginManager,
    slave: Surface,
    master: Surface,
    top: Surface,
    fixed: Vec<(usize, f64)>,
}

/// Boxes with the height 1, `width` wide, the upper one `gap` above the lower one.
/// `bend` moves the nodes of the upper body. All planes `x_i = 0` are symmetry planes.
fn boxes(
    shape: Shape,
    n: [usize; 2],
    width: [f64; 2],
    young: [f64; 2],
    gap: f64,
    lower_is_slave: bool,
    bend: impl Fn(&mut [f64]),
) -> Pair {
    let d = shape.dim();
    let size = |w: f64| [w, if d == 2 { 1.0 } else { w }, 1.0];
    let (mut x, conn) = mesh_gen::box_mesh(shape, [n[0]; 3], size(width[0]));
    let (mut upper, other) = mesh_gen::box_mesh(shape, [n[1]; 3], size(width[1]));
    let first = (x.len() / d) as u32;
    for p in upper.chunks_mut(d) {
        bend(p);
        p[d - 1] += 1.0 + gap;
    }
    x.extend(upper);
    let mut data = GlobalData::new(d, d, x).unwrap();
    let plugin = elastic(shape);
    let name = plugin.name().to_string();
    let nen = shape.num_nodes();
    let below = data.add_block("lower", nen, &conn, &[&name]).unwrap();
    let other: Vec<u32> = other.iter().map(|n| n + first).collect();
    let above = data.add_block("upper", nen, &other, &[&name]).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(plugin).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("poisson_ratio").unwrap().fill(NU);
    for (range, e) in [(&below, young[0]), (&above, young[1])] {
        let field = data.field_mut("youngs_modulus").unwrap();
        range.clone().for_each(|i| field.set(i, 0, e));
    }
    let at = |v: f64| move |x: &[f64]| (x[x.len() - 1] - v).abs() < 1e-9;
    let lower = Surface::boundary(&data, below, at(1.0)).unwrap();
    let upper = Surface::boundary(&data, above.clone(), at(1.0 + gap)).unwrap();
    let top = Surface::boundary(&data, above, at(2.0 + gap)).unwrap();
    let mut fixed = Vec::new();
    for n in 0..data.num_nodes() {
        for c in 0..d {
            if data.coords().get(n, c).abs() < 1e-12 {
                fixed.push((data.dof(n, c), 0.0));
            }
        }
    }
    let (slave, master) = match lower_is_slave {
        true => (lower, upper),
        false => (upper, lower),
    };
    Pair {
        data,
        plugins,
        slave,
        master,
        top,
        fixed,
    }
}

impl Pair {
    /// With the integrals of the undeformed bodies, as in the theory of small
    /// displacements.
    fn small_contact(&mut self) -> Contact<'static> {
        self.contact().small_sliding()
    }
    fn contact(&mut self) -> Contact<'static> {
        Contact::new(&mut self.data, &self.slave, &self.master, &self.fixed, 0.5).unwrap()
    }
    /// Pressure on the top; negative pulls.
    fn load(&mut self, p: f64) -> f64 {
        let d = self.data.dim;
        let areas = self.top.nodal_areas(&self.data);
        let f = self.data.field_mut(names::EXTERNAL_FORCE).unwrap();
        (areas.iter()).for_each(|&(n, a)| f.set(n as usize, d - 1, -p * a));
        p * areas.iter().map(|a| a.1).sum::<f64>()
    }
    /// Move the top by `v`.
    fn push(&self, v: f64) -> Vec<(usize, f64)> {
        let d = self.data.dim;
        let areas = self.top.nodal_areas(&self.data);
        let top = areas.iter().map(|&(n, _)| (n as usize * d + d - 1, v));
        self.fixed.iter().copied().chain(top).collect()
    }
    fn solve(&mut self, c: &mut Contact, bc: &[(usize, f64)]) -> Result<ContactStats> {
        c.solve(
            &mut self.data,
            &self.plugins,
            bc,
            &ContactOptions::default(),
        )
    }
    /// Forces of the supports at the bottom.
    fn support(&mut self) -> f64 {
        let (_, r) = cpu::assemble(&mut self.data, &self.plugins).unwrap();
        let d = self.data.dim;
        (0..self.data.num_nodes())
            .filter(|&n| self.data.coords().get(n, d - 1).abs() < 1e-12)
            .map(|n| r[n * d + d - 1])
            .sum()
    }
}

/// The conditions of contact, each to round-off.
fn check_conditions(c: &Contact, data: &GlobalData, scale: f64) {
    for ((s, on), p) in c.nodes().iter().zip(c.status()).zip(c.pressure()) {
        let gap = data.field(GAP).unwrap().get(s.node as usize, 0);
        assert_eq!(*p, data.field(PRESSURE).unwrap().get(s.node as usize, 0));
        assert!(*p >= -1e-7 * scale, "pressure {p}");
        assert!(gap > -1e-9, "gap {gap}");
        assert!(if on.closed() {
            gap.abs() < 1e-9
        } else {
            *p == 0.0
        });
    }
}

/// A uniform pressure passes through an interface with different meshes on its two
/// sides, for either choice of the slave. The bodies have different moduli and slide on
/// each other. The upper one is held vertically by the contact alone.
#[test]
fn patch_test() {
    // the quadrature is not exact on distorted quadrilaterals
    for (shape, tol) in [
        (Shape::T3, 1e-9),
        (Shape::Q4, 1e-9),
        (Shape::H8, 1e-5),
        (Shape::T4, 1e-9),
        (Shape::T6, 1e-9),
        (Shape::T10, 1e-8),
    ] {
        for lower_is_slave in [true, false] {
            let d = shape.dim();
            // inner nodes of the upper mesh are moved within horizontal planes
            let bend = |x: &mut [f64]| {
                let inside = |v: f64| v > 1e-9 && v < 1.0 - 1e-9;
                if d == 2 && inside(x[0]) {
                    x[0] += 0.06 * (4.0 * x[1]).cos();
                } else if d == 3 && inside(x[0]) && inside(x[1]) {
                    let (a, b) = (x[0], x[1]);
                    x[0] += 0.06 * (9.0 * b + 2.0 * x[2]).sin();
                    x[1] += 0.06 * (8.0 * a).cos();
                }
            };
            let young = [100.0, 260.0];
            let mut m = boxes(shape, [3, 4], [1.0; 2], young, 0.0, lower_is_slave, bend);
            let mut c = m.small_contact();
            let total = m.load(0.5);
            let bc = m.fixed.clone();
            let stats = m.solve(&mut c, &bc).unwrap();
            assert_eq!(stats.active, c.nodes().len(), "{shape:?} {stats:?}");
            assert!(stats.iterations <= 2, "{stats:?}");
            check_conditions(&c, &m.data, 0.5);
            for p in c.pressure() {
                assert!((p - 0.5).abs() < tol, "{shape:?} {p}");
            }
            let force = c.force()[d - 1] * if lower_is_slave { 1.0 } else { -1.0 };
            assert!((force - total).abs() < 1e-8);
            // the displacement is linear in each body
            let e = young.map(|e| if d == 2 { e / (1.0 - NU * NU) } else { e });
            let across = young.map(|e| 0.5 * if d == 2 { NU * (1.0 + NU) } else { NU } / e);
            for n in 0..m.data.num_nodes() {
                let x = m.data.coords().entity(n);
                let u = m.data.field(names::DISPLACEMENT).unwrap().entity(n);
                // a node of the interface: the first body has the lower numbers
                let body = usize::from(
                    n >= m.data.blocks[1].elems.clone().fold(n + 1, |l, e| {
                        let first = m.data.element_nodes(e).iter().min().unwrap();
                        l.min(*first as usize)
                    }),
                );
                let height = x[d - 1].min(1.0) / e[0] + (x[d - 1] - 1.0).max(0.0) / e[1];
                assert!(
                    (u[d - 1] + 0.5 * height).abs() < 0.01 * tol.max(1e-7),
                    "{shape:?} {x:?} {u:?}"
                );
                for i in 0..d - 1 {
                    assert!(
                        (u[i] - across[body] * x[i]).abs() < 0.01 * tol.max(1e-7),
                        "{shape:?} {x:?} {u:?}"
                    );
                }
            }
        }
    }
}

/// A gap closes before any force arises; the contact opens again without tension.
#[test]
fn gap_closes_and_opens() {
    let (gap, e) = (0.01, 100.0);
    let mut m = boxes(Shape::Q4, [4, 5], [1.0; 2], [e; 2], gap, true, |_| ());
    let mut c = m.small_contact();
    for (down, expected) in [
        (0.008, 0.0),
        (0.03, 0.02 / 2.0 * e / (1.0 - NU * NU)),
        (0.012, 0.002 / 2.0 * e / (1.0 - NU * NU)),
        (0.005, 0.0),
        (-0.02, 0.0),
    ] {
        let bc = m.push(-down);
        let stats = m.solve(&mut c, &bc).unwrap();
        check_conditions(&c, &m.data, 1.0);
        for p in c.pressure() {
            assert!((p - expected).abs() < 1e-8, "{down}: {p} {expected}");
        }
        assert_eq!(stats.active > 0, expected > 0.0);
        let g = m
            .data
            .field(GAP)
            .unwrap()
            .get(c.nodes()[0].node as usize, 0);
        assert!((g - (gap - down).max(0.0)).abs() < 1e-9);
    }
}

/// A small block on a large one: the edge covers slave facets in part, and the force
/// arrives at the support.
#[test]
fn forces_balance_with_partial_contact() {
    for (shape, n) in [
        (Shape::T3, [7, 5]),
        (Shape::Q4, [7, 5]),
        (Shape::H8, [5, 3]),
        (Shape::T4, [5, 3]),
    ] {
        for lower_is_slave in [true, false] {
            let width = [2.0, 0.93];
            let mut m = boxes(shape, n, width, [100.0; 2], 0.0, lower_is_slave, |_| ());
            let mut c = m.contact();
            let total = m.load(1.0);
            let bc = m.fixed.clone();
            m.solve(&mut c, &bc).unwrap();
            check_conditions(&c, &m.data, 1.0);
            let force = c.force()[shape.dim() - 1].abs();
            assert!(
                (force / total - 1.0).abs() < 1e-7,
                "{shape:?} {force} {total}"
            );
            assert!((m.support() / total - 1.0).abs() < 1e-7, "{shape:?}");
        }
    }
}

/// Without contact nothing holds the upper body, which must not pass unnoticed. The
/// state before remains.
#[test]
fn lifting_off_is_an_error() {
    let mut m = boxes(Shape::Q4, [4, 5], [1.0; 2], [100.0; 2], 0.0, true, |_| ());
    let mut c = m.contact();
    m.load(0.5);
    let bc = m.fixed.clone();
    m.solve(&mut c, &bc).unwrap();
    let u = m.data.field(names::DISPLACEMENT).unwrap().data.clone();
    let p = c.pressure().to_vec();
    m.load(-0.5);
    assert!(m.solve(&mut c, &bc).is_err());
    assert_eq!(u, m.data.field(names::DISPLACEMENT).unwrap().data);
    assert_eq!(p, c.pressure());
}

/// Dofs prescribed along the normal of a slave node have to be known from the start.
#[test]
fn wrong_input_is_an_error() {
    let mut m = boxes(Shape::Q4, [4, 5], [1.0; 2], [100.0; 2], 0.0, true, |_| ());
    let mut c = m.small_contact();
    let mut bc = m.fixed.clone();
    bc.push((c.nodes()[1].node as usize * 2 + 1, 0.0));
    assert!(m.solve(&mut c, &bc).is_err());
    assert!(Contact::new(&mut m.data, &m.top, &m.master, &m.fixed, 0.5).is_err());
}

const RADIUS: f64 = 8.0;

/// Quarter or half of a body with a round lower face on a block, with small elements
/// near the first point of contact.
fn hertz(shape: Shape, n: [usize; 2], lower_is_slave: bool) -> Pair {
    let d = shape.dim();
    let mut m = boxes(
        shape,
        n,
        [1.0; 2],
        [100.0, 300.0],
        0.0,
        lower_is_slave,
        |_| (),
    );
    // The boxes become larger towards the outside, and the lower face round.
    let grade = |v: f64| (3.0 * v).sinh() / 3f64.sinh();
    for p in m.data.field_mut(names::COORDS).unwrap().data.chunks_mut(d) {
        let z = p[d - 1] - 1.0;
        p[..d - 1].iter_mut().for_each(|x| *x = grade(*x));
        p[d - 1] = 1.0 + grade(z);
    }
    // the nodes of the upper body
    let upper = m.data.blocks[1].elems.clone();
    let mut nodes: Vec<u32> = (upper.flat_map(|e| m.data.element_nodes(e).to_vec())).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let x = m.data.field_mut(names::COORDS).unwrap();
    for n in nodes {
        let p = x.entity_mut(n as usize);
        let r2: f64 = p[..d - 1].iter().map(|x| x * x).sum();
        let up = RADIUS - (RADIUS * RADIUS - r2).sqrt();
        p[d - 1] += up * (2.0 - p[d - 1]);
    }
    m
}

/// `1 / E*` of the two bodies.
fn compliance() -> f64 {
    (1.0 - NU * NU) * (1.0 / 100.0 + 1.0 / 300.0)
}

/// Largest pressure and size of the contact against Hertz, in 2-D and 3-D and for
/// either choice of the slave.
#[test]
fn hertz_contact() {
    let pi = std::f64::consts::PI;
    for (shape, n, tol) in [
        (Shape::Q4, [40, 31], 0.02),
        (Shape::H8, [14, 11], 0.06),
        (Shape::T6, [20, 15], 0.03),
        (Shape::T10, [7, 5], 0.03),
    ] {
        for lower_is_slave in [true, false] {
            let d = shape.dim();
            let mut m = hertz(shape, n, lower_is_slave);
            let mut c = m.contact();
            // a = 0.1 or 0.2 according to Hertz, for the half or the quarter
            let a: f64 = if d == 2 { 0.1 } else { 0.2 };
            let p0 = match d {
                2 => a / (2.0 * RADIUS * compliance()),
                _ => 2.0 * a / (pi * RADIUS * compliance()),
            };
            let force = match d {
                2 => 0.25 * pi * a * p0,
                _ => 2.0 / 3.0 * pi * a * a * p0 / 4.0,
            };
            m.load(force); // the top has the area 1
            let bc = m.fixed.clone();
            let stats = m.solve(&mut c, &bc).unwrap();
            check_conditions(&c, &m.data, p0);
            assert!((c.force()[d - 1].abs() / force - 1.0).abs() < 1e-6);
            let largest = c.pressure().iter().fold(0.0f64, |m, p| m.max(*p));
            eprintln!(
                "{shape:?} slave {}: p0 {:.4} of Hertz, {:?}",
                if lower_is_slave { "flat" } else { "round" },
                largest / p0,
                stats.history
            );
            assert!((largest / p0 - 1.0).abs() < tol, "{largest} {p0}");
            // inside the circle there is pressure, outside there is none
            for (s, p) in c.nodes().iter().zip(c.pressure()) {
                let x = m.data.coords().entity(s.node as usize);
                let r = x[..d - 1].iter().map(|x| x * x).sum::<f64>().sqrt() / a;
                assert!(!(r < 0.75 && *p <= 0.0), "{shape:?}: no contact at {r} a");
                assert!(!(r > 1.25 && *p > 0.0), "{shape:?}: contact at {r} a");
            }
        }
    }
}

#[test]
fn gpu_matches_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    for (shape, n) in [
        (Shape::Q4, [20, 15]),
        (Shape::H8, [8, 7]),
        (Shape::T6, [10, 7]),
        (Shape::T10, [4, 3]),
    ] {
        let mut host = hertz(shape, n, true);
        host.load(0.02);
        let bc = host.fixed.clone();
        let mut reference = host.contact();
        host.solve(&mut reference, &bc).unwrap();
        for (precision, tol, max_error) in
            [(Precision::F32, 1e-4, 2e-3), (Precision::F64, 1e-8, 1e-6)]
        {
            if precision == Precision::F64 && !ctx.supports_f64() {
                continue;
            }
            let mut m = hertz(shape, n, true);
            m.load(0.02);
            let c = m.contact();
            let asm = GpuAssembler::with_precision(&ctx, &m.data, &m.plugins, precision).unwrap();
            let mut c = c.gpu(Some((&ctx, &asm)));
            let opts = ContactOptions {
                tol,
                ..Default::default()
            };
            let stats = c.solve(&mut m.data, &m.plugins, &bc, &opts).unwrap();
            assert_eq!(c.status(), reference.status());
            let largest = reference.pressure().iter().fold(0.0f64, |m, p| m.max(*p));
            let error = (c.pressure().iter().zip(reference.pressure()))
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            eprintln!("{shape:?} {precision:?}: {:.1e} {stats:?}", error / largest);
            assert!(error / largest < max_error);
        }
    }
}

/// Prescribe the whole displacement of the top and of the bottom.
fn grip(m: &Pair, top: &[f64]) -> Vec<(usize, f64)> {
    let d = m.data.dim;
    let mut bc = Vec::new();
    for n in 0..m.data.num_nodes() {
        let z = m.data.coords().get(n, d - 1);
        if z.abs() < 1e-12 {
            bc.extend((0..d).map(|c| (n * d + c, 0.0)));
        } else if (z - 2.0).abs() < 1e-9 {
            bc.extend((0..d).map(|c| (n * d + c, top[c])));
        }
    }
    bc
}

fn length(v: &[f64]) -> f64 {
    v.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// Coulomb's law at each node, and the fields.
fn check_friction(c: &Contact, data: &GlobalData, mu: f64, scale: f64) {
    let d = data.dim;
    for (a, s) in c.nodes().iter().enumerate() {
        let (p, t) = (c.pressure()[a], &c.traction()[a]);
        let node = s.node as usize;
        assert_eq!(t[..d], *data.field(FRICTION).unwrap().entity(node));
        assert_eq!(
            c.status()[a] as u8 as f64,
            data.field(STATUS).unwrap().get(node, 0)
        );
        let along: f64 = t.iter().zip(&s.normal).map(|(t, n)| t * n).sum();
        assert!(along.abs() < 1e-9 * scale);
        match c.status()[a] {
            Status::Open => assert_eq!(length(t), 0.0),
            Status::Stick => assert!(length(t) <= mu * p + 1e-6 * scale),
            Status::Slip => assert!((length(t) - mu * p).abs() < 1e-6 * scale, "{t:?} {p}"),
        }
    }
}

/// With matching meshes and enough friction the two bodies are one.
#[test]
fn sticking_bodies_are_like_one() {
    for (shape, n) in [(Shape::Q4, 6), (Shape::H8, 4), (Shape::T6, 3)] {
        let d = shape.dim();
        let mut top = vec![0.004; d];
        top[d - 1] = -0.02;
        let mut m = boxes(shape, [n; 2], [1.0; 2], [100.0; 2], 0.0, true, |_| ());
        m.fixed = grip(&m, &top);
        let bc = m.fixed.clone();
        let mut c = m.contact().friction(2.0);
        let stats = m.solve(&mut c, &bc).unwrap();
        assert_eq!(stats.stick, c.nodes().len(), "{stats:?}");
        check_friction(&c, &m.data, 2.0, 1.0);

        // the same nodes, with those of the interface merged
        let lower = m.data.blocks[0].elems.clone();
        let first = lower
            .flat_map(|e| m.data.element_nodes(e).to_vec())
            .max()
            .unwrap()
            + 1;
        let same = |a: u32, b: u32| {
            let x = |n: u32| m.data.coords().entity(n as usize).to_vec();
            let d: Vec<f64> = x(a).iter().zip(&x(b)).map(|(a, b)| a - b).collect();
            length(&d) < 1e-9
        };
        let merged: Vec<u32> = (0..m.data.num_nodes() as u32)
            .map(|n| match n >= first {
                true => (0..first).find(|&o| same(n, o)).unwrap_or(n),
                false => n,
            })
            .collect();
        let conn: Vec<u32> = (m.data.connectivity.iter())
            .map(|&n| merged[n as usize])
            .collect();
        let mut one = GlobalData::new(d, d, m.data.coords().data.clone()).unwrap();
        let kernel = m.data.blocks[0].kernels[0].clone();
        one.add_block("one", shape.num_nodes(), &conn, &[&kernel])
            .unwrap();
        m.plugins.setup(&mut one).unwrap();
        one.field_mut("youngs_modulus").unwrap().fill(100.0);
        one.field_mut("poisson_ratio").unwrap().fill(NU);
        // the nodes that are left over
        let mut bc = bc.clone();
        for n in (0..merged.len()).filter(|&n| merged[n] as usize != n) {
            bc.extend((0..d).map(|c| (n * d + c, 0.0)));
        }
        let (mut k, r) = cpu::assemble(&mut one, &m.plugins).unwrap();
        let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
        solver::apply_dirichlet(&mut k, &mut rhs, &bc);
        let mut u = vec![0.0; rhs.len()];
        solver::pcg(&k, &rhs, &mut u, 1e-12, 5000).unwrap();
        let v = &m.data.field(names::DISPLACEMENT).unwrap().data;
        for (n, &o) in merged.iter().enumerate() {
            for c in 0..d {
                let (a, b) = (v[n * d + c], u[o as usize * d + c]);
                assert!((a - b).abs() < 1e-9, "{shape:?} node {n}: {a} {b}");
            }
        }
    }
}

/// Dragged far enough every node slips: the force is `mu P`, in the direction of the
/// motion, in 3-D also askew to the mesh. When the motion turns round, so does the force,
/// and in between the bodies stick.
#[test]
fn sliding_there_and_back() {
    let mu = 0.4;
    for (shape, n) in [
        (Shape::T3, [5, 7]),
        (Shape::Q4, [5, 7]),
        (Shape::H8, [3, 4]),
        (Shape::T4, [3, 4]),
    ] {
        for lower_is_slave in [true, false] {
            let d = shape.dim();
            let mut m = boxes(shape, n, [1.0; 2], [100.0; 2], 0.0, lower_is_slave, |_| ());
            let direction = if d == 2 { vec![1.0] } else { vec![0.8, 0.6] };
            let top = |slide: f64| -> Vec<f64> {
                let along = direction.iter().map(|v| v * slide);
                along.chain([-0.02]).collect()
            };
            m.fixed = grip(&m, &top(0.0));
            let mut c = m.small_contact().friction(mu);
            let sign = if lower_is_slave { -1.0 } else { 1.0 };
            for (slide, sticks, side) in [
                (0.0, true, 0.0),
                (0.2, false, 1.0),
                (0.199, true, 0.0),
                (-0.2, false, -1.0),
            ] {
                let bc = grip(&m, &top(slide));
                let stats = m.solve(&mut c, &bc).unwrap();
                check_conditions(&c, &m.data, 1.0);
                check_friction(&c, &m.data, mu, 1.0);
                assert_eq!(stats.stick > 0, sticks, "{shape:?} {slide} {stats:?}");
                if sticks {
                    continue;
                }
                assert!(stats.dissipated > 0.0);
                // The traction follows the slip, which differs a little from the motion
                // because the bodies also spread.
                let f = c.force();
                let along: f64 = (direction.iter().zip(f))
                    .map(|(d, f)| d * f * sign * side)
                    .sum();
                assert!(
                    (along / (mu * f[d - 1].abs()) - 1.0).abs() < 0.01,
                    "{shape:?} {f:?}"
                );
            }
        }
    }
}

/// A force beyond the friction moves the body away; one below it does not.
#[test]
fn friction_holds_a_body_up_to_its_limit() {
    let mut m = boxes(Shape::Q4, [5, 7], [1.0; 2], [100.0; 2], 0.0, true, |_| ());
    // only the lower body is supported
    let bottom = |f: &(usize, f64)| m.data.coords().get(f.0 / 2, 1) < 1e-12;
    let held: Vec<_> = m.fixed.iter().copied().filter(bottom).collect();
    m.fixed = held.clone();
    let mut c = m.contact().friction(0.5);
    let total = m.load(1.0);
    m.solve(&mut c, &held).unwrap();
    let push = |m: &mut Pair, q: f64| {
        // near the interface, so that the body does not tilt
        let nodes = m.master.nodal_areas(&m.data);
        let f = m.data.field_mut(names::EXTERNAL_FORCE).unwrap();
        (nodes.iter()).for_each(|&(n, a)| f.set(n as usize, 0, q * a));
    };
    push(&mut m, 0.45);
    m.solve(&mut c, &held).unwrap();
    check_friction(&c, &m.data, 0.5, 1.0);
    assert!((c.force()[0].abs() / total - 0.45).abs() < 1e-7);
    push(&mut m, 0.6);
    assert!(m.solve(&mut c, &held).is_err());
}

/// Cattaneo and Mindlin: a round body pressed on a block of the same material and then
/// pushed with 0.6 of the limit sticks in the middle.
#[test]
fn partial_slip_matches_cattaneo() {
    let (mu, ratio) = (0.3, 0.6);
    let radius = 8.0;
    for lower_is_slave in [true, false] {
        let mut m = boxes(
            Shape::Q4,
            [80, 62],
            [1.0; 2],
            [100.0; 2],
            0.0,
            lower_is_slave,
            |_| (),
        );
        let x = &mut m.data.field_mut(names::COORDS).unwrap().data;
        // both sides of the axis; the upper body has the higher numbers
        let first = 2 * 81 * 81;
        for (i, p) in x.chunks_mut(2).enumerate() {
            let grade = |v: f64| (3.0 * v).sinh() / 3f64.sinh();
            p[0] = grade(2.0 * p[0] - 1.0);
            p[1] = 1.0 + grade(p[1] - 1.0);
            if 2 * i >= first {
                let up = radius - (radius * radius - p[0] * p[0]).sqrt();
                p[1] += up * (2.0 - p[1]);
            }
        }
        m.fixed = grip(&m, &[0.0, 0.0]);
        let free: Vec<usize> = (m.top.nodal_areas(&m.data).iter())
            .map(|a| 2 * a.0 as usize)
            .collect();
        m.fixed.retain(|f| !free.contains(&f.0));
        let mut c = m.contact().friction(mu);
        let mut bc = m.fixed.clone();
        bc.iter_mut()
            .filter(|f| free.contains(&(f.0 - f.0 % 2)))
            .for_each(|f| f.1 = -0.0015);
        m.solve(&mut c, &bc).unwrap();
        let force = c.force()[1].abs();
        let areas = m.top.nodal_areas(&m.data);
        let f = m.data.field_mut(names::EXTERNAL_FORCE).unwrap();
        (areas.iter()).for_each(|&(n, a)| f.set(n as usize, 0, 0.5 * a * ratio * mu * force));
        let stats = m.solve(&mut c, &bc).unwrap();
        check_friction(&c, &m.data, mu, 1.0);

        let force = c.force()[1].abs();
        let compliance = 2.0 * (1.0 - NU * NU) / 100.0;
        let a = (4.0 * force * radius * compliance / std::f64::consts::PI).sqrt();
        let stick = a * (1.0 - ratio).sqrt();
        eprintln!("a = {a:.4}, c = {stick:.4}, {stats:?}");
        assert!(a > 0.05 && a < 0.15, "{a}");
        for (s, status) in c.nodes().iter().zip(c.status()) {
            let x = m.data.coords().get(s.node as usize, 0).abs();
            if x < 0.85 * stick {
                assert_eq!(*status, Status::Stick, "{x}");
            } else if x > 1.15 * stick && x < 0.9 * a {
                assert_eq!(*status, Status::Slip, "{x}");
            } else if x > 1.1 * a {
                assert_eq!(*status, Status::Open, "{x}");
            }
        }
    }
}

#[test]
fn friction_on_the_gpu_matches_the_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    for (shape, n) in [(Shape::Q4, [6, 8]), (Shape::H8, [3, 4])] {
        let d = shape.dim();
        let make = || {
            let mut m = boxes(shape, n, [1.0; 2], [100.0; 2], 0.0, true, |_| ());
            m.fixed = grip(&m, &vec![0.0; d]);
            m
        };
        // some nodes slip and others stick
        let mut top = vec![if d == 2 { 0.036 } else { 0.024 }; d];
        top[d - 1] = -0.02;
        let mut host = make();
        let bc = grip(&host, &top);
        let mut reference = host.contact().friction(0.3);
        let stats = host.solve(&mut reference, &bc).unwrap();
        assert!(stats.stick > 0 && stats.stick < stats.active, "{stats:?}");
        for (precision, tol, max_error) in
            [(Precision::F32, 1e-4, 2e-3), (Precision::F64, 1e-8, 1e-6)]
        {
            if precision == Precision::F64 && !ctx.supports_f64() {
                continue;
            }
            let mut m = make();
            let c = m.contact().friction(0.3);
            let asm = GpuAssembler::with_precision(&ctx, &m.data, &m.plugins, precision).unwrap();
            let mut c = c.gpu(Some((&ctx, &asm)));
            let opts = ContactOptions {
                tol,
                ..Default::default()
            };
            c.solve(&mut m.data, &m.plugins, &bc, &opts).unwrap();
            assert_eq!(c.status(), reference.status());
            let error = (c.traction().iter().flatten())
                .zip(reference.traction().iter().flatten())
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            eprintln!("{shape:?} {precision:?}: {error:.1e}");
            assert!(error < max_error);
        }
    }
}

/// Solver, pressure and force.
type Outcome = Result<(ContactStats, Vec<f64>, f64)>;

/// A punch on a block that yields, with the load in one increment.
fn yielding(
    gpu: Option<(&GpuContext, Precision)>,
    search: LineSearch,
    load: f64,
    mu: f64,
) -> Outcome {
    let shape = Shape::Q4;
    let mut m = hertz(shape, [16, 13], true);
    // the lower body gets the other material
    let law = MetalPlasticity::small_strain(IsotropicHardening::linear());
    let plastic = SolidPlugin::new(shape, law);
    let name = plastic.name().to_string();
    let elastic = SolidPlugin::new(shape, LinearElastic);
    let mut data = GlobalData::new(2, 2, m.data.coords().data.clone()).unwrap();
    for (i, kernel) in [(0, name), (1, elastic.name().to_string())] {
        let elems = m.data.blocks[i].elems.clone();
        let conn: Vec<u32> = (elems.flat_map(|e| m.data.element_nodes(e).to_vec())).collect();
        let commit = format!("{kernel}_commit");
        let kernels = [kernel.as_str(), commit.as_str()];
        (data.add_block(["lower", "upper"][i], 4, &conn, &kernels[..2 - i])).unwrap();
    }
    let mut plugins = PluginManager::new();
    plugins.add(plastic).unwrap().add(elastic).unwrap();
    plugins.setup(&mut data).unwrap();
    for (name, v) in [
        ("poisson_ratio", NU),
        ("yield_stress", 0.5),
        ("hardening_modulus", 1.0),
    ] {
        data.field_mut(name).unwrap().fill(v);
    }
    let young = m.data.field("youngs_modulus").unwrap().data.clone();
    data.field_mut("youngs_modulus").unwrap().data = young;
    (m.data, m.plugins) = (data, plugins);
    m.load(load);
    let c = m.contact();
    let asm = gpu.map(|(ctx, precision)| {
        GpuAssembler::with_precision(ctx, &m.data, &m.plugins, precision).unwrap()
    });
    let mut c = c.friction(mu).gpu(gpu.map(|g| g.0).zip(asm.as_ref()));
    let f32 = matches!(gpu, Some((_, Precision::F32)));
    let opts = ContactOptions {
        line_search: search,
        tol: if f32 { 1e-4 } else { 1e-8 },
        ..Default::default()
    };
    let bc = m.fixed.clone();
    let result = c.solve(&mut m.data, &m.plugins, &bc, &opts);
    // the log is there also after a failure
    let limit = if search == LineSearch::Never { 40 } else { 80 };
    assert!(c.log().len() > 1 && c.log().len() <= limit + 1);
    let stats = result?;
    let steps: Vec<f64> = c.log()[1..].iter().map(|i| i.step).collect();
    assert_eq!(steps, stats.steps);
    let total = |f: fn(&prisma::contact::Iteration) -> usize| c.log().iter().map(f).sum::<usize>();
    assert_eq!(total(|i| i.backtracks), stats.backtracks);
    assert_eq!(total(|i| i.linear_iterations), stats.linear_iterations);
    assert_eq!(c.log().last().unwrap().residual, stats.residual);
    assert!(c.log()[1].penetration > 1e-6 && c.log().last().unwrap().penetration < 1e-9);
    check_conditions(&c, &m.data, if f32 { 1e3 } else { 1.0 } * load);
    Ok((stats, c.pressure().to_vec(), c.force()[1].abs()))
}

/// Full steps go too far when the block yields. The line search finds the solution, also
/// with friction, and full steps are tried first by default.
#[test]
fn line_search_with_a_yielding_block() {
    for (load, mu) in [(0.05, 0.0), (0.2, 0.0), (0.6, 0.0), (0.2, 0.3)] {
        assert!(yielding(None, LineSearch::Never, load, mu).is_err());
        let (stats, pressure, force) = yielding(None, LineSearch::Always, load, mu).unwrap();
        assert!(stats.line_search && stats.backtracks > 0 && stats.discarded == 0);
        assert!(stats.steps.iter().any(|s| *s < 1.0) && stats.steps.last() == Some(&1.0));
        assert!((force / load - 1.0).abs() < 1e-7, "{force} {load}");
        let (again, same, _) = yielding(None, LineSearch::WhenNeeded, load, mu).unwrap();
        assert!(again.line_search && again.discarded > 0);
        assert_eq!(pressure, same);
    }
    // where full steps converge both find the same
    let (full, a, _) = yielding(None, LineSearch::WhenNeeded, 0.02, 0.0).unwrap();
    let (_, b, _) = yielding(None, LineSearch::Always, 0.02, 0.0).unwrap();
    assert!(!full.line_search && full.discarded == 0);
    assert!(a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-7));
}

#[test]
fn line_search_on_the_gpu_matches_the_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    let (_, reference, _) = yielding(None, LineSearch::Always, 0.2, 0.0).unwrap();
    for (precision, max_error) in [(Precision::F32, 5e-3), (Precision::F64, 1e-6)] {
        if precision == Precision::F64 && !ctx.supports_f64() {
            continue;
        }
        let gpu = Some((&ctx, precision));
        let (stats, p, _) = yielding(gpu, LineSearch::Always, 0.2, 0.0).unwrap();
        assert!(stats.backtracks > 0);
        let error = (p.iter().zip(&reference)).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("{precision:?}: {error:.1e} {:?}", stats.steps);
        assert!(error < max_error);
    }
}

/// With a linear material the line search leaves every step alone.
#[test]
fn line_search_keeps_full_steps_of_linear_materials() {
    let run = |line_search| {
        let mut m = hertz(Shape::Q4, [20, 15], true);
        m.load(0.02);
        let bc = m.fixed.clone();
        let mut c = m.contact().friction(0.3);
        let opts = ContactOptions {
            line_search,
            ..Default::default()
        };
        let stats = c.solve(&mut m.data, &m.plugins, &bc, &opts).unwrap();
        assert!(stats.steps.iter().all(|s| *s == 1.0));
        (stats.history, c.pressure().to_vec())
    };
    assert_eq!(run(LineSearch::Never), run(LineSearch::Always));
}

/// Block of the width 6 with a round body of the width 2 that starts at `x`.
fn runner(shape: Shape, x: f64) -> Pair {
    let d = shape.dim();
    let n = if d == 2 { [30, 13] } else { [12, 5] };
    let mut m = boxes(shape, n, [6.0, 2.0], [100.0, 300.0], 0.0, true, |_| ());
    let upper = m.data.blocks[1].elems.clone();
    let mut nodes: Vec<u32> = (upper.flat_map(|e| m.data.element_nodes(e).to_vec())).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let coords = m.data.field_mut(names::COORDS).unwrap();
    for n in nodes {
        let p = coords.entity_mut(n as usize);
        let up = 4.0 - (16.0 - (p[0] - 1.0) * (p[0] - 1.0)).sqrt();
        p[d - 1] += up * (2.0 - p[d - 1]);
        p[0] += x;
    }
    // held at the bottom and the top, and in 3-D by the symmetry plane y = 0
    let planes = m.fixed.clone();
    m.fixed = grip(&m, &vec![0.0; d]);
    if d == 3 {
        let more = planes
            .iter()
            .filter(|f| f.0 % 3 == 1 && !m.fixed.contains(f));
        let more: Vec<_> = more.copied().collect();
        m.fixed.extend(more);
    }
    m
}

/// Forces and their moment on one body are those on the other, where they are now.
fn check_balance(m: &Pair, c: &Contact) {
    let d = m.data.dim;
    let x = |n: u32| {
        let u = m
            .data
            .field(names::DISPLACEMENT)
            .unwrap()
            .entity(n as usize);
        let x = m.data.coords().entity(n as usize);
        [x[0] + u[0], x[d - 1] + u[d - 1]]
    };
    let (mut force, mut moment, mut size) = ([0.0; 2], 0.0, 0.0);
    for (a, s) in c.nodes().iter().enumerate() {
        let t = [0, d - 1].map(|i| c.pressure()[a] * s.normal[i] + c.traction()[a][i]);
        let own = (s.node, -s.area);
        for (n, w) in s.master.iter().copied().chain([own]) {
            let x = x(n);
            (0..2).for_each(|i| force[i] += w * t[i]);
            moment += w * (x[0] * t[1] - x[1] * t[0]);
        }
        size += s.area * t[1].abs();
    }
    assert!(length(&force) < 1e-9 * size, "{force:?} {size}");
    assert!(moment.abs() < 1e-3 * size, "moment {moment} {size}");
}

/// Without friction it does not matter how a body came to its place: slid there over many
/// elements, or put there from the start. This fails if the forces do not follow.
#[test]
fn contact_follows_a_sliding_body() {
    for shape in [Shape::Q4, Shape::H8] {
        let d = shape.dim();
        let (start, distance) = (0.6, 2.37);
        let press = |m: &Pair, slide: f64| -> Vec<(usize, f64)> {
            let mut top = vec![0.0; d];
            (top[0], top[d - 1]) = (slide, -0.05);
            let moved = grip(m, &top);
            let rest = m.fixed.iter().filter(|f| !moved.iter().any(|g| g.0 == f.0));
            moved.iter().chain(rest).copied().collect()
        };
        let mut there = runner(shape, start + distance);
        let mut expected = there.contact();
        let bc = press(&there, 0.0);
        there.solve(&mut expected, &bc).unwrap();
        check_balance(&there, &expected);

        let run = |small: bool| {
            let mut m = runner(shape, start);
            let mut c = m.contact();
            if small {
                c = c.small_sliding();
            }
            for step in 0..=4 {
                let bc = press(&m, distance * step as f64 / 4.0);
                m.solve(&mut c, &bc).unwrap();
            }
            let field = m.data.field(PRESSURE).unwrap().data.clone();
            let expected = &there.data.field(PRESSURE).unwrap().data;
            let largest = expected.iter().fold(0.0f64, |m, p| m.max(*p));
            let error = (field.iter().zip(expected)).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            if !small {
                check_balance(&m, &c);
            }
            error / largest
        };
        let error = run(false);
        assert!(error < 1e-6, "{shape:?} {error}");
        assert!(run(true) > 0.5);
    }
}

/// The same with friction: once all nodes slip, the friction is `mu p` where the bodies
/// touch now, also when the body is dragged back.
#[test]
fn friction_follows_a_sliding_body() {
    let mu = 0.3;
    for shape in [Shape::Q4, Shape::H8] {
        let d = shape.dim();
        let mut m = runner(shape, 0.6);
        let mut c = m.contact().friction(mu);
        let mut centres = Vec::new();
        for slide in [0.0, 0.5, 1.0, 1.5, 2.0, 1.4] {
            let mut top = vec![0.0; d];
            (top[0], top[d - 1]) = (slide, -0.05);
            let moved = grip(&m, &top);
            let rest = m.fixed.iter().filter(|f| !moved.iter().any(|g| g.0 == f.0));
            let bc: Vec<_> = moved.iter().chain(rest).copied().collect();
            let stats = m.solve(&mut c, &bc).unwrap();
            check_friction(&c, &m.data, mu, 1.0);
            check_balance(&m, &c);
            let sum = |f: &dyn Fn(usize) -> f64| (0..c.nodes().len()).map(f).sum::<f64>();
            let area = |a: usize| c.nodes()[a].area * c.pressure()[a];
            let x = |a: usize| m.data.coords().get(c.nodes()[a].node as usize, 0);
            centres.push((slide, sum(&|a| area(a) * x(a)) / sum(&area)));
            if slide > 0.0 {
                assert_eq!(stats.stick, 0, "{shape:?} {slide}");
                let drag = c.force()[0] / (mu * c.force()[d - 1]);
                // the block holds the body back; the force is that on the body
                let side = if slide == 1.4 { 1.0 } else { -1.0 };
                assert!((drag * side - 1.0).abs() < 0.1, "{shape:?} {slide} {drag}");
            }
        }
        for (slide, centre) in centres {
            assert!(
                (centre - 1.6 - slide).abs() < 0.15,
                "{shape:?} {slide} {centre}"
            );
        }
    }
}

/// An arm, cut free from a block by a slot, bends until it touches the block: contact of a
/// body with itself, between two parts of its surface without common nodes. Against the
/// theory of beams, as in `examples/contact/overload_stop.rs`: first the tip touches, then the
/// contact moves towards the load. The flexibility of the root comes from the deflection
/// before contact.
#[test]
fn a_body_touches_itself() {
    let (length, slot, load, young) = (40.0, 0.5, 20.0, 210_000.0);
    // a grid with cells of 1 x 0.5, without those of the slot
    let id = |i: usize, j: usize| (i + 51 * j) as u32;
    let (mut x, mut conn) = (Vec::new(), Vec::new());
    for j in 0..14 {
        x.extend((0..51).flat_map(|i| [i as f64 - 10.0, 0.5 * j as f64 - 4.0]));
    }
    for (i, j) in (0..13).flat_map(|j| (0..50).map(move |i| (i, j))) {
        if i < 10 || j != 8 {
            conn.extend([id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let mut data = GlobalData::new(2, 2, x).unwrap();
    let solid = Solid::new(Shape::Q4, LinearElastic).incompatible().unwrap();
    let name = ElementKernel::name(&solid).to_string();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(solid)).unwrap();
    let block = data.add_block("block", 4, &conn, &[&name]).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("poisson_ratio").unwrap().fill(NU);
    data.field_mut("youngs_modulus").unwrap().fill(young);

    let at = |a: f64, b: f64| (a - b).abs() < 1e-9;
    let part = |select: &dyn Fn(&[f64]) -> bool| {
        Surface::boundary(&data, block.clone(), |x: &[f64]| select(x)).unwrap()
    };
    let arm = part(&|x| at(x[1], slot) && x[0] > 0.5);
    let floor = part(&|x| at(x[1], 0.0) && x[0] > 0.5);
    let pad = part(&|x| at(x[1], slot + 2.0) && (x[0] - load).abs() < 1.5).nodal_areas(&data);
    let width: f64 = pad.iter().map(|a| a.1).sum();
    let fixed: Vec<(usize, f64)> = (0..data.num_nodes())
        .filter(|&n| at(data.coords().get(n, 1), -4.0))
        .flat_map(|n| [(2 * n, 0.0), (2 * n + 1, 0.0)])
        .collect();
    let tip = id(50, 9) as usize;

    let bending = young / (1.0 - NU * NU) * 8.0 / 12.0;
    for (slave, master) in [(&arm, &floor), (&floor, &arm)] {
        data.field_mut(names::DISPLACEMENT).unwrap().fill(0.0);
        let mut contact = Contact::new(&mut data, slave, master, &fixed, 1.0).unwrap();
        let mut extra = 0.0; // length of the beam that stands for the root
        for force in [5.0, 30.0, 80.0, 110.0] {
            let f = data.field_mut(names::EXTERNAL_FORCE).unwrap();
            (pad.iter()).for_each(|&(n, a)| f.set(n as usize, 1, -force * a / width));
            let stats = contact
                .solve(&mut data, &plugins, &fixed, &ContactOptions::default())
                .unwrap();
            check_conditions(&contact, &data, 10.0);
            let sink = |e: f64| {
                let (a, l) = (load + e, length + e);
                force * a * a * (3.0 * l - a) / (6.0 * bending)
            };
            if force == 5.0 {
                assert_eq!(stats.active, 0);
                let tip = -data.field(names::DISPLACEMENT).unwrap().get(tip, 1);
                let (mut low, mut high) = (0.0, 10.0);
                for _ in 0..50 {
                    extra = 0.5 * (low + high);
                    match sink(extra) < tip {
                        true => low = extra,
                        false => high = extra,
                    }
                }
                continue;
            }
            let (a, l) = (load + extra, length + extra);
            let moved = a + 6.0 * bending * slot / (force * a * a);
            let (reaction, place) = match moved < l {
                true => (force * (a / moved).powi(2), moved - extra),
                false => (3.0 * bending * (sink(extra) - slot) / l.powi(3), length),
            };
            assert_eq!(moved < l, force > 50.0);
            let got = contact.force()[1].abs();
            assert!((got / reaction - 1.0).abs() < 0.015, "{got} {reaction}");
            let forces = (contact.nodes().iter().zip(contact.pressure()))
                .map(|(s, p)| (p * s.area, data.coords().get(s.node as usize, 0)));
            let centre = forces.map(|(f, x)| f * x).sum::<f64>() / got;
            assert!((centre - place).abs() < 0.3, "{centre} {place}");
        }
    }
}

/// Surfaces that are too far apart at the start: `new` refuses them, `new_apart` finds them
/// once they come within reach, and the result is that of `new`.
#[test]
fn surfaces_may_start_apart() {
    let make = || boxes(Shape::Q4, [4, 5], [1.0; 2], [100.0; 2], 1.0, true, |_| ());
    let mut m = make();
    let new = |m: &mut Pair, reach| Contact::new(&mut m.data, &m.slave, &m.master, &m.fixed, reach);
    assert!(new(&mut m, 0.5).is_err());
    let mut c = Contact::new_apart(&mut m.data, &m.slave, &m.master, &m.fixed, 0.5).unwrap();
    assert!(c.nodes().is_empty());
    let mut other = make();
    let mut near = new(&mut other, 1.5).unwrap();
    for (push, touches) in [(-0.4, false), (-0.8, false), (-1.1, true)] {
        let bc = m.push(push);
        let stats = m.solve(&mut c, &bc).unwrap();
        other.solve(&mut near, &bc).unwrap();
        assert_eq!(stats.active > 0, touches, "{push}");
    }
    check_conditions(&c, &m.data, 10.0);
    let (a, b) = (c.force()[1], near.force()[1]);
    assert!(a.abs() > 1.0 && (a / b - 1.0).abs() < 1e-7, "{a} {b}");
}

/// Two blocks, the upper one with a bent face, are pressed together with friction, once at
/// rest and once while both turn by 20 degrees in the same increment. The state relative to
/// the blocks must be the same: neither the rotation of a gap that closes nor the start of
/// Newton's method, here the turned bodies, counts as slip.
#[test]
fn friction_turns_with_the_bodies() {
    for shape in [Shape::Q4, Shape::H8] {
        let d = shape.dim();
        let (mut x, conn) = mesh_gen::box_mesh(shape, [5, 2, 2], [2.0, 1.0, 1.0]);
        let (mut upper, other) = mesh_gen::box_mesh(shape, [4, 2, 2], [1.6, 1.0, 1.0]);
        let first = (x.len() / d) as u32;
        x.chunks_mut(d).for_each(|p| p[0] -= 1.0);
        for p in upper.chunks_mut(d) {
            p[0] -= 0.7; // not symmetric, so that there is friction
            p[d - 1] += 1.0 + 0.05 * p[0] * p[0] * (1.0 - p[d - 1]);
        }
        x.extend(upper);
        let mut data = GlobalData::new(d, d, x.clone()).unwrap();
        let plugin = SolidPlugin::with_kinematics(shape, TotalLagrangian, NeoHookean::Material);
        let plugin = plugin.unwrap();
        let name = plugin.name().to_string();
        let nen = shape.num_nodes();
        let below = data.add_block("lower", nen, &conn, &[&name]).unwrap();
        let other: Vec<u32> = other.iter().map(|n| n + first).collect();
        let above = data.add_block("upper", nen, &other, &[&name]).unwrap();
        let mut plugins = PluginManager::new();
        plugins.add(plugin).unwrap();
        plugins.setup(&mut data).unwrap();
        data.field_mut("poisson_ratio").unwrap().fill(NU);
        data.field_mut("youngs_modulus").unwrap().fill(100.0);
        let master = Surface::boundary(&data, below, |p| (p[d - 1] - 1.0).abs() < 1e-9).unwrap();
        let slave =
            Surface::boundary(&data, above, |p| p[d - 1] > 1.0 - 1e-9 && p[d - 1] < 1.2).unwrap();

        // bottom and top are held, and both turn by `angle` about the origin
        let turn = |p: &[f64], angle: f64| {
            let ((s, c), mut q) = (angle.sin_cos(), p.to_vec());
            (q[0], q[d - 1]) = (c * p[0] - s * p[d - 1], s * p[0] + c * p[d - 1]);
            q
        };
        let grip = |down: f64, angle: f64| -> Vec<(usize, f64)> {
            let ends = (0..x.len() / d).filter(|n| {
                let z = x[n * d + d - 1];
                z.abs() < 1e-9 || (z - 2.0).abs() < 1e-9
            });
            ends.flat_map(|n| {
                let old = &x[n * d..][..d];
                let mut p = old.to_vec();
                p[d - 1] -= if p[d - 1] > 1.0 { down } else { 0.0 };
                let new = turn(&p, angle);
                (0..d).map(move |i| (n * d + i, new[i] - old[i]))
            })
            .collect()
        };
        let opts = ContactOptions::default();
        let mut run = |angle: f64| {
            data.field_mut(names::DISPLACEMENT).unwrap().fill(0.0);
            let fixed = grip(0.0, 0.0);
            let mut c = Contact::new(&mut data, &slave, &master, &fixed, 0.3).unwrap();
            c = c.friction(0.1);
            let first = c
                .solve(&mut data, &plugins, &grip(0.01, 0.0), &opts)
                .unwrap();
            let u = &data.field(names::DISPLACEMENT).unwrap().data;
            let guess: Vec<f64> = (u.chunks(d).zip(x.chunks(d)))
                .flat_map(|(u, x)| {
                    let p: Vec<f64> = u.iter().zip(x).map(|(u, x)| u + x).collect();
                    let q = turn(&p, angle);
                    (0..d).map(|i| q[i] - x[i]).collect::<Vec<_>>()
                })
                .collect();
            let bc = grip(0.06, angle);
            let stats = c
                .solve_from(&guess, &mut data, &plugins, &bc, &opts)
                .unwrap();
            assert!(stats.active > first.active, "{shape:?}: no gap closes");
            assert!(stats.stick < stats.active, "{shape:?}: nothing slips");
            check_friction(&c, &data, 0.1, 100.0);
            let f = c.force();
            let back = turn(&f[..d], -angle);
            (back, c.pressure().to_vec(), stats)
        };
        let (force, pressure, rest) = run(0.0);
        let (turned, other, moving) = run(20f64.to_radians());
        assert_eq!(
            (rest.active, rest.stick),
            (moving.active, moving.stick),
            "{shape:?}"
        );
        assert!(force[0].abs() > 1e-3 * force[d - 1].abs(), "{force:?}");
        for (a, b) in force.iter().zip(&turned) {
            assert!(
                (a - b).abs() < 1e-5 * length(&force),
                "{force:?} {turned:?}"
            );
        }
        for (a, b) in pressure.iter().zip(&other) {
            assert!((a - b).abs() < 1e-4 * length(&pressure), "{a} {b}");
        }
        assert!((rest.slip / moving.slip - 1.0).abs() < 1e-3);
        assert!((rest.dissipated / moving.dissipated - 1.0).abs() < 1e-3);
    }
}

/// Smooth friction approaches the law of Coulomb where the slip is large against its length,
/// and never exceeds it: a body slides there and back. Nodes that slip by no more than this
/// length count as sticking, and the line search does not change the result.
#[test]
fn smooth_friction_approaches_coulomb() {
    let mu = 0.3;
    for shape in [Shape::Q4, Shape::H8] {
        let d = shape.dim();
        let run = |creep: f64, line_search: LineSearch| -> Vec<[f64; 4]> {
            let opts = ContactOptions {
                line_search,
                ..Default::default()
            };
            let mut m = runner(shape, 0.6);
            let mut c = m.contact().friction(mu).creep(creep);
            let mut out = Vec::new();
            for slide in [0.0, 0.5, 0.2] {
                let mut top = vec![0.0; d];
                (top[0], top[d - 1]) = (slide, -0.05);
                let moved = grip(&m, &top);
                let rest = m.fixed.iter().filter(|f| !moved.iter().any(|g| g.0 == f.0));
                let bc: Vec<_> = moved.iter().chain(rest).copied().collect();
                let stats = c.solve(&mut m.data, &m.plugins, &bc, &opts).unwrap();
                assert_eq!(stats.line_search, line_search == LineSearch::Always);
                let stuck = c.status().iter().filter(|s| **s == Status::Stick).count();
                assert_eq!(stuck, stats.stick, "{shape:?}");
                if slide == 0.5 {
                    // by 0.5 over a length of 1 or of up to 0.1
                    let all = if creep == 1.0 { stats.active } else { 0 };
                    assert_eq!(stuck, all, "{shape:?} {creep}");
                }
                check_balance(&m, &c);
                for (t, p) in c.traction().iter().zip(c.pressure()) {
                    assert!(length(t) <= mu * p.max(0.0) + 1e-6, "{shape:?} {t:?} {p}");
                }
                out.push([c.force()[0], c.force()[d - 1], stats.slip, stats.dissipated]);
            }
            out
        };
        let coulomb = run(0.0, LineSearch::WhenNeeded);
        let error = |creep: f64| {
            let smooth = run(creep, LineSearch::WhenNeeded);
            // from the second on, where the whole contact slips
            let pairs = coulomb.iter().zip(&smooth).skip(1);
            pairs.fold(0.0f64, |m, (a, b)| {
                (0..4).fold(m, |m, i| m.max((b[i] / a[i] - 1.0).abs()))
            })
        };
        let (coarse, fine) = (error(0.1), error(0.01));
        assert!(coarse < 0.1 && fine < 3e-3, "{shape:?} {coarse} {fine}");
        assert!(coarse > 10.0 * fine, "{shape:?} {coarse} {fine}");
        if shape == Shape::Q4 {
            run(1.0, LineSearch::WhenNeeded);
            let full = run(0.01, LineSearch::WhenNeeded);
            for (a, b) in full.iter().zip(run(0.01, LineSearch::Always)) {
                let size = length(a);
                (0..4).for_each(|i| assert!((a[i] - b[i]).abs() < 1e-5 * size, "{a:?} {b:?}"));
            }
        }
    }
}

#[test]
fn matrix_free_contact_matches_assembled() {
    for shape in [Shape::Q4, Shape::H8] {
        let dim = shape.dim();
        let solve = |free: bool| {
            let mut m = boxes(shape, [3, 4], [1.0; 2], [100.0; 2], 0.0, true, |_| ());
            m.fixed = grip(&m, &vec![0.0; dim]);
            let mut c = m.contact().friction(0.3);
            if free {
                c = c.matrix_free();
            }
            for slide in [0.0, 0.04] {
                let mut top = vec![slide; dim];
                top[dim - 1] = -0.02;
                let bc = grip(&m, &top);
                m.solve(&mut c, &bc).unwrap();
            }
            assert_eq!(c.hierarchy().is_empty(), free);
            (c, m.data.field(names::DISPLACEMENT).unwrap().data.clone())
        };
        let (reference, u) = solve(false);
        let (free, v) = solve(true);
        assert_eq!(free.status(), reference.status());
        assert!(free.status().contains(&Status::Slip));
        for (x, y) in u
            .iter()
            .zip(v.iter())
            .chain(reference.pressure().iter().zip(free.pressure()))
            .chain(
                reference
                    .traction()
                    .iter()
                    .flatten()
                    .zip(free.traction().iter().flatten()),
            )
        {
            assert!((x - y).abs() < 1e-7, "{shape:?}: {x} vs {y}");
        }
    }
}

#[test]
fn matrix_free_gpu_contact_matches_cpu() {
    let Ok(ctx) = GpuContext::new() else { return };
    let make = || boxes(Shape::Q4, [3, 4], [1.0; 2], [100.0; 2], 0.0, true, |_| ());
    let mut host = make();
    let bc = host.push(-0.02);
    let mut reference = host.contact();
    host.solve(&mut reference, &bc).unwrap();
    let mut m = make();
    let contact = m.contact();
    let asm = GpuAssembler::matrix_free(&ctx, &m.data, &m.plugins, Precision::F32).unwrap();
    let mut c = contact.gpu(Some((&ctx, &asm)));
    let opts = ContactOptions {
        tol: 1e-4,
        ..Default::default()
    };
    c.solve(&mut m.data, &m.plugins, &bc, &opts).unwrap();
    assert_eq!(c.status(), reference.status());
    assert!(c.hierarchy().is_empty());
    for (x, y) in c.pressure().iter().zip(reference.pressure()) {
        assert!((x - y).abs() < 2e-3, "{x} vs {y}");
    }
}

#[test]
fn gpu_solve_matrix_free_friction_matches_assembled() {
    let Ok(ctx) = GpuContext::new() else { return };
    for (shape, precision) in [
        (Shape::Q4, Precision::F32),
        (
            Shape::H8,
            if ctx.supports_f64() {
                Precision::F64
            } else {
                Precision::F32
            },
        ),
    ] {
        let d = shape.dim();
        let make = || {
            let mut m = boxes(shape, [2, 3], [1.0; 2], [100.0; 2], 0.0, true, |_| ());
            m.fixed = grip(&m, &vec![0.0; d]);
            m
        };
        let mut host = make();
        let mut reference = host.contact().friction(0.3);
        let mut m = make();
        let contact = m.contact().friction(0.3);
        let asm = GpuAssembler::matrix_free(&ctx, &m.data, &m.plugins, precision).unwrap();
        let mut c = contact.gpu_solve(&ctx, &asm);
        let (tol, error) = if precision == Precision::F32 {
            (1e-4, 2e-3)
        } else {
            (1e-8, 1e-6)
        };
        let opts = ContactOptions {
            tol,
            ..Default::default()
        };
        for slide in [0.0, 0.04] {
            let mut top = vec![slide; d];
            top[d - 1] = -0.02;
            let bc = grip(&m, &top);
            host.solve(&mut reference, &bc).unwrap();
            let stats = c.solve(&mut m.data, &m.plugins, &bc, &opts).unwrap();
            assert!(stats.linear_iterations > 0);
            assert_eq!(c.status(), reference.status());
            for (x, y) in c.pressure().iter().zip(reference.pressure()).chain(
                c.traction()
                    .iter()
                    .flatten()
                    .zip(reference.traction().iter().flatten()),
            ) {
                assert!((x - y).abs() < error, "{shape:?}: {x} vs {y}");
            }
        }
        assert!(c.status().contains(&Status::Slip));
    }
}
