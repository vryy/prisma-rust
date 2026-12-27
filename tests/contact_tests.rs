//! Mortar contact: patch tests, a gap that closes, separation, Hertz, GPU.

use prisma::contact::{Contact, ContactOptions, ContactStats, GAP, PRESSURE, Surface};
use prisma::elements::{Shape, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::LinearElastic;
use prisma::*;

const NU: f64 = 0.3;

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
    let plugin = SolidPlugin::new(shape, LinearElastic);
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
    for ((s, on), p) in c.nodes().iter().zip(c.active()).zip(c.pressure()) {
        let gap = data.field(GAP).unwrap().get(s.node as usize, 0);
        assert_eq!(*p, data.field(PRESSURE).unwrap().get(s.node as usize, 0));
        assert!(*p >= -1e-7 * scale, "pressure {p}");
        assert!(gap > -1e-9, "gap {gap}");
        assert!(if *on { gap.abs() < 1e-9 } else { *p == 0.0 });
    }
}

/// A uniform pressure passes through an interface with different meshes on its two
/// sides, for either choice of the slave. The bodies have different moduli and slide on
/// each other. The upper one is held vertically by the contact alone.
#[test]
fn patch_test() {
    // the quadrature is not exact on distorted quadrilaterals
    for (shape, tol) in [(Shape::Q4, 1e-9), (Shape::H8, 1e-5), (Shape::T4, 1e-9)] {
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
            let mut c = m.contact();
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
    let mut c = m.contact();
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
    let mut c = m.contact();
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
    for (shape, n, tol) in [(Shape::Q4, [40, 31], 0.02), (Shape::H8, [14, 11], 0.06)] {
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
    for (shape, n) in [(Shape::Q4, [20, 15]), (Shape::H8, [8, 7])] {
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
            assert_eq!(c.active(), reference.active());
            let largest = reference.pressure().iter().fold(0.0f64, |m, p| m.max(*p));
            let error = (c.pressure().iter().zip(reference.pressure()))
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            eprintln!("{shape:?} {precision:?}: {:.1e} {stats:?}", error / largest);
            assert!(error / largest < max_error);
        }
    }
}
