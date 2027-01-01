//! Input decks through every component they feed: global data, element,
//! materials and kinematics, loads, boundary conditions, solvers, GPU
//! assembly, post-processing and VTK export.
//!
//! Reference values marked "CalculiX" come from CalculiX 2.21 run on the same
//! deck.

use prisma::elements::Shape;
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::io::abaqus;
use prisma::*;
use std::fmt::Write;

const DECK: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/decks/cantilever.inp");

const STEEL: &str = "*MATERIAL, NAME=STEEL\n*ELASTIC\n1000., 0.3\n*DENSITY\n2.5,\n";
const RUBBER: &str = "*MATERIAL, NAME=RUBBER\n*HYPERELASTIC, NEO HOOKE\n0.4, 2.\n*DENSITY\n2.5,\n";

/// Label of node / element `i`: sparse and in descending order, so that
/// nothing works by accident with labels used as indices.
fn label(i: usize) -> usize {
    100_000 - 7 * i
}

/// A box from `mesh_gen` as deck text, elements in set `ALL`.
fn box_deck(n: [usize; 3], l: [f64; 3]) -> String {
    let (coords, conn) = mesh_gen::box_hex8(n[0], n[1], n[2], l[0], l[1], l[2]);
    let mut s = String::from("*NODE, NSET=ALL\n");
    for (i, x) in coords.chunks(3).enumerate() {
        writeln!(s, "{}, {:?}, {:?}, {:?}", label(i), x[0], x[1], x[2]).unwrap();
    }
    s += "*ELEMENT, TYPE=C3D8, ELSET=ALL\n";
    for (e, c) in conn.chunks(8).enumerate() {
        let nodes: Vec<String> = c.iter().map(|&i| label(i as usize).to_string()).collect();
        writeln!(s, "{}, {}", label(e), nodes.join(", ")).unwrap();
    }
    s
}

/// Data line(s) listing the nodes of a box that satisfy `f`.
fn nodes_where(n: [usize; 3], l: [f64; 3], f: impl Fn(&[f64]) -> bool) -> String {
    let (coords, _) = mesh_gen::box_hex8(n[0], n[1], n[2], l[0], l[1], l[2]);
    (coords.chunks(3).enumerate())
        .filter(|(_, x)| f(x))
        .map(|(i, _)| format!("{}\n", label(i)))
        .collect()
}

fn build(deck: &str) -> Analysis {
    abaqus::parse(deck).unwrap().build().unwrap()
}

#[track_caller]
fn build_fails(deck: &str, part: &str) {
    let msg = match abaqus::parse(deck).unwrap().build() {
        Ok(_) => panic!("build must fail with '{part}'"),
        Err(e) => e.to_string(),
    };
    assert!(msg.contains(part), "{msg}");
}

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len());
    let max = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= tol * max, "{x:e} vs {y:e} (scale {max:e})");
    }
}

/// Newton on the host with `steps` equal load increments; leaves the solution
/// in `displacement` and the post-processed fields up to date.
fn solve(a: &mut Analysis, steps: usize) {
    let load = a.data.field(names::EXTERNAL_FORCE).unwrap().data.clone();
    for s in 1..=steps {
        if s > 1 {
            cpu::run_stage(&mut a.data, &a.plugins, COMMIT_STATE).unwrap();
        }
        let t = s as f64 / steps as f64;
        a.data.field_mut(names::EXTERNAL_FORCE).unwrap().data =
            load.iter().map(|f| t * f).collect();
        for iter in 0.. {
            assert!(iter < 15, "no convergence in increment {s}");
            let (mut k, r) = cpu::assemble(&mut a.data, &a.plugins).unwrap();
            let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
            let u = &mut a.data.field_mut(names::DISPLACEMENT).unwrap().data;
            let bc: Vec<_> = a
                .prescribed
                .iter()
                .map(|&(d, v)| (d, t * v - u[d]))
                .collect();
            solver::apply_dirichlet(&mut k, &mut rhs, &bc);
            let mut du = vec![0.0; u.len()];
            solver::pcg(&k, &rhs, &mut du, 1e-12, 20_000).unwrap();
            u.iter_mut().zip(&du).for_each(|(u, d)| *u += d);
            let max = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            if max(&du) <= 1e-9 * max(u) {
                break;
            }
        }
    }
    cpu::assemble(&mut a.data, &a.plugins).unwrap();
    cpu::run_stage(&mut a.data, &a.plugins, Stage::PostProcess).unwrap();
}

/// Displacement at the node with this label.
fn u_at(a: &Analysis, m: &Model, label: u32) -> [f64; 3] {
    let i = m.node_labels.iter().position(|&l| l == label).unwrap();
    let n = a.node_map[i].unwrap() as usize;
    a.data
        .field(names::DISPLACEMENT)
        .unwrap()
        .entity(n)
        .try_into()
        .unwrap()
}

// ------------------------------------------------ global data and element ---

#[test]
fn global_data_and_hex8_match_the_mesh_generator() {
    let (n, l) = ([3, 2, 2], [3., 1., 1.5]);
    let deck = format!(
        "{}{STEEL}*SOLID SECTION, ELSET=ALL, MATERIAL=STEEL\n",
        box_deck(n, l)
    );
    let mut a = build(&deck);

    let (coords, conn) = mesh_gen::box_hex8(n[0], n[1], n[2], l[0], l[1], l[2]);
    let mut data = GlobalData::new(3, 3, coords).unwrap();
    data.add_block("ref", 8, &conn, &["h8_elastic", "von_mises"])
        .unwrap();
    a.plugins.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(1000.);
    data.field_mut("poisson_ratio").unwrap().fill(0.3);

    assert_eq!(a.data.coords().data, data.coords().data);
    assert_eq!(a.data.connectivity, data.connectivity);
    assert_eq!(a.data.elem_ptr, data.elem_ptr);
    assert_eq!(a.data.blocks[0].kernels, ["h8_elastic", "von_mises"]);
    let (k, _) = cpu::assemble(&mut a.data, &a.plugins).unwrap();
    let (k_ref, _) = cpu::assemble(&mut data, &a.plugins).unwrap();
    assert_eq!(k.values, k_ref.values);
}

#[test]
fn sections_become_blocks_with_their_material() {
    let deck = format!(
        "{}*ELSET, ELSET=MID\n{}\n*ELSET, ELSET=ENDS\n{}, {}\n{STEEL}*MATERIAL, NAME=SOFT\n*ELASTIC\n5., 0.1\n\
         *SOLID SECTION, ELSET=MID, MATERIAL=SOFT\n*SOLID SECTION, ELSET=ENDS, MATERIAL=STEEL\n",
        box_deck([3, 1, 1], [3., 1., 1.]),
        label(1),
        label(0),
        label(2),
    );
    let a = build(&deck);
    let names: Vec<_> = a
        .data
        .blocks
        .iter()
        .map(|b| (b.name.as_str(), b.elems.clone()))
        .collect();
    assert_eq!(names, [("MID", 0..1), ("ENDS", 1..3)]);
    assert_eq!(a.elem_map, [1, 0, 2]); // elements are regrouped by section
    assert_eq!(
        a.data.field("youngs_modulus").unwrap().data,
        [5., 1000., 1000.]
    );
    assert_eq!(a.data.field("poisson_ratio").unwrap().data, [0.1, 0.3, 0.3]);
    assert_eq!(a.data.field("density").unwrap().data, [0., 2.5, 2.5]);
    let x0 = |e: usize| a.data.coords().get(a.data.element_nodes(e)[0] as usize, 0);
    assert_eq!([x0(0), x0(1), x0(2)], [1., 0., 2.]);
}

#[test]
fn unused_nodes_are_left_out() {
    // a reference point ahead of the mesh shifts every index
    let deck = |extra: &str| {
        format!(
            "*NODE, NSET=REF\n1, 9., 9., 9.\n{}{STEEL}*SOLID SECTION, ELSET=ALL, MATERIAL=STEEL\n\
             *BOUNDARY\nREF, 1, 3\n{}, 2\n*STEP\n*STATIC\n*CLOAD\n{}, 1, 4.\n{extra}*END STEP\n",
            box_deck([1, 1, 1], [1., 1., 1.]),
            label(3),
            label(6)
        )
    };
    let a = build(&deck(""));
    assert_eq!(a.data.num_nodes(), 8);
    assert_eq!(a.node_map[..3], [None, Some(0), Some(1)]);
    assert_eq!(a.prescribed, [(3 * 3 + 1, 0.)]);
    assert_eq!(a.data.field(names::EXTERNAL_FORCE).unwrap().get(6, 0), 4.);
    assert!(a.warnings.iter().any(|w| w.contains("1 node(s)")));
    build_fails(&deck("REF, 1, 1.\n"), "node 1 carries a load");
}

#[test]
fn inconsistent_models_are_rejected() {
    let mesh = box_deck([2, 1, 1], [2., 1., 1.]);
    let all = "*SOLID SECTION, ELSET=ALL, MATERIAL=STEEL\n";
    let one = format!(
        "*ELSET, ELSET=ONE\n{}\n*SOLID SECTION, ELSET=ONE, MATERIAL=STEEL\n",
        label(0)
    );
    build_fails(
        &format!("{mesh}{STEEL}{one}"),
        &format!("element {} has no section", label(1)),
    );
    build_fails(&format!("{mesh}{STEEL}{one}{all}"), "more than one section");
    build_fails(
        &format!("{mesh}*MATERIAL, NAME=STEEL\n{all}"),
        "no elastic behaviour",
    );
    build_fails(
        &format!(
            "{mesh}*MATERIAL, NAME=STEEL\n*ELASTIC\n1., 0.\n{all}*STEP\n*STATIC\n*DLOAD\n, GRAV, 1., 1.\n*END STEP\n"
        ),
        "no density",
    );
    let flipped = "*NODE\n1,0,0,0\n2,1,0,0\n3,1,1,0\n4,0,1,0\n5,0,0,1\n6,1,0,1\n7,1,1,1\n8,0,1,1\n\
                   *ELEMENT, TYPE=C3D8, ELSET=ALL\n42, 5,6,7,8,1,2,3,4\n";
    build_fails(&format!("{flipped}{STEEL}{all}"), "element 42 is inverted");
}

// ------------------------------------------------ materials and kinematics ---

/// One element under uniaxial tension `force`, free to contract.
fn tension(material: &str, step: &str, force: f64) -> String {
    let (n, l) = ([1, 1, 1], [1., 1., 1.]);
    let name = material.split(['=', '\n']).nth(1).unwrap();
    let mut s = format!(
        "{}{material}*SOLID SECTION, ELSET=ALL, MATERIAL={name}\n",
        box_deck(n, l)
    );
    for (c, d) in ["X", "Y", "Z"].iter().enumerate() {
        let set = nodes_where(n, l, |x| x[c] == 0.);
        write!(s, "*NSET, NSET={d}0\n{set}*BOUNDARY\n{d}0, {d}SYMM\n").unwrap();
    }
    let end = nodes_where(n, l, |x| x[0] == 1.);
    let f = force / 4.;
    write!(
        s,
        "*NSET, NSET=END\n{end}{step}\n*STATIC\n*CLOAD\nEND, 1, {f:?}\n*END STEP\n"
    )
    .unwrap();
    s
}

#[test]
fn linear_elastic_uniaxial_tension() {
    let mut a = build(&tension(STEEL, "*STEP", 50.));
    solve(&mut a, 1);
    let e = 50. / 1000.;
    let far = a.data.field(names::DISPLACEMENT).unwrap().entity(7); // node (1, 1, 1)
    close(&[far[0], far[1], far[2]], &[e, -0.3 * e, -0.3 * e], 1e-10);
    close(
        a.data.field("stress").unwrap().entity(0),
        &[50., 0., 0., 0., 0., 0.],
        1e-10,
    );
    close(&a.data.field("von_mises").unwrap().data, &[50.], 1e-10);
}

#[test]
fn neo_hookean_uses_updated_lagrangian() {
    let mut a = build(&tension(RUBBER, "*STEP, NLGEOM=YES", 0.5));
    assert_eq!(a.data.blocks[0].kernels[0], "h8_ul_neo_hooke");
    solve(&mut a, 5);
    let far = a.data.field(names::DISPLACEMENT).unwrap().entity(7); // node (1, 1, 1)
    let (l1, l2) = (1. + far[0], 1. + far[1]);
    // closed form: sigma = (mu (b - 1) + lam ln J) / J, zero sideways, F / l2^2 axially
    let (mu, lam) = (0.8, 1.0 - 2. / 3. * 0.8);
    let j = l1 * l2 * l2;
    let sigma = |l: f64| (mu * (l * l - 1.) + lam * j.ln()) / j;
    assert!(sigma(l2).abs() < 1e-9, "{}", sigma(l2));
    assert!((sigma(l1) - 0.5 / (l2 * l2)).abs() < 1e-9);
    // `stress` and `von_mises` are Cauchy
    assert!((a.data.field("von_mises").unwrap().data[0] - 0.5 / (l2 * l2)).abs() < 1e-9);
}

#[test]
fn material_must_fit_the_kinematics() {
    let a = build(&tension(STEEL, "*STEP, NLGEOM", 1.));
    assert_eq!(a.data.blocks[0].kernels[0], "h8_ul_svk");
    assert!(
        a.warnings
            .iter()
            .any(|w| w.contains("*ELASTIC with NLGEOM"))
    );
    build_fails(&tension(RUBBER, "*STEP", 1.), "needs finite strain");
}

/// The example deck as a soft beam that bends by most of its length.
fn large_bending() -> String {
    let deck = std::fs::read_to_string(DECK).unwrap();
    deck.replace("210.0E9, 0.3", "1000., 0.3")
        .replace("7850.0", "0.05")
        .replace("-1000.0", "-0.2")
        .replace("NLGEOM=NO", "NLGEOM=YES")
}

/// Same deck with C3D8R. CalculiX scales the hourglass stiffness with 0.0005 E,
/// Prisma with 0.005 of the shear modulus; use the former to compare.
fn calculix_c3d8r(deck: &str) -> (Model, Analysis) {
    use prisma::elements::{Hex8, Hex8Plugin};
    use prisma::materials::{LinearElastic, StVenantKirchhoff};
    let m = abaqus::parse(&deck.replace("TYPE=C3D8", "TYPE=C3D8R")).unwrap();
    let mut a = m.build().unwrap();
    let e = match m.step.as_ref().unwrap().nlgeom {
        true => Hex8::with_kinematics(UpdatedLagrangian, StVenantKirchhoff::Spatial).unwrap(),
        false => Hex8::new(LinearElastic),
    };
    let e = Hex8Plugin::from(e.reduced_with(0.0005 * 2.0 * (1.0 + 0.3)));
    assert_eq!(a.data.blocks[0].kernels[0], e.name());
    a.plugins = PluginManager::new();
    a.plugins
        .add(e)
        .unwrap()
        .add(plugins::VonMisesPlugin)
        .unwrap();
    (m, a)
}

#[test]
fn elastic_nlgeom_matches_calculix_in_large_bending() {
    let m = abaqus::parse(&large_bending()).unwrap();
    let mut a = m.build().unwrap();
    solve(&mut a, 20);
    close(&u_at(&a, &m, 99), &[-2.30633, -3.75192e-4, -6.53796], 2e-6); // CalculiX
}

#[test]
fn c3d8r_matches_calculix() {
    let (m, mut a) = calculix_c3d8r(&std::fs::read_to_string(DECK).unwrap());
    solve(&mut a, 1);
    close(
        &u_at(&a, &m, 99),
        &[4.87316e-4, 3.14759e-8, -7.28478e-3],
        2e-6,
    ); // CalculiX
    let (m, mut a) = calculix_c3d8r(&large_bending());
    solve(&mut a, 20);
    close(&u_at(&a, &m, 99), &[-3.98446, -9.39001e-4, -8.00671], 2e-6); // CalculiX
}

#[test]
fn element_types_and_materials_can_be_mixed() {
    // three elements in a row: C3D8 and C3D8R in one section, rubber in another
    let mesh = box_deck([3, 1, 1], [3., 1., 1.]);
    let line = |e: usize| {
        mesh.lines()
            .find(|l| l.starts_with(&format!("{}, ", label(e))) && l.matches(',').count() == 8)
            .unwrap()
    };
    let nodes = mesh.split("*ELEMENT").next().unwrap();
    let deck = format!(
        "{nodes}*ELEMENT, TYPE=C3D8, ELSET=A\n{}\n*ELEMENT, TYPE=C3D8R, ELSET=A\n{}\n*ELEMENT, TYPE=C3D8R, ELSET=B\n{}\n\
         {STEEL}{RUBBER}*SOLID SECTION, ELSET=A, MATERIAL=STEEL\n*SOLID SECTION, ELSET=B, MATERIAL=RUBBER\n\
         *STEP, NLGEOM\n*STATIC\n*END STEP\n",
        line(0),
        line(1),
        line(2)
    );
    let mut a = build(&deck);
    let kernels: Vec<_> = a
        .data
        .blocks
        .iter()
        .map(|b| b.kernels[0].as_str())
        .collect();
    assert_eq!(
        kernels,
        ["h8_ul_svk", "h8r_ul_svk", "h8r_ul_neo_hooke"]
    );
    assert_eq!(a.elem_map, [0, 1, 2]);
    cpu::assemble(&mut a.data, &a.plugins).unwrap();
}

#[test]
fn neo_hookean_beam_matches_calculix_at_small_strain() {
    let deck = std::fs::read_to_string(DECK).unwrap();
    // units of 1e11 Pa; CalculiX is inaccurate with D1 = 2e-11
    let deck = deck
        .replace(
            "*ELASTIC\n210.0E9, 0.3",
            "*HYPERELASTIC, NEO HOOKE\n0.4, 2.0",
        )
        .replace("7850.0", "7.85E-8")
        .replace("-1000.0", "-1.0E-8")
        .replace("NLGEOM=NO", "NLGEOM=YES");
    let m = abaqus::parse(&deck).unwrap();
    let mut a = m.build().unwrap();
    solve(&mut a, 1);
    close(
        &u_at(&a, &m, 99),
        &[2.92108e-4, -1.37141e-8, -4.4024e-3],
        1e-5,
    ); // CalculiX
}

/// `BBAR` and `FBAR` cure a nearly incompressible beam of locking.
#[test]
fn bbar_and_fbar_do_not_lock() {
    let (n, l) = ([8, 1, 2], [4.0, 1.0, 1.0]);
    let root = nodes_where(n, l, |x| x[0] == 0.0);
    let tip = nodes_where(n, l, |x| x[0] == l[0]);
    for (parameter, nlgeom, kernel) in [
        ("BBAR", "NO", "h8b_elastic"),
        ("FBAR", "YES", "h8b_ul_svk"),
    ] {
        let deflection = |parameter: &str| {
            let deck = format!(
                "{}*NSET, NSET=ROOT\n{root}*NSET, NSET=TIP\n{tip}\
                 *MATERIAL, NAME=M\n*ELASTIC\n1000., 0.4999\n\
                 *SOLID SECTION, ELSET=ALL, MATERIAL=M\n*BOUNDARY\nROOT, 1, 3\n\
                 *STEP, NLGEOM={nlgeom}\n*STATIC\n*CLOAD\nTIP, 3, -1e-3\n*END STEP\n",
                box_deck(n, l).replace("TYPE=C3D8", &format!("TYPE=C3D8{parameter}"))
            );
            let m = abaqus::parse(&deck).unwrap();
            let mut a = m.build().unwrap();
            solve(&mut a, 1);
            let label = tip.lines().next().unwrap().parse().unwrap();
            (a.data.blocks[0].kernels[0].clone(), u_at(&a, &m, label)[2])
        };
        let (_, full) = deflection("");
        let (name, averaged) = deflection(&format!(", {parameter}"));
        println!("{name}: {averaged:.3e}, full integration {full:.3e}");
        assert_eq!(name, kernel);
        assert!(averaged < 2.0 * full && full < 0.0);
    }
}

// ------------------------------------------- loads and boundary conditions ---

#[test]
fn point_loads_and_gravity_fill_external_force() {
    let (n, l) = ([3, 2, 2], [3., 1., 1.5]);
    let deck = format!(
        "{}{STEEL}*SOLID SECTION, ELSET=ALL, MATERIAL=STEEL\n*STEP\n*STATIC\n*CLOAD\n{}, 2, 7.\n\
         *DLOAD\nALL, GRAV, 9.81, 0., 0., -1.\n{}, GRAV, 2., 1., 0., 0.\n*END STEP\n",
        box_deck(n, l),
        label(5),
        label(0)
    );
    let a = build(&deck);
    let f = a.data.field(names::EXTERNAL_FORCE).unwrap();
    let total = |c: usize| (0..f.len_entities()).map(|n| f.get(n, c)).sum::<f64>();
    let mass = 2.5 * 4.5;
    close(
        &[total(0), total(1), total(2)],
        &[2. * mass / 12., 7., -9.81 * mass],
        1e-13,
    );
    assert_eq!(f.get(5, 1), 7.);
    // a corner node carries an eighth of its element
    close(&[f.get(0, 2)], &[-9.81 * mass / 12. / 8.], 1e-13);
}

#[test]
fn gravity_on_a_distorted_element() {
    // moment of the nodal forces = weight at the centroid of a truncated pyramid
    let deck = format!(
        "*NODE\n1,-1,-1,0\n2,1,-1,0\n3,1,1,0\n4,-1,1,0\n5,-.5,-.5,1\n6,.5,-.5,1\n7,.5,.5,1\n8,-.5,.5,1\n\
         *ELEMENT, TYPE=C3D8, ELSET=ALL\n1, 1,2,3,4,5,6,7,8\n{STEEL}\
         *SOLID SECTION, ELSET=ALL, MATERIAL=STEEL\n*STEP\n*STATIC\n*DLOAD\nALL, GRAV, 1., 1., 0., 0.\n*END STEP\n"
    );
    let a = build(&deck);
    let f = a.data.field(names::EXTERNAL_FORCE).unwrap();
    let (mut weight, mut moment) = (0., 0.);
    for n in 0..8 {
        weight += f.get(n, 0);
        moment += f.get(n, 0) * a.data.coords().get(n, 2);
    }
    // frustum: V = h/3 (A + a + sqrt(A a)), z = h/4 (A + 2 sqrt(A a) + 3a) / (A + sqrt(A a) + a)
    let volume = (4. + 1. + 2.) / 3.;
    close(
        &[weight, moment],
        &[2.5 * volume, 2.5 * volume * (4. + 4. + 3.) / 28.],
        1e-13,
    );
}

#[test]
fn prescribed_displacements_pass_the_patch_test() {
    // u = A x on the surface must give u = A x inside, with uniform stress
    let (n, l) = ([3, 3, 3], [1., 1., 1.]);
    let g = [
        [1e-3, 2e-4, -3e-4],
        [5e-4, -2e-3, 1e-4],
        [-1e-4, 3e-4, 1.5e-3],
    ];
    let (coords, _) = mesh_gen::box_hex8(n[0], n[1], n[2], l[0], l[1], l[2]);
    let exact: Vec<f64> = (coords.chunks(3))
        .flat_map(|x| g.map(|r| r[0] * x[0] + r[1] * x[1] + r[2] * x[2]))
        .collect();
    let mut deck = format!(
        "{}{STEEL}*SOLID SECTION, ELSET=ALL, MATERIAL=STEEL\n*BOUNDARY\nALL, 1, 3\n*STEP\n*STATIC\n*BOUNDARY, OP=NEW\n",
        box_deck(n, l)
    );
    for (i, x) in coords.chunks(3).enumerate() {
        if x.iter().any(|&v| v == 0. || v == 1.) {
            for c in 0..3 {
                writeln!(deck, "{}, {}, , {:?}", label(i), c + 1, exact[3 * i + c]).unwrap();
            }
        }
    }
    deck += "*END STEP\n";
    let mut a = build(&deck);
    assert_eq!(a.prescribed.len(), 3 * (64 - 8));
    solve(&mut a, 1);
    close(
        &a.data.field(names::DISPLACEMENT).unwrap().data,
        &exact,
        1e-10,
    );
    let s = a.data.field("stress").unwrap();
    for e in 1..27 {
        close(s.entity(e), s.entity(0), 1e-9);
    }
}

// ------------------------------------------------ whole analysis and output ---

#[test]
fn example_deck_matches_calculix() {
    let m = abaqus::read(DECK).unwrap();
    let mut a = m.build().unwrap();
    solve(&mut a, 1);
    close(
        &u_at(&a, &m, 99),
        &[2.63458e-4, -2.9857e-8, -3.94373e-3],
        2e-6,
    ); // CalculiX
}

#[test]
fn prescribed_tip_displacement_matches_calculix() {
    let deck = std::fs::read_to_string(DECK).unwrap();
    let deck = deck.replace("*CLOAD\nTIP, 3, -1000.0", "*BOUNDARY\nTIP, 3, 3, 0.01");
    let m = abaqus::parse(&deck).unwrap();
    let mut a = m.build().unwrap();
    solve(&mut a, 1);
    close(&u_at(&a, &m, 99), &[-7.81102e-4, 1.09912e-6, 0.01], 1e-6); // CalculiX
}

#[test]
fn amg_solves_a_deck() {
    let mut a = abaqus::read(DECK).unwrap().build().unwrap();
    let (mut k, r) = cpu::assemble(&mut a.data, &a.plugins).unwrap();
    let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
    solver::apply_dirichlet(&mut k, &mut rhs, &a.prescribed);
    let (mut x, mut y) = (vec![0.0; rhs.len()], vec![0.0; rhs.len()]);
    solver::amg_pcg(&k, &a.data, &rhs, &mut x, 1e-12, 500).unwrap();
    solver::pcg(&k, &rhs, &mut y, 1e-12, 20_000).unwrap();
    close(&x, &y, 1e-8);
}

#[test]
fn gpu_assembles_a_deck() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    let elastic = std::fs::read_to_string(DECK).unwrap();
    let reduced = elastic.replace("TYPE=C3D8", "TYPE=C3D8R");
    let decks = [
        reduced.replace("NLGEOM=NO", "NLGEOM"),
        reduced,
        elastic,
        tension(RUBBER, "*STEP, NLGEOM", 0.5),
    ];
    for deck in decks {
        let mut a = build(&deck);
        let asm = GpuAssembler::with_precision(&ctx, &a.data, &a.plugins, Precision::F32).unwrap();
        asm.assemble();
        let (k, r) = (
            asm.download_stiffness().unwrap(),
            asm.download_residual().unwrap(),
        );
        let (k_ref, r_ref) = cpu::assemble(&mut a.data, &a.plugins).unwrap();
        close(&k.values, &k_ref.values, 1e-6);
        close(&r, &r_ref, 1e-6);
    }
}

#[test]
fn vtk_export_of_a_deck() {
    let mut a = abaqus::read(DECK).unwrap().build().unwrap();
    solve(&mut a, 1);
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("deck.vtk");
    io::write_vtk(&a.data, &path).unwrap();
    let vtk = std::fs::read_to_string(path).unwrap();
    for part in [
        "POINTS 99 double",
        "CELLS 40 360",
        "VECTORS displacement double",
        "density 1 40",
        "von_mises 1 40",
    ] {
        assert!(vtk.contains(part), "{part}");
    }
}

// ------------------------------------------------------- other elements ---

/// Slender distorted cantilever (straight edges) under self-weight and an end
/// load. Axisymmetric, it is an annular plate clamped at the inner radius 5;
/// for C3D8I the elements are parallelepipeds. Labels are `i + 1`.
fn shape_deck(ty: &str, shape: Shape, nlgeom: bool) -> String {
    let n = match shape {
        Shape::T3 | Shape::T4 | Shape::Q4 | Shape::W6 => [12, 2, 2],
        Shape::H8 => [8, 2, 2],
        // the hourglass modes of a single row of C3D20R are nearly free
        Shape::H20 if ty.ends_with('R') => [4, 2, 2],
        _ => [4, 1, 1],
    };
    let l = [10.0, 1.0, 1.0];
    let (coords, conn) = mesh_gen::box_mesh(shape, n, l);
    let dim = shape.dim();
    let axisymmetric = ty.starts_with("CAX");
    let mut s = String::from("*NODE, NSET=ALL\n");
    for (i, x) in coords.chunks(dim).enumerate() {
        // affine in each cell along x, so midside nodes stay in the middle
        let (shift, taper) = match shape {
            Shape::H8 => (0.3 * x[1], 1.0),
            _ => (0.2 * (x[1] - 0.5), 1.0 - 0.03 * x[0]),
        };
        let shift = if axisymmetric { shift + 5.0 } else { shift };
        let z = x.get(2).copied().unwrap_or(0.0);
        writeln!(
            s,
            "{}, {:?}, {:?}, {:?}",
            i + 1,
            x[0] + shift,
            x[1] * taper,
            z
        )
        .unwrap();
    }
    writeln!(s, "*ELEMENT, TYPE={ty}, ELSET=ALL").unwrap();
    for (e, c) in conn.chunks(shape.num_nodes()).enumerate() {
        let nodes: Vec<u32> = std::iter::once(e as u32).chain(c.iter().copied()).collect();
        let text: Vec<String> = nodes.iter().map(|n| (n + 1).to_string()).collect();
        // at most 16 values per line
        let lines: Vec<String> = text.chunks(16).map(|l| l.join(", ")).collect();
        writeln!(s, "{}", lines.join(",\n")).unwrap();
    }
    let set = |f: &dyn Fn(&[f64]) -> bool| -> String {
        (coords.chunks(dim).enumerate())
            .filter(|(_, x)| f(x))
            .map(|(i, _)| format!("{}\n", i + 1))
            .collect()
    };
    let (root, tip) = (set(&|x| x[0] < 1e-9), set(&|x| x[0] > l[0] - 1e-9));
    let total = if axisymmetric { -4.0 } else { -0.4 };
    let f = total / tip.lines().count() as f64;
    let thickness = if dim == 2 && !axisymmetric { "0.5" } else { "" };
    let down = if axisymmetric { "0., -1." } else { "0.6, -0.8" };
    let (g, nl) = if nlgeom {
        (0.5, ", NLGEOM")
    } else {
        (0.05, "")
    };
    write!(
        s,
        "*NSET, NSET=ROOT\n{root}*NSET, NSET=TIP\n{tip}\
         *MATERIAL, NAME=M\n*ELASTIC\n1000., 0.3\n*DENSITY\n0.05,\n\
         *SOLID SECTION, ELSET=ALL, MATERIAL=M\n{thickness},\n\
         *BOUNDARY\nROOT, 1, 3\n\
         *STEP{nl}\n*STATIC\n0.1, 1.\n*CLOAD\nTIP, 2, {f:?}\n\
         *DLOAD\nALL, GRAV, {g:?}, {down}, 0.\n*NODE PRINT, NSET=TIP\nU\n*END STEP\n"
    )
    .unwrap();
    s
}
/// Displacement of the last tip node, small strain and NLGEOM. CalculiX 2.21
/// ran the decks of `shape_deck` unchanged.
#[test]
fn other_elements_match_calculix() {
    type Tip = [f64; 3];
    let cases: [(&str, Shape, Tip, Tip); 11] = [
        (
            "C3D6",
            Shape::W6,
            [3.620210e-2, -9.383802e-1, 9.354155e-5],
            [-2.517086e-2, -1.034870, 6.990912e-5],
        ),
        (
            "C3D15",
            Shape::W15,
            [8.643270e-2, -2.008210, 0.0],
            [-1.895766e-1, -2.105283, 0.0],
        ),
        (
            "CPE3",
            Shape::T3,
            [6.961129e-2, -1.803159, 0.0],
            [-1.353289e-1, -1.838082, 0.0],
        ),
        (
            "CPE6",
            Shape::T6,
            [1.565422e-1, -3.640434, 0.0],
            [-5.750964e-1, -3.342004, 0.0],
        ),
        (
            "CPE4",
            Shape::Q4,
            [1.068958e-1, -2.687263, 0.0],
            [-3.224567e-1, -2.620504, 0.0],
        ),
        (
            "CPE8",
            Shape::Q8,
            [1.563358e-1, -3.677753, 0.0],
            [-5.841878e-1, -3.354999, 0.0],
        ),
        (
            "C3D4",
            Shape::T4,
            [1.403896e-2, -5.958294e-1, 9.806562e-2],
            [-1.108872e-2, -6.610947e-1, 1.075078e-1],
        ),
        (
            "C3D10",
            Shape::T10,
            [8.626644e-2, -1.988199, 1.222815e-2],
            [-1.838967e-1, -2.080512, 1.522340e-2],
        ),
        (
            "C3D20",
            Shape::H20,
            [8.639906e-2, -2.030071, -2.985957e-4],
            [-1.948821e-1, -2.122305, -3.523422e-4],
        ),
        (
            "CPE8R",
            Shape::Q8,
            [1.552144e-1, -3.700210, 0.0],
            [-6.018600e-1, -3.393191, 0.0],
        ),
        (
            "C3D20R",
            Shape::H20,
            [8.655011e-2, -2.094268, 9.325898e-4],
            [-2.104630e-1, -2.190329, 9.198027e-4],
        ),
    ];
    for (ty, shape, linear, nonlinear) in cases {
        for (nlgeom, expected) in [(false, linear), (true, nonlinear)] {
            let m = abaqus::parse(&shape_deck(ty, shape, nlgeom)).unwrap();
            let mut a = m.build().unwrap();
            solve(&mut a, if nlgeom { 10 } else { 1 });
            let tip = *m.node_sets["TIP"].last().unwrap() as usize;
            let u = a.data.field(names::DISPLACEMENT).unwrap().entity(tip);
            println!("{ty} {nlgeom}");
            close(u, &expected[..shape.dim()], 2e-6);
        }
    }
}

/// The tapered beam of [`shape_deck`] beyond yield.
fn plastic_deck(nlgeom: bool) -> String {
    let plastic = "*ELASTIC\n1000., 0.3\n*PLASTIC\n8., 0.\n16., 0.02\n24., 0.1\n";
    let deck = shape_deck("C3D20R", Shape::H20, nlgeom);
    assert!(deck.contains("*ELASTIC\n1000., 0.3\n"));
    deck.replace("*ELASTIC\n1000., 0.3\n", plastic)
}

/// CalculiX ran the decks with `*STATIC, DIRECT`, so with the same increments.
/// In finite strain its elastic law and flow rule are not the same (neo-Hookean,
/// no exponential map); the difference is of the order of the elastic strain.
#[test]
fn plastic_beam_matches_calculix() {
    for (nlgeom, kernel, expected, tol) in [
        (
            false,
            "h20r_mises",
            [1.524673e-1, -4.099849, 1.325096e-3],
            2e-6,
        ),
        (
            true,
            "h20r_ul_mises",
            [-7.204577e-1, -3.726966, 1.700264e-3],
            2e-3,
        ),
    ] {
        let m = abaqus::parse(&plastic_deck(nlgeom)).unwrap();
        let mut a = m.build().unwrap();
        let commit = format!("{kernel}_commit");
        assert_eq!(a.data.blocks[0].kernels, [kernel, &commit, "von_mises"]);
        solve(&mut a, 10);
        let tip = *m.node_sets["TIP"].last().unwrap() as usize;
        let u = a.data.field(names::DISPLACEMENT).unwrap().entity(tip);
        close(u, &expected, tol);
        let p = &a.data.field("equivalent_plastic_strain").unwrap().data;
        assert!(p.iter().any(|&p| p > 0.01));
    }
}

/// Two hardening curves of different length and an elastic part in one model.
#[test]
fn plastic_materials_get_their_own_curve() {
    let set = |i: usize| format!("*ELSET, ELSET=E{i}\n{}\n", label(i));
    let section = |i: usize| format!("*SOLID SECTION, ELSET=E{i}, MATERIAL=M{i}\n");
    let elastic = |i: usize| format!("*MATERIAL, NAME=M{i}\n*ELASTIC\n1000., 0.3\n");
    let jc = "*PLASTIC, HARDENING=JOHNSON COOK\n3., 2., 0.5\n\
              *RATE DEPENDENT, TYPE=JOHNSON COOK\n0.1, 0.01\n";
    let deck = format!(
        "{}{}{}{}*PLASTIC\n5., 0.\n{}*PLASTIC\n6., 0.\n7., 0.1\n9., 0.3\n{}{}{jc}{}*STEP\n*STATIC\n0.5, 2.\n*END STEP\n",
        box_deck([4, 1, 1], [4., 1., 1.]),
        (0..4).map(set).collect::<String>(),
        "",
        elastic(0),
        elastic(1),
        elastic(2),
        elastic(3),
        (0..4).map(section).collect::<String>(),
    );
    let d = build(&deck).data;
    let kernels: Vec<&str> = d.blocks.iter().map(|b| b.kernels[0].as_str()).collect();
    assert_eq!(
        kernels,
        [
            "h8_mises",
            "h8_mises",
            "h8_elastic",
            "h8_johnson_cook"
        ]
    );
    let row = |f: &str, e: usize| d.field(f).unwrap().entity(e).to_vec();
    assert_eq!(row("yield_stress", 0), [5., 5., 5.]);
    assert_eq!(row("hardening_strain", 0), [0., 0., 0.]);
    assert_eq!(row("yield_stress", 1), [6., 7., 9.]);
    assert_eq!(row("hardening_strain", 1), [0., 0.1, 0.3]);
    assert_eq!(row("johnson_cook", 3), [3., 2., 0.5, 0.1, 0.01, 1., 0., 0.]);
    assert_eq!(row("time_increment", 0), [0.5]);
    build_fails(
        &tension(&format!("{RUBBER}*PLASTIC\n1.\n"), "*STEP, NLGEOM", 1.),
        "plasticity needs linear elasticity",
    );
}

/// As above, for elements that need another reference than the same deck.
#[test]
fn plane_stress_axisymmetric_and_incompatible_elements_match_references() {
    type Tip = Option<[f64; 2]>;
    // * CPS: CalculiX approximates plane stress by a 3-D element. The same
    //   deck with CPE and the constants E (1 + 2 nu) / (1 + nu)^2, nu / (1 + nu)
    //   is exactly plane stress for this material.
    // * CAX: CalculiX uses a sector of 2 degrees, which agrees to 1e-5 for
    //   quadratic elements. Its CAX4 does not converge to the same solution,
    //   so the reference is an independent small-strain implementation.
    // * C3D8I: the same as in CalculiX for parallelepipeds only.
    let cases: [(&str, Shape, Tip, Tip, f64); 9] = [
        (
            "CPS6",
            Shape::T6,
            Some([1.738250e-1, -4.075217]),
            Some([-6.981089e-1, -3.636690]),
            2e-6,
        ),
        (
            "CAX6",
            Shape::T6,
            Some([1.041040e-2, -2.784419e-1]),
            Some([4.881804e-3, -5.294555e-1]),
            1e-5,
        ),
        (
            "CPS4",
            Shape::Q4,
            Some([1.187216e-1, -2.983607]),
            Some([-3.967710e-1, -2.863430]),
            2e-6,
        ),
        (
            "CPS8",
            Shape::Q8,
            Some([1.733654e-1, -4.106274]),
            Some([-7.037574e-1, -3.643759]),
            2e-6,
        ),
        (
            "CPS8R",
            Shape::Q8,
            Some([1.720147e-1, -4.126946]),
            Some([-7.241556e-1, -3.684475]),
            2e-6,
        ),
        (
            "CAX4",
            Shape::Q4,
            Some([7.99298e-3, -2.2542104e-1]),
            None,
            1e-7,
        ),
        (
            "CAX8",
            Shape::Q8,
            Some([1.036804e-2, -2.793749e-1]),
            Some([4.721499e-3, -5.300523e-1]),
            1e-5,
        ),
        (
            "CAX8R",
            Shape::Q8,
            Some([1.030763e-2, -2.811551e-1]),
            Some([4.507779e-3, -5.331409e-1]),
            1e-5,
        ),
        (
            "C3D8I",
            Shape::H8,
            Some([1.185728e-1, -1.625779]),
            Some([-6.298244e-2, -1.811571]),
            2e-6,
        ),
    ];
    for (ty, shape, linear, nonlinear, tol) in cases {
        for (nlgeom, expected) in [(false, linear), (true, nonlinear)] {
            let Some(expected) = expected else { continue };
            let m = abaqus::parse(&shape_deck(ty, shape, nlgeom)).unwrap();
            let mut a = m.build().unwrap();
            solve(&mut a, if nlgeom { 10 } else { 1 });
            let tip = *m.node_sets["TIP"].last().unwrap() as usize;
            let u = a.data.field(names::DISPLACEMENT).unwrap().entity(tip);
            println!("{ty} {nlgeom}");
            close(&u[..2], &expected, tol);
        }
    }
}

/// Elements that CalculiX does not have, against the converged deflection (32x4
/// Q8 and Q9 agree to 5e-4): nearer than their relatives on the same mesh.
#[test]
fn nine_and_15_node_and_incompatible_2d_elements_are_accurate() {
    let error = |ty: &str, shape, kernel: &str, converged: f64| {
        let m = abaqus::parse(&shape_deck(ty, shape, true)).unwrap();
        let mut a = m.build().unwrap();
        solve(&mut a, 10);
        assert_eq!(a.data.blocks[0].kernels[0], format!("{kernel}_ul_svk"));
        let tip = *m.node_sets["TIP"].last().unwrap() as usize;
        let u = a.data.field(names::DISPLACEMENT).unwrap().entity(tip);
        println!("{ty}: {:?}, {converged:?}", u[1]);
        (u[1] / converged - 1.0).abs()
    };
    for (state, kernel, converged) in [
        ("CPE", "", -3.4896),
        ("CPS", "_ps", -3.7462),
        ("CAX", "_ax", -0.5548),
    ] {
        let e = |end: &str, shape: Shape, i: &str| {
            let kernel = format!("{}{i}{kernel}", shape.name());
            error(&format!("{state}{end}"), shape, &kernel, converged)
        };
        let (q8, q9) = (e("8", Shape::Q8, ""), e("9", Shape::Q9, ""));
        assert!(q9 < 0.025 && q9 < q8, "{state}9: {q9}, {state}8: {q8}");
        let t15 = e("15", Shape::T15, "");
        assert!(t15 < 7e-3 && t15 < 0.2 * q8, "{state}15: {t15}");
        let (q8r, q9r) = (e("8R", Shape::Q8, "r"), e("9R", Shape::Q9, "r"));
        assert!(
            q9r < 0.025 && q9r < q8r,
            "{state}9R: {q9r}, {state}8R: {q8r}"
        );
        let (q4, q4i) = (e("4", Shape::Q4, ""), e("4I", Shape::Q4, "i"));
        assert!(
            q4i < 0.025 && q4i < 0.2 * q4,
            "{state}4I: {q4i}, {state}4: {q4}"
        );
    }
}

/// The decks with 15-node triangles against closed forms, for which there is no other program.
/// A wrong order of the nodes, or the wrong plane state, fails.
#[test]
fn decks_with_15_node_triangles_match_closed_forms() {
    let (young, nu) = (200_000.0, 0.3);
    let solved = |file: &str| {
        let m = abaqus::read(format!("{}/{file}", DECK.rsplit_once('/').unwrap().0)).unwrap();
        assert!(m.elem_types.iter().all(|t| t.num_nodes() == 15));
        // written and read again, it is the same mesh
        let again = abaqus::parse(&abaqus::to_text(&m).unwrap()).unwrap();
        assert_eq!(again.elements, m.elements);
        assert_eq!(again.elem_types, m.elem_types);
        let mut a = m.build().unwrap();
        solve(&mut a, 1);
        a
    };
    let compare = |a: &Analysis, exact: &dyn Fn(f64, f64) -> [f64; 2], tol: f64| {
        let x = a.data.coords().data.chunks(2);
        let expected: Vec<f64> = x.flat_map(|x| exact(x[0], x[1])).collect();
        let u = &a.data.field(names::DISPLACEMENT).unwrap().data;
        close(u, &expected, tol);
    };

    // pure bending to the curvature 1e-4, which T15 represents exactly
    let a = solved("bending_t15_plane_stress.inp");
    assert_eq!(a.data.blocks[0].kernels[0], "t15_ps_elastic");
    let k = 1e-4;
    let bending = |x: f64, y: f64| [k * x * y, -0.5 * k * (x * x + nu * y * y)];
    compare(&a, &bending, 1e-9);
    let szz = |a: &Analysis| a.data.field("stress").unwrap().entity(0)[2];
    assert!(szz(&a).abs() < 1e-9);

    // Lame: pressure 60 in a cylinder with the radii 1 and 2, held at the ends
    let a = solved("pressure_t15_axisymmetric.inp");
    assert_eq!(a.data.blocks[0].kernels[0], "t15_ax_elastic");
    let c = 60.0 / 3.0; // p a^2 / (b^2 - a^2)
    let u = |r: f64| (1.0 + nu) / young * c * ((1.0 - 2.0 * nu) * r + 4.0 / r);
    compare(&a, &|r, _| [u(r), 0.0], 2e-4);
}

/// C3D27 in Abaqus' node order, for which there is no CalculiX element.
/// `order[k]` is the entry of [`Shape::H27`] that Abaqus numbers `21 + k`.
fn c3d27_deck(order: [usize; 7]) -> String {
    let deck = shape_deck("C3D27", Shape::H27, false);
    let (head, rest) = deck.split_once("ELSET=ALL\n").unwrap();
    let (elems, tail) = rest.split_once("*NSET").unwrap();
    let values: Vec<&str> = elems.split([',', '\n']).map(str::trim).collect();
    let values: Vec<&str> = values.into_iter().filter(|v| !v.is_empty()).collect();
    let mut s = format!("{head}ELSET=ALL\n");
    for e in values.chunks(28) {
        let mut v = e.to_vec();
        for (k, &i) in order.iter().enumerate() {
            v[21 + k] = e[1 + i];
        }
        writeln!(s, "{},\n{}", v[..16].join(", "), v[16..].join(", ")).unwrap();
    }
    s + "*NSET" + tail
}

#[test]
fn c3d27_node_order() {
    // centre, -z, +z, -y, +x, +y, -x
    let order = [26, 24, 25, 22, 21, 23, 20];
    let m = abaqus::parse(&c3d27_deck(order)).unwrap();
    let (_, conn) = mesh_gen::box_mesh(Shape::H27, [4, 1, 1], [10.0, 1.0, 1.0]);
    assert_eq!(m.elements.concat(), conn);
    let mut a = m.build().unwrap();
    assert_eq!(a.data.blocks[0].kernels[0], "h27_elastic");
    let reduced = c3d27_deck(order).replace("C3D27", "C3D27R");
    let r = abaqus::parse(&reduced).unwrap();
    assert_eq!(r.elements, m.elements);
    let mut b = r.build().unwrap();
    assert_eq!(b.data.blocks[0].kernels[0], "h27r_elastic");
    solve(&mut b, 1);
    solve(&mut a, 1);
    let tip = *m.node_sets["TIP"].last().unwrap() as usize;
    let u = a.data.field(names::DISPLACEMENT).unwrap().entity(tip);
    close(&u[1..2], &[-2.030071], 2e-2); // close to C3D20
    let u = b.data.field(names::DISPLACEMENT).unwrap().entity(tip);
    close(&u[1..2], &[-2.094268], 2e-2); // close to C3D20R

    // any other order is noticed instead of giving a wrong result
    for i in 0..7 {
        for j in 0..i {
            let mut wrong = order;
            wrong.swap(i, j);
            build_fails(&c3d27_deck(wrong), "inverted or badly distorted");
        }
    }
}

const SQUARE: &str = "*NODE\n1, 0., 0.\n2, 2., 0.\n3, 2., 1.\n4, 0., 1.\n\
     *ELEMENT, TYPE=CPE4, ELSET=ALL\n1, 1, 2, 3, 4\n\
     *MATERIAL, NAME=M\n*ELASTIC\n1000., 0.3\n*DENSITY\n2.5,\n\
     *SOLID SECTION, ELSET=ALL, MATERIAL=M\n0.5,\n";

/// Uniaxial tension in plane strain, against the closed form.
#[test]
fn plane_strain_tension() {
    let mut a = build(&format!(
        "{SQUARE}*BOUNDARY\n1, ENCASTRE\n4, XSYMM\n2, YSYMM\n1, 1, 6\n\
         *STEP\n*STATIC\n*CLOAD\n2, 1, 10.\n3, 1, 10.\n*END STEP\n"
    ));
    assert_eq!((a.data.dim, a.data.ndof_per_node), (2, 2));
    assert_eq!(a.prescribed.len(), 2 + 1 + 1);
    solve(&mut a, 1);
    let s = 20. / 0.5; // force / (height * thickness)
    let ex = (1. - 0.3 * 0.3) * s / 1000.;
    let ey = -0.3 * 1.3 * s / 1000.;
    let u = a.data.field(names::DISPLACEMENT).unwrap().entity(2);
    close(u, &[2. * ex, ey], 1e-10);
    let stress = a.data.field("stress").unwrap().entity(0);
    close(stress, &[s, 0., 0.3 * s, 0., 0., 0.], 1e-10);
}

/// The same in plane stress.
#[test]
fn plane_stress_tension() {
    let mut a = build(&format!(
        "{}*BOUNDARY\n1, PINNED\n4, XSYMM\n2, YSYMM\n\
         *STEP\n*STATIC\n*CLOAD\n2, 1, 10.\n3, 1, 10.\n*END STEP\n",
        SQUARE.replace("CPE4", "CPS4")
    ));
    assert_eq!(a.data.blocks[0].kernels[0], "q4_ps_elastic");
    solve(&mut a, 1);
    let s = 20. / 0.5;
    let u = a.data.field(names::DISPLACEMENT).unwrap().entity(2);
    close(u, &[2. * s / 1000., -0.3 * s / 1000.], 1e-10);
    let stress = a.data.field("stress").unwrap().entity(0);
    close(stress, &[s, 0., 0., 0., 0., 0.], 1e-10);
}

/// A solid cylinder of radius 2 and height 1 on its end: the weight is that of
/// the whole body, whatever the section says about a thickness.
#[test]
fn axisymmetric_gravity() {
    let deck = SQUARE.replace("CPE4", "CAX4");
    let step = "*STEP\n*STATIC\n*DLOAD\nALL, GRAV, 10., 0., -1., 0.\n*END STEP\n";
    let on_axis = "*BOUNDARY\n1, XSYMM\n4, XSYMM\n";
    let a = build(&format!("{deck}{on_axis}{step}"));
    assert!(a.data.field("thickness").is_err());
    let f = &a.data.field(names::EXTERNAL_FORCE).unwrap().data;
    let pi = std::f64::consts::PI;
    let w = -2.5 * 10. * pi * 4. / 2.; // per end
    // a third of it at the axis, two thirds at the radius
    let (i, o) = (w / 3., w * 2. / 3.);
    close(f, &[0., i, 0., o, 0., o, 0., i], 1e-13);
    assert!(!a.warnings.iter().any(|w| w.contains("axis of revolution")));

    let a = build(&format!("{deck}{step}"));
    assert!(
        a.warnings
            .iter()
            .any(|w| w.starts_with("node 1 is on the axis"))
    );
    build_fails(
        &format!("{deck}{}", step.replace("0., -1., 0.", "1., 0., 0.")),
        "radial component",
    );
    build_fails(
        &deck.replace("1, 0., 0.\n", "1, -1., 0.\n"),
        "node 1 of an axisymmetric element has a negative radius",
    );
    build_fails(
        &format!("{deck}*ELEMENT, TYPE=CPS4, ELSET=ALL\n2, 1, 2, 3, 4\n"),
        "axisymmetric and plane elements",
    );
}

#[test]
fn gravity_in_2d_includes_the_thickness() {
    let a = build(&format!(
        "{SQUARE}*STEP\n*STATIC\n*DLOAD\nALL, GRAV, 10., 0., -1., 0.\n*END STEP\n"
    ));
    let f = &a.data.field(names::EXTERNAL_FORCE).unwrap().data;
    let w = -2.5 * 10. * (2. * 1. * 0.5) / 4.;
    close(f, &[0., w, 0., w, 0., w, 0., w], 1e-13);
}

#[test]
fn errors_in_2d() {
    let step = |s: &str| format!("{SQUARE}*STEP\n*STATIC\n{s}\n*END STEP\n");
    build_fails(&step("*CLOAD\n2, 3, 1."), "node 2 carries a load in z");
    build_fails(&step("*DLOAD\nALL, GRAV, 1., 0., 0., 1."), "z component");
    build_fails(&step("*BOUNDARY\n2, 3, 3, 0.1"), "displacement in z");
    build_fails(&SQUARE.replace("2., 1.", "2., 1., 0.1"), "node 3 of a 2-D");
    build_fails(
        &SQUARE.replace("1, 1, 2, 3, 4", "1, 1, 4, 3, 2"),
        "inverted",
    );
    build_fails(
        &format!("{SQUARE}*NODE\n5, 0., 0., 1.\n*ELEMENT, TYPE=C3D4, ELSET=ALL\n2, 1, 2, 3, 5\n"),
        "2-D and 3-D",
    );
}

/// VTK cell types of the exported meshes.
#[test]
fn vtk_cell_types() {
    let types = [
        (Shape::T3, 5),
        (Shape::T6, 22),
        (Shape::T15, 69),
        (Shape::Q4, 9),
        (Shape::Q8, 23),
        (Shape::Q9, 28),
        (Shape::T4, 10),
        (Shape::T10, 24),
        (Shape::H8, 12),
        (Shape::H20, 25),
        (Shape::H27, 29),
        (Shape::W6, 13),
        (Shape::W15, 26),
        (Shape::P5, 14),
        (Shape::P13, 27),
    ];
    for (s, cell) in types {
        let (x, conn) = mesh_gen::box_mesh(s, [1; 3], [1.; 3]);
        let mut d = GlobalData::new(s.dim(), s.dim(), x).unwrap();
        d.add_block("b", s.num_nodes(), &conn, &[]).unwrap();
        let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(s.name());
        io::write_vtk(&d, &path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let line = text.split("CELL_TYPES").nth(1).unwrap().lines().nth(1);
        assert_eq!(line, Some(cell.to_string().as_str()), "{s:?}");
    }
}

// ------------------------------------------------------------- Mohr-Coulomb ---

/// The deck of the strip footing with another dilation angle and settlement.
fn footing(dilation: &str, settlement: &str) -> String {
    let deck = include_str!("../examples/decks/strip_footing.inp");
    let new = deck
        .replace("\n20.0, 10.0\n", &format!("\n20.0, {dilation}\n"))
        .replace("2, 2, -0.06", &format!("2, 2, -{settlement}"));
    assert_ne!(new, deck);
    new
}

/// Dilation angle, settlement in m, and the force on the footing from CalculiX 2.21.
const FOOTING_FORCES: [(&str, &str, f64); 5] = [
    ("20.0", "0.004", -67.44293),
    ("20.0", "0.008", -103.6877),
    ("20.0", "0.016", -150.4550),
    ("10.0", "0.003", -54.73715),
    ("5.0", "0.002", -38.32920),
];

/// Prisma takes one increment, because CalculiX 2.21 does not carry the plastic strain of
/// `*MOHR COULOMB` from one to the next: its result is the same for any number of them.
#[test]
fn strip_footing_matches_calculix() {
    use prisma::newton::Criterion;
    use prisma::statics::{Statics, StaticsOptions, solve_ilu_gmres};
    for (dilation, settlement, force) in FOOTING_FORCES {
        let model = io::abaqus::parse(&footing(dilation, settlement)).unwrap();
        assert!(model.is_unsymmetric());
        let mut a = model.build().unwrap();
        let options = StaticsOptions {
            max_iter_line_search: 100,
            criterion: Criterion::Residual,
            ..Default::default()
        };
        Statics::new(&mut a.data, &a.plugins, &a.prescribed)
            .linear_solver(&mut solve_ilu_gmres)
            .solve(&options)
            .unwrap();
        let (_, r) = cpu::assemble(&mut a.data, &a.plugins).unwrap();
        let moved = a.prescribed.iter().filter(|(_, v)| *v != 0.0);
        let sum: f64 = moved.map(|&(d, _)| r[d]).sum();
        assert!((sum / force - 1.0).abs() < 1e-5, "{sum} != {force}");
    }
}

#[test]
fn mohr_coulomb_kinematics_and_cohesion() {
    let deck = footing("5.0", "0.06");
    for (nlgeom, kernel) in [("NO", "q8r_mohr_coulomb"), ("YES", "q8r_ul_mohr_coulomb")] {
        let a = build(&deck.replace("NLGEOM=NO", &format!("NLGEOM={nlgeom}")));
        assert!(a.plugins.kernel(kernel).is_ok(), "{nlgeom}");
    }
    let c = "*MOHR COULOMB HARDENING\n10.0, 0.0\n";
    assert!(deck.contains(c));
    build_fails(&deck.replace(c, ""), "cohesion is missing");
    let warned = |d: &str| {
        let a = build(d);
        a.warnings.iter().any(|w| w.contains("limit in tension"))
    };
    assert!(!warned(&deck));
    assert!(warned(&deck.replace("CPE8R", "CPS8R")));
}

// ------------------------------------------------------------ hardening soil ---

/// A block of soil, 3 high, under its own weight.
fn soil_deck(material: &str, initial: &str, first: &str) -> String {
    let (n, l) = ([2, 2, 3], [1.0, 1.0, 3.0]);
    let base = nodes_where(n, l, |x| x[2] == 0.0);
    let sides_x = nodes_where(n, l, |x| x[0] == 0.0 || x[0] == 1.0);
    let sides_y = nodes_where(n, l, |x| x[1] == 0.0 || x[1] == 1.0);
    format!(
        "{}*NSET, NSET=BASE\n{base}*NSET, NSET=SX\n{sides_x}*NSET, NSET=SY\n{sides_y}\
         *SOLID SECTION, ELSET=ALL, MATERIAL=SOIL\n*MATERIAL, NAME=SOIL\n{material}\n\
         *DENSITY\n2.,\n{initial}*BOUNDARY\nBASE, 3\nSX, 1\nSY, 2\n{first}\
         *STEP\n*STATIC\n*END STEP\n",
        box_deck(n, l)
    )
}
const SOIL: &str = "*HARDENING SOIL\n0., 35., 5., 30e3\n100.";
const INITIAL: &str =
    "*INITIAL CONDITIONS, TYPE=STRESS, GEOSTATIC\nALL, -60., 0., 0., 3., 0.4264235636489539\n";
const FIRST: &str = "*STEP\n*GEOSTATIC\n*DLOAD\nALL, GRAV, 10., 0., 0., -1.\n*END STEP\n";

/// The weight in the geostatic step balances the stress that grows with the depth.
#[test]
fn geostatic_stress_balances_the_weight() {
    let deck = soil_deck(SOIL, INITIAL, FIRST);
    let m = abaqus::parse(&deck).unwrap();
    assert!(m.is_unsymmetric());
    let mut a = m.build().unwrap();
    let g = a.geostatic.clone().unwrap();
    // the loads stay in the step
    close(
        &a.data.field(names::EXTERNAL_FORCE).unwrap().data,
        &g.external_force,
        1e-15,
    );
    let (_, mut r) = cpu::assemble(&mut a.data, &a.plugins).unwrap();
    let weight = 2.0 * 10.0 * 3.0;
    let dofs = (0..r.len()).filter(|d| d % 3 == 2 && g.fixed.contains(d));
    let base: f64 = dofs.map(|d| r[d]).sum();
    assert!((base / weight - 1.0).abs() < 1e-12, "{base}");
    g.fixed.iter().for_each(|&d| r[d] = 0.0);
    assert!(r.iter().all(|r| r.abs() < 1e-12 * weight), "{r:?}");
    let stress = &a.data.field("stress").unwrap().data;
    let max = stress.chunks(6).map(|s| -s[2]).fold(0.0, f64::max);
    assert!((max - 50.0).abs() < 1e-9, "{max}"); // middle of the lowest elements
}

#[test]
fn hardening_soil_needs_a_consistent_deck() {
    build_fails(&soil_deck(SOIL, INITIAL, ""), "*GEOSTATIC");
    build_fails(&soil_deck(SOIL, "", FIRST), "needs an initial stress");
    build_fails(
        &soil_deck("*ELASTIC\n1e4, 0.3", INITIAL, FIRST),
        "only hardening soil",
    );
    let steep = INITIAL.replace("0.4264235636489539", "0.1");
    build_fails(&soil_deck(SOIL, &steep, FIRST), "exceeds the strength");
    // small strain, or updated Lagrangian with NLGEOM
    for (step, kernel) in [
        ("", "h8_hardening_soil"),
        (", NLGEOM", "h8_ul_hardening_soil"),
    ] {
        let deck = soil_deck(SOIL, INITIAL, FIRST);
        let deck = deck.replace("*STEP\n*STATIC", &format!("*STEP{step}\n*STATIC"));
        assert_eq!(build(&deck).data.blocks[0].kernels[0], kernel);
    }
    let modes = soil_deck(SOIL, INITIAL, FIRST).replace("TYPE=C3D8,", "TYPE=C3D8I,");
    build_fails(&modes, "incompatible modes");
    // with cohesion soil may start without stress
    let cohesive = SOIL.replace("\n0., 35.", "\n5., 35.");
    let a = build(&soil_deck(&cohesive, "", ""));
    assert!(a.geostatic.is_none());
}
