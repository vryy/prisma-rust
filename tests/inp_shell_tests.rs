//! Shells in input files: `S4`, and Kirchhoff-Love shells on NURBS.

use prisma::elements::KirchhoffLove;
use prisma::io::abaqus::{parse, read, shell, to_text};
use prisma::model::{Analysis, ElementType, Model};
use prisma::statics::{Statics, StaticsOptions};
use prisma::*;

fn direct(k: &CsrMatrix, data: &GlobalData, b: &[f64], x: &mut [f64]) -> Result<usize> {
    ldl::SparseLdl::new(k, data.ndof_per_node)?.solve_refined(k, b, x)?;
    Ok(0)
}

/// The full load in `steps` increments.
fn solve(deck: &str, steps: usize) -> Analysis {
    let model = parse(deck).unwrap_or_else(|e| panic!("{e}"));
    let mut a = model.build().unwrap();
    let load = a.data.field(names::EXTERNAL_FORCE).unwrap().data.clone();
    for i in 1..=steps {
        let t = i as f64 / steps as f64;
        let force = a.data.field_mut(names::EXTERNAL_FORCE).unwrap();
        force.data = load.iter().map(|f| t * f).collect();
        let bc: Vec<_> = a.prescribed.iter().map(|&(d, v)| (d, t * v)).collect();
        let mut solver = direct;
        let options = StaticsOptions {
            tol: 1e-7,
            max_iter: 40,
            ..Default::default()
        };
        Statics::new(&mut a.data, &a.plugins, &bc)
            .ties(&a.ties)
            .linear_solver(&mut solver)
            .solve(&options)
            .unwrap();
        cpu::assemble(&mut a.data, &a.plugins).unwrap();
        cpu::run_stage(&mut a.data, &a.plugins, COMMIT_STATE).unwrap();
    }
    a
}
fn displacement(a: &Analysis, node: usize) -> Vec<f64> {
    let u = a.data.field(names::DISPLACEMENT).unwrap();
    u.entity(a.node_map[node - 1].unwrap() as usize).to_vec()
}
#[track_caller]
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * b.abs(), "{a} instead of {b}");
}
#[track_caller]
fn fails(deck: &str, part: &str) {
    let e = match parse(deck) {
        Err(e) => e.to_string(),
        Ok(m) => m.build().err().expect("no error").to_string(),
    };
    assert!(e.contains(part), "{e}");
}

const E: f64 = 2e5;
const L: f64 = 10.0;
const B: f64 = 1.0;
const H: f64 = 0.1;
const EI: f64 = E * B * H * H * H / 12.0;

/// Strip of 20 `S4` along x, nodes `i` and `100 + i` for i from 1 to 21, clamped at x = 0.
/// `step` are the lines from `*STEP` on, without `*END STEP`.
fn strip(section: &str, material: &str, step: &str) -> String {
    let mut d = "*NODE\n".to_string();
    for (first, y) in [(0, 0.0), (100, B)] {
        for i in 1..=21 {
            let x = L * (i - 1) as f64 / 20.0;
            d += &format!("{}, {x}, {y}\n", first + i);
        }
    }
    d += "*ELEMENT, TYPE=S4, ELSET=STRIP\n";
    for i in 1..=20 {
        d += &format!("{i}, {i}, {}, {}, {}\n", i + 1, 101 + i, 100 + i);
    }
    d += "*NSET, NSET=ROOT\n1, 101\n*NSET, NSET=TIP\n21, 121\n";
    d += &format!("*SHELL SECTION, ELSET=STRIP, MATERIAL=M\n{section}\n");
    d += &format!("*MATERIAL, NAME=M\n*ELASTIC\n{E}, 0.\n{material}");
    d + "*BOUNDARY\nROOT, ENCASTRE\n" + step + "\n*END STEP\n"
}

#[test]
fn strip_under_force_moment_and_weight() {
    let run = |load: &str| {
        let step = format!("*STEP\n*STATIC\n{load}");
        displacement(&solve(&strip("0.1", "*DENSITY\n3.\n", &step), 1), 21)
    };
    let u = run("*CLOAD\nTIP, 3, 0.5");
    close(u[2], L.powi(3) / (3.0 * EI), 2e-3);
    close(u[4], -L * L / (2.0 * EI), 1e-6);
    let u = run("*CLOAD\nTIP, 5, 0.5");
    close(u[4], L / EI, 1e-6);
    close(u[2], -L * L / (2.0 * EI), 1e-6);
    // density 3, thickness 0.1, g 10 downwards
    let u = run("*DLOAD\nSTRIP, GRAV, 10., 0., 0., -2.");
    close(u[2], -3.0 * H * B * 10.0 * L.powi(4) / (8.0 * EI), 3e-3);
}

/// Named supports hold displacements and rotations.
#[test]
fn supports() {
    let held = |kind: &str| -> Vec<usize> {
        let deck = strip("0.1", "", "*STEP\n*STATIC").replace("ENCASTRE", kind);
        let m = parse(&deck).unwrap();
        let at = m.constraints.iter().filter(|c| c.0 == 0);
        at.map(|c| c.1 + 1).collect()
    };
    assert_eq!(held("ENCASTRE"), [1, 2, 3, 4, 5, 6]);
    assert_eq!(held("PINNED"), [1, 2, 3]);
    assert_eq!(held("XSYMM"), [1, 5, 6]);
    assert_eq!(held("YSYMM"), [2, 4, 6]);
    assert_eq!(held("ZSYMM"), [3, 4, 5]);
    assert_eq!(held("XASYMM"), [2, 3, 4]);
    assert_eq!(held("3, 5"), [3, 4, 5]);
}

/// With `NLGEOM` an end moment bends the strip into an arc, here half a circle.
#[test]
fn moment_rolls_the_strip_up() {
    let angle = std::f64::consts::PI;
    let step = format!(
        "*STEP, NLGEOM\n*STATIC\n*CLOAD\nTIP, 5, {}",
        0.5 * EI * angle / L
    );
    let a = solve(&strip("0.1", "", &step), 8);
    assert!(a.plugins.kernel("shell4_ul_svk").is_ok());
    let u = displacement(&a, 21);
    let r = L / angle;
    close(u[4], angle, 5e-3);
    close(u[0], -L, 5e-3);
    close(u[2], -2.0 * r, 5e-3);
}

/// Elastic, perfectly plastic: `M / My = 3/2 - (ky / k)^2 / 2`.
#[test]
fn plastic_bending() {
    let yield_stress = 200.0;
    let moment = 1.3 * yield_stress * B * H * H / 6.0;
    let step = format!("*STEP\n*STATIC\n*CLOAD\nTIP, 5, {}", 0.5 * moment);
    let deck = strip("0.1, 12", "*PLASTIC\n200., 0.\n", &step)
        .replace("MATERIAL=M\n0", "MATERIAL=M, SECTION INTEGRATION=GAUSS\n0")
        // free to contract across the strip, and as much where it is elastic as where it is
        // plastic: only then is the stress uniaxial
        .replace("2e5, 0.\n*PL", "2e5, 0.4999\n*PL")
        .replace("200000, 0.\n*PL", "200000, 0.4999\n*PL")
        .replace(
            "ROOT, ENCASTRE",
            "ROOT, 1, 1\n1, 2, 2\nROOT, 3, 3\nROOT, 5, 6",
        );
    let m = parse(&deck).unwrap();
    assert_eq!((m.shell_points, m.warnings.len()), (Some(12), 0));
    let a = solve(&deck, 10);
    let curvature = 2.0 * yield_stress / (E * H) * 2.5f64.sqrt();
    close(displacement(&a, 21)[4], curvature * L, 0.015);
    let p = &a.data.field("equivalent_plastic_strain").unwrap().data;
    assert!(p[10] > 0.0);
}

/// The normal on `*NODE` replaces the average of the elements, whatever its sign and length.
#[test]
fn normals() {
    let deck = strip("0.1", "", "*STEP\n*STATIC");
    let plain = parse(&deck).unwrap().build().unwrap();
    let at = |a: &Analysis| a.data.field("director").unwrap().entity(0)[..3].to_vec();
    assert_eq!(at(&plain), [0.0, 0.0, 1.0]);
    let tilted = deck.replace("\n1, 0, 0\n", "\n1, 0, 0, 0., 0.6, 0., -1.6\n");
    assert_ne!(tilted, deck);
    let n = at(&parse(&tilted).unwrap().build().unwrap());
    let length = (0.36f64 + 2.56).sqrt();
    close(n[0], -0.6 / length, 1e-14);
    close(n[2], 1.6 / length, 1e-14);
    let flat = deck.replace("\n1, 0, 0\n", "\n1, 0, 0, 0., 1., 0., 0.\n");
    fails(&flat, "the normal given for node 1");
}

/// Strip on NURBS of degree 3, 10 x 1 elements: 13 x 4 control points.
fn nurbs_strip(supports: &str, step: &str) -> String {
    let patch = nurbs::Patch::new([1, 1], |i, j| [L * i as f64, B * j as f64, 0.0, 1.0]);
    let mesh = patch.refine(3, [10, 1]).unwrap();
    let mut d = "*NODE\n".to_string();
    for (n, x) in mesh.coords.chunks(3).enumerate() {
        d += &format!("{}, {:?}, {:?}, {:?}\n", n + 1, x[0], x[1], x[2]);
    }
    d += "*NURBS SURFACE, TYPE=Kirchhoff-Love, ELSET=STRIP, POINTS=13, GENERATE\n1, 52\n";
    d += "*NSET, NSET=ROOT, GENERATE\n1, 40, 13\n*NSET, NSET=NEXT, GENERATE\n2, 41, 13\n";
    d += "*NSET, NSET=TIP, GENERATE\n13, 52, 13\n";
    d += "*SHELL SECTION, ELSET=STRIP, MATERIAL=M\n0.1\n";
    d += &format!("*MATERIAL, NAME=M\n*ELASTIC\n{E}, 0.\n*DENSITY\n3.\n");
    d + supports + step + "\n*END STEP\n"
}
const CLAMP: &str = "*BOUNDARY\nROOT, 1, 3\nNEXT, 3, 3\n";
const TIED: &str = "*BOUNDARY\nROOT, 1, 3\n*EQUATION\n2\nNEXT, 3, 1., ROOT, 3, -1.\n";

#[test]
fn nurbs_strip_under_force_and_weight() {
    for supports in [CLAMP, TIED] {
        let run = |load: &str| {
            let step = format!("*STEP\n*STATIC\n{load}");
            solve(&nurbs_strip(supports, &step), 1)
        };
        let a = run("*CLOAD\nTIP, 3, 0.25");
        assert_eq!(a.surfaces.len(), 1);
        close(displacement(&a, 13)[2], L.powi(3) / (3.0 * EI), 1e-3);
        let a = run("*DLOAD\n, GRAV, 10., 0., 0., -1.");
        let total: f64 = a
            .data
            .field(names::EXTERNAL_FORCE)
            .unwrap()
            .data
            .iter()
            .sum();
        close(total, -3.0 * H * B * L * 10.0, 1e-12);
        close(
            displacement(&a, 13)[2],
            -3.0 * H * B * 10.0 * L.powi(4) / (8.0 * EI),
            1e-3,
        );
    }
}

/// `P = 2 EI / L^2`: 0.49346 L down and 0.16064 L back, see `kinematics_tests.rs`.
#[test]
fn nurbs_strip_bends_to_the_elastica() {
    let load = 2.0 * EI / (L * L) / 4.0;
    let step = format!("*STEP, NLGEOM\n*STATIC\n*CLOAD\nTIP, 3, -{load}");
    let a = solve(&nurbs_strip(TIED, &step), 4);
    assert!(a.plugins.kernel("kl3_ul_svk").is_ok());
    let u = displacement(&a, 13);
    close(u[0], -0.16064 * L, 2e-3);
    close(u[2], -0.49346 * L, 2e-3);
}

/// Two half models of a strip clamped at both ends, `S4` and NURBS with symmetry, agree.
#[test]
fn symmetry() {
    // stiffness of the middle: 192 EI / L^3 for the length 2 L
    let expected = 1.0 / (24.0 * EI / L.powi(3));
    let step = "*STEP\n*STATIC\n*BOUNDARY\nTIP, XSYMM\n*CLOAD\nTIP, 3, 0.5";
    close(
        displacement(&solve(&strip("0.1", "", step), 1), 21)[2],
        2.0 * expected,
        3e-3,
    );
    let supports =
        "*NSET, NSET=LAST, GENERATE\n12, 51, 13\n*EQUATION\n2\nTIP, 3, 1., LAST, 3, -1.\n";
    let step = "*STEP\n*STATIC\n*BOUNDARY\nTIP, 1, 1\n*CLOAD\nTIP, 3, 0.25";
    // the order of the terms does not matter
    let swapped = supports.replace("TIP, 3, 1., LAST, 3, -1.", "LAST, 3, 2., TIP, 3, -2.");
    assert_ne!(swapped, supports);
    for supports in [supports, &swapped] {
        let a = solve(&nurbs_strip(&(supports.to_string() + CLAMP), step), 1);
        assert_eq!(a.ties.len(), 4);
        close(displacement(&a, 13)[2], 2.0 * expected, 3e-3);
        assert_eq!(displacement(&a, 13)[2], displacement(&a, 12)[2]);
    }
}

/// A model from a file has the same stiffness as the elements used directly, with weights.
#[test]
fn nurbs_surface_equals_the_element() {
    let arc = nurbs::arc(1.1);
    let patch = nurbs::Patch::new([2, 1], |i, j| {
        let [x, y, w] = arc[i];
        [x, y, 0.7 * j as f64 * w, w]
    });
    for degree in [2, 3, 4] {
        let mesh = patch.refine(degree, [3, 2]).unwrap();
        let shell = KirchhoffLove::new(degree).unwrap();
        let mut plugins = PluginManager::new();
        (plugins.add(elements::KirchhoffLovePlugin::from(shell.clone()))).unwrap();
        let mut data = GlobalData::new(3, 3, mesh.coords.clone()).unwrap();
        let elems = shell.add_block(&mut data, "shell", &mesh).unwrap();
        plugins.setup(&mut data).unwrap();
        shell.init_block(&mut data, elems, &mesh).unwrap();
        for (name, v) in [
            ("youngs_modulus", 200.0),
            ("poisson_ratio", 0.3),
            ("thickness", 0.1),
        ] {
            data.field_mut(name).unwrap().fill(v);
        }
        let (k, _) = cpu::assemble(&mut data, &plugins).unwrap();

        let mut d = "*NODE\n".to_string();
        for (n, x) in mesh.coords.chunks(3).enumerate() {
            d += &format!("{}, {:?}, {:?}, {:?}\n", n + 1, x[0], x[1], x[2]);
        }
        d += &format!(
            "*NURBS SURFACE, TYPE=Kirchhoff-Love, ELSET=S, DEGREE={degree}, POINTS={}, GENERATE, FIRST ELEMENT=7\n1, {}\n",
            mesh.size()[0],
            mesh.weights.len()
        );
        d += "*NURBS WEIGHT\n";
        for (n, w) in mesh.weights.iter().enumerate() {
            d += &format!("{}, {w:?}\n", n + 1);
        }
        d += "*SHELL SECTION, ELSET=S, MATERIAL=M\n0.1\n*MATERIAL, NAME=M\n*ELASTIC\n200., 0.3\n";
        let m = parse(&d).unwrap();
        assert_eq!(m.elem_labels, (7..13).collect::<Vec<u32>>());
        assert_eq!(m.elem_types, [ElementType::KirchhoffLove { degree }; 6]);
        let mut a = m.build().unwrap();
        let (k1, _) = cpu::assemble(&mut a.data, &a.plugins).unwrap();
        assert!(k.values == k1.values);
        round_trip(&m);
    }
}

/// `model` written and read again, up to round-off.
fn round_trip(model: &Model) {
    let text = to_text(model).unwrap();
    let m = parse(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(m.elements, model.elements);
    assert_eq!(m.elem_types, model.elem_types);
    assert_eq!(m.elem_labels, model.elem_labels);
    assert_eq!(
        (&m.elem_sets, &m.node_sets),
        (&model.elem_sets, &model.node_sets)
    );
    assert_eq!(
        (m.shell_points, &m.nurbs),
        (model.shell_points, &model.nurbs)
    );
    assert_eq!((&m.sections, &m.ties), (&model.sections, &model.ties));
    assert_eq!(m.constraints, model.constraints);
    assert_eq!((&m.step, &m.materials), (&model.step, &model.materials));
    assert_eq!(m.normals.len(), model.normals.len());
    for ((i, a), (j, b)) in m.normals.iter().zip(&model.normals) {
        assert!(i == j && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-12));
    }
    assert_eq!(m.nurbs_weights.len(), model.nurbs_weights.len());
    for ((i, a), (j, b)) in m.nurbs_weights.iter().zip(&model.nurbs_weights) {
        assert!(i == j && (a - b).abs() < 1e-12);
    }
}

#[test]
fn round_trips() {
    let step = "*STEP, NLGEOM\n*STATIC\n0.1, 1.\n*CLOAD\nTIP, 5, 0.5\n*BOUNDARY\n21, 6, 6, 0.25";
    let deck = strip("0.1, 7", "*PLASTIC\n200., 0.\n", step)
        .replace("\n1, 0, 0\n", "\n1, 0, 0, 0., 0.6, 0., -1.6\n");
    round_trip(&parse(&deck).unwrap());
    round_trip(&parse(&nurbs_strip(TIED, "*STEP\n*STATIC\n*CLOAD\nTIP, 3, 0.25")).unwrap());
    for deck in ["scordelis_lo_roof.inp", "hemisphere_kirchhoff_love.inp"] {
        let path = format!("{}/examples/decks/{deck}", env!("CARGO_MANIFEST_DIR"));
        round_trip(&read(path).unwrap());
    }
}

#[test]
fn s4r_is_s4_with_a_warning() {
    let deck = strip("0.1, 5", "", "*STEP\n*STATIC");
    let warnings = |d: &str| parse(d).unwrap().warnings;
    assert!(warnings(&deck).iter().any(|w| w.contains("Simpson")));
    let deck = deck.replace("TYPE=S4", "TYPE=S4R");
    assert!(warnings(&deck).iter().any(|w| w.starts_with("S4R")));
    assert_eq!(parse(&deck).unwrap().elem_types, [ElementType::Shell; 20]);
}

#[test]
fn errors() {
    let s4 = |section: &str| strip(section, "", "*STEP\n*STATIC");
    fails(&s4(""), "data line is missing");
    fails(&s4("0."), "thickness must be positive");
    fails(&s4("0.1, 1"), "2 to 20");
    fails(
        &s4("0.1").replace("SHELL SECTION", "SOLID SECTION"),
        "need *SHELL SECTION",
    );
    fails(
        &s4("0.1").replace("MATERIAL=M\n0", "MATERIAL=M, OFFSET=1\n0"),
        "OFFSET",
    );
    let deck = s4("0.1")
        .replace(
            "*NSET, NSET=ROOT",
            "*ELEMENT, TYPE=C3D4, ELSET=SOLID\n50, 1, 2, 101, 121\n*NSET, NSET=ROOT",
        )
        .replace(
            "*MATERIAL,",
            "*SOLID SECTION, ELSET=SOLID, MATERIAL=M\n*MATERIAL,",
        );
    fails(&deck, "shells cannot be used in the same model with solids");

    let nurbs = |supports: &str| nurbs_strip(supports, "*STEP\n*STATIC");
    fails(&nurbs("*BOUNDARY\nROOT, ENCASTRE\n"), "have no rotations");
    fails(&nurbs("*BOUNDARY\nROOT, 1, 4\n"), "have no rotations");
    let ty = |s: &str| nurbs("").replace("TYPE=Kirchhoff-Love, ", s);
    fails(
        &ty(""),
        "TYPE is missing, the elements on the surface: KIRCHHOFF-LOVE",
    );
    fails(
        &ty("TYPE=MEMBRANE, "),
        "TYPE=MEMBRANE is not supported, only KIRCHHOFF-LOVE",
    );
    fails(
        &nurbs("").replace("POINTS=13", "POINTS=12"),
        "at least 4 rows of 12",
    );
    fails(
        &nurbs("").replace("POINTS=13", "POINTS=26"),
        "at least 4 rows of 26",
    );
    fails(
        &nurbs("").replace("1, 52\n*NSET", "2, 53\n*NSET"),
        "node 53 is not defined",
    );
    fails(
        &nurbs("*NURBS WEIGHT\nROOT, 0.\n"),
        "weight must be positive",
    );
    let load = nurbs_strip(CLAMP, "*STEP\n*STATIC\n*CLOAD\nTIP, 5, 1.");
    fails(&load, "no degree of freedom 5");

    let equation = |lines: &str| nurbs(&format!("*EQUATION\n{lines}\n"));
    fails(&equation("3\n1, 1, 1., 2, 1, -1.\n3, 1, 1."), "two terms");
    fails(
        &equation("2\n1, 1, 1., 2, 1, 1."),
        "only equal degrees of freedom",
    );
    fails(&equation("2\n1, 1, 1., 2, 1"), "two terms need");
    fails(
        &equation("2\nROOT, 1, 1., STRIP2, 1, -1."),
        "'STRIP2' is not defined",
    );
    fails(
        &equation("2\n1, 1, 1., 2, 1, -1.\n2\n1, 1, 1., 3, 1, -1."),
        "tied twice",
    );
    fails(&equation("2\n1, 5, 1., 2, 1, -1."), "does not exist");
    let conflict = nurbs_strip(
        "*EQUATION\n2\n1, 3, 1., 2, 3, -1.\n",
        "*STEP\n*STATIC\n*BOUNDARY\n1, 3, 3, 0.1\n2, 3, 3, 0.2",
    );
    fails(&conflict, "prescribed with different values");
    fails(
        &equation("2\n1, 3, 1., 13, 3, -1."),
        "only nodes next to each other",
    );
}

/// Every material with both shells and both kinds of strain gives a symmetric or unsymmetric
/// stiffness that is that of `*ELASTIC` before yielding.
#[test]
fn materials() {
    let plastic = "*PLASTIC\n200., 0.\n";
    let gtn =
        format!("{plastic}*POROUS METAL PLASTICITY, RELATIVE DENSITY=0.999999\n1.5, 1., 2.25\n");
    let soil = "*MOHR COULOMB\n30., 0.\n*MOHR COULOMB HARDENING\n10.\n";
    for step in ["*STEP\n*STATIC", "*STEP, NLGEOM\n*STATIC"] {
        for nurbs in [false, true] {
            let stiffness = |material: &str| {
                let deck = match nurbs {
                    true => nurbs_strip(CLAMP, step).replace("*DENSITY\n3.\n", material),
                    false => strip("0.1", material, step),
                };
                let mut a = parse(&deck).unwrap().build().unwrap();
                cpu::assemble(&mut a.data, &a.plugins).unwrap().0.values
            };
            let elastic = stiffness("");
            let largest = elastic.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
            for material in [
                plastic,
                &gtn,
                soil,
                "*PLASTIC, HARDENING=JOHNSON COOK\n200., 100., 0.3\n",
            ] {
                let k = stiffness(material);
                assert_eq!(k.len(), elastic.len());
                let same = k
                    .iter()
                    .zip(&elastic)
                    .all(|(a, b)| (a - b).abs() < 1e-4 * largest);
                assert!(same, "{material}");
            }
        }
    }
}

/// `*HYPERELASTIC` with the constants of `*ELASTIC` has the same stiffness without load.
#[test]
fn hyperelastic() {
    let (e, nu) = (E, 0.3);
    let (g, k) = (e / (2.0 * (1.0 + nu)), e / (3.0 * (1.0 - 2.0 * nu)));
    let law = format!("*HYPERELASTIC, NEO HOOKE\n{}, {}\n", g / 2.0, 2.0 / k);
    let deck = strip("0.1", "", "*STEP, NLGEOM\n*STATIC");
    let elastic = format!("*ELASTIC\n{E}, 0.\n");
    assert!(deck.contains(&elastic));
    let stiffness = |material: &str| {
        let model = parse(&deck.replace(&elastic, material)).unwrap();
        let mut a = model.build().unwrap();
        cpu::assemble(&mut a.data, &a.plugins).unwrap().0.values
    };
    let (a, b) = (stiffness(&law), stiffness(&format!("*ELASTIC\n{E}, 0.3\n")));
    let largest = b.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    assert!(
        a.iter()
            .zip(&b)
            .all(|(a, b)| (a - b).abs() < 1e-9 * largest)
    );
}

fn shipped(name: &str) -> String {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/decks/");
    std::fs::read_to_string(format!("{folder}{name}.inp")).unwrap()
}

/// The decks in the documentation of `io::abaqus::shell`, with the values in their comments.
#[test]
fn documented_decks() {
    let deck = shipped("strip_reissner_mindlin");
    close(displacement(&solve(&deck, 1), 3)[2], -0.3, 1e-6);
    round_trip(&parse(&deck).unwrap());
    let deck = shipped("strip_kirchhoff_love");
    close(displacement(&solve(&deck, 1), 4)[2], -0.2, 1e-6);
    round_trip(&parse(&deck).unwrap());
}

/// `shell::model` gets the model back from the data that it became.
#[test]
fn model_from_data() {
    for name in ["scordelis_lo_roof", "hemisphere_kirchhoff_love"] {
        let read = parse(&shipped(name)).unwrap();
        let mut a = read.build().unwrap();
        let mesh = a.surfaces.first().map(|s| s.mesh.clone());
        let surface = mesh.as_ref();
        let material = read.materials["MATERIAL"].clone();
        let make =
            |a: &Analysis| shell::model(&a.data, surface, material.clone(), &a.prescribed, &a.ties);
        let m = make(&a).unwrap();
        assert_eq!(
            (&m.elements, &m.elem_types),
            (&read.elements, &read.elem_types)
        );
        assert_eq!((&m.sections, &m.nurbs), (&read.sections, &read.nurbs));
        assert_eq!(
            (&m.coords, &m.nurbs_weights),
            (&read.coords, &read.nurbs_weights)
        );
        let b = parse(&to_text(&m).unwrap()).unwrap().build().unwrap();
        assert_eq!((&b.prescribed, &b.ties), (&a.prescribed, &a.ties));
        let force = |a: &Analysis| a.data.field(names::EXTERNAL_FORCE).unwrap().data.clone();
        assert_eq!(force(&b), force(&a));

        a.data.field_mut("thickness").unwrap().data[0] = 1.0;
        let e = make(&a).unwrap_err().to_string();
        assert!(e.contains("the thickness is not the same"), "{e}");
    }
}

/// Whoever looks for the element type finds the keyword.
#[test]
fn unknown_type_names_the_keyword() {
    fails(
        "*NODE\n1\n*ELEMENT, TYPE=S3\n1, 1, 1, 1\n",
        "*NURBS SURFACE, TYPE=KIRCHHOFF-LOVE",
    );
}
