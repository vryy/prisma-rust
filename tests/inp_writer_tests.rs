//! Models written as input files: reading them gives the same model.

use prisma::elements::Shape;
use prisma::io::abaqus::{parse, read, to_text, write};
use prisma::materials::GtnParameters;
use prisma::model::*;

fn close(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-11 * b.abs().max(1e-3)
}

/// `model` written and read again. Everything exact but the numbers, which are rounded.
#[track_caller]
fn round_trip(model: &Model) -> String {
    let text = to_text(model).unwrap();
    let m = parse(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(m.title, model.title);
    let x = |m: &Model| m.coords.as_flattened().to_vec();
    assert!(x(&m).iter().zip(x(model)).all(|(a, b)| close(*a, b)));
    assert_eq!(m.node_labels, model.node_labels);
    assert_eq!(m.elements, model.elements);
    assert_eq!(m.elem_types, model.elem_types);
    assert_eq!(m.elem_labels, model.elem_labels);
    assert_eq!(m.node_sets, model.node_sets);
    assert_eq!(m.elem_sets, model.elem_sets);
    assert_eq!(m.sections, model.sections);
    assert_eq!(m.contact_pair, model.contact_pair);
    assert_eq!(m.constraints.len(), model.constraints.len());
    for (a, b) in m.constraints.iter().zip(&model.constraints) {
        assert!((a.0, a.1) == (b.0, b.1) && close(a.2, b.2), "{a:?} {b:?}");
    }
    // numbers inside the materials and the step
    let values = |s: String| -> (Vec<String>, Vec<f64>) {
        let parts = s
            .split([' ', ',', '(', ')', '[', ']'])
            .filter(|p| !p.is_empty());
        let (numbers, text): (Vec<&str>, Vec<&str>) = parts.partition(|p| p.parse::<f64>().is_ok());
        let text = text.into_iter().map(String::from).collect();
        (text, numbers.iter().map(|n| n.parse().unwrap()).collect())
    };
    for (a, b) in [
        (
            format!("{:?}", m.materials),
            format!("{:?}", model.materials),
        ),
        (format!("{:?}", m.step), format!("{:?}", model.step)),
        (
            format!("{:?} {:?}", m.geostatic, m.initial_stress),
            format!("{:?} {:?}", model.geostatic, model.initial_stress),
        ),
    ] {
        let ((ta, na), (tb, nb)) = (values(a), values(b));
        assert_eq!(ta, tb);
        assert_eq!(na.len(), nb.len());
        assert!(
            na.iter().zip(&nb).all(|(a, b)| close(*a, *b)),
            "{na:?}\n{nb:?}"
        );
    }
    assert_eq!(m.pore_pressure, model.pore_pressure);
    assert_eq!(m.void_ratio, model.void_ratio);
    assert_eq!(m.contact, model.contact);
    assert_eq!(m.warnings, model.warnings);
    // CalculiX reads at most 20 characters
    let data = text
        .lines()
        .filter(|l| l.starts_with(|c: char| c.is_ascii_digit() || c == '-'));
    for f in data.flat_map(|l| l.split(',')) {
        assert!(f.trim().len() <= 20, "{f}");
    }
    text
}

#[test]
fn decks_are_kept() {
    for deck in [
        "cantilever",
        "strip_footing",
        "strip_footing_hardening_soil",
        "necking",
        "necking_gtn",
        "necking_johnson_cook",
        "triaxial_cam_clay",
    ] {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/decks/");
        round_trip(&read(format!("{dir}{deck}.inp")).unwrap());
    }
}

/// A single element of every type.
#[test]
fn every_element_type() {
    let solids = [
        "C3D4", "C3D8", "C3D8I", "C3D8R", "C3D10", "C3D20", "C3D20R", "C3D27", "C3D27R",
    ];
    let plane = ["4", "4I", "8", "8R", "9", "9R"];
    let plane = ["CPE", "CPS", "CAX"]
        .iter()
        .flat_map(|s| plane.map(|n| format!("{s}{n}")));
    for ty in solids.map(String::from).into_iter().chain(plane) {
        let digits: String = ty[3..].chars().filter(char::is_ascii_digit).collect();
        let n: usize = digits.parse().unwrap();
        let nodes: String = (1..=n).map(|i| format!("{}, {i}.5\n", 10 * i)).collect();
        // all in one order that is not that of the nodes
        let conn: Vec<String> = (1..=n).rev().map(|i| (10 * i).to_string()).collect();
        let lines: Vec<String> = conn.chunks(8).map(|c| c.join(",")).collect();
        let deck = format!(
            "*NODE\n{nodes}*ELEMENT, TYPE={ty}\n7,\n{}\n",
            lines.join(",\n")
        );
        let text = round_trip(&parse(&deck).unwrap());
        assert!(text.contains(&format!("TYPE={ty}\n")), "{text}");
    }
}

#[test]
fn bbar_and_fbar() {
    for (ty, conn) in [
        ("C3D8", "1, 2, 3, 4, 5, 6, 7, 8"),
        ("CPE4", "1, 2, 3, 4"),
        ("CAX4", "1, 2, 3, 4"),
    ] {
        for (parameter, nlgeom) in [("BBAR", "NO"), ("FBAR", "YES")] {
            let nodes: String = (1..=8).map(|i| format!("{i}, {i}.5\n")).collect();
            let element = format!("*ELEMENT, TYPE={ty}, {parameter}");
            let deck = format!(
                "*NODE\n{nodes}{element}, ELSET=E\n7, {conn}\n*ELEMENT, TYPE={ty}\n8, {conn}\n\
                 *STEP, NLGEOM={nlgeom}\n*STATIC\n*END STEP\n"
            );
            let text = round_trip(&parse(&deck).unwrap());
            assert!(text.contains(&format!("{element}, ELSET=E\n")), "{text}");
            assert!(text.contains(&format!("TYPE={ty}\n")), "{text}");
        }
    }
}

#[test]
fn materials_sets_and_loads() {
    let deck = "*HEADING\nfirst line\nsecond line\n\
        *NODE\n5, 0.1, 0.\n3, 1., 0.\n8, 1., 1.\n2, 0., 1.\n11, 2., 0.\n12, 2., 1.\n\
        *ELEMENT, TYPE=CPE4, ELSET=LEFT\n4, 5, 3, 8, 2\n\
        *ELEMENT, TYPE=CPS4\n9, 3, 11, 12, 8\n\
        *ELSET, ELSET=\"right side\"\n9\n*ELSET, ELSET=EMPTY\n\
        *NSET, NSET=\"Two nodes\"\n5, 2\n\
        *SOLID SECTION, ELSET=LEFT, MATERIAL=A\n0.3\n\
        *SOLID SECTION, ELSET=\"right side\", MATERIAL=\"b 1\"\n\
        *MATERIAL, NAME=A\n*HYPERELASTIC, NEO HOOKE\n0.4, 2.\n*DENSITY\n2.5\n\
        *MATERIAL, NAME=\"b 1\"\n*ELASTIC\n1000., 0.3\n\
        *PLASTIC, HARDENING=JOHNSON COOK\n7., 5., 0.26, 1.03, 1500., 20.\n\
        *RATE DEPENDENT, TYPE=JOHNSON COOK\n0.014, 2.\n\
        *BOUNDARY\n\"Two nodes\", 1, 2\n11, 2\n\
        *STEP, NAME=\"Pull it\", NLGEOM\n*STATIC, DIRECT\n0.1, 0.3, 1e-7, 0.1\n\
        *BOUNDARY\n12, 1, 1, 0.123456789\n\"Two nodes\", 2, 2, -1e-3\n\
        *CLOAD\n8, 2, -12.5\n3, 1, 1e-9\n\
        *DLOAD\nLEFT, GRAV, 9.81, 1., 2., 0.\n\
        *NODE PRINT, NSET=\"Two nodes\", TOTALS=YES\nRF\n*END STEP\n";
    let text = round_trip(&parse(deck).unwrap());
    // sets are used where they fit
    assert!(text.contains("\"Two nodes\", 1, 1\n"), "{text}");
    assert!(text.contains("\"Two nodes\", 2, 2, -0.001\n"), "{text}");
    assert!(text.contains("NSET=\"Two nodes\", TOTALS=YES"), "{text}");
    assert!(text.contains("LEFT, GRAV, 9.81"), "{text}");
    assert!(text.contains("*STATIC, DIRECT\n"), "{text}");
    assert!(
        text.contains("*NODE PRINT, NSET=\"Two nodes\", TOTALS=YES\nRF"),
        "{text}"
    );

    // no step
    let i = deck.find("*STEP").unwrap();
    round_trip(&parse(&deck[..i]).unwrap());
}

#[test]
fn what_input_files_cannot_hold_is_an_error() {
    let good = parse("*NODE\n1, 0.\n*MATERIAL, NAME=M\n*ELASTIC\n1., 0.3\n").unwrap();
    let fails = |change: &dyn Fn(&mut Model), part: &str| {
        let mut m = good.clone();
        change(&mut m);
        let e = to_text(&m).expect_err(part).to_string();
        assert!(e.contains(part), "{e}");
    };
    fails(&|m| m.title = "a\n*NODE".into(), "title");
    fails(&|m| m.node_labels.clear(), "label");
    fails(&|m| m.constraints.push((0, 0, 1.0)), "needs a step");
    fails(
        &|m| drop(m.node_sets.insert("a\"b".into(), vec![0])),
        "bad name",
    );
    fails(
        &|m| {
            let voids = GtnParameters {
                residual_strength: 0.1,
                ..Default::default()
            };
            m.materials.get_mut("M").unwrap().voids = Some(voids);
        },
        "residual strength",
    );
    fails(
        &|m| {
            let t10r = ElementType::solid(Shape::T10)
                .with_integration(prisma::elements::Integration::Reduced);
            m.elem_types.push(t10r);
            m.elements.push(vec![0; 10]);
            m.elem_labels.push(1);
        },
        "no element like",
    );
    let e = write(&good, "no/such/folder/a.inp")
        .unwrap_err()
        .to_string();
    assert!(e.contains("no/such/folder"), "{e}");
}

/// Hardening soil with its initial stress, and loads that stay, change or go.
#[test]
fn soil_with_a_geostatic_step() {
    let head = "*NODE\n1, 0., 0.\n2, 1., 0.\n3, 1., 1.\n4, 0., 1.\n5, 2., 0.\n6, 2., 1.\n\
                *ELEMENT, TYPE=CPE4, ELSET=E\n1, 1, 2, 3, 4\n2, 2, 5, 6, 3\n\
                *SOLID SECTION, ELSET=E, MATERIAL=M\n*MATERIAL, NAME=M\n\
                *HARDENING SOIL, OCR=1.3\n5., 25., 3., 12e3, 11e3, 40e3, 0.25, 0.7\n100., 0.6, 0.85\n\
                *DENSITY\n2.,\n";
    let first = "*BOUNDARY\n1, 1, 2\n2, 2\n*STEP, NAME=INITIAL, NLGEOM\n*GEOSTATIC\n\
                 *BOUNDARY\n4, 2\n*CLOAD\n3, 2, -5.\n*DLOAD\nE, GRAV, 10., 0., -1.\n*END STEP\n\
                 *STEP, NAME=S\n*STATIC\n0.1, 1.\n";
    for stress in [
        "*INITIAL CONDITIONS, TYPE=STRESS, GEOSTATIC\nE, -30., 0., -10., 1., 0.6, 0.65\n",
        "*INITIAL CONDITIONS, TYPE=STRESS\n1, -6., -10., -6., 1., 0., 0.\n",
    ] {
        for second in [
            "",
            "*BOUNDARY\n4, 2, 2, -0.1\n5, 2\n",
            "*CLOAD\n3, 2, -7.\n6, 1, 1.\n*BOUNDARY\n4, 2, 2, -0.1\n",
            "*CLOAD, OP=NEW\n*DLOAD, OP=NEW\n",
            "*DLOAD\n1, GRAV, 5., 1., 0.\n",
        ] {
            let deck = format!("{head}{stress}{first}{second}*END STEP\n");
            round_trip(&parse(&deck).unwrap());
        }
    }
}

/// Water in the pores, soils, curves of the loads and the ends of the increments.
#[test]
fn soil_with_water() {
    let head = "*NODE\n1, 0., 0.\n2, 1., 0.\n3, 1., 1.\n4, 0., 1.\n5, 0.5, 0.\n6, 1., 0.5\n\
                7, 0.5, 1.\n8, 0., 0.5\n*NSET, NSET=ALL, GENERATE\n1, 8\n\
                *ELEMENT, TYPE=CAX8RP, ELSET=E\n1, 1, 2, 3, 4, 5, 6, 7, 8\n\
                *SOLID SECTION, ELSET=E, MATERIAL=M\n*MATERIAL, NAME=M\n";
    let rest = "*PERMEABILITY, SPECIFIC=9.81\n1e-9,\n*POROUS BULK MODULI\n, 2e6\n\
                *INITIAL CONDITIONS, TYPE=RATIO\nALL, 0.8\n\
                *INITIAL CONDITIONS, TYPE=STRESS\nE, -50., -100., -50.\n\
                *AMPLITUDE, NAME=A\n0., 1., 5., 2., 10., 1.5\n*TIME POINTS, NAME=T\n1., 4., 10.\n\
                *BOUNDARY\nALL, 1\n1, 2\n4, 8\n\
                *STEP\n*GEOSTATIC\n*CLOAD\n4, 2, -1.\n3, 2, -2.\n*END STEP\n\
                *STEP\n*SOILS, CONSOLIDATION\n6., 10.\n*CLOAD, AMPLITUDE=A\n4, 2, -1.\n\
                *OUTPUT, FIELD, TIME POINTS=T\n*END STEP\n";
    for soil in [
        "*MODIFIED CAM CLAY, OCR=1.5\n1.1, 0.2, 0.04, 0.9, 0.25\n",
        "*CASM, OCR=2.\n1.1, 0.2, 0.04, 0.9, 0.25, 3., 2.5\n",
        "*CASM, FLOW=GENERAL\n1.1, 0.2, 0.04, 0.9, 0.25, 3., 2.5, 2.\n",
        "*CASM, FLOW=ROWE\n1.1, 0.2, 0.04, 0.9, 0.25, 3., 2.5\n",
        "*ELASTIC\n1e4, 0.3\n*MOHR COULOMB\n25., 5.\n*MOHR COULOMB HARDENING\n1., 0.\n",
        "*HARDENING SOIL, OCR=1.3\n5., 25., 3., 12e3\n100.,\n",
    ] {
        let model = parse(&format!("{head}{soil}{rest}")).unwrap();
        assert!(model.pore_pressure && model.void_ratio == Some(0.8));
        let step = model.step.as_ref().unwrap();
        assert_eq!(step.procedure, StepProcedure::Consolidation);
        assert_eq!(step.increment_ends(), [0.1, 0.4, 1.0]);
        // the load with an amplitude replaces that of the first step, the other one stays
        assert_eq!(step.load_curves[0].loads, [(3, 1, -1.0)]);
        assert_eq!(step.point_loads, [(2, 1, -2.0)]);
        // degree of freedom 8 comes after the two displacements
        assert!(model.constraints.contains(&(3, 2, 0.0)));
        round_trip(&model);

        let analysis = model.build().unwrap();
        assert_eq!(analysis.data.ndof_per_node, 3);
        // no pressure at the nodes in the middle of the edges
        let idle = |n: usize| analysis.prescribed.contains(&(3 * n + 2, 0.0));
        assert_eq!(
            (0..8).filter(|&n| idle(n)).collect::<Vec<_>>(),
            [3, 4, 5, 6, 7]
        );
    }
}

#[test]
fn curves_are_linear_between_their_points() {
    let curve = Amplitude::Tabular(vec![(1.0, 2.0), (3.0, 6.0), (4.0, 0.0)]);
    for (t, value) in [
        (0.0, 2.0),
        (1.0, 2.0),
        (2.0, 4.0),
        (3.0, 6.0),
        (3.5, 3.0),
        (9.0, 0.0),
    ] {
        assert_eq!(curve.at(t), value, "{t}");
    }
}

/// `*STATIC, RIKS` and contact of a shell with itself.
#[test]
fn path_of_a_shell_with_contact() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/decks/");
    let deck = std::fs::read_to_string(format!("{dir}strip_kirchhoff_love.inp")).unwrap();
    let mut model = parse(&deck).unwrap();
    model.contact = Some(ShellContact {
        stiffness: 100.0,
        mirrored: [true, false, true],
        plates: vec![((0, 2), true), ((3, 0), false)],
    });
    model.warnings.push(
        "*SHELL SELF CONTACT is an extension of Prisma. Abaqus and CalculiX do not read this file"
            .into(),
    );
    let step = model.step.as_mut().unwrap();
    step.procedure = StepProcedure::Riks;
    step.max_increments = Some(17);
    let text = to_text(&model).unwrap();
    for part in ["MIRROR=XZ", "INC=17", "*STATIC, RIKS"] {
        assert!(text.contains(part), "{part}\n{text}");
    }
    let mut read = parse(&text).unwrap();
    // the order of the warnings does not matter
    read.warnings.sort();
    model.warnings.sort();
    assert_eq!(read.warnings, model.warnings);
    (read.warnings, model.warnings) = (Vec::new(), Vec::new());
    assert_eq!((&read.contact, &read.step), (&model.contact, &model.step));
    assert!(read.build().unwrap().contact.is_some());
}

/// Combinations that do not work are errors that say why.
#[test]
fn what_does_not_go_together() {
    let deck = |ty: &str, material: &str, step: &str| {
        let nodes: String = (1..=8)
            .map(|i| {
                let x = [
                    [0, 0],
                    [2, 0],
                    [2, 2],
                    [0, 2],
                    [1, 0],
                    [2, 1],
                    [1, 2],
                    [0, 1],
                ][i - 1];
                format!("{i}, {}., {}.\n", x[0], x[1])
            })
            .collect();
        format!(
            "*NODE\n{nodes}*ELEMENT, TYPE={ty}, ELSET=E\n1, 1, 2, 3, 4, 5, 6, 7, 8\n\
             *SOLID SECTION, ELSET=E, MATERIAL=M\n*MATERIAL, NAME=M\n{material}\
             *AMPLITUDE, NAME=A\n0., 0., 1., 1.\n{step}*END STEP\n"
        )
    };
    let elastic = "*ELASTIC\n1., 0.3\n";
    let wet = "*ELASTIC\n1., 0.3\n*PERMEABILITY\n1.,\n";
    let clay = "*MODIFIED CAM CLAY\n1., 0.2, 0.04, 1.\n";
    let riks = "*STEP\n*STATIC, RIKS\n0.1, 1., 0., 1., 1.\n";
    for (ty, material, step, part) in [
        ("CPE8P", elastic, "*STEP\n*STATIC\n", "PERMEABILITY"),
        (
            "CPE8",
            elastic,
            "*STEP\n*SOILS, CONSOLIDATION\n",
            "pore pressure",
        ),
        ("CPE8P", wet, "*STEP\n*SOILS\n", "CONSOLIDATION"),
        ("CPE8P", wet, "*STEP, NLGEOM\n*STATIC\n", "small strain"),
        ("CPE8P", wet, riks, "*STATIC or *SOILS"),
        ("CPS8P", wet, "*STEP\n*STATIC\n", "not supported"),
        (
            "CPE8",
            elastic,
            "*STEP\n*STATIC\n*BOUNDARY\n1, 8\n",
            "pore pressure",
        ),
        (
            "CPE8P",
            wet,
            "*STEP\n*STATIC\n*BOUNDARY\n1, 3\n",
            "degree of freedom 8",
        ),
        (
            "CPE8P",
            wet,
            "*STEP\n*STATIC\n*BOUNDARY\n1, 8, 8, 2.\n",
            "zero",
        ),
        ("CPE8", clay, "*STEP\n*STATIC\n", "initial stress"),
        ("CPE8", clay, "*STEP, NLGEOM\n*STATIC\n", "small strain"),
        (
            "CPE8",
            elastic,
            "*STEP\n*STATIC\n*CLOAD, AMPLITUDE=B\n1, 1, 1.\n",
            "not defined",
        ),
        (
            "CPE8",
            elastic,
            &format!("{riks}*CLOAD, AMPLITUDE=A\n1, 1, 1.\n"),
            "AMPLITUDE",
        ),
        (
            "CPE8",
            elastic,
            "*STEP\n*STATIC, DIRECT, RIKS\n0.1, 1., 0., 1., 1.\n",
            "together",
        ),
        (
            "CPE8",
            elastic,
            "*TIME POINTS, NAME=T\n0.3\n*STEP\n*STATIC, DIRECT\n0.5, 1.\n*OUTPUT, FIELD, TIME POINTS=T\n",
            "DIRECT does not work",
        ),
        (
            "CPE8",
            elastic,
            "*STEP\n*STATIC, RIKS\n0.1, 1.\n",
            "must be 1",
        ),
        (
            "CPE8",
            elastic,
            "*STEP\n*DYNAMIC\n*OUTPUT, FIELD, TIME POINTS=B\n",
            "not defined",
        ),
    ] {
        let text = deck(ty, material, step);
        let e = match parse(&text) {
            Err(e) => e,
            Ok(m) => m
                .build()
                .err()
                .unwrap_or_else(|| panic!("no error\n{text}")),
        };
        assert!(e.to_string().contains(part), "{part}: {e}");
    }
}

#[test]
fn ends_of_the_increments() {
    let mut step = Step {
        increments: Increments {
            initial: 3.0,
            period: 10.0,
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(step.increment_ends(), [0.25, 0.5, 0.75, 1.0]);
    step.time_points = vec![1.0, 7.0, 12.0]; // the last one is after the end
    assert_eq!(step.increment_ends(), [0.1, 0.4, 0.7, 1.0]);
    step.time_points.clear();
    step.fixed_increments = true;
    let ends = step.increment_ends();
    let expected = [0.3, 0.6, 0.9, 1.0];
    assert!(
        ends.iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() < 1e-12)
            && ends.len() == 4
    );
}

/// Two blocks of 1 x 1, one on the other, that share no nodes. `{pair}` stands before the step.
fn blocks(pair: &str, step: &str) -> String {
    format!(
        "*NODE\n1, 0., 0.\n2, 1., 0.\n3, 1., 1.\n4, 0., 1.\n\
         5, 0., 1.\n6, 1., 1.\n7, 1., 2.\n8, 0., 2.\n\
         *ELEMENT, TYPE=CPE4, ELSET=LOW\n1, 1, 2, 3, 4\n*ELEMENT, TYPE=CPE4, ELSET=HIGH\n2, 5, 6, 7, 8\n\
         *MATERIAL, NAME=M\n*ELASTIC\n1000., 0.\n\
         *SOLID SECTION, ELSET=LOW, MATERIAL=M\n*SOLID SECTION, ELSET=HIGH, MATERIAL=M\n\
         *BOUNDARY\n1, 1, 2\n2, 2\n5, 1\n8, 1\n\
         *SURFACE, NAME=BELOW, TYPE=ELEMENT\nLOW, S3\n*SURFACE, NAME=ABOVE\n2, S1\n{pair}{step}*END STEP\n"
    )
}
const PAIR: &str = "*SURFACE INTERACTION, NAME=DRY\n*FRICTION, ELASTIC SLIP=1e-3\n0.3\n\
                    *CONTACT PAIR, INTERACTION=DRY, TYPE=SURFACE TO SURFACE, REACH=0.5\nBELOW, ABOVE\n";

#[test]
fn contact_pair() {
    let step = "*STEP\n*STATIC\n*BOUNDARY\n7, 2, 2, -0.02\n8, 2, 2, -0.02\n";
    let model = parse(&blocks(PAIR, step)).unwrap();
    let pair = model.contact_pair.as_ref().unwrap();
    assert_eq!(
        (&pair.slave[..], &pair.master[..]),
        (&[(0, 3)][..], &[(1, 1)][..])
    );
    assert_eq!(
        (pair.friction, pair.creep, pair.reach),
        (0.3, 1e-3, Some(0.5))
    );
    assert!(!pair.small_sliding);
    round_trip(&model);

    // without the options that have a default
    let plain = PAIR
        .replace(
            "*FRICTION, ELASTIC SLIP=1e-3\n0.3\n",
            "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD\n",
        )
        .replace(", TYPE=SURFACE TO SURFACE, REACH=0.5", ", SMALL SLIDING");
    let plain = parse(&blocks(&plain, step)).unwrap();
    let pair = plain.contact_pair.as_ref().unwrap();
    assert!(pair.small_sliding && pair.reach.is_none() && pair.friction == 0.0);
    round_trip(&plain);

    // both blocks take half of the way: p = E * 0.01
    for model in [model, plain] {
        let mut a = model.build().unwrap();
        let mut contact = a.contact_pair.take().unwrap();
        let options = prisma::contact::ContactOptions::default();
        let (data, bc) = (&mut a.data, &a.prescribed);
        contact.solve(data, &a.plugins, bc, &options).unwrap();
        assert!(contact.pressure().iter().all(|p| (p - 10.0).abs() < 1e-8));
        assert!((contact.force()[1].abs() - 10.0).abs() < 1e-8);
    }
}

#[test]
fn contact_that_is_not_supported_is_an_error() {
    let step = "*STEP\n*STATIC\n";
    for (pair, step, part) in [
        (
            PAIR.replace("BELOW,", "X,"),
            step,
            "surface 'X' is not defined",
        ),
        (
            PAIR.replace("=DRY, TYPE", "=X, TYPE"),
            step,
            "interaction 'X' is not defined",
        ),
        (
            PAIR.replace("SURFACE TO", "NODE TO"),
            step,
            "only SURFACE TO SURFACE",
        ),
        (PAIR.replace("0.3", "-0.3"), step, "must not be negative"),
        (PAIR.replace("=0.5", "=0."), step, "REACH"),
        (
            format!("{PAIR}*CONTACT PAIR, INTERACTION=DRY\nBELOW, ABOVE\n"),
            step,
            "only one pair",
        ),
        (
            "*FRICTION\n0.3\n".into(),
            step,
            "must follow *SURFACE INTERACTION",
        ),
        (
            "*SURFACE, NAME=Z\n1, SPOS\n".into(),
            step,
            "a face such as S1",
        ),
        (
            format!("*SURFACE, NAME=Z\n1, S5\n{}", PAIR.replace("BELOW,", "Z,")),
            step,
            "no face 5",
        ),
        (
            PAIR.into(),
            "*STEP\n*STATIC, RIKS\n0.1, 1., 0., 1., 1.\n",
            "needs one *STATIC step",
        ),
        (
            PAIR.into(),
            "*STEP\n*DYNAMIC\n0.1, 1.\n",
            "needs one *STATIC step",
        ),
    ] {
        let model = parse(&blocks(&pair, step)).and_then(|m| m.build().map(|_| ()));
        let e = model.expect_err(part).to_string();
        assert!(e.contains(part), "{part}: {e}");
    }
}
