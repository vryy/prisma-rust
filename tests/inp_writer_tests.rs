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
    assert_eq!(m.point_output, model.point_output);
    assert_eq!(m.node_output, model.node_output);
    assert_eq!(m.sections, model.sections);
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
        *EL PRINT, ELSET=\"right side\"\nS, MISES\n\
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
