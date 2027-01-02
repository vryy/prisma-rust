//! Abaqus input parser, keyword by keyword: what is read, and what is rejected
//! with which message. `inp_model_tests.rs` covers the way into the solver.

use prisma::elements::{Integration, Shape, StressState};
use prisma::io::abaqus::{parse, read};
use prisma::model::{ElementType, Increments, Law, Model, StepProcedure};
use std::path::PathBuf;

const CUBE: &str = "\
*NODE
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
5, 0., 0., 1.
6, 1., 0., 1.
7, 1., 1., 1.
8, 0., 1., 1.
*ELEMENT, TYPE=C3D8, ELSET=ALL
1, 1, 2, 3, 4, 5, 6, 7, 8
";

/// A unit cube followed by `rest`.
fn cube(rest: &str) -> Model {
    parse(&format!("{CUBE}{rest}")).unwrap()
}

/// The cube with these lines inside a static step.
fn step(lines: &str) -> String {
    format!("{CUBE}*STEP\n*STATIC\n{lines}\n*END STEP\n")
}

/// Parsing must fail, and the message must contain every one of `parts`.
#[track_caller]
fn fails(deck: &str, parts: &[&str]) {
    let msg = parse(deck).expect_err("deck must be rejected").to_string();
    for p in parts {
        assert!(msg.contains(p), "'{msg}' does not mention '{p}'");
    }
}

/// Same, for lines after the cube (whose last line is number 11).
#[track_caller]
fn cube_fails(rest: &str, parts: &[&str]) {
    fails(&format!("{CUBE}{rest}"), parts);
}

/// A folder of its own for tests that need files.
fn folder(name: &str, files: &[(&str, &[u8])]) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    for (f, content) in files {
        std::fs::write(dir.join(f), content).unwrap();
    }
    dir
}

// ----------------------------------------------------------------- syntax ---

#[test]
fn syntax_case_blanks_comments_and_line_ends() {
    let m = parse(
        "** comment\r\n*node ,  nset = Bottom\r\n 1 ,1. , 2.,3.\r\n\r\n** comment\r\n2,\t4.,5.,6.\r\n\
         *NSET,NSET=BOTTOM\r\n2\r\n*sOLID   section, elset=E, material=m\r\n*Elset, elset=e\r\n\
         *Material, name=M\r\n",
    )
    .unwrap();
    assert_eq!(m.coords, [[1., 2., 3.], [4., 5., 6.]]);
    assert_eq!(m.node_sets["BOTTOM"], [0, 1]);
    assert_eq!(m.sections[0].elem_set, "E");
}

#[test]
fn syntax_numbers() {
    let m = parse("*NODE\n1, 1.5D+3, -2.E-1, .5\n2, 7\n3, , 1d0\n").unwrap();
    assert_eq!(m.coords, [[1500., -0.2, 0.5], [7., 0., 0.], [0., 1., 0.]]);
    for bad in ["1.0x", "nan", "inf", "1 2", "1e999"] {
        fails(&format!("*NODE\n1, {bad}\n"), &["<input>:2:", bad]);
    }
}

#[test]
fn dynamic_procedures_and_increments() {
    let implicit = cube("*STEP\n*DYNAMIC\n0.01, 0.2, 0.001, 0.04\n*END STEP\n");
    let step = implicit.step.unwrap();
    assert_eq!(step.procedure, StepProcedure::DynamicImplicit);
    assert_eq!(
        step.increments,
        Increments {
            initial: 0.01,
            period: 0.2,
            min: 0.001,
            max: 0.04,
        }
    );

    let explicit = cube("*STEP\n*DYNAMIC, EXPLICIT\n, 0.1\n*END STEP\n");
    let step = explicit.step.unwrap();
    assert_eq!(step.procedure, StepProcedure::DynamicExplicit);
    assert_eq!(step.increments.period, 0.1);
    assert_eq!(step.increments.initial, 0.1);

    let explicit = cube("*STEP\n*DYNAMIC, EXPLICIT\n, 0.1, , 1e-5\n*END STEP\n");
    let increments = explicit.step.unwrap().increments;
    assert_eq!((increments.period, increments.max), (0.1, 1e-5));
    assert_eq!(increments.initial, 1e-5);
    for line in ["0.1", "0.1, 0.2", ", 0.2, 0.1"] {
        cube_fails(
            &format!("*STEP\n*DYNAMIC, EXPLICIT\n{line}\n*END STEP\n"),
            &["must be blank", "the time period is the second"],
        );
    }
    cube_fails(
        "*STEP\n*DYNAMIC, EXPLICIT\n, -0.1\n*END STEP\n",
        &["times must be positive"],
    );
    cube_fails(
        "*STEP\n*DYNAMIC\n0.1, 1., 0.2, 2.\n*END STEP\n",
        &["between the minimum and maximum"],
    );
    cube_fails(
        "*STEP\n*GEOSTATIC\n*END STEP\n*STEP\n*DYNAMIC\n*END STEP\n",
        &["after a step with *GEOSTATIC"],
    );
    cube_fails(
        "*STEP\n*STATIC\n*DYNAMIC\n*END STEP\n",
        &["already has a procedure"],
    );
}

#[test]
fn syntax_quoted_names_keep_case_and_commas() {
    let m = cube(
        "*NSET, NSET=\"Left, top\"\n1\n*NSET, NSET=left\n2\n*NSET, NSET=Q\n\"Left, top\", LEFT\n",
    );
    assert_eq!(m.node_sets["Left, top"], [0]);
    assert_eq!(m.node_sets["LEFT"], [1]);
    assert_eq!(m.node_sets["Q"], [0, 1]);
}

#[test]
fn syntax_continuation_lines() {
    let nodes = CUBE.split("*ELEMENT").next().unwrap();
    let m = parse(&format!(
        "{nodes}*ELEMENT,\n TYPE=C3D8,\n ELSET=A\n1, 1, 2, 3,\n4, 5, 6,\n** comment\n7, 8\n2, 1,2,3,4,5,6,7,8,\n"
    ))
    .unwrap();
    assert_eq!(m.elements, [[0, 1, 2, 3, 4, 5, 6, 7]; 2]);
    assert_eq!(m.elem_sets["A"], [0, 1]);
    fails("*NODE,\n*NSET, NSET=A\n", &["<input>:1:", "comma"]);
}

#[test]
fn syntax_malformed_input() {
    fails("1, 2, 3\n", &["<input>:1:", "before the first keyword"]);
    fails("*NODE, NSET=A, NSET=B\n", &["NSET given twice"]);
    fails("*NODE, NSET\n", &["NSET needs a value"]);
    fails("*NODE, NSET=\n", &["NSET needs a value"]);
    // a data line of commas only must not panic anywhere
    for kw in [
        "*NODE",
        "*ELEMENT, TYPE=C3D8",
        "*NSET, NSET=A",
        "*NSET, NSET=A, GENERATE",
        "*ELSET, ELSET=A",
        "*MATERIAL, NAME=M\n*ELASTIC",
        "*MATERIAL, NAME=M\n*HYPERELASTIC, NEO HOOKE",
        "*MATERIAL, NAME=M\n*DENSITY",
        "*BOUNDARY",
        "*STEP\n*STATIC\n*CLOAD",
        "*STEP\n*STATIC\n*DLOAD",
    ] {
        assert!(parse(&format!("{kw}\n,,\n")).is_err(), "{kw}");
    }
}

#[test]
fn unsupported_input_is_never_skipped() {
    fails("*HEADING\nx\n*TIE, NAME=A\n", &["<input>:3:", "*TIE"]);
    fails("*NODE, SYSTEM=C\n", &["SYSTEM"]);
    for kw in [
        "*PART, NAME=P",
        "*ASSEMBLY, NAME=A",
        "*INSTANCE, NAME=I, PART=P",
    ] {
        fails(kw, &["flat input file"]);
    }
    let dynamic = cube("*STEP\n*DYNAMIC\n*END STEP\n");
    assert_eq!(
        dynamic.step.unwrap().procedure,
        StepProcedure::DynamicImplicit
    );
}

#[test]
fn output_requests_are_ignored() {
    let m = parse(&step(
        "*RESTART, WRITE, FREQUENCY=0\n*OUTPUT, FIELD, VARIABLE=PRESELECT\n*NODE OUTPUT\nU, RF\n\
         *EL PRINT, ELSET=ALL\nS",
    ))
    .unwrap();
    assert!(m.step.unwrap().point_loads.is_empty());
}

#[test]
fn node_print_reaction_totals() {
    let m = cube(
        "*NSET, NSET=SUPPORT\n1, 2\n*STEP\n*STATIC\n\
         *NODE PRINT, NSET=SUPPORT, TOTALS=YES\nRF\n*END STEP\n",
    );
    assert_eq!(m.reaction_force_sets, ["SUPPORT"]);

    cube_fails(
        "*NSET, NSET=SUPPORT\n1\n*STEP\n*STATIC\n\
         *NODE PRINT, NSET=MISSING, TOTALS=YES\nRF\n*END STEP\n",
        &["node set 'MISSING' is not defined"],
    );
    cube_fails(
        "*NSET, NSET=SUPPORT\n1\n*STEP\n*STATIC\n\
         *NODE PRINT, NSET=SUPPORT, TOTALS=YES\nU\n*END STEP\n",
        &["supports only the RF variable"],
    );
}

// ------------------------------------------------------ *HEADING, *INCLUDE ---

#[test]
fn heading() {
    assert_eq!(
        parse("*HEADING\nBeam, steel\nUnits: N, m\n").unwrap().title,
        "Beam, steel\nUnits: N, m"
    );
    assert_eq!(parse("").unwrap().title, "");
}

#[test]
fn include_is_transparent() {
    // whole blocks, bare data lines in the middle of a block, and nesting
    let dir = folder(
        "include",
        &[
            (
                "main.inp",
                b"*NODE\n1, 1.\n*INCLUDE, INPUT=n.inc\n4, 4.\n*Include, input=Sets.inc\n",
            ),
            ("n.inc", b"2, 2.\n*INCLUDE, INPUT=\"n 2.inc\""),
            ("n 2.inc", b"3, 3."),
            ("Sets.inc", b"*NSET, NSET=S\n4\n"),
        ],
    );
    let m = read(dir.join("main.inp")).unwrap();
    assert_eq!(
        m.coords.iter().map(|x| x[0]).collect::<Vec<_>>(),
        [1., 2., 3., 4.]
    );
    assert_eq!(m.node_sets["S"], [3]);
}

#[test]
fn include_errors_name_the_right_file() {
    let dir = folder(
        "include_errors",
        &[
            ("bad.inp", b"*NODE\n*INCLUDE, INPUT=bad.inc\n"),
            ("bad.inc", b"1, 0.\n1, 0.\n"),
            ("after.inp", b"*NODE\n*INCLUDE, INPUT=ok.inc\n2, zero\n"),
            ("ok.inc", b"1, 0.\n"),
            ("missing.inp", b"*INCLUDE, INPUT=nowhere.inc\n"),
            ("loop.inp", b"*INCLUDE, INPUT=loop.inp\n"),
        ],
    );
    let msg = |f: &str| read(dir.join(f)).unwrap_err().to_string();
    assert!(msg("bad.inp").contains("bad.inc:2:"), "{}", msg("bad.inp"));
    assert!(
        msg("after.inp").contains("after.inp:3:"),
        "{}",
        msg("after.inp")
    );
    assert!(msg("missing.inp").contains("nowhere.inc"));
    assert!(msg("loop.inp").contains("nested too deeply"));
    assert!(msg("no_such_deck.inp").contains("cannot read"));
    fails("*INCLUDE, INPUT=a.inc\n", &["read from a file"]);
}

#[test]
fn files_in_legacy_encodings_are_read() {
    let dir = folder(
        "latin1",
        &[("a.inp", b"*HEADING\nTr\xe4ger\n*NODE\n1, 2.\n")],
    );
    assert_eq!(read(dir.join("a.inp")).unwrap().coords, [[2., 0., 0.]]);
}

// ------------------------------------------------------------------- mesh ---

#[test]
fn node() {
    let m = parse("*NODE\n10, 1., 2., 3.\n7, 4., 5., 6.\n*NODE, NSET=N\n900000000\n").unwrap();
    assert_eq!(m.node_labels, [10, 7, 900000000]);
    assert_eq!(m.coords[1], [4., 5., 6.]);
    assert_eq!(m.node_sets["N"], [2]);
    fails(
        "*NODE\n1, 0.\n1, 1.\n",
        &["<input>:3:", "node 1 is defined twice"],
    );
    fails("*NODE\n0, 0.\n", &["positive integer"]);
    fails("*NODE\n1, 0., 0., 0., 1.\n", &["at most 4 values"]);
}

#[test]
fn element() {
    let m = cube("*ELEMENT, TYPE=c3d8\n70, 8, 7, 6, 5, 4, 3, 2, 1\n");
    assert_eq!(m.elem_labels, [1, 70]);
    assert_eq!(m.elements[1], [7, 6, 5, 4, 3, 2, 1, 0]);
    assert_eq!(m.elem_sets["ALL"], [0]);
    // the integration rule differs from Abaqus
    assert_eq!(m.warnings.len(), 1);
    assert!(m.warnings[0].contains("C3D8:"));
    assert_eq!(m.elem_types, [ElementType::Hex8; 2]);
    let m = cube("*ELEMENT, TYPE=C3D8R, ELSET=R\n2, 1, 2, 3, 4, 5, 6, 7, 8\n");
    assert_eq!(m.elem_types, [ElementType::Hex8, ElementType::Hex8Reduced]);
    assert_eq!(m.elem_sets["R"], [1]);
    assert!(m.warnings.iter().any(|w| w.contains("hourglass")));

    for ty in [
        "C3D8H", "C3D8RH", "C3D6H", "C3D10R", "C3D9", "CPE6H", "CPE4R", "CPS4R", "CAX4R", "CAX8H",
        "CPE9I", "CPS15R", "CPS15M", "C3D15H", "SC8R", "S3",
    ] {
        cube_fails(&format!("*ELEMENT, TYPE={ty}\n"), &["<input>:12:", ty]);
    }
    cube_fails("*ELEMENT\n", &["TYPE is required"]);
    let e = |line: &str| format!("*ELEMENT, TYPE=C3D8\n{line}\n");
    cube_fails(&e("1, 1,2,3,4,5,6,7,8"), &["element 1 is defined twice"]);
    cube_fails(&e("2, 1,2,3,4,5,6,7"), &["<input>:13:", "found 8 values"]);
    cube_fails(&e("2, 1,2,3,4,5,6,7,"), &["found 8 values"]);
    cube_fails(&e("2, 1,2,3,4,5,6,7,8,9"), &["at most 9"]);
    cube_fails(
        &e("2, 1,2,3,4,5,6,7,99"),
        &["<input>:13:", "node 99 is not defined"],
    );
}

#[test]
fn other_element_types() {
    let nodes: String = (1..=27).map(|i| format!("{i}, {i}.\n")).collect();
    let deck = |ty: &str, data: &str| format!("*NODE\n{nodes}*ELEMENT, TYPE={ty}\n{data}\n");
    for (ty, r) in [
        ("CPE8R", Shape::Q8),
        ("C3D20R", Shape::H20),
        ("C3D27R", Shape::H27),
    ] {
        let nodes: Vec<String> = (1..=r.num_nodes()).map(|i| i.to_string()).collect();
        let lines: Vec<String> = nodes.chunks(15).map(|c| c.join(", ")).collect();
        let m = parse(&deck(ty, &format!("7, {}", lines.join(",\n")))).unwrap();
        assert_eq!(
            m.elem_types,
            [ElementType::solid(r).with_integration(Integration::Reduced)]
        );
        assert_eq!(m.warnings.len(), usize::from(ty == "C3D27R"));
    }
    for (ty, shape) in [
        ("CPE3", Shape::T3),
        ("CPE6", Shape::T6),
        ("CPE15", Shape::T15),
        ("CPE4", Shape::Q4),
        ("CPE8", Shape::Q8),
        ("C3D4", Shape::T4),
        ("C3D10", Shape::T10),
        ("C3D5", Shape::P5),
        ("C3D6", Shape::W6),
        ("C3D15", Shape::W15),
        ("C3D20", Shape::H20),
        ("C3D27", Shape::H27),
    ] {
        let n = shape.num_nodes();
        let list = |n: usize| -> String {
            let v: Vec<String> = (1..=n).map(|i| i.to_string()).collect();
            let lines: Vec<String> = v.chunks(15).map(|c| c.join(", ")).collect();
            format!("7, {}", lines.join(",\n"))
        };
        let m = parse(&deck(ty, &list(n))).unwrap();
        assert_eq!(m.elem_types, [ElementType::solid(shape)]);
        assert_eq!(m.elements[0].len(), n);
        assert_eq!(
            m.elements[0][..n.min(20)],
            Vec::from_iter(0..n.min(20) as u32)
        );
        let expected = format!("{n} nodes, found {n} values");
        fails(&deck(ty, &list(n - 1)), &[ty, &expected]);
        assert_eq!(m.warnings.len(), usize::from(ty == "CPE4"));
    }
}

#[test]
fn two_dimensional_and_incompatible_element_types() {
    use Integration::*;
    let nodes: String = (1..=15).map(|i| format!("{i}, {i}.\n")).collect();
    let check = |ty: &str, expected: ElementType, warnings: usize| {
        let list: Vec<String> = (1..=expected.num_nodes()).map(|i| i.to_string()).collect();
        let list = list.join(", ");
        let m = parse(&format!("*NODE\n{nodes}*ELEMENT, TYPE={ty}\n7, {list}\n")).unwrap();
        assert_eq!(m.elem_types, [expected], "{ty}");
        assert_eq!(
            m.elements[0],
            Vec::from_iter(0..expected.num_nodes() as u32)
        );
        assert_eq!(m.warnings.len(), warnings, "{ty}");
    };
    for (prefix, state) in [
        ("CPE", StressState::PlaneStrain),
        ("CPS", StressState::PlaneStress),
        ("CAX", StressState::Axisymmetric),
    ] {
        for (end, shape, integration) in [
            ("3", Shape::T3, Full),
            ("4", Shape::Q4, Full),
            ("4I", Shape::Q4, Incompatible),
            ("6", Shape::T6, Full),
            ("6M", Shape::T6, Modified),
            ("8", Shape::Q8, Full),
            ("8R", Shape::Q8, Reduced),
            ("9", Shape::Q9, Full),
            ("9R", Shape::Q9, Reduced),
            ("15", Shape::T15, Full),
        ] {
            let ty = ElementType::solid(shape)
                .with_integration(integration)
                .with_stress_state(state);
            // the linear ones differ from Abaqus, except in plane stress, and the modified ones
            let differs = (shape == Shape::Q4 && prefix != "CPS") || integration == Modified;
            let warnings = usize::from(differs);
            check(&format!("{prefix}{end}"), ty, warnings);
        }
    }
    let c3d8i = ElementType::solid(Shape::H8).with_integration(Incompatible);
    check("C3D8I", c3d8i, 1);
}

#[test]
fn modified_tetrahedron() {
    let nodes: String = (1..=10).map(|i| format!("{i}, {i}.\n")).collect();
    let list = "1, 2, 3, 4, 5, 6, 7, 8, 9, 10";
    let m = parse(&format!("*NODE\n{nodes}*ELEMENT, TYPE=C3D10M\n7, {list}\n")).unwrap();
    let expected = ElementType::solid(Shape::T10).with_integration(Integration::Modified);
    assert_eq!(m.elem_types, [expected]);
    assert!(m.warnings[0].contains("C3D10M"), "{:?}", m.warnings);
}

/// `BBAR` in small strain, `FBAR` with `NLGEOM`.
#[test]
fn bbar_and_fbar() {
    let nodes: String = (1..=8).map(|i| format!("{i}, {i}.\n")).collect();
    let deck = |ty: &str, parameter: &str, step: &str| {
        let n = if ty == "C3D8" { 8 } else { 4 };
        let list: Vec<String> = (1..=n).map(|i| i.to_string()).collect();
        let list = list.join(", ");
        format!("*NODE\n{nodes}*ELEMENT, TYPE={ty}, {parameter}\n7, {list}\n{step}")
    };
    let small = "*STEP\n*STATIC\n*END STEP\n";
    let finite = "*STEP, NLGEOM\n*STATIC\n*END STEP\n";
    for (ty, shape, state) in [
        ("C3D8", Shape::H8, StressState::PlaneStrain),
        ("CPE4", Shape::Q4, StressState::PlaneStrain),
        ("CAX4", Shape::Q4, StressState::Axisymmetric),
    ] {
        let expected = ElementType::solid(shape)
            .with_integration(Integration::MeanDilatation)
            .with_stress_state(state);
        for (parameter, step) in [("BBAR", ""), ("bbar", small), ("FBAR", finite)] {
            let m = parse(&deck(ty, parameter, step)).unwrap();
            assert_eq!(m.elem_types, [expected], "{ty}, {parameter}");
            assert!(m.warnings.is_empty(), "{:?}", m.warnings);
        }
        fails(&deck(ty, "BBAR", finite), &["<input>:10", "use FBAR"]);
        fails(&deck(ty, "FBAR", small), &["<input>:10", "use BBAR"]);
        fails(&deck(ty, "FBAR", ""), &["use BBAR"]);
        fails(&deck(ty, "BBAR, FBAR", small), &["not both"]);
        fails(&deck(ty, "BBAR=NO", small), &["takes no value"]);
    }
    for ty in ["CPS4", "CPE4I", "C3D4"] {
        fails(
            &deck(ty, "BBAR", small),
            &["only for C3D8, CPE4 and CAX4", ty],
        );
    }
}

#[test]
fn elements_may_precede_their_nodes() {
    let (nodes, elems) = CUBE.split_at(CUBE.find("*ELEMENT").unwrap());
    let m = parse(&format!("{elems}{nodes}")).unwrap();
    assert_eq!(m.elements, [[0, 1, 2, 3, 4, 5, 6, 7]]);
}

#[test]
fn nset() {
    let m = cube(
        "*NSET, NSET=A\n5, 3, 3,\n1\n*NSET, NSET=G, GENERATE\n1, 7, 3\n8, 8\n\
         *NSET, NSET=B\nA, 2\n*NSET, NSET=A\n8\n*NSET, NSET=E, ELSET=ALL\n",
    );
    assert_eq!(m.node_sets["A"], [0, 2, 4, 7]); // sorted, unique, extended
    assert_eq!(m.node_sets["G"], [0, 3, 6, 7]);
    assert_eq!(m.node_sets["B"], [0, 1, 2, 4]); // A as it was at that point
    assert_eq!(m.node_sets["E"], [0, 1, 2, 3, 4, 5, 6, 7]);

    cube_fails("*NSET\n1\n", &["NSET is required"]);
    cube_fails(
        "*NSET, NSET=A\n99\n",
        &["<input>:12:", "node 99 is not defined"],
    );
    cube_fails(
        "*NSET, NSET=A\nB\n",
        &["<input>:13:", "set 'B' is not defined yet"],
    );
    cube_fails("*NSET, NSET=A, ELSET=B\n", &["element set 'B'"]);
    cube_fails("*NSET, NSET=A, GENERATE\n1, 8, 2\n", &["steps of 2"]);
    cube_fails("*NSET, NSET=A, GENERATE\n8, 1\n", &["from 8 to 1"]);
    cube_fails("*NSET, NSET=A, GENERATE\n8\n", &["first, last"]);
    cube_fails("*NSET, NSET=A, INSTANCE=P\n1\n", &["INSTANCE"]);
}

#[test]
fn elset() {
    let more: String = (2..=6).map(|e| format!("{e}, 1,2,3,4,5,6,7,8\n")).collect();
    let m = cube(&format!(
        "*ELEMENT, TYPE=C3D8, ELSET=ALL\n{more}*ELSET, ELSET=ODD, GENERATE\n1, 5, 2\n*ELSET, ELSET=S\nODD, 6\n"
    ));
    assert_eq!(m.elem_sets["ALL"], [0, 1, 2, 3, 4, 5]);
    assert_eq!(m.elem_sets["ODD"], [0, 2, 4]);
    assert_eq!(m.elem_sets["S"], [0, 2, 4, 5]);
    // node and element sets have separate names
    assert_eq!(cube("*NSET, NSET=ALL\n8\n").node_sets["ALL"], [7]);
    cube_fails("*ELSET, ELSET=A\n5\n", &["element 5 is not defined"]);
}

// ------------------------------------------------- materials and sections ---

#[test]
fn material_elastic_density() {
    let m = parse(
        "*MATERIAL, NAME=Steel\n*DENSITY\n7850.,\n*ELASTIC\n210.E9, 0.3\n\
         *MATERIAL, NAME=CORK\n*ELASTIC, TYPE=ISOTROPIC\n1.E6\n",
    )
    .unwrap();
    let steel = &m.materials["STEEL"];
    assert_eq!(
        steel.law,
        Some(Law::Elastic {
            young: 210e9,
            poisson: 0.3
        })
    );
    assert_eq!(steel.density, Some(7850.));
    let cork = &m.materials["CORK"];
    assert_eq!(
        cork.law,
        Some(Law::Elastic {
            young: 1e6,
            poisson: 0.
        })
    );
    assert_eq!(cork.density, None);

    let mat = |s: &str| format!("*MATERIAL, NAME=M\n{s}\n");
    fails(&mat("*ELASTIC\n1., 0.5"), &["<input>:3:", "Poisson"]);
    fails(&mat("*ELASTIC\n0., 0.3"), &["Young"]);
    fails(&mat("*ELASTIC"), &["data line is missing"]);
    fails(&mat("*ELASTIC\n1., 0.3, 20."), &["at most 2"]); // temperature
    fails(&mat("*ELASTIC\n1., 0.3\n2., 0.3"), &["only one data line"]);
    fails(&mat("*ELASTIC, TYPE=ORTHOTROPIC\n1."), &["ORTHOTROPIC"]);
    fails(
        &mat("*ELASTIC\n1.\n*ELASTIC\n1."),
        &["already has an elastic"],
    );
    fails(&mat("*DENSITY\n0."), &["density must be positive"]);
    fails(
        &mat("*DENSITY\n1.\n*DENSITY\n1."),
        &["already has a density"],
    );
    fails(&mat("*VISCOELASTIC\n1., 0."), &["*VISCOELASTIC"]);
    fails(&mat("*MATERIAL, NAME=m"), &["'M' is defined twice"]);
    fails("*ELASTIC\n1., 0.\n", &["must follow a *MATERIAL"]);
    // another option ends the material
    fails(
        &mat("*NODE\n*ELASTIC\n1., 0."),
        &["must follow a *MATERIAL"],
    );
}

#[test]
fn plasticity() {
    use prisma::materials::JohnsonCookParameters;
    use prisma::model::Plasticity;
    let mat = |s: &str| format!("*MATERIAL, NAME=M\n*ELASTIC\n1., 0.3\n{s}\n");
    let read = |s: &str| parse(&mat(s)).unwrap().materials["M"].plasticity.clone();
    let curve = Some(Plasticity::Mises(vec![(250., 0.), (300., 0.1)]));
    assert_eq!(read("*PLASTIC\n250.\n300., 0.1"), curve);
    assert_eq!(
        read("*Plastic, hardening=isotropic\n250., 0.\n300., 0.1"),
        curve
    );
    let jc = "*PLASTIC, HARDENING=JOHNSON COOK\n792., 510., 0.26, 1.03, 1793., 293.\n";
    let mut p = JohnsonCookParameters {
        a: 792.,
        b: 510.,
        n: 0.26,
        m: 1.03,
        reference_temperature: 293.,
        melting_temperature: 1793.,
        ..Default::default()
    };
    assert_eq!(read(jc), Some(Plasticity::JohnsonCook(p)));
    assert!(parse(&mat(jc)).unwrap().warnings[0].contains("temperature is zero"));
    (p.c, p.rate0) = (0.014, 2.);
    let rate = format!("{jc}*RATE DEPENDENT, TYPE=JOHNSON COOK\n0.014, 2.");
    assert_eq!(read(&rate), Some(Plasticity::JohnsonCook(p)));
    let m = parse(&mat("*PLASTIC, HARDENING=JOHNSON COOK\n792., 510., 0.26")).unwrap();
    assert!(m.warnings.is_empty());

    fails(&mat("*PLASTIC"), &["*PLASTIC", "data line is missing"]);
    fails(&mat("*PLASTIC\n250., 0.1"), &["<input>:5:", "must be zero"]);
    fails(
        &mat("*PLASTIC\n250.\n300., 0."),
        &["<input>:6:", "must increase"],
    );
    fails(&mat("*PLASTIC\n0."), &["yield stress must be positive"]);
    fails(&mat("*PLASTIC\n250., 0., 20."), &["at most 2"]); // temperature
    fails(&mat("*PLASTIC, RATE=1.\n250."), &["RATE"]);
    fails(&mat("*PLASTIC, HARDENING=KINEMATIC\n250."), &["KINEMATIC"]);
    fails(
        &mat("*PLASTIC\n1.\n*PLASTIC\n1."),
        &["already has a plastic"],
    );
    let jc = |v: &str| mat(&format!("*PLASTIC, HARDENING=JOHNSON COOK\n{v}"));
    fails(&jc("0., 1., 1."), &["A must be positive"]);
    fails(&jc("1., 1., 0."), &["n must be positive"]);
    fails(&jc("1., 1., 1., 1., 20., 30."), &["melting temperature"]);
    fails(&jc("1., 1., 1., 0., 30., 20."), &["m must be positive"]);
    let rate = "*RATE DEPENDENT, TYPE=JOHNSON COOK\n0.1, 1.";
    fails(&mat(rate), &["must follow *PLASTIC"]);
    fails(
        &mat(&format!("*PLASTIC\n1.\n{rate}")),
        &["must follow *PLASTIC"],
    );
    fails(
        &jc("1.\n*RATE DEPENDENT\n40., 5."),
        &["only TYPE=JOHNSON COOK"],
    );
    fails(
        &jc("1.\n*RATE DEPENDENT, TYPE=JOHNSON COOK\n0.1"),
        &["reference strain rate"],
    );
    fails("*PLASTIC\n1.\n", &["must follow a *MATERIAL"]);
}

#[test]
fn hyperelastic_constants() {
    let m = parse("*MATERIAL, NAME=R\n*HYPERELASTIC, neo  hooke\n0.4, 2.\n").unwrap();
    let Some(Law::NeoHooke { young, poisson }) = m.materials["R"].law else {
        panic!("wrong law");
    };
    // mu = 2 C10, K = 2 / D1
    assert!((young / (2. * (1. + poisson)) - 0.8).abs() < 1e-14);
    assert!((young / (3. * (1. - 2. * poisson)) - 1.0).abs() < 1e-14);
    assert!(m.warnings[0].contains("NEO HOOKE"));

    let mat = |s: &str| format!("*MATERIAL, NAME=M\n*HYPERELASTIC{s}\n");
    fails(&mat("\n1., 0., 1."), &["NEO HOOKE"]);
    fails(&mat(", OGDEN\n1."), &["OGDEN"]);
    fails(&mat(", NEO HOOKE\n1."), &["incompressible"]);
    fails(&mat(", NEO HOOKE\n-1., 1."), &["C10"]);
}

#[test]
fn solid_section() {
    let mat = "*MATERIAL, NAME=M\n*ELASTIC\n1., 0.\n";
    // CAE writes a data line with a lone comma
    let m = cube(&format!("*SOLID SECTION, ELSET=all, MATERIAL=m\n,\n{mat}"));
    assert_eq!(
        (
            m.sections[0].elem_set.as_str(),
            m.sections[0].material.as_str()
        ),
        ("ALL", "M")
    );
    cube_fails(
        "*SOLID SECTION, ELSET=X, MATERIAL=M\n",
        &["<input>:12:", "element set 'X'"],
    );
    cube_fails("*SOLID SECTION, ELSET=ALL, MATERIAL=M\n", &["material 'M'"]);
    assert_eq!(m.sections[0].thickness, 1.0); // blank is the default
    let m = cube(&format!(
        "*SOLID SECTION, ELSET=all, MATERIAL=m\n0.5\n{mat}"
    ));
    assert_eq!(m.sections[0].thickness, 0.5);
    cube_fails(
        &format!("*SOLID SECTION, ELSET=all, MATERIAL=m\n-1.\n{mat}"),
        &["thickness must be positive"],
    );
    cube_fails("*SOLID SECTION, ELSET=ALL\n", &["MATERIAL is required"]);
    cube_fails(
        "*SOLID SECTION, ELSET=ALL, MATERIAL=M, ORIENTATION=O\n",
        &["ORIENTATION"],
    );
}

// ------------------------------------------------------------ constraints ---

#[test]
fn boundary_components() {
    let m = cube("*BOUNDARY\n1, 1, 3\n2, 2\n3, 2, 3, 0.\n");
    let c = [
        (0, 0, 0.),
        (0, 1, 0.),
        (0, 2, 0.),
        (1, 1, 0.),
        (2, 1, 0.),
        (2, 2, 0.),
    ];
    assert_eq!(m.constraints, c);
    // rotations do not exist on solids
    let m = cube("*BOUNDARY\n1, 1, 6\n2, 4\n");
    assert_eq!(m.constraints, &c[..3]);
    assert!(m.warnings.iter().any(|w| w.contains("rotations")));
}

#[test]
fn boundary_named_types() {
    for (name, comps) in [
        ("ENCASTRE", &[0, 1, 2][..]),
        ("Pinned", &[0, 1, 2]),
        ("XSYMM", &[0]),
        ("YSYMM", &[1]),
        ("ZSYMM", &[2]),
        ("XASYMM", &[1, 2]),
        ("YASYMM", &[0, 2]),
        ("ZASYMM", &[0, 1]),
    ] {
        let m = cube(&format!("*NSET, NSET=S\n3\n*BOUNDARY\nS, {name}\n"));
        let got: Vec<usize> = m.constraints.iter().map(|c| c.1).collect();
        assert_eq!(got, comps, "{name}");
    }
}

#[test]
fn boundary_in_step_overrides_the_model() {
    let deck = |op: &str| {
        let model = "*BOUNDARY\n1, 1, 2\n";
        format!(
            "{CUBE}{model}*STEP\n*STATIC\n*BOUNDARY{op}\n1, 1, 1, 0.5\n*BOUNDARY{op}\n2, 1, 1, 0.1\n*END STEP\n"
        )
    };
    let kept = [(0, 0, 0.5), (0, 1, 0.), (1, 0, 0.1)];
    assert_eq!(parse(&deck("")).unwrap().constraints, kept);
    assert_eq!(parse(&deck(", OP=MOD")).unwrap().constraints, kept);
    assert_eq!(
        parse(&deck(", OP=NEW")).unwrap().constraints,
        [kept[0], kept[2]]
    );
}

#[test]
fn boundary_errors() {
    let b = |s: &str| format!("*BOUNDARY\n{s}\n");
    cube_fails(&b("1, 1, 1, 0.1"), &["inside a *STEP"]);
    cube_fails(&b("1, 3, 1"), &["3-1"]);
    cube_fails(&b("1, 8"), &["8-8"]);
    cube_fails(&b("1, FIXED"), &["FIXED"]);
    cube_fails(&b("1, ENCASTRE, 1"), &["no further values"]);
    cube_fails(&b("99, 1"), &["<input>:13:", "node 99"]);
    cube_fails(&b("TOP, 1"), &["<input>:13:", "node set 'TOP'"]);
    cube_fails("*BOUNDARY, TYPE=VELOCITY\n1, 1\n", &["VELOCITY"]);
    cube_fails("*BOUNDARY, AMPLITUDE=A\n1, 1\n", &["AMPLITUDE"]);
    fails(
        &step("*BOUNDARY\n1, 1, 1, 0.1\n1, 1, 1, 0.2"),
        &["node 1", "different values"],
    );
}

// ---------------------------------------------------------- step and loads ---

#[test]
fn step_and_static() {
    assert!(cube("").step.is_none());
    let s = parse("*STEP\n*STATIC\n*END STEP\n").unwrap().step.unwrap();
    assert!(!s.nlgeom);
    assert!(!s.fixed_increments);
    assert_eq!((s.increments.initial, s.increments.period), (1., 1.));

    let s = parse("*STEP\n*STATIC, DIRECT\n*END STEP\n")
        .unwrap()
        .step
        .unwrap();
    assert!(s.fixed_increments);
    fails(
        "*STEP\n*STATIC, DIRECT\n0.3, 1.\n*END STEP\n",
        &["period to be a multiple"],
    );
    let s = parse("*STEP\n*STATIC, DIRECT, DIRECT\n*END STEP\n");
    assert!(s.is_err());

    for (p, on) in [
        ("", false),
        (", NLGEOM", true),
        (", NLGEOM=yes", true),
        (", NLGEOM=NO", false),
    ] {
        let deck = format!(
            "*STEP, NAME=Pull, INC=50{p}\nsubtitle\n*STATIC\n0.1, 2., 1e-4, 0.5\n*END STEP\n"
        );
        let s = parse(&deck).unwrap().step.unwrap();
        assert_eq!((s.name.as_str(), s.nlgeom), ("PULL", on), "{p}");
        assert_eq!(
            s.increments,
            Increments {
                initial: 0.1,
                period: 2.,
                min: 1e-4,
                max: 0.5
            }
        );
    }

    fails("*STEP, NLGEOM=MAYBE\n", &["NLGEOM=MAYBE"]);
    fails("*STEP\n*STATIC\n", &["<input>:1:", "no *END STEP"]);
    fails("*STEP\n*END STEP\n", &["no analysis procedure"]);
    fails("*STEP\n*STEP\n", &["no *END STEP"]);
    fails("*STEP, PERTURBATION\n", &["PERTURBATION"]);
    fails("*STEP\n*STATIC, RIKS\n", &["RIKS"]);
    fails("*STEP\n*STATIC\n2., 1.\n", &["longer than the step"]);
    fails("*STEP\n*STATIC\n-1.\n", &["negative"]);
    let one = "*STEP\n*STATIC\n*END STEP\n";
    fails(&format!("{one}{one}"), &["only one step"]);
    fails(&format!("{one}*BOUNDARY\n"), &["after *END STEP"]);
    fails("*STEP\n*NODE\n", &["not allowed inside"]);
    fails("*STATIC\n", &["only allowed inside"]);
}

#[test]
fn cload() {
    let m = parse(&step("*NSET, NSET=S\n2, 3\n*CLOAD\nS, 1, 10.\n8, 3, -5.")).unwrap();
    assert_eq!(
        m.step.unwrap().point_loads,
        [(1, 0, 10.), (2, 0, 10.), (7, 2, -5.)]
    );
    // repeated loads add up, as separate loads written by CAE have to
    let m = parse(&step("*CLOAD, OP=NEW\n1, 1, 10.\n*CLOAD, OP=NEW\n1, 1, 1.")).unwrap();
    assert_eq!(m.step.unwrap().point_loads, [(0, 0, 11.)]);
    assert!(m.warnings.iter().any(|w| w.contains("*CLOAD")));

    fails(
        &step("*CLOAD\n1, 4, 1."),
        &["<input>:15:", "degree of freedom 4"],
    );
    fails(&step("*CLOAD, FOLLOWER\n1, 1, 1."), &["FOLLOWER"]);
    fails(&step("*CLOAD\nTOP, 1, 1."), &["node set 'TOP'"]);
    cube_fails("*CLOAD\n1, 1, 1.\n", &["only allowed inside"]);
}

#[test]
fn dload_gravity() {
    let deck = |t: &str| step(&format!("*DLOAD\n{t}, GRAV, 10., 0., -3., 4."));
    for target in ["ALL", "1", ""] {
        let g = parse(&deck(target)).unwrap().step.unwrap().gravity;
        assert_eq!(g[0].elements, [0], "'{target}'");
        assert_eq!(g[0].acceleration, [0., -6., 8.]); // direction is normalised
    }
    fails(&deck("X"), &["<input>:15:", "element set 'X'"]);
    fails(&step("*DLOAD\nALL, GRAV, 10."), &["direction"]);
    fails(&step("*DLOAD\nALL, P1, 10."), &["'P1' is not supported"]);
}

#[test]
fn mohr_coulomb() {
    use prisma::materials::MohrCoulombParameters;
    use prisma::model::Plasticity;
    let mat = |s: &str| format!("*MATERIAL, NAME=M\n*ELASTIC\n1., 0.3\n{s}\n");
    let soil = MohrCoulombParameters {
        cohesion: 10.,
        friction_angle: 30.,
        dilation_angle: 5.,
    };
    let m = parse(&mat(
        "*MOHR COULOMB\n30., 5.\n*Mohr Coulomb Hardening\n10., 0.",
    ))
    .unwrap();
    let expected = Some(Plasticity::MohrCoulomb(soil));
    assert_eq!(m.materials["M"].plasticity, expected);
    assert!(m.warnings[0].contains("potential"));

    let mc = |s: &str| mat(&format!("*MOHR COULOMB\n{s}"));
    fails(&mc("90., 5."), &["<input>:5:", "friction angle"]);
    fails(&mc("30., 31."), &["dilation angle"]);
    fails(&mc("30., -1."), &["dilation angle"]);
    fails(&mc("30., 5., 20."), &["at most 2"]); // temperature
    fails(&mc("30.\n*PLASTIC\n1."), &["already has a plastic"]);
    fails(
        &mat("*MOHR COULOMB, ECCENTRICITY=0.2\n30."),
        &["ECCENTRICITY"],
    );
    let c = |s: &str| mc(&format!("0.\n*MOHR COULOMB HARDENING\n{s}"));
    fails(&c("-1."), &["<input>:7:", "must not be negative"]);
    fails(&c("0."), &["must be positive"]);
    fails(&c("1., 0.1"), &["must be zero"]);
    fails(&c("1., 0.\n2., 0.1"), &["hardening is not supported"]);
    fails(
        &c("1.\n*MOHR COULOMB HARDENING\n1."),
        &["already has a cohesion"],
    );
    fails(
        &mat("*MOHR COULOMB HARDENING\n1."),
        &["must follow *MOHR COULOMB"],
    );

    // the solver is chosen by the material
    cube("*STEP, UNSYMM=YES\n*STATIC\n*END STEP\n");
    cube_fails("*STEP, UNSYMM=MAYBE\n*STATIC\n*END STEP\n", &["UNSYMM"]);
}

#[test]
fn porous_metal_plasticity() {
    use prisma::materials::GtnParameters;
    use prisma::model::Plasticity;
    let mat = |s: &str| format!("*MATERIAL, NAME=M\n*ELASTIC\n1., 0.3\n{s}\n");
    let voids = |s: &str| parse(&mat(s)).unwrap().materials["M"].voids;
    let porous = |s: &str| mat(&format!("*POROUS METAL PLASTICITY\n{s}"));

    // the order of *PLASTIC does not matter
    let all = "*POROUS METAL PLASTICITY, RELATIVE DENSITY=0.75\n1.5, 1., 2.25\n\
               *VOID NUCLEATION\n0.3, 0.1, 0.04\n*POROUS FAILURE CRITERIA\n0.4, 0.3\n";
    let expected = GtnParameters {
        initial_porosity: 0.25,
        coalescence: Some((0.3, 0.4)),
        ..Default::default()
    };
    for text in [
        format!("{all}*PLASTIC\n2., 0."),
        format!("*PLASTIC\n2., 0.\n{all}"),
    ] {
        let m = parse(&mat(&text)).unwrap();
        assert_eq!(m.materials["M"].voids, Some(expected));
        let curve = Plasticity::Mises(vec![(2., 0.)]);
        assert_eq!(m.materials["M"].plasticity, Some(curve));
        assert!(m.warnings.iter().any(|w| w.contains("Abaqus/Explicit")));
    }
    // neither voids at the start nor nucleation nor coalescence without the options
    let v = voids("*POROUS METAL PLASTICITY\n1., 1., 1.").unwrap();
    assert_eq!((v.initial_porosity, v.nucleated_porosity), (0., 0.));
    assert_eq!(v.coalescence, None);
    assert_eq!(voids("*PLASTIC\n2., 0."), None);

    fails(&porous("0., 1., 1."), &["<input>:5:", "must be positive"]);
    fails(&porous("1., 1., 1.1"), &["q3"]);
    fails(&porous("1., 1., 1., 20."), &["at most 3"]); // temperature
    fails(
        &mat("*POROUS METAL PLASTICITY, RELATIVE DENSITY=1.1\n1., 1., 1."),
        &["<input>:4:", "RELATIVE DENSITY"],
    );
    fails(
        &porous("1., 1., 1.\n*POROUS METAL PLASTICITY\n1., 1., 1."),
        &["already has a porous"],
    );
    for (option, line) in [
        ("*VOID NUCLEATION", "0.3, 0.1, 0.04"),
        ("*VOID NUCLEATION", "0.183115, 0.119, 0.0"),
        ("*POROUS FAILURE CRITERIA", "0.25, 0.15"),
    ] {
        let one = format!("{option}\n{line}");
        fails(&mat(&one), &["must follow *POROUS METAL PLASTICITY"]);
        let twice = porous(&format!("1., 1., 1.\n{one}\n{one}"));
        fails(&twice, &["<input>:8:", "already has"]);
    }
    let after = |s: &str| porous(&format!("1.5, 1., 2.25\n{s}"));
    let m = parse(&after("*VOID NUCLEATION\n0.183115, 0.119, 0.0")).unwrap();
    let v = m.materials["M"].voids.unwrap();
    assert_eq!(v.nucleated_porosity, 0.0);
    assert_eq!(v.nucleation_strain, 0.183115);
    assert_eq!(v.nucleation_deviation, 0.119);
    fails(&after("*VOID NUCLEATION\n0.3, 0.1, -0.01"), &["volume"]);
    fails(&after("*VOID NUCLEATION\n0.3, 0.1"), &["volume"]);
    fails(&after("*VOID NUCLEATION\n0.3, 0., 0.04"), &["deviation"]);
    fails(&after("*VOID NUCLEATION\n0.3, 0.1, 1."), &["volume"]);
    // critical porosity first
    fails(
        &after("*POROUS FAILURE CRITERIA\n0.15, 0.25"),
        &["<input>:7:", "must be smaller"],
    );
    fails(&after("*POROUS FAILURE CRITERIA\n0.9, 0.7"), &["0.6667"]);
}

#[test]
fn hardening_soil() {
    use prisma::materials::HardeningSoilParameters;
    let mat = |s: &str| format!("*MATERIAL, NAME=M\n*HARDENING SOIL{s}\n");
    // blank fields take the usual values, which are not zero
    let m = parse(&mat("\n10., 20., 5., 15e3\n100.")).unwrap();
    let usual = HardeningSoilParameters::new(10., 20., 5., 15e3);
    let law = |soil, ocr| Some(Law::HardeningSoil { soil, ocr });
    assert_eq!(m.materials["M"].law, law(usual, 1.));
    assert!(m.warnings[0].contains("extension"));
    // and a zero is a zero
    let m = parse(&mat(
        ", OCR=1.5\n1., 30., 0., 20e3, 18e3, 70e3, 0., 0.\n150., 0.55, 0.8",
    ))
    .unwrap();
    let soil = HardeningSoilParameters {
        cohesion: 1.,
        friction_angle: 30.,
        dilation_angle: 0.,
        e50: 20e3,
        eoed: 18e3,
        eur: 70e3,
        poisson_ur: 0.,
        power: 0.,
        reference_pressure: 150.,
        k0_nc: 0.55,
        failure_ratio: 0.8,
    };
    assert_eq!(m.materials["M"].law, law(soil, 1.5));

    fails(&mat("\n10., 20., 5., 15e3"), &["two data lines"]);
    fails(
        &mat("\n10., 20., 5., 15e3\n,"),
        &["<input>:4:", "reference pressure"],
    );
    fails(
        &mat("\n10., 20., 25., 15e3\n100."),
        &["<input>:3:", "dilation_angle"],
    );
    fails(
        &mat("\n10., 20., 5., 15e3, , 15e3\n100."),
        &["eur must be larger"],
    );
    fails(&mat(", OCR=0.5\n10., 20., 5., 15e3\n100."), &["OCR=0.5"]);
    fails(&mat(", POP=5.\n10., 20., 5., 15e3\n100."), &["POP"]);
    fails(
        &mat("\n10., 20., 5., 15e3\n100.\n*ELASTIC\n1., 0.3"),
        &["already has an elastic"],
    );
    fails(
        "*HARDENING SOIL\n10., 20., 5., 15e3\n100.\n",
        &["must follow a *MATERIAL"],
    );
}

/// The step that may follow a geostatic one.
const STATIC: &str = "*STEP\n*STATIC\n*END STEP\n";

#[test]
fn initial_conditions() {
    use prisma::model::StressField::{Layered, Uniform};
    let read = |s: &str| {
        let deck = format!("*INITIAL CONDITIONS, TYPE=STRESS{s}\n*STEP\n*GEOSTATIC\n*END STEP\n");
        cube(&(deck + STATIC)).initial_stress
    };
    let s = read(", GEOSTATIC\nALL, -180., -10., 0., 0., 0.5\n1, -1., 0., -1., 0., 0.4, 0.6");
    let layered = |vertical, lateral| Layered { vertical, lateral };
    assert_eq!(s[0].elements, [0]);
    assert_eq!(s[0].stress, layered([(-180., -10.), (0., 0.)], [0.5; 2]));
    assert_eq!(s[1].stress, layered([(-1., 0.); 2], [0.4, 0.6]));
    // the height is z in 3-D and y in 2-D, where the second ratio is for z
    let field = layered([(-180., -10.), (0., 0.)], [0.5, 0.4]);
    assert_eq!(field.at([1., 2., -5.], 3), [-45., -36., -90., 0., 0., 0.]);
    assert_eq!(field.at([1., -5., 0.], 2), [-45., -90., -36., 0., 0., 0.]);
    // Abaqus has 13 before 23
    let s = read("\nALL, 1., 2., 3., 4., 5., 6.");
    assert_eq!(s[0].stress, Uniform([1., 2., 3., 4., 6., 5.]));

    cube_fails(
        "*INITIAL CONDITIONS, TYPE=VELOCITY\nALL, 1.\n",
        &["TYPE=VELOCITY"],
    );
    cube_fails(
        "*INITIAL CONDITIONS, TYPE=STRESS\n",
        &["data line is missing"],
    );
    let geostatic = |s: &str| format!("*INITIAL CONDITIONS, TYPE=STRESS, GEOSTATIC\n{s}\n");
    cube_fails(
        &geostatic("ALL, 1., 0., 2., 1."),
        &["<input>:13:", "lateral"],
    );
    cube_fails(&geostatic("ALL, 1., 0., 2., 0., 0.5"), &["same height"]);
    cube_fails(&geostatic("X, 1., 0., 2., 1., 0.5"), &["element set 'X'"]);
}

#[test]
fn geostatic_step() {
    let two = |first: &str, second: &str| {
        format!(
            "{CUBE}*BOUNDARY\n1, 1, 3\n*STEP\n*GEOSTATIC\n{first}\n*END STEP\n\
             *STEP\n*STATIC\n0.5, 1.\n{second}\n*END STEP\n"
        )
    };
    let read = |first: &str, second: &str| {
        let m = parse(&two(first, second)).unwrap();
        (m.geostatic.unwrap(), m.step.unwrap(), m.constraints)
    };
    // loads stay, are replaced, or removed
    let first =
        "*CLOAD\n5, 3, -1.\n6, 3, -1.\n*DLOAD\nALL, GRAV, 10., 0., 0., -1.\n*BOUNDARY\n2, 3";
    let (g, s, constraints) = read(
        first,
        "*CLOAD\n6, 3, -5.\n7, 1, 2.\n*BOUNDARY\n2, 3, 3, -0.1",
    );
    assert_eq!(g.point_loads, [(4, 2, -1.), (5, 2, -1.)]);
    assert_eq!(g.fixed, [(0, 0), (0, 1), (0, 2), (1, 2)]);
    assert_eq!(s.point_loads, [(4, 2, -1.), (5, 2, -5.), (6, 0, 2.)]);
    assert_eq!((g.gravity.len(), &s.gravity), (1, &g.gravity));
    assert_eq!(constraints[3], (1, 2, -0.1));
    assert_eq!(s.increments.count(), 2);

    let (_, s, _) = read(
        first,
        "*CLOAD, OP=NEW\n7, 1, 2.\n*DLOAD\n1, GRAV, 20., 0., 0., -1.",
    );
    assert_eq!(s.point_loads, [(6, 0, 2.)]);
    assert_eq!(s.gravity.len(), 1);
    assert_eq!(s.gravity[0].acceleration, [0., 0., -20.]);
    let (g, s, _) = read(first, "*DLOAD, OP=NEW");
    assert_eq!((g.gravity.len(), s.gravity.len()), (1, 0));

    fails(
        &two("*BOUNDARY\n2, 3, 3, 0.1", ""),
        &["only zero displacements"],
    );
    fails(
        &two("", "*BOUNDARY, OP=NEW\n1, 1, 3"),
        &["OP=NEW is not supported"],
    );
    fails(&two("*STATIC", ""), &["already has a procedure"]);
    fails(&two("", "*GEOSTATIC"), &["already has a procedure"]);
    let geostatic = "*STEP\n*GEOSTATIC\n*END STEP\n";
    fails(geostatic, &["*STATIC must follow"]);
    fails(&format!("{geostatic}{geostatic}"), &["only the first step"]);
    fails(&format!("{STATIC}{geostatic}"), &["only one step"]);
    fails(&format!("{geostatic}*NODE\n"), &["after *END STEP"]);
    fails("*STEP\n*GEOSTATIC, UTOL=1.\n", &["UTOL"]);
    // geometric nonlinearity stays on
    let m = parse(&format!("*STEP, NLGEOM\n*GEOSTATIC\n*END STEP\n{STATIC}")).unwrap();
    assert!(m.step.unwrap().nlgeom);
}

const AMPLITUDES: &str = "*AMPLITUDE, NAME=UP\n0., 0., 0.25, 1., 0.5, 0., 1., -1.\n2., 3.\n\
     *AMPLITUDE, NAME=TURN, DEFINITION=PERIODIC, TIME=STEP TIME\n2, 3., 0.1, 0.5\n1., 2., -3., 4.\n";

#[test]
fn amplitudes() {
    let deck = format!(
        "*NODE\n1, 0., 0., 0.\n2, 1., 0., 0.\n{AMPLITUDES}*BOUNDARY\n1, 1, 3\n*STEP\n*STATIC\n0.1, 1.\n\
         *BOUNDARY, AMPLITUDE=UP\n2, 1, 1, 0.5\n2, 2, 2, 0.\n*BOUNDARY\n2, 3, 3, 2.\n\
         *BOUNDARY, AMPLITUDE=TURN\n1, 2, 2, 4.\n*END STEP\n"
    );
    let m = parse(&deck).unwrap();
    let up = &m.amplitudes["UP"];
    for (t, a) in [
        (-1.0, 0.0),
        (0.0, 0.0),
        (0.125, 0.5),
        (0.25, 1.0),
        (0.75, -0.5),
        (1.5, 1.0),
        (9.0, 3.0),
    ] {
        assert!((up.at(t) - a).abs() < 1e-15, "{t}");
    }
    let turn = &m.amplitudes["TURN"];
    assert_eq!(turn.at(0.0), 0.5); // before its start
    let w = 3.0 * (0.7 - 0.1f64);
    let a = 0.5 + w.cos() + 2.0 * w.sin() - 3.0 * (2.0 * w).cos() + 4.0 * (2.0 * w).sin();
    assert!((turn.at(0.7) - a).abs() < 1e-14);
    // zero stays zero, so it needs no amplitude
    let of: Vec<_> = m
        .constraint_amplitudes
        .iter()
        .map(|(k, a)| (*k, a.as_str()))
        .collect();
    assert_eq!(of, [((0, 1), "TURN"), ((1, 0), "UP")]);
    // the writer gives the same back
    let again = parse(&prisma::io::abaqus::to_text(&m).unwrap()).unwrap();
    assert_eq!(again.amplitudes, m.amplitudes);
    assert_eq!(again.constraint_amplitudes, m.constraint_amplitudes);
    assert_eq!(again.constraints, m.constraints);

    for (from, to, part) in [
        ("0.25, 1., 0.5", "0.25, 1., 0.25", "increasing times"),
        ("2., 3.\n*AMP", "2.\n*AMP", "pairs of numbers"),
        ("2, 3., 0.1", "3, 3., 0.1", "3 terms are announced"),
        ("=PERIODIC", "=MODULATED", "DEFINITION=MODULATED"),
        ("=STEP TIME", "=TOTAL TIME", "TIME=TOTAL TIME"),
        ("NAME=TURN", "NAME=UP", "defined twice"),
        (
            "2, 1, 1, 0.5\n",
            "2, 1, 1, 0.5\n2, 1, 1, 0.6\n",
            "prescribed twice",
        ),
        (
            "*BOUNDARY\n2, 3",
            "*BOUNDARY\n2, 1, 1, 0.5\n2, 3",
            "prescribed twice",
        ),
        (
            "*BOUNDARY, AMPLITUDE=UP",
            "*BOUNDARY, AMPLITUDE=X",
            "AMPLITUDE=X is not defined",
        ),
    ] {
        assert!(deck.contains(from), "{from}");
        let e = parse(&deck.replacen(from, to, 1)).unwrap_err().to_string();
        assert!(e.contains(part), "{part}: {e}");
    }
}

#[test]
fn element_print_validates_set_position_and_variables() {
    let m = parse(&step("*el print, elset=all\ns11, mises\nS11")).unwrap();
    assert_eq!(m.point_output["ALL"], ["S11", "MISES"]);
    fails(&step("*EL PRINT, ELSET=UNKNOWN\nS"), &["UNKNOWN"]);
    fails(&step("*EL PRINT, ELSET=ALL\nBAD"), &["BAD"]);
    fails(
        &step("*EL PRINT, ELSET=ALL, POSITION=CENTROIDAL\nS"),
        &["integration point"],
    );
}

#[test]
fn node_print_merges_components_and_validates_the_step() {
    let deck = |lines: &str| format!("*NSET, NSET=END\n1,2\n*STEP\n*STATIC\n{lines}\n*END STEP\n");
    let model = cube(&deck(
        "*NODE PRINT, NSET=END\nU2,RF3\n*NODE PRINT, NSET=END\nU\nRF3",
    ));
    let vars: Vec<_> = model.node_output["END"]
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(vars, ["U1", "U2", "U3", "RF3"]);
    cube_fails(&deck("*NODE PRINT, NSET=END\nU4"), &["U4"]);
    cube_fails(&deck("*NODE PRINT, NSET=BAD\nALL"), &["BAD"]);
    cube_fails(
        &deck("*NODE PRINT, NSET=END\nU").replace("*STATIC", "*DYNAMIC"),
        &["*STATIC"],
    );
}
