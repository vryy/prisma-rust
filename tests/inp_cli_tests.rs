//! The `prisma` program: arguments, result file, exit codes.

mod common;

use common::TestFolder;
use std::path::Path;
use std::process::{Command, Output};

const DECK: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/decks/cantilever.inp");
const DYNAMICS_DECK: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/decks/dynamics.inp");

/// Empty folder for one test.
fn folder(name: &str) -> TestFolder {
    TestFolder::new(&format!("cli/{name}"))
}

fn prisma(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_prisma"))
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap()
}
#[track_caller]
fn succeeds(dir: &Path, args: &[&str]) -> String {
    let o = prisma(dir, args);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(o.status.success(), "{args:?}: {err}");
    String::from_utf8(o.stdout).unwrap()
}
#[track_caller]
fn fails(dir: &Path, args: &[&str], code: i32, part: &str) {
    let o = prisma(dir, args);
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(code), "{args:?}: {err}");
    assert!(err.contains(part), "{args:?}: {err}");
}

/// Files below `dir`, with `/` as separator.
fn files(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        let name = p.file_name().unwrap().to_str().unwrap().to_string();
        match p.is_dir() {
            true => out.extend(files(&p).iter().map(|f| format!("{name}/{f}"))),
            false => out.push(name),
        }
    }
    out.sort();
    out
}

/// Writing VTK files is slow, so pass `--vtk` only to runs whose files are checked, with few
/// increments.
fn latest_vtk(dir: &Path, prefix: &str) -> String {
    let name = files(dir)
        .into_iter()
        .filter(|name| name.starts_with(&format!("{prefix}_")) && name.ends_with(".vtk"))
        .max()
        .unwrap_or_else(|| panic!("no VTK frame for {prefix}"));
    std::fs::read_to_string(dir.join(name)).unwrap()
}

/// Largest |u_i| that the program prints.
fn max_u(stdout: &str) -> f64 {
    let s = stdout.split("max |u_i| = ").nth(1).expect(stdout);
    s.split(',').next().unwrap().parse().unwrap()
}

#[test]
fn output_name() {
    let dir = folder("output_name");
    succeeds(&dir, &["--i", DECK, "--cpu"]);
    assert!(files(&dir).is_empty());
    for args in [
        &["--i", DECK, "--vtk", "--cpu"][..], // named after the input
        &["--o", "xxx", "--i", DECK, "--vtk", "--cpu"],
        &["--input", DECK, "--output", "y.VTK", "--vtk", "--cpu"],
        &["-i", DECK, "-o", "short", "--vtk", "--cpu"],
        &["--i", DECK, "--o", "run.1", "--vtk", "--cpu"],
        &["--i", DECK, "--o", "new/sub/z", "--vtk", "--cpu"], // creates folders
        &["--i", DECK, "--o", "new", "--vtk", "--cpu"],       // an existing folder
        &["--i", DECK, "--o", "other/", "--vtk", "--cpu"],
    ] {
        succeeds(&dir, args);
    }
    let mut expected = [
        "cantilever.vtk.series",
        "cantilever_000.vtk",
        "new/cantilever.vtk.series",
        "new/cantilever_000.vtk",
        "new/sub/z.vtk.series",
        "new/sub/z_000.vtk",
        "other/cantilever.vtk.series",
        "other/cantilever_000.vtk",
        "run.1.vtk.series",
        "run.1_000.vtk",
        "short.vtk.series",
        "short_000.vtk",
        "xxx.vtk.series",
        "xxx_000.vtk",
        "y.vtk.series",
        "y_000.vtk",
    ];
    expected.sort_unstable();
    assert_eq!(files(&dir), expected);
    let vtk = std::fs::read_to_string(dir.join("xxx_000.vtk")).unwrap();
    let series = std::fs::read_to_string(dir.join("xxx.vtk.series")).unwrap();
    assert!(series.contains("\"time\": 1.0"));
    for part in [
        "POINTS 99",
        "VECTORS displacement double",
        "stress 6 40",
        "von_mises 1 40",
    ] {
        assert!(vtk.contains(part), "{part}");
    }
}

#[test]
fn cpu_and_default_device_agree() {
    let dir = folder("devices");
    // CalculiX: tip deflection 3.94373e-3
    let cpu = succeeds(&dir, &["--i", DECK, "--o", "cpu", "--cpu"]);
    assert!(cpu.contains("CPU [F64]"), "{cpu}");
    assert!((max_u(&cpu) / 3.94373e-3 - 1.0).abs() < 1e-5);
    // the GPU if there is one; f32 only has a few digits
    let default = succeeds(&dir, &["--i", DECK, "--o", "default"]);
    assert!(
        (max_u(&default) / max_u(&cpu) - 1.0).abs() < 1e-3,
        "{default}"
    );
}

#[test]
fn node_print_reaction_totals_write_csv() {
    let dir = folder("reaction_csv");
    let input = std::fs::read_to_string(DECK).unwrap();
    let deck = input
        .replace(
            "1.0, 1.0\n*CLOAD",
            "1.0, 1.0\n*NODE PRINT, NSET=ROOT, TOTALS=YES\nRF\n*CLOAD",
        )
        .replace(
            "*STEP, NAME=LOAD",
            "*NSET, NSET=ROOT\n1000\n*NODE\n1000, 0., 0., 0.\n*STEP, NAME=LOAD",
        )
        .replace("*DLOAD\nBEAM, GRAV, 9.81, 0.0, 0.0, -1.0\n", "");
    assert_ne!(deck, input);
    std::fs::write(dir.join("reaction.inp"), deck).unwrap();
    let output = succeeds(
        &dir,
        &["--i", "reaction.inp", "--o", "reaction.vtk", "--cpu"],
    );
    assert!(output.contains("reaction CSV: reaction.csv"), "{output}");
    let csv = std::fs::read_to_string(dir.join("reaction.csv")).unwrap();
    let mut lines = csv.lines();
    assert_eq!(lines.next(), Some("time,ROOT_RF1,ROOT_RF2,ROOT_RF3"));
    let row: Vec<f64> = lines
        .next()
        .unwrap()
        .split(',')
        .map(|value| value.parse().unwrap())
        .collect();
    assert_eq!(row.len(), 4);
    assert!((row[0] - 1.0).abs() < 1e-12);
    assert!((row[3] - 9000.0).abs() < 1e-6, "{row:?}");
    assert!(lines.next().is_none());
}

#[test]
fn falls_back_to_the_cpu_without_a_gpu() {
    let dir = folder("no_gpu");
    let o = Command::new(env!("CARGO_BIN_EXE_prisma"))
        .args(["--i", DECK, "--o", "a"])
        .env("WGPU_ADAPTER_NAME", "no such adapter")
        .env("WGPU_BACKEND", "noop") // not available
        .current_dir(&dir)
        .output()
        .unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(
        out.contains("no GPU adapter") && out.contains("CPU [F64]"),
        "{out}"
    );
}

#[test]
fn nonlinear_deck_runs_in_increments() {
    let dir = folder("nlgeom");
    let deck = std::fs::read_to_string(DECK).unwrap();
    let deck = deck
        .replace("210.0E9, 0.3", "1000., 0.3")
        .replace("7850.0", "0.05")
        .replace("-1000.0", "-0.2")
        .replace("NLGEOM=NO", "NLGEOM")
        .replace("1.0, 1.0\n", "0.1, 1.0\n");
    std::fs::write(dir.join("a.inp"), &deck).unwrap();
    let out = succeeds(&dir, &["--i", "a.inp", "--o", "xxx", "--vtk", "--cpu"]);
    assert!(out.contains(" 10/10 "), "{out}");
    assert!((max_u(&out) / 6.53796 - 1.0).abs() < 1e-5, "{out}"); // CalculiX

    // far too much load for one increment: an error, not a result
    let hard = deck
        .replace("0.1, 1.0\n", "1.0, 1.0\n")
        .replace("-0.2\n", "-5000.\n");
    std::fs::write(dir.join("b.inp"), hard).unwrap();
    fails(&dir, &["--i", "b.inp", "--cpu"], 1, "increment 1 of 1");
    let fixed = deck
        .replace("*STATIC\n", "*STATIC, DIRECT\n")
        .replace("0.1, 1.0\n", "1.0, 1.0\n")
        .replace("-0.2\n", "-5000.\n");
    std::fs::write(dir.join("c.inp"), fixed).unwrap();
    fails(
        &dir,
        &["--i", "c.inp", "--cpu"],
        1,
        "fixed increment 1 of 1",
    );
    assert_eq!(
        files(&dir),
        [
            "a.inp",
            "b.inp",
            "c.inp",
            "xxx.vtk.series",
            "xxx_000.vtk",
            "xxx_001.vtk",
            "xxx_002.vtk",
            "xxx_003.vtk",
            "xxx_004.vtk",
            "xxx_005.vtk",
            "xxx_006.vtk",
            "xxx_007.vtk",
            "xxx_008.vtk",
            "xxx_009.vtk",
        ]
    );
}

#[test]
fn dynamic_decks_run_in_the_cli() {
    let dir = folder("dynamics");
    let implicit = succeeds(
        &dir,
        &["--i", DYNAMICS_DECK, "--o", "implicit", "--vtk", "--cpu"],
    );
    for summary in [
        "solver summary",
        "Newton iterations",
        "PCG iterations",
        "SA-AMG: ",
        "Abaqus applies them at once",
        "memory footprint",
        "rollback snapshot",
    ] {
        assert!(implicit.contains(summary), "{implicit}");
    }
    let accepted = implicit
        .split("accepted time steps: ")
        .nth(1)
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .parse::<usize>()
        .unwrap();
    let frames = files(&dir)
        .iter()
        .filter(|name| name.starts_with("implicit_") && name.ends_with(".vtk"))
        .count();
    assert_eq!(frames, accepted);
    let vtk = latest_vtk(&dir, "implicit");
    assert!(vtk.contains("velocity 3 8"));
    assert!(vtk.contains("acceleration 3 8"));

    let explicit_deck = std::fs::read_to_string(DYNAMICS_DECK)
        .unwrap()
        .replace("*DYNAMIC\n", "*DYNAMIC, EXPLICIT\n")
        .replace("0.0001, 0.001, 0.000001, 0.0002", ", 0.001");
    std::fs::write(dir.join("explicit.inp"), explicit_deck).unwrap();
    let explicit = succeeds(&dir, &["--i", "explicit.inp", "--o", "explicit"]);
    assert!(explicit.contains("solver summary"), "{explicit}");
    assert!(explicit.contains("accepted time steps"), "{explicit}");
    assert!(explicit.contains("memory footprint"), "{explicit}");
    assert!(
        explicit.contains("CPU [F64] (dynamics assembly)"),
        "{explicit}"
    );
}

#[test]
fn wrong_arguments() {
    let dir = folder("arguments");
    fails(&dir, &[], 2, "no input file");
    fails(&dir, &["--o", "x"], 2, "no input file");
    fails(&dir, &["--i"], 2, "--i needs a value");
    fails(&dir, &["--i", "--o", "x"], 2, "--i needs a value");
    fails(&dir, &["--i", DECK, "--i", DECK], 2, "given twice");
    fails(&dir, &["--i", DECK, "extra"], 2, "unknown argument 'extra'");
    assert!(succeeds(&dir, &["--help"]).contains("Usage: prisma --i"));
    assert!(succeeds(&dir, &["--help"]).contains("--vtk"));
    assert_eq!(
        succeeds(&dir, &["-V"]).trim(),
        concat!("prisma ", env!("CARGO_PKG_VERSION"))
    );
    assert!(files(&dir).is_empty());
}

#[test]
fn errors_leave_no_output_behind() {
    let dir = folder("errors");
    fails(
        &dir,
        &["--i", "missing.inp", "--o", "x", "--vtk"],
        1,
        "missing.inp",
    );
    std::fs::write(dir.join("bad.inp"), "*NODE\n1, zero\n").unwrap();
    fails(
        &dir,
        &["--i", "bad.inp", "--o", "x", "--vtk"],
        1,
        "bad.inp:2:",
    );
    // the output folder would have to be created below a file
    fails(
        &dir,
        &["--i", DECK, "--o", "bad.inp/x", "--vtk", "--cpu"],
        1,
        "cannot write",
    );
    assert_eq!(files(&dir), ["bad.inp"]);
}

fn solve_rows(out: &str) -> impl Iterator<Item = Vec<&str>> {
    out.lines()
        .skip_while(|line| {
            line.split_whitespace().nth(1) != Some("time")
                || !line.trim_start().starts_with("increment ")
        })
        .skip(1)
        .map(|line| line.split_whitespace().collect::<Vec<_>>())
        .take_while(|row| row.first().is_some_and(|value| value.contains('/')))
}

/// Bends far in a single increment, which full Newton steps cannot do.
#[test]
fn large_bending_uses_the_line_search() {
    use std::fmt::Write;
    let dir = folder("line_search");
    let deck = |initial: f64| {
        let (nx, id) = (10, |i: usize, j: usize, k: usize| 1 + i + 11 * (j + 2 * k));
        let mut d = String::from("*NODE\n");
        for (j, k) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            for i in 0..=nx {
                writeln!(d, "{}, {i}., {j}., {k}.", id(i, j, k)).unwrap();
            }
        }
        d += "*ELEMENT, TYPE=C3D8I, ELSET=ALL\n";
        for i in 0..nx {
            let face = |k| [id(i, 0, k), id(i + 1, 0, k), id(i + 1, 1, k), id(i, 1, k)];
            let nodes = [face(0), face(1)]
                .concat()
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>();
            writeln!(d, "{}, {}", i + 1, nodes.join(", ")).unwrap();
        }
        d += "*NSET, NSET=ROOT\n1, 12, 23, 34\n*NSET, NSET=TIP\n11, 22, 33, 44\n";
        d += "*MATERIAL, NAME=M\n*HYPERELASTIC, NEO HOOKE\n192.3, 0.0024\n";
        d += "*SOLID SECTION, ELSET=ALL, MATERIAL=M\n*STEP, NLGEOM=YES\n*STATIC\n";
        writeln!(
            d,
            "{initial}, 1.\n*BOUNDARY\nROOT, ENCASTRE\n*CLOAD\nTIP, 3, -1.\n*END STEP"
        )
        .unwrap();
        d
    };
    let run = |initial: f64| {
        std::fs::write(dir.join("a.inp"), deck(initial)).unwrap();
        succeeds(&dir, &["--i", "a.inp", "--cpu"])
    };
    let (one, many) = (run(1.0), run(0.05));
    assert!(one.contains("LS = substeps using line search"), "{one}");
    assert!(!one.contains("solve   :"), "{one}");
    assert!(
        solve_rows(&one).any(|row| row[5] == "1" && row[6].parse::<f64>().unwrap() <= 1.0),
        "{one}"
    );
    assert!(max_u(&one) > 5.0, "{one}");
    assert!(
        (max_u(&one) / max_u(&many) - 1.0).abs() < 1e-5,
        "{one}{many}"
    );
}

/// The program must carry the plastic strain from one increment to the next, on
/// every device, and the result must be that of the last increment.
#[test]
fn plastic_deck_keeps_its_history() {
    let dir = folder("plastic");
    // one element pulled to 2 % strain, free sideways
    let deck = |plastic: &str, time: &str| {
        format!(
            "*NODE\n1,0,0,0\n2,1,0,0\n3,1,1,0\n4,0,1,0\n5,0,0,1\n6,1,0,1\n7,1,1,1\n8,0,1,1\n\
             *ELEMENT, TYPE=C3D8R, ELSET=ALL\n1, 1,2,3,4,5,6,7,8\n\
             *MATERIAL, NAME=M\n*ELASTIC\n200000., 0.3\n{plastic}\
             *SOLID SECTION, ELSET=ALL, MATERIAL=M\n\
             *BOUNDARY\n1, 1, 3\n2, 2, 3\n3, 3\n4, 1\n4, 3\n5, 1, 2\n6, 2\n8, 1\n\
             *STEP\n*STATIC\n{time}\n*BOUNDARY\n2, 1, 1, 0.02\n3, 1, 1, 0.02\n6, 1, 1, 0.02\n\
             7, 1, 1, 0.02\n*END STEP\n"
        )
    };
    let mises = |out: &str| -> f64 {
        let s = out
            .split("von Mises (element average) = ")
            .nth(1)
            .expect(out);
        s.lines().next().unwrap().parse().unwrap()
    };
    let table = "*PLASTIC\n250., 0.\n350., 0.1\n";
    // stress for the rate factor r: r (250 + 1000 p) = E (0.02 - p)
    let sigma = |r: f64| {
        let p = (200e3 * 0.02 - 250.0 * r) / (200e3 + 1000.0 * r);
        r * (250.0 + 1000.0 * p)
    };
    let rate = "*PLASTIC, HARDENING=JOHNSON COOK\n250., 1000., 1.\n\
                *RATE DEPENDENT, TYPE=JOHNSON COOK\n0.05, 1.\n";
    for (name, deck, expected) in [
        ("table", deck(table, "0.1, 1."), sigma(1.0)),
        ("slow", deck(rate, "0.1, 1."), sigma(1.0)), // below the reference rate
        (
            "fast",
            deck(rate, "1e-6, 1e-5"),
            sigma(1.0 + 0.05 * 2000f64.ln()),
        ),
    ] {
        std::fs::write(dir.join("a.inp"), deck).unwrap();
        for args in [
            &["--i", "a.inp", "--vtk", "--cpu"][..],
            &["--i", "a.inp", "--vtk"],
        ] {
            let out = succeeds(&dir, args);
            assert!((mises(&out) / expected - 1.0).abs() < 1e-3, "{name}: {out}");
            assert!(out.contains("max equivalent plastic strain"), "{out}");
            let vtk = latest_vtk(&dir, "a");
            assert!(!vtk.contains("porosity"));
            // the history in the file is that of the last increment too
            let state = vtk.split("h8r_").nth(2).unwrap().lines().nth(1).unwrap();
            assert!(
                state.split(' ').any(|v| v.parse::<f64>().unwrap() > 0.015),
                "{state}"
            );
        }
    }
}

/// The deck written by the example `strip_footing --cells 4 --e`, with the result of the
/// example. An increment that is too large must be halved without changing much.
#[test]
fn strip_footing() {
    let deck = include_str!("../examples/decks/strip_footing.inp");
    let dir = folder("strip_footing");
    std::fs::write(dir.join("a.inp"), deck).unwrap();
    // vertical force on the footing after the last increment, kN
    let force = |out: &str| -> f64 {
        let line = solve_rows(out).last().expect(out);
        line.last().unwrap().parse().unwrap()
    };
    for args in [&["--i", "a.inp", "--cpu"][..], &["--i", "a.inp"]] {
        let out = succeeds(&dir, args);
        assert!(out.contains(" 60/60 "), "{out}");
        assert!((force(&out) / -153.11 - 1.0).abs() < 1e-3, "{out}");
    }

    // the example with --updated-lagrangian
    let finite = deck.replace("NLGEOM=NO", "NLGEOM=YES");
    std::fs::write(dir.join("d.inp"), finite).unwrap();
    for args in [&["--i", "d.inp", "--cpu"][..], &["--i", "d.inp"]] {
        let out = succeeds(&dir, args);
        assert!((force(&out) / -158.69 - 1.0).abs() < 1e-3, "{out}");
    }

    let i = deck.find("*STATIC").unwrap();
    let j = i + deck[i..].find("*BOUNDARY").unwrap();
    let coarse = format!("{}*STATIC\n0.1, 1.\n{}", &deck[..i], &deck[j..]);
    let coarse = coarse.replace("\n20.0, 10.0\n", "\n20.0, 20.0\n");
    std::fs::write(dir.join("b.inp"), &coarse).unwrap();
    let out = succeeds(&dir, &["--i", "b.inp", "--cpu"]);
    assert!(
        solve_rows(&out).any(|row| row[8] != "0" && row[9] != "1"),
        "{out}"
    );
    assert!((force(&out) / -154.0 - 1.0).abs() < 2e-3, "{out}");

    // no smaller increment allowed
    let coarse = coarse.replace("\n0.1, 1.\n", "\n0.1, 1., 0.1\n");
    std::fs::write(dir.join("c.inp"), coarse).unwrap();
    fails(&dir, &["--i", "c.inp", "--cpu"], 1, "minimum increment");
}

/// The decks written by the example `necking --e`, with the results of the example. The
/// first is the bar with voids, which breaks at the end.
#[test]
fn necking() {
    let dir = folder("necking");
    let force = |out: &str, increment: &str| -> f64 {
        let start = format!("{increment}/");
        let line = solve_rows(out)
            .find(|row| row[0].starts_with(&start))
            .expect(out);
        line.last().unwrap().parse().unwrap()
    };
    let gtn = include_str!("../examples/decks/necking_gtn.inp");
    let mises = include_str!("../examples/decks/necking.inp");
    let johnson_cook = include_str!("../examples/decks/necking_johnson_cook.inp");
    for (deck, expected) in [
        (gtn, [("40", 77.136e3), ("60", 62.983e3), ("70", 0.912e3)]),
        (
            mises,
            [("40", 77.227e3), ("60", 68.999e3), ("100", 22.498e3)],
        ),
        (
            johnson_cook,
            [("40", 130.306e3), ("60", 111.20e3), ("100", 26.761e3)],
        ),
    ] {
        std::fs::write(dir.join("a.inp"), deck).unwrap();
        for args in [&["--i", "a.inp", "--cpu"][..], &["--i", "a.inp"]] {
            let out = succeeds(&dir, args);
            for (increment, expected) in expected {
                let f = force(&out, increment);
                let passed = match expected < 1e3 {
                    // The bar is broken: small rests of the force. On the way there it is
                    // unstable, and the round-off in f32 changes them, between 1 and 6 %
                    // of the largest force.
                    true if out.contains("[F32]") => f > 0.0 && f < 0.1 * force(&out, "40"),
                    true => (f / expected - 1.0).abs() < 0.1,
                    false => (f / expected - 1.0).abs() < 1e-3,
                };
                assert!(passed, "{increment}: {f}\n{out}");
            }
            assert_eq!(out.contains("max porosity"), deck == gtn, "{out}");
        }
    }
    // the porosity is in the result: the first two increments are enough to see that
    let step = "0.01428571428571, 1.0, 1.428571428571e-5, 0.01428571428571";
    assert!(gtn.contains(step) && gtn.contains("END, 2, 2, 4.9"));
    let short = gtn
        .replace(step, "0.5, 1.0")
        .replace("END, 2, 2, 4.9", "END, 2, 2, 0.14");
    std::fs::write(dir.join("c.inp"), short).unwrap();
    succeeds(&dir, &["--i", "c.inp", "--vtk"]);
    assert!(latest_vtk(&dir, "c").contains("porosity"));
    // voids without hardening curve
    let i = gtn.find("** yield stress").unwrap();
    let j = gtn.find("** q1").unwrap();
    std::fs::write(dir.join("b.inp"), format!("{}{}", &gtn[..i], &gtn[j..])).unwrap();
    fails(
        &dir,
        &["--i", "b.inp", "--cpu"],
        1,
        "needs isotropic hardening",
    );
}

/// Vertical force on the footing after the last increment, kN.
fn footing_force(out: &str) -> f64 {
    let line = solve_rows(out).last().expect(out);
    line.last().unwrap().parse().unwrap()
}

/// The deck written by the example `strip_footing --hardening-soil --cells 4 --e`, up to a tenth of
/// the settlement, with the result of the example.
#[test]
fn strip_footing_on_hardening_soil() {
    let deck = include_str!("../examples/decks/strip_footing_hardening_soil.inp");
    let short = deck
        .replace("FOOTING, 2, 2, -0.2\n", "FOOTING, 2, 2, -0.02\n")
        .replace("\n0.01, 1.0", "\n0.1, 1.0")
        .replace(", 0.01\n", ", 0.1\n");
    let dir = folder("strip_footing_hardening_soil");
    std::fs::write(dir.join("a.inp"), &short).unwrap();
    for args in [
        &["--i", "a.inp", "--vtk", "--cpu"][..],
        &["--i", "a.inp", "--vtk"],
    ] {
        let out = succeeds(&dir, args);
        assert!(out.contains(" 10/10 "), "{out}");
        assert!(!out.contains("balanced in"), "{out}");
        assert!((footing_force(&out) / -72.4115 - 1.0).abs() < 1e-3, "{out}");
        let vtk = latest_vtk(&dir, "a");
        for field in [
            "plastic_shear_strain",
            "preconsolidation_pressure",
            "reaction_force",
        ] {
            assert!(vtk.contains(field), "{field}");
        }
    }

    // the example with --updated-lagrangian, half the settlement in ten increments
    let large = short.replace("NLGEOM=NO", "NLGEOM=YES");
    let large = large.replace("FOOTING, 2, 2, -0.02\n", "FOOTING, 2, 2, -0.1\n");
    std::fs::write(dir.join("c.inp"), large).unwrap();
    for args in [&["--i", "c.inp", "--cpu"][..], &["--i", "c.inp"]] {
        let out = succeeds(&dir, args);
        assert!(
            (footing_force(&out) / -177.1751 - 1.0).abs() < 1e-3,
            "{out}"
        );
    }

    // A tenth more stress than the loads hold: the ground moves until they balance, and the
    // footing starts from there
    let loose = short.replace("SOIL, -20.0, -8.0, -20.0,", "SOIL, -22.0, -8.0, -22.0,");
    std::fs::write(dir.join("b.inp"), loose).unwrap();
    for args in [&["--i", "b.inp", "--cpu"][..], &["--i", "b.inp"]] {
        let out = succeeds(&dir, args);
        assert!(out.contains("balanced in"), "{out}");
        // more pressure in the past makes it a little stiffer
        let ratio = footing_force(&out) / -72.4115;
        assert!(ratio > 1.0 && ratio < 1.1, "{out}");
    }
}

/// Loads of a geostatic step act first and stay, so in linear elasticity the end is that of
/// one step with all of them.
#[test]
fn geostatic_loads_stay() {
    let mesh = "*NODE\n1, 0., 0.\n2, 1., 0.\n3, 1., 1.\n4, 0., 1.\n\
                *ELEMENT, TYPE=CPE4, ELSET=E\n1, 1, 2, 3, 4\n\
                *SOLID SECTION, ELSET=E, MATERIAL=M\n*MATERIAL, NAME=M\n*ELASTIC\n100., 0.3\n\
                *BOUNDARY\n1, 1, 2\n2, 2\n";
    let one = "*STEP\n*STATIC\n*CLOAD\n3, 2, -1.\n4, 2, -1.\n3, 1, 0.5\n*END STEP\n";
    let two = "*STEP\n*GEOSTATIC\n*CLOAD\n3, 2, -1.\n4, 2, -1.\n*END STEP\n\
               *STEP\n*STATIC\n0.25, 1.\n*CLOAD\n3, 1, 0.5\n*END STEP\n";
    let dir = folder("geostatic");
    let [a, b] = [("a.inp", one), ("b.inp", two)].map(|(name, steps)| {
        std::fs::write(dir.join(name), format!("{mesh}{steps}")).unwrap();
        max_u(&succeeds(&dir, &["--i", name, "--cpu"]))
    });
    assert!((a / b - 1.0).abs() < 1e-6, "{a} {b}");
    succeeds(&dir, &["--i", "b.inp", "--vtk", "--cpu"]);
    let frames = files(&dir)
        .iter()
        .filter(|name| name.starts_with("b_") && name.ends_with(".vtk"))
        .count();
    assert_eq!(frames, 5);
}

/// The values are those of `examples/shell` for the same meshes.
#[test]
fn shells() {
    let dir = folder("shells");
    let deck = |name: &str| {
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/decks/");
        std::fs::read_to_string(format!("{folder}{name}.inp")).unwrap()
    };
    std::fs::write(dir.join("roof.inp"), deck("scordelis_lo_roof")).unwrap();
    // one linear step, with 100 times the loads of the linear problem
    let hemisphere = deck("hemisphere_kirchhoff_love");
    let linear = hemisphere.replace("NLGEOM=YES", "NLGEOM=NO");
    assert_ne!(linear, hemisphere);
    let linear = linear.replace("*STATIC\n0.05, 1.", "*STATIC\n1., 1.");
    std::fs::write(dir.join("hemisphere.inp"), linear).unwrap();

    for device in [&["--cpu"][..], &["--vtk"]] {
        let run = |name: &str| succeeds(&dir, &[&["--i", name], device].concat());
        let u = max_u(&run("roof.inp"));
        assert!((u / 0.299159 - 1.0).abs() < 1e-4, "{u}");
        let u = max_u(&run("hemisphere.inp"));
        assert!((u / 9.34315 - 1.0).abs() < 1e-4, "{u}");
    }
    let vtk = latest_vtk(&dir, "roof");
    for part in ["POINTS 289", "stress_top 6 256", "von_mises 1 256"] {
        assert!(vtk.contains(part), "{part}");
    }
    let vtk = latest_vtk(&dir, "hemisphere");
    for part in ["POINTS", "VECTORS displacement double", "stress_bottom 6"] {
        assert!(vtk.contains(part), "{part}");
    }
}

/// A layer of elastic soil that is loaded at once and drained at the top, against Terzaghi's
/// solution. `*AMPLITUDE`, `*SOILS`, `*PERMEABILITY` and pore pressure without another program.
#[test]
fn consolidation_of_a_layer() {
    let dir = folder("consolidation");
    let n = 10; // elements over the height of 1 m
    let mut nodes = String::new();
    let mut elements = String::new();
    // rows of three and two nodes
    for j in 0..=2 * n {
        let y = j as f64 / (2 * n) as f64;
        for i in (0..3).filter(|i| j % 2 == 0 || i % 2 == 0) {
            nodes += &format!("{}, {:?}, {y:?}\n", 10 * j + i + 1, 0.05 * i as f64);
        }
    }
    for e in 0..n {
        let a = 20 * e + 1;
        let c = [a, a + 2, a + 22, a + 20, a + 1, a + 12, a + 21, a + 10];
        elements += &format!("{}, {}\n", e + 1, c.map(|n| n.to_string()).join(", "));
    }
    // E, nu, k / gamma = 1e-3, so that c_v = 1e-3 E_oed; the load is 1 kPa on 0.1 m
    let (young, poisson) = (1000.0, 0.25);
    let oedometric = young * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
    let top = 20 * n + 1;
    for factor in [0.05, 0.3] {
        let time = factor / (1e-3 * oedometric);
        let deck = format!(
            "*NODE\n{nodes}*ELEMENT, TYPE=CPE8P, ELSET=SOIL\n{elements}\
             *NSET, NSET=LEFT, GENERATE\n1, {top}, 10\n*NSET, NSET=RIGHT, GENERATE\n3, {0}, 10\n\
             *NSET, NSET=TOP, GENERATE\n{top}, {0}\n\
             *SOLID SECTION, ELSET=SOIL, MATERIAL=M\n*MATERIAL, NAME=M\n\
             *ELASTIC\n{young:?}, {poisson:?}\n*PERMEABILITY, SPECIFIC=10.\n0.01,\n\
             *AMPLITUDE, NAME=ONCE\n0., 1.\n\
             *BOUNDARY\nLEFT, 1\nRIGHT, 1\n1, 2\n2, 2\n3, 2\nTOP, 8\n\
             *STEP\n*SOILS, CONSOLIDATION\n{1:?}, {time:?}\n*CLOAD, AMPLITUDE=ONCE\n\
             {top}, 2, {2:?}\n{3}, 2, {4:?}\n{0}, 2, {2:?}\n*END STEP\n",
            top + 2,
            time / 100.0,
            -0.1 / 6.0,
            top + 1,
            -0.4 / 6.0,
        );
        std::fs::write(dir.join("layer.inp"), deck).unwrap();
        let out = succeeds(&dir, &["--i", "layer.inp", "--o", "layer", "--cpu"]);
        let settlement = max_u(&out) * oedometric;
        let series = (0..200).map(|m| {
            let m = std::f64::consts::PI * (m as f64 + 0.5);
            2.0 / (m * m) * (-m * m * factor).exp()
        });
        let exact = 1.0 - series.sum::<f64>();
        assert!(
            (settlement / exact - 1.0).abs() < 0.02,
            "{settlement} {exact}"
        );
    }
}
