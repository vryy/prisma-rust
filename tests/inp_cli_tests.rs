//! The `prisma` program: arguments, result file, exit codes.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const DECK: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/decks/cantilever.inp");
const DYNAMICS_DECK: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/decks/dynamics.inp");

/// Empty folder for one test.
fn folder(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("cli")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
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
    assert_eq!(files(&dir), ["cantilever.node.csv"]);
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
        "cantilever.node.csv",
        "cantilever.vtk.series",
        "cantilever_000.vtk",
        "new/cantilever.node.csv",
        "new/cantilever.vtk.series",
        "new/cantilever_000.vtk",
        "new/sub/z.node.csv",
        "new/sub/z.vtk.series",
        "new/sub/z_000.vtk",
        "other/cantilever.node.csv",
        "other/cantilever.vtk.series",
        "other/cantilever_000.vtk",
        "run.1.node.csv",
        "run.1.vtk.series",
        "run.1_000.vtk",
        "short.node.csv",
        "short.vtk.series",
        "short_000.vtk",
        "xxx.node.csv",
        "xxx.vtk.series",
        "xxx_000.vtk",
        "y.node.csv",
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
    let cpu = succeeds(&dir, &["--i", DECK, "--o", "cpu", "--vtk", "--cpu"]);
    assert!(cpu.contains("CPU [F64]"), "{cpu}");
    assert!((max_u(&cpu) / 3.94373e-3 - 1.0).abs() < 1e-5);
    // the GPU if there is one; f32 only has a few digits
    let default = succeeds(&dir, &["--i", DECK, "--o", "default", "--vtk"]);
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
        .args(["--i", DECK, "--o", "a", "--vtk"])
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
    // Adaptive cuts accepted some substeps before the failure. The fixed
    // step accepted none, so it did not create a nodal file.
    let partial = std::fs::read_to_string(dir.join("b.node.csv")).unwrap();
    let times: Vec<f64> = partial
        .lines()
        .skip(1)
        .map(|line| line.split(',').next().unwrap().parse().unwrap())
        .collect();
    assert!(!times.is_empty() && times.iter().all(|&t| t > 0. && t < 1.));
    assert_eq!(
        files(&dir),
        [
            "a.inp",
            "b.inp",
            "b.node.csv",
            "c.inp",
            "xxx.node.csv",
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
    let explicit = succeeds(&dir, &["--i", "explicit.inp", "--o", "explicit", "--vtk"]);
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
    for args in [
        &["--i", "a.inp", "--vtk", "--cpu"][..],
        &["--i", "a.inp", "--vtk"],
    ] {
        let out = succeeds(&dir, args);
        assert!(out.contains(" 60/60 "), "{out}");
        assert!((force(&out) / -153.11 - 1.0).abs() < 1e-3, "{out}");
    }
    let vtk = latest_vtk(&dir, "a");
    assert!(vtk.contains("reaction_force"));

    // the example with --updated-lagrangian
    let finite = deck.replace("NLGEOM=NO", "NLGEOM=YES");
    std::fs::write(dir.join("d.inp"), finite).unwrap();
    for args in [
        &["--i", "d.inp", "--vtk", "--cpu"][..],
        &["--i", "d.inp", "--vtk"],
    ] {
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
        for args in [
            &["--i", "a.inp", "--vtk", "--cpu"][..],
            &["--i", "a.inp", "--vtk"],
        ] {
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
        let vtk = latest_vtk(&dir, "a");
        assert_eq!(vtk.contains("porosity"), deck == gtn);
    }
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
        for field in ["plastic_shear_strain", "preconsolidation_pressure"] {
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

    for device in [&["--cpu"][..], &[]] {
        let run = |name: &str| succeeds(&dir, &[&["--i", name, "--vtk"], device].concat());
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

#[test]
fn point_stress_is_unaveraged_and_filtered() {
    let dir = folder("point_stress");
    let deck = std::fs::read_to_string(DECK)
        .unwrap()
        .replace("*STEP,", "*ELSET, ELSET=PROBE\n1\n*STEP,")
        .replace(
            "*END STEP",
            "*EL PRINT, ELSET=PROBE, POSITION=INTEGRATION POINTS\nS11, MISES\n*END STEP",
        );
    std::fs::write(dir.join("probe.inp"), deck).unwrap();
    succeeds(&dir, &["--cpu", "--i", "probe.inp", "--o", "out"]);
    let csv = std::fs::read_to_string(dir.join("out.ip.csv")).unwrap();
    let rows: Vec<_> = csv.lines().skip(1).collect();
    assert_eq!(rows.len(), 16);
    let mut values = Vec::new();
    for (q, pair) in rows.chunks_exact(2).enumerate() {
        for (row, var) in pair.iter().zip(["S11", "MISES"]) {
            let value = row
                .strip_prefix(&format!("1,PROBE,1,{},{var},", q + 1))
                .unwrap()
                .split(',')
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap();
            assert!(value.is_finite());
            if var == "S11" {
                values.push(value);
            }
        }
    }
    assert!(values.iter().any(|v| (v - values[0]).abs() > 1.0));
}

#[test]
fn all_point_terms_and_coordinates() {
    let dir = folder("all_points");
    let deck = "*NODE
1,2,4,6
2,4,4,6
3,4,8,6
4,2,8,6
5,2,4,12
6,4,4,12
7,4,8,12
8,2,8,12
*ELEMENT, TYPE=C3D8, ELSET=BAR
91,1,2,3,4,5,6,7,8
*MATERIAL, NAME=M
*ELASTIC
200000., 0.3
*PLASTIC
250., 0.
350., 0.1
*SOLID SECTION, ELSET=BAR, MATERIAL=M
*BOUNDARY
1,1,3
2,2,3
3,3
4,1
4,3
5,1,2
6,2
8,1
*STEP
*STATIC
1.,1.
*BOUNDARY
2,1,1,0.04
3,1,1,0.04
6,1,1,0.04
7,1,1,0.04
*EL PRINT, ELSET=BAR
ALL
*END STEP
";
    std::fs::write(dir.join("bar.inp"), deck).unwrap();
    succeeds(&dir, &["--cpu", "--i", "bar.inp"]);
    let csv = std::fs::read_to_string(dir.join("bar.ip.csv")).unwrap();
    let mut lines = csv.lines();
    assert_eq!(
        lines.next(),
        Some("time,elset,element,ip,variable,value,x,y,z,xi,eta,zeta")
    );
    let mut points = std::collections::BTreeMap::new();
    for row in lines {
        let c: Vec<_> = row.split(',').collect();
        assert_eq!(&c[..3], &["1", "BAR", "91"]);
        let number = |i: usize| c[i].parse::<f64>().unwrap();
        for i in 0..3 {
            let local = number(9 + i);
            assert!((local.abs() - 1. / 3f64.sqrt()).abs() < 1e-12);
            assert!((number(6 + i) - (i + 1) as f64 * (3. + local)).abs() < 1e-12);
        }
        let terms = points
            .entry(c[3])
            .or_insert_with(std::collections::BTreeMap::new);
        assert!(terms.insert(c[4], number(5)).is_none());
    }
    assert_eq!(points.len(), 8);
    for terms in points.values() {
        assert_eq!(terms.len(), 20);
        assert!((terms["E11"] - 0.02).abs() < 1e-10);
        assert!((terms["MISES"] - terms["S11"]).abs() < 1e-5);
        assert!((terms["EQUIVALENT_PLASTIC_STRAIN"] - (4000. - 250.) / 201000.).abs() < 1e-8);
    }
}

#[test]
fn el_print_option_matches_and_extends_deck_requests() {
    let dir = folder("el_print_option");
    let deck = std::fs::read_to_string(DECK).unwrap();
    let print = |vars: &str| {
        deck.replace(
            "*END STEP",
            &format!("*EL PRINT, ELSET=BEAM\n{vars}\n*END STEP"),
        )
    };
    std::fs::write(dir.join("all.inp"), print("ALL")).unwrap();
    std::fs::write(dir.join("some.inp"), print("S11")).unwrap();
    succeeds(&dir, &["--cpu", "--i", "all.inp"]);
    succeeds(
        &dir,
        &["--cpu", "--i", DECK, "--el-print", "beam", "--o", "cli"],
    );
    let csv = |file: &str| std::fs::read_to_string(dir.join(file)).unwrap();
    assert_eq!(csv("all.ip.csv"), csv("cli.ip.csv"));
    succeeds(
        &dir,
        &[
            "--cpu",
            "--i",
            "some.inp",
            "--el-print",
            "BEAM:s11,e11",
            "--el-print",
            "beam:mises",
        ],
    );
    let selected = csv("some.ip.csv");
    let expected: Vec<_> = csv("cli.ip.csv")
        .lines()
        .filter(|row| {
            matches!(
                row.split(',').nth(4),
                Some("variable" | "S11" | "E11" | "MISES")
            )
        })
        .map(str::to_owned)
        .collect();
    assert_eq!(selected.lines().collect::<Vec<_>>(), expected);
    fails(&dir, &["--i", DECK, "--el-print"], 2, "needs a value");
    fails(&dir, &["--i", DECK, "--el-print", "UNKNOWN"], 1, "UNKNOWN");
    fails(&dir, &["--i", DECK, "--el-print", "BEAM:BAD"], 1, "BAD");
}

#[test]
fn node_print_matches_cli_and_totals() {
    let dir = folder("node_output");
    let base = std::fs::read_to_string(DECK)
        .unwrap()
        .replace("1.0, 1.0\n*CLOAD", "0.5, 1.0\n*CLOAD")
        .replace("*DLOAD\nBEAM, GRAV, 9.81, 0.0, 0.0, -1.0\n", "")
        .replace(
            "*NODE PRINT, NSET=TIP\nU",
            "*NODE PRINT, NSET=ROOT, TOTALS=YES\nRF",
        );
    let deck = base.replace(
        "*END STEP",
        "*NODE PRINT, NSET=TIP\nU3, RF3\n*NODE PRINT, NSET=ROOT, TOTALS=NO\nALL\n*END STEP",
    );
    std::fs::write(dir.join("deck.inp"), deck).unwrap();
    std::fs::write(dir.join("cli.inp"), base).unwrap();
    succeeds(
        &dir,
        &["--cpu", "--i", "deck.inp", "--node-print", "TIP:U3"],
    );
    succeeds(
        &dir,
        &[
            "--cpu",
            "--i",
            "cli.inp",
            "--node-print",
            "tip:u3,rf3",
            "--node-print",
            "ROOT",
        ],
    );
    let csv = |file: &str| std::fs::read_to_string(dir.join(file)).unwrap();
    let nodes = csv("deck.node.csv");
    assert_eq!(nodes, csv("cli.node.csv"));
    assert_eq!(
        nodes.lines().next(),
        Some("time,nset,node,variable,value,x,y,z")
    );
    let rows: Vec<_> = nodes
        .lines()
        .skip(1)
        .map(|row| row.split(',').collect::<Vec<_>>())
        .collect();
    assert_eq!(rows.len(), 2 * 9 * (6 + 2));
    for (i, total) in csv("deck.csv").lines().skip(1).enumerate() {
        let t = (i + 1) as f64 / 2.;
        let mut sum = 0.;
        let mut tip = false;
        for row in rows.iter().filter(|r| r[0].parse::<f64>().unwrap() == t) {
            let value = row[4].parse::<f64>().unwrap();
            match (row[1], row[3]) {
                ("ROOT", "RF3") => sum += value,
                ("ROOT", "U1" | "U2" | "U3") | ("TIP", "RF3") => assert_eq!(value, 0.),
                ("TIP", "U3") if row[2] == "11" => {
                    assert_eq!(&row[5..], &["10", "0", "0"]);
                    assert!(value < 0.);
                    tip = true;
                }
                _ => {}
            }
        }
        assert!(tip);
        assert!((sum - 9000. * t).abs() < 1e-6);
        assert!(
            (sum - total
                .split(',')
                .next_back()
                .unwrap()
                .parse::<f64>()
                .unwrap())
            .abs()
                < 1e-8
        );
    }
    fails(
        &dir,
        &["--i", "cli.inp", "--node-print"],
        2,
        "needs a value",
    );
    fails(
        &dir,
        &["--i", "cli.inp", "--node-print", "MISSING"],
        1,
        "MISSING",
    );
    fails(
        &dir,
        &["--i", "cli.inp", "--node-print", "TIP:UR1"],
        1,
        "UR1",
    );
}

#[test]
fn print_selectors_accept_labels_and_input_indices() {
    let dir = folder("print_indices");
    // Make the first node and element labels different from their positions.
    let deck = "*NODE
101,0,0
7,1,0
9,1,1
8,0,1
*ELEMENT,TYPE=CPE3,ELSET=PLATE
52,101,7,9
38,101,9,8
*MATERIAL, NAME=M
*ELASTIC
1000.,0.3
*SOLID SECTION, ELSET=PLATE, MATERIAL=M
1.
*BOUNDARY
101,1,2
8,1,2
*STEP
*STATIC
1.,1.
*CLOAD
9,1,1.
*END STEP
";
    std::fs::write(dir.join("plate.inp"), deck).unwrap();
    succeeds(
        &dir,
        &[
            "--cpu",
            "--i",
            "plate.inp",
            "--node-print",
            "@0:RF1",
            "--node-print",
            "7-9:U1",
            "--el-print",
            "52:MISES",
            "--el-print",
            "@1:S11",
        ],
    );
    let nodes = std::fs::read_to_string(dir.join("plate.node.csv")).unwrap();
    assert_eq!(nodes.lines().count(), 5);
    for row in ["1,@0,101,RF1,", "1,7-9,7,U1,", "1,7-9,8,U1,", "1,7-9,9,U1,"] {
        assert!(nodes.contains(row), "{nodes}");
    }
    let points = std::fs::read_to_string(dir.join("plate.ip.csv")).unwrap();
    assert_eq!(points.lines().count(), 3);
    assert!(points.contains("1,52,52,1,MISES,"));
    assert!(points.contains("1,@1,38,1,S11,"));
    succeeds(
        &dir,
        &[
            "--cpu",
            "--i",
            "plate.inp",
            "--node-print",
            "101,9,9:U2",
            "--el-print",
            "@0-1:S22",
        ],
    );
    let nodes = std::fs::read_to_string(dir.join("plate.node.csv")).unwrap();
    assert_eq!(nodes.lines().count(), 3);
    assert!(nodes.contains("1,\"101,9,9\",101,U2,"));
    assert!(nodes.contains("1,\"101,9,9\",9,U2,"));
    for (flag, value, message) in [
        ("--node-print", "@4", "node index 4"),
        ("--node-print", "7,42", "node label 42"),
        ("--el-print", "@2", "element index 2"),
        ("--el-print", "1", "element label 1"),
        ("--el-print", "@1-0", "invalid element selector"),
    ] {
        fails(&dir, &["--i", "plate.inp", flag, value], 1, message);
    }
}
