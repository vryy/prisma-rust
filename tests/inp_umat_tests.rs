//! User subroutines UMAT: interface, comparison with the laws of this crate, errors.
//!
//! Needs a Fortran compiler. Without one the tests pass and say so, unless the environment
//! variable `PRISMA_REQUIRE_FORTRAN` is set.

use prisma::io::abaqus;
use prisma::materials::{Umat, UserLibrary, UserMaterial, umat};
use prisma::*;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;

const ROOT: &str = env!("CARGO_MANIFEST_DIR");

fn file(name: &str) -> PathBuf {
    Path::new(ROOT).join(name)
}
fn fortran() -> bool {
    let fc = std::env::var("FC").unwrap_or("gfortran".into());
    let found = Command::new(fc).arg("--version").output().is_ok();
    assert!(
        found || std::env::var_os("PRISMA_REQUIRE_FORTRAN").is_none(),
        "no Fortran compiler"
    );
    if !found {
        println!("no Fortran compiler, UMAT not tested");
    }
    found
}
fn library(name: &str) -> Arc<UserLibrary> {
    Arc::new(UserLibrary::open(file(name)).unwrap())
}

/// Empty folder for one test.
fn folder(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("umat")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}
fn prisma(dir: &Path, deck: &str, args: &[&str]) -> Output {
    std::fs::write(dir.join("job.inp"), deck).unwrap();
    Command::new(env!("CARGO_BIN_EXE_prisma"))
        .args(["--i", "job.inp", "--o", "job"])
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap()
}
#[track_caller]
fn fails(dir: &Path, deck: &str, args: &[&str], part: &str) {
    let o = prisma(dir, deck, args);
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(err.contains(part), "{err}");
}
/// Output and reactions at the increments.
#[track_caller]
fn reactions(dir: &Path, deck: &str, args: &[&str]) -> (String, Vec<Vec<f64>>) {
    let o = prisma(dir, deck, args);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let csv = std::fs::read_to_string(dir.join("job.csv")).unwrap();
    let row = |l: &str| l.split(',').map(|v| v.parse().unwrap()).collect();
    (
        String::from_utf8(o.stdout).unwrap(),
        csv.lines().skip(1).map(row).collect(),
    )
}
#[track_caller]
fn close(a: &[Vec<f64>], b: &[Vec<f64>], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        let size = b[1..].iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tol * size, "{a:?} {b:?}");
        }
    }
}

/// The last frame of the VTK series.
fn latest_vtk(dir: &Path) -> String {
    let frame = (std::fs::read_dir(dir).unwrap())
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "vtk"))
        .max()
        .expect("no VTK file");
    std::fs::read_to_string(frame).unwrap()
}
/// Halved increments, from the table that the program prints.
fn cuts(out: &str) -> usize {
    let mut lines = out
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>());
    let head = lines.find(|l| {
        l.first() == Some(&"increment")
            && l.contains(&"cuts")
            && l.contains(&"min_dt")
            && !l.contains(&"=")
    });
    let column = head.expect(out).iter().position(|&c| c == "cuts").unwrap();
    (lines.filter(|l| l.first().is_some_and(|c| c.contains('/'))))
        .map(|l| l[column].parse::<usize>().unwrap())
        .sum()
}

const USER: &str = "*USER MATERIAL, CONSTANTS=4\n210000., 0.3, 250., 2000.\n*DEPVAR\n1\n";
const BUILT_IN: &str = "*ELASTIC\n210000., 0.3\n*PLASTIC\n250., 0.\n2250., 1.\n";

/// Distorted patch of four quadrilaterals, pulled and sheared, then given back.
fn plane_deck(ty: &str, material: &str) -> String {
    format!(
        "*NODE\n1, 2., 0.\n2, 3., 0.\n3, 4., 0.\n4, 2., 1.\n5, 3.2, 0.9\n6, 4., 1.\n7, 2., 2.\n\
         8, 3., 2.\n9, 4., 2.\n\
         *ELEMENT, TYPE={ty}, ELSET=ALL\n1, 1, 2, 5, 4\n2, 2, 3, 6, 5\n3, 4, 5, 8, 7\n\
         4, 5, 6, 9, 8\n*NSET, NSET=LOW\n1, 2, 3\n*NSET, NSET=TOP\n7, 8, 9\n\
         *SOLID SECTION, ELSET=ALL, MATERIAL=STEEL\n*MATERIAL, NAME=STEEL\n{material}\
         *BOUNDARY\nLOW, 1, 2\n*STEP\n*STATIC\n0.1, 1.\n*BOUNDARY\nTOP, 1, 1, 0.01\n\
         TOP, 2, 2, 0.02\n*NODE PRINT, NSET=TOP, TOTALS=YES\nRF\n*END STEP\n"
    )
}

#[test]
fn mises_as_built_in() {
    if !fortran() {
        return;
    }
    let dir = folder("mises");
    let source = file("examples/umat/mises.f");
    let args = ["--umat", source.to_str().unwrap()];
    let block = std::fs::read_to_string(file("examples/decks/umat_mises.inp")).unwrap();
    let own = "*USER MATERIAL, CONSTANTS=4\n210000., 0.3, 250., 2000.\n\
               ** equivalent plastic strain\n*DEPVAR\n1\n";
    assert!(block.contains(own));
    let mut decks = vec![(block.clone(), block.replace(own, BUILT_IN))];
    // UNSYMM: GMRES instead of CG
    let unsymm = block.replace("CONSTANTS=4", "CONSTANTS=4, UNSYMM");
    decks.push((unsymm, decks[0].1.clone()));
    for ty in ["C3D8, BBAR", "C3D8R", "C3D8I"] {
        let with = |d: &str| {
            let d = d.replace("TYPE=C3D8", &format!("TYPE={ty}"));
            match ty {
                // incompatible modes find no solution later, whatever the law
                "C3D8I" => d
                    .replace("2, 2, 0.3", "2, 2, 0.1")
                    .replace("3, 3, -0.2", "3, 3, -0.07"),
                _ => d,
            }
        };
        decks.push((with(&decks[0].0), with(&decks[0].1)));
    }
    for ty in ["CPE4", "CPE4I", "CAX4", "CAX4, BBAR"] {
        let with = |material: &str| {
            let d = plane_deck(ty, material);
            match ty {
                "CPE4I" => d
                    .replace("1, 1, 0.01", "1, 1, 0.002")
                    .replace("2, 2, 0.02", "2, 2, 0.004"),
                _ => d,
            }
        };
        decks.push((with(USER), with(BUILT_IN)));
    }
    for (user, built_in) in decks {
        let (out, a) = reactions(&dir, &user, &args);
        assert!(out.contains("mises.f"), "{out}");
        assert_eq!(out.contains("GMRES"), user.contains("UNSYMM"), "{out}");
        let (out, b) = reactions(&dir, &built_in, &["--cpu"]);
        assert!(!out.contains("plastic strain (element average) = 0.0000e0"));
        close(&a, &b, 1e-7);
    }
    // state variables and stress are in the result
    prisma(&dir, &block, &[&args[..], &["--vtk"]].concat());
    let vtk = latest_vtk(&dir);
    assert!(vtk.contains("SDV1 1 16"), "{vtk}");
}

#[test]
fn elastic_without_state() {
    if !fortran() {
        return;
    }
    let dir = folder("elastic");
    let source = file("examples/umat/elastic.f");
    let user = "*USER MATERIAL, CONSTANTS=2\n210000., 0.3\n";
    let args = ["--umat", source.to_str().unwrap()];
    for ty in ["CPE4", "CAX4"] {
        let (_, a) = reactions(&dir, &plane_deck(ty, user), &args);
        let (_, b) = reactions(
            &dir,
            &plane_deck(ty, "*ELASTIC\n210000., 0.3\n"),
            &["--cpu"],
        );
        close(&a, &b, 1e-12);
    }
}

/// A material point of the law in `tests/umat/arguments.f`.
fn point(dim: usize, unsymmetric: bool) -> (GlobalData, MaterialPoint, Umat) {
    let coords = vec![0.0; 8 * dim];
    let mut data = GlobalData::new(dim, dim, coords).unwrap();
    for (name, v) in [
        ("time_increment", vec![0.25]),
        (umat::INCREMENT, vec![0.5, 1.5, 3.0, 2.0]),
    ] {
        (data.register_field(FieldSpec::global(name, v.len()))).unwrap();
        data.field_mut(name).unwrap().data = v;
    }
    let material = UserMaterial {
        constants: vec![500.0, 7.0],
        num_state: 21,
        unsymmetric,
    };
    let law = Umat::new(library("tests/umat/arguments.f"), "Soil 1", material);
    let strain = match dim {
        2 => [1e-3, 2e-3, 3e-3, 4e-3, 0.0, 0.0],
        _ => [1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3],
    };
    let mp = MaterialPoint {
        elem: 4,
        qp: 2,
        strain,
        def_grad: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        stress: [0.0; 6],
        tangent: [[0.0; 6]; 6],
        state: vec![0.0; law.num_state()],
    };
    (data, mp, law)
}

#[test]
fn order_of_components() {
    if !fortran() {
        return;
    }
    // here xx, yy, zz, xy, yz, xz; the subroutine has 11, 22, 33, 12, 13, 23
    let abaqus = [1.0, 2.0, 3.0, 4.0, 6.0, 5.0];
    for (dim, n) in [(3, 6), (2, 4)] {
        for unsymmetric in [true, false] {
            let (data, mut mp, law) = point(dim, unsymmetric);
            law.cpu().unwrap().evaluate(&data, &mut mp);
            for i in 0..6 {
                let mut stress = 0.0;
                for j in 0..6 {
                    let given = |i: usize, j: usize| 10.0 * abaqus[i] + abaqus[j];
                    let (c, s) = match i < n && j < n {
                        false => (0.0, 0.0),
                        true => {
                            let d = if i == j { 500.0 } else { 0.0 };
                            let sym = 0.5 * (given(i, j) + given(j, i));
                            (
                                if unsymmetric { given(i, j) } else { sym } + d,
                                given(i, j) + d,
                            )
                        }
                    };
                    assert_eq!(mp.tangent[i][j], c, "{dim} {i} {j}");
                    stress += s * mp.strain[j];
                }
                assert!((mp.stress[i] - stress).abs() < 1e-12, "{dim} {i}");
            }
        }
    }
}

#[test]
fn arguments() {
    if !fortran() {
        return;
    }
    for (dim, nshr) in [(3, 3.0), (2, 1.0)] {
        let (data, mut mp, law) = point(dim, true);
        let law = law.cpu().unwrap();
        law.evaluate(&data, &mut mp);
        let expected = [
            3.0,
            nshr,
            3.0 + nshr,
            21.0,
            2.0,
            7.0, // sizes, last of PROPS
            0.5,
            1.5,
            0.25, // times
            0.0,
            0.0,
            0.0,
            1.0,
            5.0,
            3.0, // not described: origin, length, element, point
            3.0,
            2.0,
            3.0,
            1.0,
            1.0,
            0.0,
        ];
        assert_eq!(mp.state[15..], expected);
        // the next increment goes on from there
        let stress = mp.stress;
        mp.strain = mp.strain.map(|e| 3.0 * e);
        law.evaluate(&data, &mut mp);
        for (s, s1) in mp.stress.iter().zip(stress) {
            assert!((s - 3.0 * s1).abs() < 1e-12);
        }
        assert_eq!(mp.state[15 + 19], 2.0); // calls
        assert!((mp.state[15 + 20] - 4e-3).abs() < 1e-18); // STRAN(4)
    }
}

#[test]
fn element_information() {
    if !fortran() {
        return;
    }
    let text = "*NODE\n1, 0., 0.\n2, 2., 0.\n3, 2., 2.\n4, 0., 2.\n\
         *ELEMENT, TYPE=CPE4, ELSET=ALL\n70, 1, 2, 3, 4\n\
         *SOLID SECTION, ELSET=ALL, MATERIAL=\"Soil 1\"\n*MATERIAL, NAME=\"Soil 1\"\n\
         *DEPVAR\n21\n*USER MATERIAL, CONSTANTS=2\n500., 7.\n\
         *BOUNDARY\n1, 1, 2\n4, 1\n*STEP\n*STATIC\n0.5, 1.\n*END STEP\n";
    let mut model = abaqus::parse(text).unwrap();
    model.user_library = Some(library("tests/umat/arguments.f"));
    let mut a = model.build().unwrap();
    cpu::assemble(&mut a.data, &a.plugins).unwrap();
    let state = a.data.field("q4_umat_soil_1_state").unwrap();
    let g = 1.0 / 3f64.sqrt();
    for (q, s) in state.data.chunks(36).enumerate() {
        let s = &s[15..];
        assert!(((s[9] - 1.0).abs() - g).abs() < 1e-12 && ((s[10] - 1.0).abs() - g).abs() < 1e-12);
        assert!((s[12] - 2.0).abs() < 1e-12); // square root of the area
        assert_eq!((s[13], s[14], s[8]), (70.0, q as f64 + 1.0, 0.5));
    }
}

#[test]
fn utility_routines() {
    if !fortran() {
        return;
    }
    let (data, mut mp, _) = point(3, false);
    let material = |v| UserMaterial {
        constants: vec![v],
        num_state: 1,
        unsymmetric: false,
    };
    let law = Umat::new(library("tests/umat/utilities.f90"), "A", material(0.0));
    mp.state = vec![0.0; law.num_state()];
    law.cpu().unwrap().evaluate(&data, &mut mp);
    assert_eq!(mp.state[15], 0.0, "errors in the utility routines");

    // STDB_ABQERR(-3, ...) and XIT end the program
    let dir = folder("xit");
    let source = file("tests/umat/utilities.f90");
    let deck = plane_deck("CPE4", "*USER MATERIAL, CONSTANTS=1\n2.5\n*DEPVAR\n1\n");
    // the routine tests 3-D tensors whatever the element is
    let args = ["--umat", source.to_str().unwrap()];
    fails(&dir, &deck, &args, "element 1, value 2.500000E+00 in UMAT");
    fails(&dir, &deck, &args, "(XIT)");
}

#[test]
fn smaller_increments() {
    if !fortran() {
        return;
    }
    let dir = folder("cutback");
    let source = file("tests/umat/cutback.f");
    let args = ["--umat", source.to_str().unwrap()];
    let user = |limit| format!("*USER MATERIAL, CONSTANTS=3\n210000., 0.3, {limit}\n");
    let deck = plane_deck("CPE4", &user("7e-4")).replace("0.1, 1.\n", "0.1, 1., 1e-3\n");
    let (out, a) = reactions(&dir, &deck, &args);
    assert!(cuts(&out) > 0 && out.contains("PNEWDT"), "{out}");
    assert!(a.len() > 10);
    let (_, b) = reactions(
        &dir,
        &plane_deck("CPE4", "*ELASTIC\n210000., 0.3\n"),
        &["--cpu"],
    );
    close(&a[a.len() - 1..], &b[9..], 1e-10);
    // never small enough
    fails(
        &dir,
        &plane_deck("CPE4", &user("1e-9")),
        &args,
        "increment 1 of 10",
    );
}

#[test]
fn initial_stress() {
    if !fortran() {
        return;
    }
    // soil under its own weight, held by the initial stress from the start
    let text = "*NODE\n1, 0., 0.\n2, 1., 0.\n3, 1., 1.\n4, 0., 1.\n\
         *ELEMENT, TYPE=CPE4, ELSET=ALL\n1, 1, 2, 3, 4\n\
         *SOLID SECTION, ELSET=ALL, MATERIAL=SOIL\n*MATERIAL, NAME=SOIL\n\
         *USER MATERIAL, CONSTANTS=2\n1e4, 0.3\n*DENSITY\n2.\n\
         *INITIAL CONDITIONS, TYPE=STRESS, GEOSTATIC\nALL, 0., 1., -20., 0., 0.5\n\
         *BOUNDARY\n1, 1, 2\n2, 1, 2\n3, 1\n4, 1\n\
         *STEP\n*GEOSTATIC\n*DLOAD\nALL, GRAV, 10., 0., -1.\n*END STEP\n\
         *STEP\n*STATIC\n*END STEP\n";
    let dir = folder("initial_stress");
    let source = file("examples/umat/elastic.f");
    let o = prisma(&dir, text, &["--umat", source.to_str().unwrap(), "--vtk"]);
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let u = out.split("max |u_i| = ").nth(1).unwrap();
    assert!(
        u.split(',').next().unwrap().parse::<f64>().unwrap() < 1e-15,
        "{out}"
    );
    let vtk = latest_vtk(&dir);
    let stress = vtk.split("\nstress 6 1 double\n").nth(1).unwrap();
    let s: Vec<f64> = (stress.split_whitespace().take(3))
        .map(|v| v.parse().unwrap())
        .collect();
    for (s, e) in s.iter().zip([-5.0, -10.0, -5.0]) {
        assert!((s - e).abs() < 1e-9, "{s} {e}");
    }
}

#[test]
fn input_file() {
    let head = "*MATERIAL, NAME=A\n";
    let constants = "*USER MATERIAL, CONSTANTS=9, UNSYMM\n1, 2, , 4, 5, 6, 7, 8\n9\n";
    for text in [
        format!("{head}{constants}*DEPVAR\n3\n1, EPS, \"plastic strain\"\n"),
        format!("{head}*DEPVAR\n3\n{constants}"),
    ] {
        let mut m = abaqus::parse(&text).unwrap();
        let user = UserMaterial {
            constants: vec![1.0, 2.0, 0.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            num_state: 3,
            unsymmetric: true,
        };
        assert_eq!(m.materials["A"].user.as_ref(), Some(&user));
        // the writer gives the same back
        m.warnings.clear();
        let again = abaqus::parse(&abaqus::to_text(&m).unwrap()).unwrap();
        assert_eq!(again.materials, m.materials);
    }
    for (text, part) in [
        ("*USER MATERIAL\n1.\n", "CONSTANTS is required"),
        ("*USER MATERIAL, CONSTANTS=x\n1.\n", "whole number"),
        ("*USER MATERIAL, CONSTANTS=9\n1.\n", "needs 2 data line(s)"),
        (
            "*USER MATERIAL, CONSTANTS=1\n1.\n2.\n",
            "needs 1 data line(s)",
        ),
        ("*USER MATERIAL, CONSTANTS=1\n1., 2.\n", "more values"),
        (
            "*USER MATERIAL, CONSTANTS=1, TYPE=THERMAL\n1.\n",
            "MECHANICAL",
        ),
        (
            "*USER MATERIAL, CONSTANTS=1, HYBRID FORMULATION=TOTAL\n1.\n",
            "not supported",
        ),
        ("*DEPVAR\n3\n", "only supported with *USER MATERIAL"),
        ("*USER MATERIAL, CONSTANTS=0\n*DEPVAR\n0\n", "at least 1"),
        (
            "*USER MATERIAL, CONSTANTS=0\n*DEPVAR, DELETE=1\n1\n",
            "not supported",
        ),
    ] {
        let e = abaqus::parse(&format!("{head}{text}"))
            .unwrap_err()
            .to_string();
        assert!(e.contains(part), "{text}: {e}");
    }
}

#[test]
fn errors() {
    let dir = folder("errors");
    let deck = plane_deck("CPE4", USER);
    fails(&dir, &deck, &[], "--umat");
    let none = plane_deck("CPE4", BUILT_IN);
    fails(&dir, &none, &["--umat", "x.f"], "no *USER MATERIAL");
    fails(
        &dir,
        &deck,
        &["--umat", "missing.f"],
        "cannot read missing.f",
    );
    std::fs::write(dir.join("a.txt"), "").unwrap();
    fails(&dir, &deck, &["--umat", "a.txt"], "unknown ending");
    if !fortran() {
        return;
    }
    std::fs::write(dir.join("bad.f90"), "subroutine umat\n  x = = 1\nend\n").unwrap();
    fails(&dir, &deck, &["--umat", "bad.f90"], "bad.f90:2");
    std::fs::write(dir.join("other.f90"), "subroutine other\nend\n").unwrap();
    fails(&dir, &deck, &["--umat", "other.f90"], "no SUBROUTINE UMAT");
    if cfg!(target_os = "linux") {
        let text = "subroutine umat\n  call getvrm\nend\n";
        std::fs::write(dir.join("calls.f90"), text).unwrap();
        fails(&dir, &deck, &["--umat", "calls.f90"], "getvrm");
    }
    let source = file("examples/umat/mises.f");
    let args = ["--umat", source.to_str().unwrap()];
    let nlgeom = deck.replace("*STEP\n", "*STEP, NLGEOM=YES\n");
    fails(&dir, &nlgeom, &args, "small strain");
    fails(&dir, &plane_deck("CPS4", USER), &args, "plane stress");
    let both = plane_deck("CPE4", &format!("*ELASTIC\n1., 0.\n{USER}"));
    fails(&dir, &both, &args, "cannot be combined");
    let implicit = deck.replace("*STATIC\n0.1, 1.", "*DYNAMIC\n0.1, 1.");
    let implicit = implicit.replace("*NODE PRINT, NSET=TOP, TOTALS=YES\nRF\n", "");
    fails(&dir, &implicit, &args, "static steps");
}

/// A library compiled by the user, and the same law several times at once.
#[test]
fn compiled_library_and_threads() {
    if !fortran() {
        return;
    }
    let dir = folder("library");
    let lib = dir.join(format!("elastic.{}", std::env::consts::DLL_EXTENSION));
    // without a routine of this crate; the include file is given by the user
    std::fs::write(
        dir.join("ABA_PARAM.INC"),
        "      implicit real*8(a-h,o-z)\n",
    )
    .unwrap();
    let fc = std::env::var("FC").unwrap_or("gfortran".into());
    let status = Command::new(fc)
        .args(["-shared", "-fPIC", "-I"])
        .arg(&dir)
        .arg("-o")
        .arg(&lib)
        .arg(file("examples/umat/elastic.f"))
        .status()
        .unwrap();
    assert!(status.success());
    let deck = plane_deck("CPE4", "*USER MATERIAL, CONSTANTS=2\n210000., 0.3\n");
    reactions(&dir, &deck, &["--umat", lib.to_str().unwrap()]);

    let mut model = abaqus::read(file("examples/decks/umat_mises.inp")).unwrap();
    model.user_library = Some(library("examples/umat/mises.f"));
    let mut a = model.build().unwrap();
    for (i, u) in (a.data.field_mut("displacement").unwrap().data.iter_mut()).enumerate() {
        *u = 0.01 * (i as f64).sin();
    }
    let (k, r) = cpu::assemble(&mut a.data, &a.plugins).unwrap();
    let mut asm = cpu::CpuAssembler::new(&a.data);
    asm.assemble(&mut a.data, &a.plugins).unwrap();
    let size = |v: &[f64]| v.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    for (a, b) in [(asm.residual(), r), (asm.stiffness().values, k.values)] {
        let d: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a - b).collect();
        assert!(size(&d) < 1e-12 * size(&b));
    }
}
