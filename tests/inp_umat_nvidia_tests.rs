//! UMATs with `nvfortran`: the checks before the analysis, and the results of calls for many
//! points at once.
//!
//! `tests/umat/nvfortran` stands in for the compiler. It is gfortran with OpenACC on the host,
//! so nothing here runs on an NVIDIA GPU. Needs gfortran, like `inp_umat_tests`, and Linux.
#![cfg(target_os = "linux")]

mod common;

use common::TestFolder;
use prisma::gpu::GpuContext;
use std::path::{Path, PathBuf};
use std::process::Command;

fn file(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(name)
}
fn read(name: &str) -> String {
    std::fs::read_to_string(file(name)).unwrap()
}
/// Whether there are gfortran and a GPU for the assembly.
fn available() -> bool {
    let fortran = Command::new("gfortran").arg("--version").output().is_ok();
    assert!(
        fortran || std::env::var_os("PRISMA_REQUIRE_FORTRAN").is_none(),
        "no Fortran compiler"
    );
    if !fortran {
        println!("no Fortran compiler, UMAT not tested");
        return false;
    }
    (GpuContext::new().inspect_err(|e| eprintln!("skipping GPU test: {e}"))).is_ok()
}

/// Whether the driver of NVIDIA is loaded, or the tests must not be skipped, as on the CI.
fn nvidia() -> bool {
    let there = Path::new("/proc/driver/nvidia/version").exists()
        || Path::new("/dev/dxg").exists() && Path::new("/usr/lib/wsl/lib/nvidia-smi").exists();
    if !there && std::env::var_os("PRISMA_REQUIRE_FORTRAN").is_none() {
        println!("no NVIDIA GPU, not tested");
        return false;
    }
    true
}

/// Run the program in a folder of its own with these environment variables. The output and the
/// last line of the reactions, or the error.
fn run(
    name: &str,
    deck: &str,
    umat: &Path,
    args: &[&str],
    env: &[(&str, &str)],
) -> Result<(String, Vec<f64>), String> {
    let dir = TestFolder::new(&format!("umat_nvidia/{name}"));
    std::fs::write(dir.join("job.inp"), deck).unwrap();
    let o = Command::new(env!("CARGO_BIN_EXE_prisma"))
        .args(["--i", "job.inp", "--o", "job", "--umat"])
        .arg(umat)
        .args(args)
        .env("NVFORTRAN", file("tests/umat/nvfortran"))
        .envs(env.iter().copied())
        .current_dir(&dir)
        .output()
        .unwrap();
    if !o.status.success() {
        return Err(String::from_utf8(o.stderr).unwrap());
    }
    let csv = std::fs::read_to_string(dir.join("job.csv")).unwrap();
    let last = csv.lines().last().unwrap().split(',');
    Ok((
        String::from_utf8(o.stdout).unwrap(),
        last.map(|v| v.parse().unwrap()).collect(),
    ))
}
#[track_caller]
fn close(what: &str, a: &[f64], b: &[f64]) {
    let size = b.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-9 * size, "{what}: {a:?} {b:?}");
    }
}

const ON_GPU: &str = "on the NVIDIA GPU, compiled with nvfortran";
const USER: &str = "*USER MATERIAL, CONSTANTS=4\n210000., 0.3, 250., 2000.\n";

fn mises() -> String {
    read("examples/decks/umat_mises.inp")
}
/// A source file in the folder of a test.
fn source(dir: &Path, name: &str, text: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path
}

#[test]
fn same_results_as_the_cpu() {
    if !nvidia() || !available() {
        return;
    }
    let block = mises();
    assert!(block.contains(USER));
    // two materials of the same subroutine, one of them unsymmetric
    let (sets, rest) = block.split_once("*SOLID SECTION").unwrap();
    let two = format!(
        "{sets}*ELSET, ELSET=A, GENERATE\n1, 8\n*ELSET, ELSET=B, GENERATE\n9, 16\n\
         *SOLID SECTION, ELSET=B, MATERIAL=SOFT\n*MATERIAL, NAME=SOFT\n\
         *USER MATERIAL, CONSTANTS=4, UNSYMM\n100000., 0.2, 150., 500.\n*DEPVAR\n3\n\
         *SOLID SECTION{}",
        rest.replacen("ELSET=BLOCK", "ELSET=A", 1)
    );
    let limit = (block.replace(USER, "*USER MATERIAL, CONSTANTS=3\n210000., 0.3, 3e-4\n"))
        .replace("*DEPVAR\n1\n", "");
    let twist =
        read("examples/decks/umat_neo_hooke.inp").replace("556, 1., 1e-5", "556, 0.1, 1e-5");
    let cases = [
        ("block", block.clone(), "examples/umat/mises.f"),
        // hourglass control, which asks for a stiffness without strain
        (
            "reduced",
            block.replace("C3D8", "C3D8R"),
            "examples/umat/mises.f",
        ),
        (
            "bbar",
            block.replace("TYPE=C3D8", "TYPE=C3D8, BBAR"),
            "examples/umat/mises.f",
        ),
        ("two", two, "examples/umat/mises.f"),
        (
            "large",
            block.replace("*STEP", "*STEP, NLGEOM=YES"),
            "examples/umat/mises.f",
        ),
        ("cutback", limit, "tests/umat/cutback.f"),
        ("twist", twist, "examples/umat/neo_hooke.f"),
    ];
    for (name, deck, umat) in cases {
        let umat = file(umat);
        let (out, cpu) = run(name, &deck, &umat, &["--umat-cpu"], &[]).unwrap();
        // not just "NVIDIA", which can be in the name of the device
        assert!(!out.contains("on the NVIDIA GPU"), "{name}: {out}");
        let (out, gpu) = run(name, &deck, &umat, &[], &[]).unwrap();
        assert!(out.contains(ON_GPU), "{name}: {out}");
        assert!(out.contains("calls on the NVIDIA GPU"), "{name}: {out}");
        assert!(!out.contains("other results"), "{name}: {out}");
        assert_eq!(out.contains("PNEWDT"), name == "cutback", "{name}: {out}");
        close(name, &gpu, &cpu);
    }
}

/// Everything is checked before the analysis, which then goes on on the CPU.
#[test]
fn reasons_to_stay_on_the_cpu() {
    if !available() {
        return;
    }
    let umat = file("examples/umat/mises.f");
    let text = read("examples/umat/mises.f");
    let declared = "      DIMENSION FLOW(6)\n";
    assert!(text.contains(declared));
    let with = |line: &str| text.replace(declared, &format!("{declared}{line}"));
    let sources = TestFolder::new("umat_nvidia/reasons_sources");
    let source = |name: &str, text: &str| source(&sources, name, text);
    source("state.inc", "      COMMON /KEPT/ LAST\n");
    let deck = mises();
    let (_, cpu) = run("reasons", &deck, &umat, &["--umat-cpu"], &[]).unwrap();
    for (path, env, part) in [
        (
            umat.clone(),
            ("NVFORTRAN", "no-such-nvfortran"),
            "was not found",
        ),
        (
            umat.clone(),
            ("NVFORTRAN", "./no-such/nvfortran"),
            "was not found",
        ),
        (umat.clone(), ("NVFORTRAN", "gfortran"), "is not nvfortran"),
        (umat.clone(), ("PRISMA_TEST_NO_GPU", "1"), "no NVIDIA GPU"),
        (
            source("common.f", &with("      COMMON /KEPT/ LAST\n")),
            ("A", ""),
            "keeps variables",
        ),
        (
            source("include.f", &with("      INCLUDE 'state.inc'\n")),
            ("A", ""),
            "state.inc: it keeps",
        ),
        (
            source(
                "write.f",
                &text.replace(
                    "      RETURN\n      END",
                    "      IF (NOEL.LT.0) WRITE(6,*) NOEL\n      RETURN\n      END",
                ),
            ),
            ("A", ""),
            "reads or writes files",
        ),
        // compiles for the CPU, but not with OpenACC
        (
            source(
                "compile.f",
                &with("#ifdef _OPENACC\n      NOT FORTRAN\n#endif\n"),
            ),
            ("A", ""),
            "cannot compile it for the GPU",
        ),
        // an error that ends the process, which must not be that of the analysis
        (
            source(
                "abort.f",
                &text.replace(
                    "      EMOD = PROPS(1)\n",
                    "#ifdef _OPENACC\n      CALL ABORT()\n#endif\n      EMOD = PROPS(1)\n",
                ),
            ),
            ("A", ""),
            "the test of the subroutine on the GPU with material STEEL failed",
        ),
    ] {
        let (out, forces) = run("reasons", &deck, &path, &[], &[env]).unwrap();
        assert!(out.contains(part), "{part}: {out}");
        assert!(out.contains("; on the CPU, 1 thread(s)"), "{part}: {out}");
        close(part, &forces, &cpu);
    }
}

/// A subroutine that gives other results on the GPU: the CPU takes over.
#[test]
fn wrong_results_are_noticed() {
    if !available() {
        return;
    }
    let deck = mises();
    let text = read("examples/umat/mises.f");
    let (_, cpu) = run(
        "wrong",
        &deck,
        &file("examples/umat/mises.f"),
        &["--umat-cpu"],
        &[],
    )
    .unwrap();
    let plastic = "      DEQPL = (SMISES-SYIELD)/(3.D0*EG+HARD)\n";
    assert!(text.contains(plastic));
    // only after the first plastic flow, so the first calls are right
    let wrong = format!("{plastic}#ifdef _OPENACC\n      DEQPL = DEQPL*1.001D0\n#endif\n");
    let sources = TestFolder::new("umat_nvidia/wrong_sources");
    let umat = source(&sources, "wrong.f", &text.replace(plastic, &wrong));
    let (out, forces) = run("wrong", &deck, &umat, &[], &[]).unwrap();
    assert!(
        out.contains(ON_GPU) && out.contains("calls on the NVIDIA GPU"),
        "{out}"
    );
    assert!(out.contains("other results than the CPU"), "{out}");
    close("wrong", &forces, &cpu);
}

/// `XIT` cannot end the program on the GPU, so the call is repeated on the CPU.
#[test]
fn xit_ends_the_program() {
    if !available() {
        return;
    }
    let text = read("examples/umat/mises.f");
    let flow = "      STATEV(1) = STATEV(1)+DEQPL\n";
    assert!(text.contains(flow));
    // not at a point that is compared with the CPU
    let stop = format!("{flow}      IF (NOEL.EQ.1.AND.NPT.EQ.2) CALL XIT\n");
    let sources = TestFolder::new("umat_nvidia/xit_sources");
    let umat = source(&sources, "xit.f", &text.replace(flow, &stop));
    let e = run("xit", &mises(), &umat, &[], &[]).unwrap_err();
    assert!(e.contains("(XIT)"), "{e}");
}

/// Free form, with subprograms of its own and all utility routines.
#[test]
fn free_form() {
    if !available() {
        return;
    }
    let text = "\
subroutine umat(stress, statev, ddsdde, sse, spd, scd, rpl, ddsddt, drplde, drpldt, stran, dstran, &
    time, dtime, temp, dtemp, predef, dpred, cmname, ndi, nshr, ntens, nstatv, props, nprops, &
    coords, drot, pnewdt, celent, dfgrd0, dfgrd1, noel, npt, layer, kspt, jstep, kinc)
  include 'aba_param.inc'
  character*80 cmname
  dimension stress(ntens), statev(nstatv), ddsdde(ntens, ntens), ddsddt(ntens), drplde(ntens), &
    stran(ntens), dstran(ntens), time(2), predef(1), dpred(1), props(nprops), coords(3), &
    drot(3, 3), dfgrd0(3, 3), dfgrd1(3, 3), jstep(4)
  dimension ps(3), an(3, 3), turned(6), r(3, 3), e(6)
  real*8 lame
  g = props(1) / (2 * (1 + props(2)))
  do i = 1, ntens
    do j = 1, ntens
      ddsdde(j, i) = 0
      if (i <= ndi .and. j <= ndi) ddsdde(j, i) = lame(props(1), props(2))
    end do
    ddsdde(i, i) = ddsdde(i, i) + g
    if (i <= ndi) ddsdde(i, i) = ddsdde(i, i) + g
  end do
  do i = 1, ntens
    e(i) = stran(i) + dstran(i)
    do j = 1, ntens
      stress(j) = stress(j) + ddsdde(j, i) * dstran(i)
    end do
  end do
  call sprind(e, ps, an, 2, ndi, nshr)
  statev(1) = ps(1) + ps(2) + ps(3) ! trace
  call sprinc(stress, ps, 1, ndi, nshr)
  call sinv(stress, statev(2), statev(3), ndi, nshr)
  statev(2) = statev(2) - (ps(1) + ps(2) + ps(3)) / 3
  do i = 1, 3
    do j = 1, 3
      r(i, j) = an(i, j)
    end do
  end do
  call rotsig(stress, r, turned, 1, ndi, nshr)
  statev(4) = turned(4) ! coaxial: no shear in the principal axes
  if (noel < 0) call stdb_abqerr(-3, 'negative element %I', noel, props(1), cmname(1:8))
end subroutine umat

real*8 function lame(e, v)
  real*8 e, v
  lame = e * v / ((1 + v) * (1 - 2 * v))
end function lame
";
    let sources = TestFolder::new("umat_nvidia/free_sources");
    let umat = source(&sources, "free.f90", text);
    let deck = (mises()).replace(USER, "*USER MATERIAL, CONSTANTS=2\n210000., 0.3\n");
    let deck = deck.replace("*DEPVAR\n1\n", "*DEPVAR\n4\n");
    let (_, cpu) = run("free", &deck, &umat, &["--umat-cpu"], &[]).unwrap();
    let (out, gpu) = run("free", &deck, &umat, &[], &[]).unwrap();
    assert!(
        out.contains(ON_GPU) && !out.contains("other results"),
        "{out}"
    );
    close("free", &gpu, &cpu);
}

#[test]
fn verbose_output() {
    if !available() {
        return;
    }
    let umat = file("examples/umat/mises.f");
    let (out, _) = run("verbose", &mises(), &umat, &["--umat-verbose"], &[]).unwrap();
    let mut rest = out.as_str();
    for part in [
        "nvidia  : compiler: ",
        "nvidia  : files in ",
        "the test of the GPU: passed",
        "source: no variables kept",
        "-acc=gpu -gpu=nordc",
        "| umat: 1, Generating acc routine seq",
        "the test of the subroutine on the GPU with material STEEL: passed",
        ON_GPU,
    ] {
        let at = rest.find(part).unwrap_or_else(|| panic!("{part}: {out}"));
        rest = &rest[at..];
    }
    // the files are kept
    let folder = out
        .split("files in ")
        .nth(1)
        .unwrap()
        .lines()
        .next()
        .unwrap();
    assert!(Path::new(folder).join("umat_gpu.f").is_file());
    std::fs::remove_dir_all(folder).unwrap();
    // and nothing of this without the option
    let (out, _) = run("verbose", &mises(), &umat, &[], &[]).unwrap();
    assert!(!out.contains("nvidia  :"), "{out}");
}
