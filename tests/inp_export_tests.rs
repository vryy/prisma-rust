//! The option `--e` of the examples: the problem is solved twice, by the example itself and by
//! the program `prisma` with the exported input file, and both must give the same results in
//! every node and element.

use prisma::gpu::GpuContext;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, Once};

static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Largest difference relative to the largest value of a field. Newton's method stops at 1e-8
/// or 1e-7, and input files have 13 digits.
const TOL: f64 = 1e-6;

/// The folder of the examples. `cargo test --tests` does not build them, and with `--test` they
/// may be out of date, so this does.
fn examples() -> PathBuf {
    static BUILD: Once = Once::new();
    let program = Path::new(env!("CARGO_BIN_EXE_prisma"));
    let folder = program.parent().unwrap();
    BUILD.call_once(|| {
        let mut cargo = Command::new(env!("CARGO"));
        cargo.current_dir(env!("CARGO_MANIFEST_DIR")).arg("build");
        if folder.file_name().unwrap() == "release" {
            cargo.arg("--release");
        }
        cargo.arg("--examples");
        assert!(cargo.status().unwrap().success(), "cannot build examples");
    });
    folder.join("examples")
}

#[track_caller]
fn run(program: &Path, folder: &Path, args: &[&str]) -> String {
    let o = Command::new(program)
        .args(args)
        .current_dir(folder)
        .output()
        .unwrap();
    let (out, err) = (
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr),
    );
    assert!(o.status.success(), "{program:?} {args:?}:\n{out}\n{err}");
    out.into_owned()
}

/// The values of a field in a VTK file.
#[track_caller]
fn field(file: &Path, name: &str) -> Vec<f64> {
    let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{file:?}: {e}"));
    // `VECTORS name double`, or `FIELD name 1` and a line with its size
    let vectors = format!("VECTORS {name} double");
    let other = format!("FIELD {name} 1");
    let mut lines = text.lines();
    match lines.find(|l| *l == vectors || *l == other) {
        Some(l) if l == other => _ = lines.next(),
        Some(_) => {}
        None => panic!("{file:?} has no {name}"),
    }
    lines
        .map_while(|l| {
            let values = l.split_whitespace().map(|v| v.parse().ok());
            values.collect::<Option<Vec<f64>>>()
        })
        .flatten()
        .collect()
}

/// Largest difference of a field between two files, over its largest value.
#[track_caller]
fn difference(a: &Path, b: &Path, name: &str) -> f64 {
    let (a, b) = (field(a, name), field(b, name));
    assert_eq!(a.len(), b.len(), "{name}");
    let size = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(size > 0.0 && size.is_finite(), "{name} is zero");
    let d = (a.iter().zip(&b)).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(!b.iter().any(|x| x.is_nan()), "{name}");
    d / size
}

/// Results of both runs.
struct Runs {
    native: PathBuf,
    exported: PathBuf,
    /// What the program printed.
    log: String,
}

/// Run the example with `options`, whose result is `file`, then export the same problem and run
/// that. For a series, `file` is its folder within the results, empty or with a `/` at the end, and
/// the last step counts. Compares `fields`.
#[track_caller]
fn same(example: &str, options: &str, file: &str, fields: &[&str], tol: f64) -> Runs {
    same_as(example, options, options, file, fields, tol)
}
/// The same with other options for the export.
#[track_caller]
fn same_as(
    example: &str,
    options: &str,
    export: &str,
    file: &str,
    fields: &[&str],
    tol: f64,
) -> Runs {
    let program = examples().join(format!("{example}{}", std::env::consts::EXE_SUFFIX));
    let name = format!("{example} {options}").replace([' ', '.'], "_");
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("export")
        .join(name);
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();

    let options: Vec<&str> = options.split(' ').collect();
    let export: Vec<&str> = export.split(' ').collect();
    run(
        &program,
        &folder,
        &[&options[..], &["--out", "native"]].concat(),
    );
    run(
        &program,
        &folder,
        &[&export[..], &["--e", "job.inp"]].concat(),
    );
    let prisma = Path::new(env!("CARGO_BIN_EXE_prisma"));
    let args = ["--i", "job.inp", "--o", "exported", "--cpu", "--vtk"];
    let log = run(prisma, &folder, &args);

    let native = match file {
        file if file.is_empty() || file.ends_with('/') => {
            let steps = std::fs::read_dir(folder.join("native").join(file)).unwrap();
            let steps = steps.map(|f| f.unwrap().path());
            steps
                .filter(|f| f.extension().is_some_and(|e| e == "vtk"))
                .max()
                .expect("the example writes a series")
        }
        file => folder.join("native").join(file),
    };
    let exported = std::fs::read_dir(&folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("exported_"))
                && path.extension().is_some_and(|ext| ext == "vtk")
        })
        .max()
        .expect("the program writes an exported VTK series");
    for name in fields {
        let d = difference(&native, &exported, name);
        println!("{example} {}: {name} {d:.1e}", options.join(" "));
        assert!(d < tol, "{example} {options:?}: {name} differs by {d:.1e}");
    }
    Runs {
        native,
        exported,
        log,
    }
}

const ELASTIC: [&str; 3] = ["displacement", "stress", "von_mises"];
const PLASTIC: [&str; 3] = ["displacement", "stress", "equivalent_plastic_strain"];
const POROUS: [&str; 4] = [
    "displacement",
    "stress",
    "equivalent_plastic_strain",
    "porosity",
];

/// This example always assembles on the GPU. In f32 its round-off is up to 1 %.
#[track_caller]
fn cantilever(options: &str, fields: &[&str]) {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    let (precision, tol) = match ctx.supports_f64() {
        true => (" --f64", TOL),
        false => ("", 0.05),
    };
    let options = format!("{options}{precision}");
    same("cantilever", &options, "cantilever.vtk", fields, tol);
}

#[test]
fn cantilever_small_strain() {
    let _guard = TEST_LOCK.lock().unwrap();
    cantilever("--cells 12 2 2", &ELASTIC);
    cantilever("--load tip --shape h20r --cells 6 1 2", &ELASTIC);
    cantilever("--shape t10 --cells 6 1 1", &ELASTIC);
    cantilever("--shape w15 --cells 6 1 1", &ELASTIC);
    cantilever("--shape p5 --cells 6 2 2", &ELASTIC);
    cantilever("--shape q8 --cells 8 1 2", &ELASTIC);
    cantilever("--load tip --shape t6 --cells 8 1 2", &ELASTIC);
    cantilever("--shape t6m --cells 8 1 2", &ELASTIC);
    cantilever("--shape t10m --cells 6 1 1", &ELASTIC);
    cantilever("--shape h8 --bbar --cells 12 2 2", &ELASTIC);
}
#[test]
fn cantilever_finite_strain() {
    let _guard = TEST_LOCK.lock().unwrap();
    cantilever(
        "--load tip --updated-lagrangian --shape h20 --cells 8 1 1",
        &ELASTIC,
    );
    cantilever("--updated-lagrangian --shape h8r --cells 12 2 4", &ELASTIC);
    // the other stress
    cantilever(
        "--load tip --total-lagrangian --shape q8r --cells 8 1 2",
        &["displacement"],
    );
}
/// With the load at once, growing, and explicit.
#[test]
fn cantilever_dynamics() {
    let _guard = TEST_LOCK.lock().unwrap();
    let fields = ["displacement", "velocity", "acceleration", "stress"];
    cantilever("--dynamics --cells 10 2 2 --t 0.05 --dt 0.002", &fields);
    cantilever(
        "--dynamics --shape h20 --cells 5 1 1 --t 0.05 --dt 0.002",
        &fields,
    );
    cantilever(
        "--dynamics --load tip --updated-lagrangian --cells 10 2 2 --t 2 --dt 0.05",
        &fields,
    );
    cantilever("--dynamics --explicit --cells 10 2 2 --t 0.002", &fields);
}

/// The force of the example in the last line of its table, and that of the program.
#[track_caller]
fn same_force(runs: &Runs, table: &str, component: usize, factor: f64) {
    let csv = std::fs::read_to_string(runs.native.with_file_name(table)).unwrap();
    let last = csv.lines().last().unwrap();
    let native: f64 = last.split(',').nth(1).unwrap().parse().unwrap();
    let mut lines = runs.log.lines();
    let header = lines
        .find(|line| line.trim_start().starts_with("increment ") && line.contains("force_x"))
        .unwrap();
    let offset = header
        .split_whitespace()
        .position(|label| label == "force_x")
        .unwrap();
    let force = lines
        .take_while(|line| line.trim_start().starts_with(|c: char| c.is_ascii_digit()))
        .last()
        .unwrap();
    let force = force.split_whitespace().nth(offset + component).unwrap();
    let exported = factor * force.parse::<f64>().unwrap();
    // the program prints five digits
    assert!(
        (native / exported - 1.0).abs() < 1e-4,
        "{native} {exported}"
    );
    assert!(runs.exported.exists());
}

#[test]
fn necking_mises() {
    let _guard = TEST_LOCK.lock().unwrap();
    let options = "--cpu --cells 3 --elongation 4 --steps 20";
    let runs = same("necking", options, "necking.vtk", &PLASTIC, TOL);
    same_force(&runs, "necking.csv", 1, 1e-3);
    let options = "--cpu --shape h20r --cells 2 --elongation 1 --steps 5";
    same("necking", options, "necking.vtk", &PLASTIC, TOL);
    let options = "--cpu --shape t15 --cells 1 --elongation 1 --steps 5";
    let runs = same("necking", options, "necking.vtk", &PLASTIC, TOL);
    same_force(&runs, "necking.csv", 1, 1e-3);
    let options = "--cpu --fbar --cells 4 --elongation 2 --steps 10";
    same("necking", options, "necking.vtk", &PLASTIC, TOL);
    let options = "--cpu --small-strain --cells 3 --elongation 4 --steps 10";
    same("necking", options, "necking.vtk", &PLASTIC, TOL);
}
#[test]
fn necking_johnson_cook() {
    let _guard = TEST_LOCK.lock().unwrap();
    let options =
        "--cpu --johnson-cook --isothermal --rate 500 --cells 3 --elongation 2 --steps 10";
    let file = "necking_johnson_cook.vtk";
    same("necking", options, file, &PLASTIC, TOL);
}
#[test]
fn necking_gtn() {
    let _guard = TEST_LOCK.lock().unwrap();
    let options = "--cpu --gtn --f0 0.002 --cells 3 --elongation 4 --steps 20";
    let runs = same("necking", options, "necking_gtn.vtk", &POROUS, TOL);
    same_force(&runs, "necking_gtn.csv", 1, 1e-3);

    let options = "--cpu --gtn --q1 1.6 --q2 0.9 --q3 2.4 --f0 0.002 --fN 0.04 \
                   --eN 0.35 --sN 0.12 --cells 3 --elongation 4 --steps 20";
    same("necking", options, "necking_gtn.vtk", &POROUS, TOL);
}

#[test]
fn upsetting() {
    let _guard = TEST_LOCK.lock().unwrap();
    for options in [
        "--isothermal",
        "--isothermal --slide --rate 10 --shape h20r",
        "--mises --small-strain",
    ] {
        let options = format!("--cpu --cells 3 --reduction 0.1 --steps 10 {options}");
        same("upsetting", &options, "upsetting.vtk", &PLASTIC, TOL);
    }
}

#[test]
fn perforated_sheet() {
    let _guard = TEST_LOCK.lock().unwrap();
    let options = "--cpu --cells 3 --elongation 2 --steps 20";
    let runs = same("perforated_sheet", options, "", &POROUS, TOL);
    same_force(&runs, "perforated_sheet.csv", 1, 2e-3);
    let options = "--cpu --cells 1 --shape t15 --elongation 0.5 --steps 5";
    let runs = same("perforated_sheet", options, "", &POROUS, TOL);
    same_force(&runs, "perforated_sheet.csv", 1, 2e-3);
    let options = "--cpu --cells 2 --shape h20r --elongation 0.5 --steps 5";
    same("perforated_sheet", options, "", &POROUS, TOL);
}

#[test]
fn strip_footing() {
    let _guard = TEST_LOCK.lock().unwrap();
    let fields = ["displacement", "stress"];
    let options = "--cpu --cells 2 --settlement 20 --steps 10";
    same("strip_footing", options, "", &fields, TOL);
    let options = "--cpu --shape t6m --cells 2 --settlement 20 --steps 10";
    same("strip_footing", options, "", &fields, TOL);
    let options = "--cpu --shape t15 --cells 1 --settlement 20 --steps 10";
    same("strip_footing", options, "", &fields, TOL);
    let options = "--cpu --hardening-soil --weight 18 --cells 2 --settlement 20 --steps 10";
    same("strip_footing", options, "", &fields, TOL);
}

/// Not about input files, but it needs the built example, too: `--gpu-solve` takes the same
/// path through failure as the solution on the CPU.
#[test]
fn strip_footing_gpu_solve() {
    let _guard = TEST_LOCK.lock().unwrap();
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipping GPU test: no GPU");
        return;
    };
    let program = examples().join(format!("strip_footing{}", std::env::consts::EXE_SUFFIX));
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("gpu_solve");
    std::fs::create_dir_all(&folder).unwrap();
    let wet = "--cells 2 --settlement 10 --steps 5 --dilatancy 0 --permeability 1e-15";
    for options in ["--cells 2 --settlement 30 --steps 10", wet] {
        let options: Vec<&str> = options.split(' ').collect();
        let curve = |more: &[&str]| -> Vec<f64> {
            let log = run(&program, &folder, &[&options[..], more].concat());
            if more[0] == "--gpu-solve" {
                assert!(
                    log.contains("GPU LU  : ") && log.contains("; 0 failed"),
                    "{log}"
                );
            }
            let csv = std::fs::read_to_string(folder.join("out/strip_footing.csv")).unwrap();
            (csv.lines().skip(1))
                .flat_map(|l| l.split(',').map(|v| v.parse().unwrap()).collect::<Vec<_>>())
                .collect()
        };
        let cpu = curve(&["--out", "out"]);
        let gpu = curve(&["--gpu-solve", "--out", "out"]);
        let tol = if ctx.supports_f64() { 1e-5 } else { 1e-2 };
        assert_eq!(cpu.len(), gpu.len());
        for (a, b) in cpu.iter().zip(&gpu) {
            assert!((a - b).abs() <= tol * a.abs(), "{a} {b}");
        }
    }
}

#[test]
fn shells() {
    let _guard = TEST_LOCK.lock().unwrap();
    let u = ["displacement"];
    let file = "shell_reissner_mindlin.vtk";
    same("shell", "--cpu --cells 12", file, &u, TOL);
    let options = "--cpu --cells 8 --kirchhoff-love --problem cylinder";
    same("shell", options, "shell_kirchhoff_love.vtk", &u, TOL);
}

/// The arc-length method of the example goes a little beyond `--load`. The file gets the load
/// that it reached, which is printed with four decimals.
#[test]
fn shells_finite_strain() {
    let _guard = TEST_LOCK.lock().unwrap();
    let base = "--cpu --updated-lagrangian --problem hemisphere";
    for (theory, file) in [
        ("--cells 6", "shell_reissner_mindlin.vtk"),
        ("--cells 4 --kirchhoff-love", "shell_kirchhoff_love.vtk"),
    ] {
        let options = format!("{base} {theory} --load 20");
        let folder = Path::new(env!("CARGO_TARGET_TMPDIR"));
        let args: Vec<&str> = options.split(' ').chain(["--out", "shell_load"]).collect();
        let log = run(&examples().join("shell"), folder, &args);
        let table = log.lines().skip_while(|l| !l.starts_with("step "));
        let last = table.take_while(|l| !l.is_empty()).last().unwrap();
        let load = last.split_whitespace().nth(1).unwrap();
        let export = format!("{base} {theory} --load {load}");
        same_as("shell", &options, &export, file, &["displacement"], 1e-5);
    }
}

const SOIL: [&str; 4] = ["displacement", "stress", "pore_pressure", "pressure"];

/// Undrained, drained at once, and with water that needs time. Only up to where the even state is
/// the only solution: beyond that round-off decides, also from run to run of the example.
#[test]
fn triaxial_test() {
    let base = "--cpu --triaxial --cells 2 --steps 10";
    let clay = "displacement,stress,pore_pressure,pressure,preconsolidation_pressure";
    let clay: Vec<&str> = clay.split(',').collect();
    for options in [
        "--strain 10",
        "--strain 10 --ocr 1.5 --bulk-modulus 2000",
        "--strain 3 --casm",
        "--strain 10 --shape t6",
        "--strain 5 --rough --drained --permeability 1e-10 --bulk-modulus 20000",
        "--strain 5 --rough --permeability 1e-10 --shape q9r",
    ] {
        same(
            "triaxial",
            &format!("{base} {options}"),
            "triaxial/",
            &clay,
            TOL,
        );
    }
    let drained = ["displacement", "stress"]; // no pressure
    let options = format!("{base} --strain 3 --ocr 2 --drained");
    same("triaxial", &options, "triaxial/", &drained, TOL);
    // these laws are solved less accurately, see the example
    for options in [
        "--strain 5 --mohr-coulomb --dilatancy 5",
        "--strain 3 --hardening-soil",
    ] {
        same(
            "triaxial",
            &format!("{base} {options}"),
            "triaxial/",
            &SOIL,
            1e-4,
        );
    }
}
#[test]
fn oedometer_test() {
    let base = "--cpu --oedometer --cells 2 --stage-steps 5";
    let drained = ["displacement", "stress"];
    for options in ["", " --casm"] {
        same(
            "triaxial",
            &format!("{base}{options}"),
            "oedometer/",
            &drained,
            TOL,
        );
    }
    for options in [" --hardening-soil", " --mohr-coulomb --poisson 0.1"] {
        let options = format!("{base}{options}");
        same("triaxial", &options, "oedometer/", &drained, 1e-5);
    }
    let options = format!("{base} --permeability 1e-10 --stage-duration 0.5");
    same("triaxial", &options, "oedometer/", &SOIL, TOL);
}
/// Both pressures change, at different rates.
#[test]
fn triaxial_path() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("export_path.csv");
    std::fs::write(&path, "100, 0\n150, 0, 5, 2\n150, 40, 8, 0.5\n120, 10, 4\n").unwrap();
    let base = format!("--cpu --cells 2 --path {}", path.display());
    let options = format!("{base} --drained");
    same(
        "triaxial",
        &options,
        "path/",
        &["displacement", "stress"],
        TOL,
    );
    let options = format!("{base} --drained --permeability 1e-10");
    same("triaxial", &options, "path/", &SOIL, TOL);
    same("triaxial", &base, "path/", &SOIL, TOL);
}
/// A file holds one test, so two of them become two files.
#[test]
fn both_soil_tests_are_two_files() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("export/both");
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    run(&examples().join("triaxial"), &folder, &["--e", "soil.inp"]);
    let mut files: Vec<_> = (std::fs::read_dir(&folder).unwrap())
        .map(|f| f.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    assert_eq!(files, ["soil_oedometer.inp", "soil_triaxial.inp"]);
}

/// The arc-length method, over the largest force and into the folds.
#[test]
fn cylinder_buckling() {
    let base = "--cpu --cells 8";
    let plastic = [
        "displacement",
        "stress_top",
        "stress_bottom",
        "von_mises",
        "equivalent_plastic_strain",
    ];
    let options = format!("{base} --press 2");
    let runs = same("cylinder_buckling", &options, "path.vtk", &plastic, TOL);
    // force on the quarter in the last step
    let csv = std::fs::read_to_string(runs.native.with_file_name("path.csv")).unwrap();
    let native: Vec<f64> = (csv.lines().last().unwrap().split(',').take(2))
        .map(|v| v.parse().unwrap())
        .collect();
    let table = runs.log.lines().skip_while(|l| !l.starts_with(" step "));
    let last = table.skip(1).take_while(|l| !l.is_empty()).last().unwrap();
    let last: Vec<&str> = last.split_whitespace().collect();
    let force: f64 = last[last.len() - 1].parse().unwrap();
    let factor: f64 = last[1].parse().unwrap();
    assert!(
        (-4.0 * force / native[1] - 1.0).abs() < 1e-5,
        "{native:?} {force}"
    );
    assert!(
        (2.0 * factor / native[0] - 1.0).abs() < 1e-5,
        "{native:?} {factor}"
    );

    // the program writes the force of the plate after each step, too
    let forces = std::fs::read_to_string(runs.exported.with_file_name("exported.csv")).unwrap();
    assert_eq!(
        forces.lines().next(),
        Some("time,PLATE_RF1,PLATE_RF2,PLATE_RF3")
    );
    assert_eq!(forces.lines().count(), csv.lines().count() - 1); // no line for the start
    let last = forces
        .lines()
        .last()
        .unwrap()
        .split(',')
        .next_back()
        .unwrap();
    let force: f64 = last.parse().unwrap();
    assert!(
        (-4.0 * force / native[1] - 1.0).abs() < 1e-8,
        "{native:?} {force}"
    );

    // stopped by the number of steps, elastic and without contact
    let options = format!("{base} --length 100 --elastic --no-contact --max-steps 12");
    let elastic = ["displacement", "stress_top", "von_mises"];
    let runs = same("cylinder_buckling", &options, "path.vtk", &elastic, TOL);
    assert!(runs.log.contains("stopped after 12 steps"), "{}", runs.log);
}

/// The arc-length method with a load: over the limit points, where it falls.
#[test]
fn snap_through_and_back() {
    let _guard = TEST_LOCK.lock().unwrap();
    let u = ["displacement"];
    let all = ["displacement", "stress", "von_mises"];
    // the examples have no von Mises stress of solids
    let solid = &all[..2];
    for (example, options) in [
        ("snap_through", "--updated-lagrangian --cells 10"),
        ("snap_back", "--updated-lagrangian --cells 10"),
        ("snap_back", "--updated-lagrangian --cells 10 --shape t6"),
        ("cylindrical_roof", "--updated-lagrangian --cells 3"),
    ] {
        let options = format!("--cpu {options}");
        same(example, &options, "path.vtk", solid, TOL);
    }
    // another stress
    same("snap_through", "--cpu --cells 10", "path.vtk", &u, TOL);
    let shell = "--cpu --updated-lagrangian --shape q4 --cells 4 --thickness 6.35";
    same("cylindrical_roof", shell, "path.vtk", &u, TOL);
}

#[test]
fn consolidation() {
    let _guard = TEST_LOCK.lock().unwrap();
    for options in [
        "--steps 12",
        "--steps 8 --shape t6 --bulk-modulus 1e4",
        "--steps 8 --shape h20 --time-factor 0.2",
    ] {
        let options = format!("--cpu --cells 5 {options}");
        same("consolidation", &options, "", &SOIL, TOL);
    }
}

/// The benchmark writes no displacements, so the force at the support is compared with the load.
#[test]
fn solver_bench() {
    let _guard = TEST_LOCK.lock().unwrap();
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("export/bench");
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    for shape in ["h8", "t10", "w6", "q8"] {
        let args = ["--shape", shape, "--cells", "6", "2", "2", "--e", "a.inp"];
        run(&examples().join("solver_bench"), &folder, &args);
        let prisma = Path::new(env!("CARGO_BIN_EXE_prisma"));
        let args = ["--i", "a.inp", "--o", "a", "--cpu", "--vtk"];
        run(prisma, &folder, &args);
        let up = if shape == "q8" { 1 } else { 2 };
        let forces = field(&folder.join("a_000.vtk"), "reaction_force");
        let force: f64 = forces.iter().skip(up).step_by(3).sum();
        let load = 7850.0 * 9.81 * 10.0;
        assert!((force / load - 1.0).abs() < 1e-7, "{shape}: {force} {load}");
    }
}

const CONTACT: [&str; 3] = ["displacement", "stress", "contact_pressure"];

#[test]
fn hertz_contact() {
    let _guard = TEST_LOCK.lock().unwrap();
    for options in [
        "--refinement 0.3",
        "--refinement 0.3 --press 0.05 --shape-die t3 --swap",
        "--refinement 0.3 --press 0.05 --shape t6m --updated-lagrangian",
        "--refinement 0.3 --dim 3 --steps 2",
        "--refinement 0.3 --press 0.05 --steps 2 --shape t10m --shape-slab h8",
    ] {
        let options = format!("--cpu {options}");
        same("hertz_contact", &options, "", &CONTACT, TOL);
    }
}
#[test]
fn frictional_contact() {
    let _guard = TEST_LOCK.lock().unwrap();
    let fields = [&CONTACT[..], &["contact_friction", "contact_status"]].concat();
    for options in [
        "--refinement 0.3",
        "--refinement 0.3 --cycle --steps 2 3",
        "--refinement 0.3 --slide 0.02 --cycle --shape q4i --updated-lagrangian",
        "--refinement 0.3 --slide 0.02 --dim 3 --steps 1 2",
    ] {
        let options = format!("--cpu {options}");
        same("frictional_contact", &options, "", &fields, 1e-5);
    }
}
#[test]
fn ironing() {
    let _guard = TEST_LOCK.lock().unwrap();
    for options in [
        "--shape q4",
        "--shape q4i --friction 0.2",
        "--die linear --block mises:yield=0.2,H=0.05 --shape q4 --fbar",
        "--block johnson-cook:A=0.1,C=0.05,rate0=0.1 --speed 2 --shape t6m",
    ] {
        let options = format!("--cpu --refinement 0.5 --press 0.5 --slide 1 --steps 4 4 {options}");
        // the example stops at 1e-6
        same("ironing", &options, "", &CONTACT, 1e-4);
    }
}
#[test]
fn overload_stop() {
    let _guard = TEST_LOCK.lock().unwrap();
    for options in ["", " --friction 0.2 --swap", " --small-strain --shape t3"] {
        let options = format!("--cpu --steps 6{options}");
        same("overload_stop", &options, "", &CONTACT, 1e-4);
    }
}
/// Large rotation, up to where the turns lie on each other. With friction the result depends on
/// the increments, so this is a case in which none has to be halved.
#[test]
fn self_contact() {
    let _guard = TEST_LOCK.lock().unwrap();
    for options in ["--turns 3.2", "--turns 2.95 --friction 0.1 --creep 0.1"] {
        let options = format!("--cpu --length 60 --steps 110 {options}");
        same("self_contact", &options, "", &CONTACT, 1e-4);
    }
}

/// The program with assembly on the GPU gives the same as on the CPU: contact, the arc-length
/// method and pore water.
#[test]
fn exported_files_on_the_gpu() {
    let _guard = TEST_LOCK.lock().unwrap();
    if !GpuContext::new().is_ok_and(|c| c.supports_f64()) {
        return eprintln!("skipping GPU test: no GPU with f64");
    }
    for (example, options, fields) in [
        (
            "hertz_contact",
            "--refinement 0.3 --press 0.05",
            &CONTACT[..],
        ),
        (
            "frictional_contact",
            "--refinement 0.3 --slide 0.02",
            &CONTACT[..],
        ),
        ("snap_through", "--cells 10", &CONTACT[..2]),
        ("consolidation", "--cells 5 --steps 6", &SOIL[..]),
    ] {
        let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("export/gpu");
        let folder = folder.join(example);
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let args = options.split(' ').chain(["--cpu", "--e", "a.inp"]);
        let args: Vec<&str> = args.collect();
        run(&examples().join(example), &folder, &args);
        let prisma = Path::new(env!("CARGO_BIN_EXE_prisma"));
        run(
            prisma,
            &folder,
            &["--i", "a.inp", "--o", "cpu", "--vtk", "--cpu"],
        );
        run(prisma, &folder, &["--i", "a.inp", "--o", "gpu", "--vtk"]);
        let last = |name: &str| {
            let files = std::fs::read_dir(&folder)
                .unwrap()
                .map(|f| f.unwrap().path());
            let ours = files.filter(|f| {
                let file = f.file_name().unwrap().to_string_lossy();
                file.starts_with(name) && file.ends_with(".vtk")
            });
            ours.max().unwrap()
        };
        for field in fields {
            let d = difference(&last("cpu_"), &last("gpu_"), field);
            println!("{example} on the GPU: {field} {d:.1e}");
            assert!(d < 1e-5, "{example}: {field} differs by {d:.1e}");
        }
    }
}

/// The examples whose problem input files cannot hold, and a part of the reason that they give.
/// A new example should export its problem and be compared above. Only if that is impossible it
/// belongs here, with `export::unsupported`.
const NOT_EXPORTED: [(&str, &str); 6] = [
    ("beam_crack", "embedded cracks"),
    ("cahn_hilliard", "Cahn-Hilliard"),
    ("extrusion", "temperatures"),
    ("l_panel_crack", "embedded cracks"),
    ("navier_stokes", "flow of a fluid"),
    ("rolling_contact", "temperatures"),
];

/// The names of all examples: the files in `examples` and `examples/contact`, and the folders
/// with a `main.rs`.
fn names() -> Vec<String> {
    let all = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let mut names = Vec::new();
    for folder in [all.clone(), all.join("contact")] {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "rs") || path.join("main.rs").exists() {
                names.push(path.file_stem().unwrap().to_str().unwrap().to_string());
            }
        }
    }
    names.sort();
    names
}

/// Every example takes `--e`, also new ones: it writes files that the program can read, or says
/// why it cannot.
#[test]
fn every_example_exports_its_problem() {
    let _guard = TEST_LOCK.lock().unwrap();
    let names = names();
    assert!(names.len() > 20, "{names:?}");
    for (name, _) in NOT_EXPORTED {
        assert!(names.iter().any(|n| n == name), "no example {name}");
    }
    for name in names {
        let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("export/all");
        let folder = folder.join(&name);
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let export = |args: &[&str]| {
            let program = examples().join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
            let mut command = Command::new(program);
            let output = command.args(args).current_dir(&folder).output().unwrap();
            let error = String::from_utf8_lossy(&output.stderr).into_owned();
            (output.status.success(), error)
        };
        let (ok, error) = export(&["--e"]);
        assert!(
            !ok && error.contains("--e needs a file name"),
            "{name}: {error}"
        );

        // one heats by default, two solve a part of the problem first
        let more = match name.as_str() {
            "upsetting" => "--isothermal",
            "cylinder_buckling" => "--cpu --cells 8",
            "frictional_contact" => "--cpu --refinement 0.3",
            _ => "",
        };
        let args = [
            &more.split_whitespace().collect::<Vec<_>>()[..],
            &["--e", "job.inp"],
        ];
        let (ok, error) = export(&args.concat());
        let files: Vec<PathBuf> = (std::fs::read_dir(&folder).unwrap())
            .map(|f| f.unwrap().path())
            .collect();
        match NOT_EXPORTED.iter().find(|n| n.0 == name) {
            Some((_, why)) => {
                assert!(!ok && error.contains(why), "{name}: {error}");
                assert!(files.is_empty(), "{name}: {files:?}");
            }
            None => {
                assert!(ok && !files.is_empty(), "{name}: {error}");
                for file in files {
                    assert_eq!(file.extension().unwrap(), "inp", "{name} wrote {file:?}");
                    let model = prisma::io::abaqus::read(&file).and_then(|m| m.build());
                    if let Err(e) = model {
                        panic!("{name}: {e}");
                    }
                }
            }
        }
    }
}

/// What input files cannot hold is an error, and nothing is written.
#[test]
fn what_cannot_be_exported_is_an_error() {
    let _guard = TEST_LOCK.lock().unwrap();
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("export/errors");
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("strain.csv"), "100, 0\nstrain, 5, 3\n").unwrap();
    for (example, options, part) in [
        ("upsetting", "--e a.inp", "--isothermal"),
        ("necking", "--johnson-cook --e a.inp", "--isothermal"),
        ("necking", "--gtn --length 0.5 --e a.inp", "nonlocal"),
        ("cantilever", "--dynamics --gamma 0.6 --e a.inp", "--gamma"),
        ("cantilever", "--shape t10r --e a.inp", "Abaqus has no"),
        ("perforated_sheet", "--e --cpu", "--e needs a file name"),
        ("shell", "--shape t3 --e a.inp", "three nodes"),
        ("strip_footing", "--unload --e a.inp", "--unload"),
        (
            "triaxial",
            "--path strain.csv --e a.inp",
            "driven by the strain",
        ),
        ("necking", "--inp a.inp", "--inp"), // the former name
        ("cylindrical_roof", "--shape t3 --e a.inp", "three nodes"),
        ("solver_bench", "--shape p13 --e a.inp", "Abaqus has no"),
        (
            "ironing",
            "--block johnson-cook:Tmelt=10 --e a.inp",
            "no temperature",
        ),
    ] {
        let o = Command::new(examples().join(example))
            .args(options.split(' '))
            .current_dir(&folder)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success(), "{example} {options}");
        assert!(err.contains(part), "{example} {options}: {err}");
        assert!(!folder.join("a.inp").exists(), "{example} {options}");
    }
}
