//! UMATs with the assembly on the GPU: the host evaluates the points, and the results are
//! those of the assembly on the host.
//!
//! Needs a Fortran compiler, like `inp_umat_tests`.

use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::gpu::{FreePreconditioner, GpuAssembler, GpuContext, GpuMatrixFree, Precision};
use prisma::kinematics::StrainMeasure;
use prisma::materials::{Umat, UserLibrary, UserMaterial};
use prisma::*;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

fn file(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(name)
}
/// The GPU, if there is one and a Fortran compiler.
fn gpu() -> Option<GpuContext> {
    let fc = std::env::var("FC").unwrap_or("gfortran".into());
    let fortran = Command::new(fc).arg("--version").output().is_ok();
    assert!(
        fortran || std::env::var_os("PRISMA_REQUIRE_FORTRAN").is_none(),
        "no Fortran compiler"
    );
    if !fortran {
        println!("no Fortran compiler, UMAT not tested");
        return None;
    }
    GpuContext::new()
        .inspect_err(|e| eprintln!("skipping GPU test: {e}"))
        .ok()
}
fn precisions(ctx: &GpuContext) -> Vec<(Precision, f64)> {
    let mut p = vec![(Precision::F32, 2e-4)];
    if ctx.supports_f64() {
        p.push((Precision::F64, 1e-10));
    }
    p
}
#[track_caller]
fn close(what: &str, a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len(), "{what}");
    let size = b.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    let d = a
        .iter()
        .zip(b)
        .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
    assert!(d <= tol * size, "{what}: {d:e} of {size:e}");
}

fn law(parallel: bool, unsymmetric: bool, finite: bool) -> Umat {
    let library = UserLibrary::open(file("examples/umat/mises.f")).unwrap();
    let library = if parallel {
        library.parallel()
    } else {
        library
    };
    let material = UserMaterial {
        constants: vec![1000.0, 0.3, 5.0, 50.0],
        num_state: 1,
        unsymmetric,
    };
    let law = Umat::new(Arc::new(library), "steel", material);
    if finite { law.finite_strain() } else { law }
}

/// Distorted mesh of one element type.
fn model(element: Solid) -> (GlobalData, PluginManager, String) {
    let shape = element.shape();
    let dim = shape.dim();
    let (mut x, conn) = mesh_gen::box_mesh(shape, [2, 1, 2], [2.0, 1.0, 1.5]);
    for (i, x) in x.iter_mut().enumerate() {
        *x += 0.02 * (3.7 * i as f64).sin();
        *x += if dim == 2 { 1.0 } else { 0.0 }; // off the axis
    }
    let name = ElementKernel::name(&element).to_string();
    let mut data = GlobalData::new(dim, dim, x).unwrap();
    let kernels = [name.as_str(), &format!("{name}_commit"), "von_mises"];
    data.add_block("b", shape.num_nodes(), &conn, &kernels)
        .unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element)).unwrap();
    plugins.add(plugins::VonMisesPlugin).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("time_increment").unwrap().fill(0.1);
    (data, plugins, name)
}
fn displace(data: &mut GlobalData, size: f64, k: f64) {
    let u = &mut data.field_mut("displacement").unwrap().data;
    for (i, u) in u.iter_mut().enumerate() {
        *u = size * (k * i as f64).sin();
    }
}

fn elements(law: &Umat, finite: bool) -> Vec<Solid> {
    let solid = |shape| match finite {
        true => Solid::with_kinematics(shape, UpdatedLagrangian, law.clone()).unwrap(),
        false => Solid::new(shape, law.clone()),
    };
    assert!(law.accepts(match finite {
        true => StrainMeasure::Almansi,
        false => StrainMeasure::Small,
    }));
    vec![
        solid(Shape::H8),
        solid(Shape::H8).mean_dilatation().unwrap(),
        solid(Shape::H8).reduced().unwrap(),
        solid(Shape::H20).reduced_with(0.01).unwrap(),
        solid(Shape::T4),
        solid(Shape::T10).modified().unwrap(),
        solid(Shape::Q4),
        solid(Shape::Q8).reduced().unwrap(),
        solid(Shape::T6).modified().unwrap(),
        solid(Shape::T15),
        solid(Shape::Q4).axisymmetric().unwrap(),
        solid(Shape::Q4)
            .axisymmetric()
            .unwrap()
            .mean_dilatation()
            .unwrap(),
    ]
}

/// Two increments with plastic flow: `K`, `R`, stress and history.
#[test]
fn every_element_as_on_the_host() {
    let Some(ctx) = gpu() else {
        return;
    };
    for (precision, tol) in precisions(&ctx) {
        for finite in [false, true] {
            // one of each kind of call and of tangent
            let law = law(finite, !finite, finite);
            for element in elements(&law, finite) {
                let (mut host, plugins, name) = model(element);
                let mut device = host.clone();
                let asm = GpuAssembler::with_precision(&ctx, &device, &plugins, precision).unwrap();
                for (size, k) in [(0.02, 1.3), (0.04, 2.1)] {
                    for data in [&mut host, &mut device] {
                        displace(data, size, k);
                    }
                    let (kh, rh) = cpu::assemble(&mut host, &plugins).unwrap();
                    cpu::run_stage(&mut host, &plugins, Stage::PostProcess).unwrap();
                    assert!(asm.assemble_state(&mut device, &plugins).unwrap());
                    asm.run_stage(Stage::PostProcess);
                    let what = format!("{name} {precision:?}");
                    close(&what, &asm.download_residual().unwrap(), &rh, tol);
                    close(
                        &what,
                        &asm.download_stiffness().unwrap().values,
                        &kh.values,
                        tol,
                    );
                    for f in ["stress", "von_mises"] {
                        asm.download_field(&mut device, f).unwrap();
                        let get = |d: &GlobalData| d.field(f).unwrap().data.clone();
                        close(&what, &get(&device), &get(&host), tol);
                    }
                    // the host computes these in f64 whatever the device does
                    for f in ["SDV1", &format!("{name}_state")] {
                        let get = |d: &GlobalData| d.field(f).unwrap().data.clone();
                        close(&what, &get(&device), &get(&host), 1e-12);
                    }
                    assert!(host.field("SDV1").unwrap().data.iter().all(|&p| p > 0.0));
                    cpu::run_stage(&mut host, &plugins, COMMIT_STATE).unwrap();
                    asm.commit(&mut device, &plugins).unwrap();
                    let old = format!("{name}_state_old");
                    let get = |d: &GlobalData| d.field(&old).unwrap().data.clone();
                    close(&what, &get(&device), &get(&host), 1e-12);
                }
                // the history takes no memory of the device
                let report = asm.memory_report().to_string();
                assert!(report.contains("host_points_") && !report.contains("_state"));
            }
        }
    }
}

/// The solver without `K` reads the same values.
#[test]
fn matrix_free_product() {
    let Some(ctx) = gpu() else {
        return;
    };
    for (precision, tol) in precisions(&ctx)
        .into_iter()
        .skip(ctx.supports_f64() as usize)
    {
        for finite in [false, true] {
            // full, averaged dilatation, hourglass control and axisymmetric
            let elements = elements(&law(false, false, finite), finite).into_iter();
            for element in elements
                .enumerate()
                .filter(|(i, _)| [0, 1, 2, 9].contains(i))
                .map(|e| e.1)
            {
                let (mut data, plugins, name) = model(element);
                displace(&mut data, 0.02, 1.3);
                let (k, _) = cpu::assemble(&mut data, &plugins).unwrap();
                let v: Vec<f64> = (0..data.num_dofs()).map(|i| (i as f64).cos()).collect();
                let mut kv = vec![0.0; v.len()];
                k.spmv(&v, &mut kv);
                let asm = GpuAssembler::matrix_free(&ctx, &data, &plugins, precision).unwrap();
                asm.assemble_state(&mut data, &plugins).unwrap();
                let pre = FreePreconditioner::Jacobi;
                let op = GpuMatrixFree::new(&ctx, &asm, &data, &plugins, pre).unwrap();
                close(
                    &format!("{name} {precision:?}"),
                    &op.product(&v).unwrap(),
                    &kv,
                    tol,
                );
            }
        }
    }
}

#[test]
fn incompatible_modes_are_an_error() {
    let Some(ctx) = gpu() else {
        return;
    };
    let element = Solid::new(Shape::H8, law(false, false, false))
        .incompatible()
        .unwrap();
    let (data, plugins, _) = model(element);
    let e = GpuAssembler::new(&ctx, &data, &plugins)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("CPU only"), "{e}");
}

/// The last line of the reactions, and the output.
fn run(name: &str, deck: &str, args: &[&str]) -> (String, Vec<f64>) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("umat_gpu")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("job.inp"), deck).unwrap();
    let o = Command::new(env!("CARGO_BIN_EXE_prisma"))
        .args(["--i", "job.inp", "--o", "job"])
        .args(args)
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let csv = std::fs::read_to_string(dir.join("job.csv")).unwrap();
    let last = csv.lines().last().unwrap().split(',');
    (
        String::from_utf8(o.stdout).unwrap(),
        last.map(|v| v.parse().unwrap()).collect(),
    )
}

#[test]
fn program() {
    let Some(ctx) = gpu() else {
        return;
    };
    let tol = if ctx.supports_f64() { 1e-7 } else { 1e-3 };
    let read = |name: &str| std::fs::read_to_string(file(name)).unwrap();
    let mises = read("examples/decks/umat_mises.inp");
    let user = "*USER MATERIAL, CONSTANTS=4\n210000., 0.3, 250., 2000.\n";
    assert!(mises.contains(user));
    // half of the block has the law of this crate, whose history is on the device
    let (sets, rest) = mises.split_once("*SOLID SECTION").unwrap();
    let mixed = format!(
        "{sets}*ELSET, ELSET=A, GENERATE\n1, 8\n*ELSET, ELSET=B, GENERATE\n9, 16\n\
         *SOLID SECTION, ELSET=B, MATERIAL=OWN\n*MATERIAL, NAME=OWN\n*ELASTIC\n210000., 0.3\n\
         *PLASTIC\n250., 0.\n2250., 1.\n*SOLID SECTION{}",
        rest.replacen("ELSET=BLOCK", "ELSET=A", 1)
    );
    let limit = format!(
        "{}3e-4\n",
        user.replace("=4", "=3").replace("250., 2000.\n", "")
    );
    let cutback = (mises.replace(user, &limit)).replace("*DEPVAR\n1\n", "");
    // 1.2 of the six turns
    let twist = read("examples/decks/umat_neo_hooke.inp");
    let time = "556, 1., 1e-5";
    assert!(twist.contains(time));
    let twist = twist.replace(time, "556, 0.2, 1e-5");
    for (name, deck, source) in [
        ("mises", mises.clone(), "examples/umat/mises.f"),
        ("mixed", mixed, "examples/umat/mises.f"),
        ("cutback", cutback, "tests/umat/cutback.f"),
        ("neo_hooke", twist, "examples/umat/neo_hooke.f"),
        (
            "unsymmetric",
            mises.replace("CONSTANTS=4", "CONSTANTS=4, UNSYMM"),
            "examples/umat/mises.f",
        ),
    ] {
        let source = file(source);
        let args = ["--umat", source.to_str().unwrap()];
        let (out, host) = run(name, &deck, &[&args[..], &["--cpu"]].concat());
        assert!(out.contains("CPU [F64]"));
        assert_eq!(out.contains("PNEWDT"), name == "cutback", "{out}");
        for more in [&[][..], &["--gpu-solve", "--umat-parallel"]] {
            let (out, device) = run(name, &deck, &[&args[..], more].concat());
            assert!(!out.contains("CPU [F64]"), "{out}");
            assert_eq!(out.contains("PNEWDT"), name == "cutback", "{out}");
            let solved = !more.is_empty() && name != "unsymmetric";
            assert_eq!(out.contains("GPU solver setup"), solved, "{out}");
            close(name, &device, &host, tol);
        }
    }
}
