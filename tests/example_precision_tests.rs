//! Every example takes `--f32` and `--f64`, see `examples/common/precision.rs`.

use std::path::Path;
use std::process::Command;

/// The names of all examples: the files in `examples` and `examples/contact`, and the folders
/// with a `main.rs`.
fn names() -> Vec<String> {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    let mut names = Vec::new();
    for folder in [examples.clone(), examples.join("contact")] {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            let source = path.extension().is_some_and(|e| e == "rs");
            if source || path.join("main.rs").exists() {
                names.push(path.file_stem().unwrap().to_str().unwrap().to_string());
            }
        }
    }
    names.sort();
    names
}

/// Both together are an error that only examples with the two options know. It comes before
/// anything is computed, so this needs no GPU.
#[test]
fn every_example_has_both_options() {
    // `cargo test --tests` does not build the examples
    let folder = Path::new(env!("CARGO_BIN_EXE_prisma")).parent().unwrap();
    let mut cargo = Command::new(env!("CARGO"));
    cargo.current_dir(env!("CARGO_MANIFEST_DIR"));
    cargo.args(["build", "--examples"]);
    if folder.file_name().unwrap() == "release" {
        cargo.arg("--release");
    }
    assert!(cargo.status().unwrap().success(), "cannot build examples");

    let names = names();
    assert!(names.len() > 20, "{names:?}");
    for name in names {
        let program = folder.join("examples").join(&name);
        let run = Command::new(program).args(["--f32", "--f64"]).output();
        let run = run.unwrap_or_else(|e| panic!("{name}: {e}"));
        let error = String::from_utf8_lossy(&run.stderr);
        assert!(
            !run.status.success() && error.contains("choose one of --f32 and --f64"),
            "{name}: {error}"
        );
    }
}
