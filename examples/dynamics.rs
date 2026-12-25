//! Run a dynamic solid analysis through the Rust API.
//!
//! Run with `cargo run --release --example dynamics`; pass an input deck and
//! output VTK path as the first and second arguments to use other files.

use prisma::{Analysis, Dynamics, DynamicsMethod, DynamicsOptions, StepProcedure, cpu, io};
use std::path::PathBuf;

fn main() -> prisma::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/examples/decks/dynamics.inp"
        ))
    });
    let output = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("dynamics.vtk"));
    if args.next().is_some() {
        return Err(prisma::Error::Input(
            "usage: dynamics [input.inp] [output.vtk]".into(),
        ));
    }

    let model = io::abaqus::read(&input)?;
    let step = model
        .step
        .as_ref()
        .ok_or_else(|| prisma::Error::Input("input deck has no step".into()))?;
    let method = match step.procedure {
        StepProcedure::DynamicExplicit => DynamicsMethod::Explicit,
        StepProcedure::DynamicImplicit => DynamicsMethod::Implicit,
        StepProcedure::Static => {
            return Err(prisma::Error::Input(
                "input deck must contain *DYNAMIC".into(),
            ));
        }
    };
    let increments = step.increments;
    let Analysis {
        mut data,
        plugins,
        prescribed,
        mass,
        ..
    } = model.build()?;
    let options = DynamicsOptions {
        method,
        increments,
        ..Default::default()
    };
    let stats = Dynamics::new(&mut data, &plugins, &mass, &prescribed)?.solve(&options)?;
    cpu::assemble(&mut data, &plugins)?;
    cpu::run_stage(&mut data, &plugins, prisma::Stage::PostProcess)?;
    io::write_vtk(&data, &output)
        .map_err(|e| prisma::Error::Input(format!("cannot write {}: {e}", output.display())))?;
    println!(
        "{}: {} steps, {} rejected, t = {:.6e}; wrote {}",
        match method {
            DynamicsMethod::Explicit => "explicit",
            DynamicsMethod::Implicit => "implicit",
        },
        stats.steps,
        stats.rejected_steps,
        stats.final_time,
        output.display()
    );
    Ok(())
}
