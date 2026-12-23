//! Runs an Abaqus input file: assembles on the GPU, solves with SA-AMG-PCG
//! and writes every field to a VTK file in the working directory.
//!
//! The load is applied in equal increments of the size given on `*STATIC`,
//! each solved with Newton's method.
//!
//! Run: `cargo run --release --example run_inp -- examples/decks/cantilever.inp`

use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::*;

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "examples/decks/cantilever.inp".into());
    let model = io::abaqus::read(&path)?;
    let Analysis {
        mut data,
        plugins,
        prescribed,
        warnings,
        ..
    } = model.build()?;
    println!("{path}: {}", model.title);
    for w in &warnings {
        println!("warning : {w}");
    }
    println!(
        "mesh    : {} nodes, {} elements in {} section(s), {} prescribed dofs",
        data.num_nodes(),
        data.num_elements(),
        data.blocks.len(),
        prescribed.len()
    );

    let ctx = GpuContext::new()?;
    let (precision, tol) = if ctx.supports_f64() {
        (Precision::F64, 1e-8)
    } else {
        (Precision::F32, 1e-4)
    };
    println!("device  : {} [{precision:?}]", ctx.describe());
    let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, precision)?;

    let full_load = data.field(names::EXTERNAL_FORCE)?.data.clone();
    let steps = model.step.as_ref().map_or(1, |s| {
        (s.increments.period / s.increments.initial).ceil() as usize
    });
    for step in 1..=steps {
        let factor = step as f64 / steps as f64;
        data.field_mut(names::EXTERNAL_FORCE)?.data =
            full_load.iter().map(|f| factor * f).collect();
        asm.upload_field(&data, names::EXTERNAL_FORCE)?;
        let mut iter = 0;
        loop {
            iter += 1;
            asm.assemble();
            let mut k = asm.download_stiffness()?;
            let mut rhs: Vec<f64> = asm.download_residual()?.iter().map(|r| -r).collect();
            let u = &data.field(names::DISPLACEMENT)?.data;
            let bc: Vec<_> = prescribed
                .iter()
                .map(|&(d, v)| (d, factor * v - u[d]))
                .collect();
            solver::apply_dirichlet(&mut k, &mut rhs, &bc);
            let mut du = vec![0.0; data.num_dofs()];
            solver::amg_pcg(&k, &data, &rhs, &mut du, 1e-10, 2000)?;
            let u = &mut data.field_mut(names::DISPLACEMENT)?.data;
            u.iter_mut().zip(&du).for_each(|(u, d)| *u += d);
            let change = norm(&du) / norm(u).max(f64::MIN_POSITIVE);
            asm.upload_field(&data, names::DISPLACEMENT)?;
            if change <= tol {
                break;
            }
            if iter == 20 || !change.is_finite() {
                return Err(Error::Solver(format!(
                    "Newton did not converge in increment {step}; use a smaller one on *STATIC"
                )));
            }
        }
        println!("step    : {step}/{steps}, {iter} Newton iterations");
    }

    asm.assemble(); // stress at the solution
    asm.run_stage(Stage::PostProcess);
    for f in ["stress", "von_mises"] {
        asm.download_field(&mut data, f)?;
    }
    let max = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    println!(
        "result  : max |u_i| = {:.6e}, max von Mises (element average) = {:.4e}",
        max(&data.field(names::DISPLACEMENT)?.data),
        max(&data.field("von_mises")?.data)
    );
    let stem = std::path::Path::new(&path).file_stem().unwrap_or_default();
    let vtk = std::path::Path::new(stem).with_extension("vtk");
    io::write_vtk(&data, &vtk).map_err(|e| Error::Mesh(e.to_string()))?;
    println!("wrote {}", vtk.display());
    Ok(())
}
