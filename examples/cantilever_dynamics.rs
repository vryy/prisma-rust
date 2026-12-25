//! Explicit or implicit GPU dynamics of a steel cantilever.
//!
//! Run `cargo run --release --example cantilever_dynamics`; pass `--implicit`
//! for Newmark integration, `--f64` for f64 GPU assembly, and optionally a CSV
//! path. Tip displacement and velocity are sampled after each accepted step.

use prisma::dynamics::{Dynamics, DynamicsMethod, DynamicsOptions};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::memory::{MemoryReport, fmt_bytes};
use prisma::model::{ElementType, Increments, Law, Material, Model, Section, Step, StepProcedure};
use prisma::newton::NewtonOptions;
use prisma::{Error, Result, mesh_gen};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

const LENGTH: f64 = 10.0;
const WIDTH: f64 = 1.0;
const HEIGHT: f64 = 1.0;
const YOUNG: f64 = 210e9;
const POISSON: f64 = 0.3;
const DENSITY: f64 = 7850.0;
const LOAD: f64 = -1.0e4;

fn cantilever_model(method: DynamicsMethod) -> Result<(Model, usize)> {
    let (nx, ny, nz) = (8, 2, 2);
    let (coordinates, connectivity) = mesh_gen::box_hex8(nx, ny, nz, LENGTH, WIDTH, HEIGHT);
    let coords: Vec<[f64; 3]> = coordinates
        .chunks_exact(3)
        .map(|x| [x[0], x[1], x[2]])
        .collect();
    let elements: Vec<Vec<u32>> = connectivity.chunks_exact(8).map(<[u32]>::to_vec).collect();
    let node_labels: Vec<u32> = (1..=coords.len() as u32).collect();
    let elem_labels: Vec<u32> = (1..=elements.len() as u32).collect();
    let fixed: Vec<(u32, usize, f64)> = coords
        .iter()
        .enumerate()
        .filter(|(_, x)| x[0] == 0.0)
        .flat_map(|(n, _)| (0..3).map(move |dof| (n as u32, dof, 0.0)))
        .collect();
    let tip_nodes: Vec<u32> = coords
        .iter()
        .enumerate()
        .filter(|(_, x)| x[0] == LENGTH)
        .map(|(n, _)| n as u32)
        .collect();
    let tip_node = coords
        .iter()
        .position(|x| x == &[LENGTH, WIDTH * 0.5, HEIGHT * 0.5])
        .ok_or_else(|| Error::Mesh("cantilever centre tip node was not generated".into()))?;
    let load_per_node = LOAD / tip_nodes.len() as f64;
    let point_loads = tip_nodes.iter().map(|&n| (n, 1, load_per_node)).collect();
    let elem_set: Vec<u32> = (0..elements.len() as u32).collect();
    let mut model = Model {
        title: "GPU cantilever dynamics".into(),
        coords,
        node_labels,
        elements,
        elem_types: vec![ElementType::Hex8; elem_labels.len()],
        elem_labels,
        elem_sets: BTreeMap::from([("SOLID".into(), elem_set)]),
        materials: BTreeMap::from([(
            "STEEL".into(),
            Material {
                law: Some(Law::Elastic {
                    young: YOUNG,
                    poisson: POISSON,
                }),
                density: Some(DENSITY),
                ..Material::default()
            },
        )]),
        sections: vec![Section {
            elem_set: "SOLID".into(),
            material: "STEEL".into(),
            thickness: 1.0,
        }],
        constraints: fixed,
        step: Some(Step {
            name: "DYNAMIC".into(),
            procedure: match method {
                DynamicsMethod::Explicit => StepProcedure::DynamicExplicit,
                DynamicsMethod::Implicit => StepProcedure::DynamicImplicit,
            },
            nlgeom: false,
            increments: Increments {
                initial: 1.0e-4,
                period: 2.0e-3,
                min: 1.0e-7,
                max: 2.0e-4,
            },
            point_loads,
            gravity: Vec::new(),
        }),
        ..Model::default()
    };
    model.node_sets.insert("TIP".into(), tip_nodes);
    Ok((model, tip_node))
}

fn main() -> Result<()> {
    let mut implicit = false;
    let mut f64_mode = false;
    let mut csv_path = PathBuf::from("cantilever_dynamics.csv");
    let mut output_seen = false;
    for arg in std::env::args_os().skip(1) {
        match arg.to_str() {
            Some("--implicit") => implicit = true,
            Some("--f64") => f64_mode = true,
            Some(value) if value.starts_with('-') => {
                return Err(Error::Input(format!(
                    "unknown option {value}; usage: cantilever_dynamics [--implicit] [--f64] [output.csv]"
                )));
            }
            _ if output_seen => {
                return Err(Error::Input(
                    "usage: cantilever_dynamics [--implicit] [--f64] [output.csv]".into(),
                ));
            }
            _ => {
                csv_path = PathBuf::from(arg);
                output_seen = true;
            }
        }
    }
    let method = if implicit {
        DynamicsMethod::Implicit
    } else {
        DynamicsMethod::Explicit
    };
    let (model, original_tip) = cantilever_model(method)?;
    let increments = model
        .step
        .as_ref()
        .expect("cantilever model defines a step")
        .increments;
    let mut analysis = model.build()?;

    // The dynamic fields are part of the assembler layout and must exist
    // before the GPU buffers are created.
    Dynamics::register_fields(&mut analysis.data)?;
    let ctx = GpuContext::new()?;
    let precision = if f64_mode {
        Precision::F64
    } else {
        Precision::F32
    };
    let setup = Instant::now();
    let assembler =
        GpuAssembler::with_precision(&ctx, &analysis.data, &analysis.plugins, precision)?;
    let setup_time = setup.elapsed();
    let tip = analysis.node_map[original_tip]
        .ok_or_else(|| Error::Mesh("cantilever tip node is not used by an element".into()))?
        as usize;
    let tip_y = analysis.data.dof(tip, 1);
    let output = File::create(&csv_path)
        .map_err(|e| Error::Input(format!("cannot create {}: {e}", csv_path.display())))?;
    let mut output = BufWriter::new(output);
    writeln!(output, "time,tip_uy,tip_vy")
        .map_err(|e| Error::Input(format!("cannot write {}: {e}", csv_path.display())))?;

    let options = DynamicsOptions {
        method,
        increments,
        newton: NewtonOptions {
            tol: 1.0e-4,
            ..NewtonOptions::default()
        },
        ..DynamicsOptions::default()
    };
    let start = Instant::now();
    let stats = Dynamics::new(
        &mut analysis.data,
        &analysis.plugins,
        &analysis.mass,
        &analysis.prescribed,
    )?
    .gpu(&assembler)
    .solve_with(&options, |time, displacement, velocity| {
        writeln!(
            output,
            "{time:.9e},{:.9e},{:.9e}",
            displacement[tip_y], velocity[tip_y]
        )
        .map_err(|e| Error::Input(format!("cannot write {}: {e}", csv_path.display())))
    })?;
    output
        .flush()
        .map_err(|e| Error::Input(format!("cannot flush {}: {e}", csv_path.display())))?;

    println!("GPU device: {} [{precision:?}]", ctx.describe());
    println!(
        "mesh: {} Hex8 elements, {} nodes, {} dofs (GPU setup {:.1} ms)",
        analysis.data.num_elements(),
        analysis.data.num_nodes(),
        analysis.data.num_dofs(),
        setup_time.as_secs_f64() * 1e3
    );
    println!(
        "\n================ solver summary ================\n\
         method: {method:?}\n\
         accepted steps: {}\n\
         rejected steps: {}\n\
         final time: {:.6e}\n\
         step range: [{:.6e}, {:.6e}]\n\
         Newton iterations: {} (max {})\n\
         PCG solves / iterations: {} / {}\n\
         peak solver working memory: {}\n\
         solve wall time: {:.1} ms",
        stats.steps,
        stats.rejected_steps,
        stats.final_time,
        stats.smallest_step,
        stats.largest_step,
        stats.newton_iterations,
        stats.max_newton_iterations,
        stats.linear_solves,
        stats.linear_iterations,
        fmt_bytes(stats.peak_solver_bytes),
        start.elapsed().as_secs_f64() * 1e3,
    );
    let mut memory = MemoryReport::new("Dynamics memory footprint summary");
    memory.extend(analysis.data.memory_report());
    memory.extend(assembler.memory_report());
    println!("\n{memory}");
    println!(
        "persistent GPU buffers: {} | exported {} accepted-step samples to {}",
        fmt_bytes(assembler.device_bytes()),
        stats.steps,
        csv_path.display()
    );
    Ok(())
}
