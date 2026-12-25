//! Explicit or implicit GPU dynamics of a steel cantilever.
//!
//! Run `cargo run --release --example cantilever_dynamics`; pass `--implicit`
//! for Newmark integration, `--shape h20` to choose an element formulation,
//! `20 5 5` for the element counts along length, width and height, `--t 0.01`
//! for the end time, `--dt 0.0001` for the nominal time increment, `--f64` for
//! f64 GPU assembly, and optionally a CSV path. Tip displacement and velocity
//! are sampled after each accepted step.

use prisma::dynamics::{Dynamics, DynamicsMethod, DynamicsOptions};
use prisma::elements::{Integration, Shape};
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

/// Element chosen on the command line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Element {
    /// `None` is `hex8`.
    shape: Option<Shape>,
    reduced: bool,
}

impl Element {
    /// The value of `--shape`, `hex8` if it is not given.
    fn from_args() -> Result<Self> {
        use Shape::*;
        let full = [None, Some(H20), Some(H27), Some(T4), Some(T10)].map(|s| (s, false));
        let plane = [Some(Q4), Some(Q8), Some(Q9)].map(|s| (s, false));
        let reduced =
            [None, Some(H20), Some(H27), Some(T10), Some(Q8), Some(Q9)].map(|s| (s, true));
        let all = (full.into_iter().chain(plane).chain(reduced))
            .map(|(shape, reduced)| Self { shape, reduced });
        let mut args = std::env::args().skip_while(|a| a != "--shape");
        let value = match args.next() {
            None => "hex8".into(),
            Some(_) => args.next().unwrap_or_default().to_lowercase(),
        };
        all.clone().find(|e| e.name() == value).ok_or_else(|| {
            let names = all.map(Self::name).collect::<Vec<_>>().join(", ");
            Error::Input(format!("--shape needs one of {names}; got '{value}'"))
        })
    }
    /// `h20`, `h20r`, ...: the start of the kernel name.
    fn name(self) -> String {
        let r = if self.reduced { "r" } else { "" };
        format!("{}{r}", self.shape.map_or("hex8", |s| s.name()))
    }
    fn dim(self) -> usize {
        self.shape.map_or(3, |s| s.dim())
    }
    fn num_nodes(self) -> usize {
        self.shape.map_or(8, |s| s.num_nodes())
    }
    /// Beam along x of the given length, width and height; the last coordinate
    /// is the height. In 2-D the width is the thickness, not part of the mesh.
    fn mesh(self, n: [usize; 3], [l, b, h]: [f64; 3]) -> (Vec<f64>, Vec<u32>) {
        match self.shape.unwrap_or(Shape::H8) {
            s if s.dim() == 2 => mesh_gen::box_mesh(s, [n[0], n[2], 0], [l, h, 0.0]),
            s => mesh_gen::box_mesh(s, n, [l, b, h]),
        }
    }
}

fn cantilever_model(
    method: DynamicsMethod,
    element: Element,
    cells: [usize; 3],
    period: f64,
    dt: f64,
) -> Result<(Model, Vec<u32>)> {
    let (coordinates, connectivity) = element.mesh(cells, [LENGTH, WIDTH, HEIGHT]);
    let dim = element.dim();
    let coords: Vec<[f64; 3]> = coordinates
        .chunks_exact(dim)
        .map(|x| [x[0], x[1], if dim == 3 { x[2] } else { 0.0 }])
        .collect();
    let elements: Vec<Vec<u32>> = connectivity
        .chunks_exact(element.num_nodes())
        .map(<[u32]>::to_vec)
        .collect();
    let node_labels: Vec<u32> = (1..=coords.len() as u32).collect();
    let elem_labels: Vec<u32> = (1..=elements.len() as u32).collect();
    let fixed: Vec<(u32, usize, f64)> = coords
        .iter()
        .enumerate()
        .filter(|(_, x)| x[0] == 0.0)
        .flat_map(|(n, _)| (0..dim).map(move |dof| (n as u32, dof, 0.0)))
        .collect();
    let tip_nodes: Vec<u32> = coords
        .iter()
        .enumerate()
        .filter(|(_, x)| x[0] == LENGTH)
        .map(|(n, _)| n as u32)
        .collect();
    if tip_nodes.is_empty() {
        return Err(Error::Mesh(
            "cantilever mesh has no nodes at its free tip".into(),
        ));
    }
    let load_per_node = LOAD / tip_nodes.len() as f64;
    let point_loads = tip_nodes.iter().map(|&n| (n, 1, load_per_node)).collect();
    let elem_set: Vec<u32> = (0..elements.len() as u32).collect();
    let element_type = match element.shape {
        None if element.reduced => ElementType::Hex8Reduced,
        None => ElementType::Hex8,
        Some(shape) => ElementType::solid(shape).with_integration(if element.reduced {
            Integration::Reduced
        } else {
            Integration::Full
        }),
    };
    let mut model = Model {
        title: format!("GPU {} cantilever dynamics", element.name()),
        coords,
        node_labels,
        elements,
        elem_types: vec![element_type; elem_labels.len()],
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
            thickness: WIDTH,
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
                initial: dt.min(period),
                period,
                min: (dt * 1.0e-3).min(period),
                max: dt,
            },
            point_loads,
            gravity: Vec::new(),
        }),
        ..Model::default()
    };
    model.node_sets.insert("TIP".into(), tip_nodes.clone());
    Ok((model, tip_nodes))
}

fn main() -> Result<()> {
    let mut implicit = false;
    let mut f64_mode = false;
    let mut cells = None;
    let mut period = 2.0e-3;
    let mut dt = 1.0e-4;
    let mut csv_path = PathBuf::from("cantilever_dynamics.csv");
    let element = Element::from_args()?;
    let mut args = std::env::args_os().skip(1);
    let mut positional = Vec::new();
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--implicit") => implicit = true,
            Some("--f64") => f64_mode = true,
            Some("--shape") => {
                if args.next().is_none() {
                    return Err(Error::Input("--shape needs an element name".into()));
                }
            }
            Some("--t") => {
                period = parse_option_value("--t", args.next())?;
            }
            Some("--dt") => {
                dt = parse_option_value("--dt", args.next())?;
            }
            Some(value) if value.starts_with('-') => {
                return Err(Error::Input(format!(
                    "unknown option {value}; usage: cantilever_dynamics [--implicit] [--shape <name>] [nx ny nz] [--t <time>] [--dt <increment>] [--f64] [output.csv]"
                )));
            }
            _ => positional.push(arg),
        }
    }
    let mut counts = Vec::new();
    let mut paths = Vec::new();
    for arg in positional {
        if let Some(text) = arg.to_str() {
            if text.parse::<f64>().is_ok() {
                let count = text.parse::<usize>().map_err(|_| {
                    Error::Input(format!(
                        "element counts must be positive integers; got '{text}'"
                    ))
                })?;
                counts.push(count);
                continue;
            }
        }
        paths.push(PathBuf::from(arg));
    }
    if !counts.is_empty() {
        if counts.len() != 3 {
            return Err(Error::Input(
                "provide exactly three element counts: nx ny nz".into(),
            ));
        }
        if counts.contains(&0) {
            return Err(Error::Input(
                "element counts nx ny nz must all be positive".into(),
            ));
        }
        cells = Some([counts[0], counts[1], counts[2]]);
    }
    if paths.len() > 1 {
        return Err(Error::Input("provide at most one CSV output path".into()));
    }
    if let Some(path) = paths.pop() {
        csv_path = path;
    }
    if !(period.is_finite() && period > 0.0) {
        return Err(Error::Input("--t must be positive and finite".into()));
    }
    if !(dt.is_finite() && dt > 0.0) {
        return Err(Error::Input("--dt must be positive and finite".into()));
    }
    let method = if implicit {
        DynamicsMethod::Implicit
    } else {
        DynamicsMethod::Explicit
    };
    let cells = cells.unwrap_or_else(|| {
        if element.shape.is_some_and(|shape| shape.is_quadratic()) {
            [4, 1, 1]
        } else {
            [8, 2, 2]
        }
    });
    let (model, original_tip_nodes) = cantilever_model(method, element, cells, period, dt)?;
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
    let tip_y_dofs: Vec<usize> = original_tip_nodes
        .iter()
        .filter_map(|&n| analysis.node_map[n as usize])
        .map(|n| analysis.data.dof(n as usize, 1))
        .collect();
    if tip_y_dofs.is_empty() {
        return Err(Error::Mesh(
            "cantilever tip nodes are not used by elements".into(),
        ));
    }
    let tip_node_count = tip_y_dofs.len() as f64;
    let divisions = if element.dim() == 2 {
        format!("{}x{} (2D)", cells[0], cells[2])
    } else {
        format!("{}x{}x{}", cells[0], cells[1], cells[2])
    };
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
    println!("GPU device: {} [{precision:?}]", ctx.describe());
    println!(
        "mesh: {} {} elements, {} nodes, {} dofs; divisions {divisions} (GPU setup {:.1} ms)",
        element.name(),
        analysis.data.num_elements(),
        analysis.data.num_nodes(),
        analysis.data.num_dofs(),
        setup_time.as_secs_f64() * 1e3
    );
    println!("\n   step        t  Newton  shortened  GMRES/CG");
    let start = Instant::now();
    let stats = Dynamics::new(
        &mut analysis.data,
        &analysis.plugins,
        &analysis.mass,
        &analysis.prescribed,
    )?
    .gpu(&assembler)
    .solve_with_step_stats(&options, |step, displacement, velocity| {
        let tip_displacement =
            tip_y_dofs.iter().map(|&dof| displacement[dof]).sum::<f64>() / tip_node_count;
        let tip_velocity =
            tip_y_dofs.iter().map(|&dof| velocity[dof]).sum::<f64>() / tip_node_count;
        writeln!(
            output,
            "{:.9e},{:.9e},{:.9e}",
            step.time, tip_displacement, tip_velocity
        )
        .map_err(|e| Error::Input(format!("cannot write {}: {e}", csv_path.display())))?;
        println!(
            "{:7} {:10.4e} {:7} {:10} {:9}",
            step.step, step.time, step.newton_iterations, step.shortened, step.linear_iterations
        );
        Ok(())
    })?;
    output
        .flush()
        .map_err(|e| Error::Input(format!("cannot flush {}: {e}", csv_path.display())))?;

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

fn parse_option_value(option: &str, value: Option<std::ffi::OsString>) -> Result<f64> {
    let value = value
        .and_then(|v| v.into_string().ok())
        .ok_or_else(|| Error::Input(format!("{option} needs a positive finite number")))?;
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| Error::Input(format!("{option} needs a positive finite number")))
}
