//! A clamped steel beam under a load at its tip that grows in proportion to time, by explicit
//! or implicit dynamics, assembled on the GPU.
//!
//! The beam swings about the static deflection. The result is compared with the exact solution
//! of Euler-Bernoulli beam theory, the sum over the modes. The element beam also shears, and
//! linear elements on the coarse default mesh are much too stiff in bending: use `--shape h20`.
//!
//! `cargo run --release --example cantilever_dynamics -- [--explicit | --implicit] [--cells <nx> <ny> <nz>] [--shape <name>] [--t <s>] [--dt <s>] [--f64] [--out <folder>]`
//!
//! * `--explicit` (default): central difference. The stability limit can reduce the step.
//! * `--implicit`: Newmark with average acceleration.
//! * `--t`: end of the time, 2e-3 by default. The first period of the beam is about 0.12.
//! * `--dt`: first and largest time step, 1e-4 by default.
//! * `--shape` is `h8` (default), `h20`, `h27`, `t4`, `t10`, or in plane strain `t3`, `q4`, `q8`,
//!   `q9`; `h8r`, `h20r`, `h27r`, `t10r`, `q8r` and `q9r` use reduced integration.
//! * `--cells` are those along the length, width and height; 2-D ignores `ny`.
//! * `--f64`: assembly in f64.
//!
//! Writes the mean displacement and velocity of the tip after each step, and those of beam
//! theory, to `cantilever_dynamics.csv` in `output/cantilever_dynamics` or the folder of `--out`.
//! `python3 scripts/plot/cantilever_dynamics.py` runs both methods and plots them.

#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/output.rs"]
mod output;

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
use std::time::Instant;

const LENGTH: f64 = 10.0;
const WIDTH: f64 = 1.0;
const HEIGHT: f64 = 1.0;
const YOUNG: f64 = 210e9;
const POISSON: f64 = 0.3;
const DENSITY: f64 = 7850.0;
const LOAD: f64 = -1.0e4;

/// Element chosen on the command line.
#[derive(Clone, Copy, Debug)]
struct Element {
    shape: Shape,
    reduced: bool,
}

impl Element {
    /// `h8`, `h20`, `h20r`, ...
    fn parse(name: &str) -> Result<Self> {
        use Shape::*;
        let full = [H8, H20, H27, T4, T10, T3, Q4, Q8, Q9].map(|s| (s, false));
        let reduced = [H8, H20, H27, T10, Q8, Q9].map(|s| (s, true));
        let mut all =
            (full.into_iter().chain(reduced)).map(|(shape, reduced)| Self { shape, reduced });
        let names = || all.clone().map(Self::name).collect::<Vec<_>>().join(", ");
        let message = format!("--shape needs one of {}; got '{name}'", names());
        (all.find(|e| e.name() == name.to_lowercase())).ok_or(Error::Input(message))
    }
    /// The value of `--shape`.
    fn name(self) -> String {
        let r = if self.reduced { "r" } else { "" };
        format!("{}{r}", self.shape.name())
    }
    /// Beam along x; the last coordinate is the height. In 2-D the width is the thickness,
    /// not part of the mesh.
    fn mesh(self, n: [usize; 3]) -> (Vec<f64>, Vec<u32>) {
        match self.shape.dim() {
            2 => mesh_gen::box_mesh(self.shape, [n[0], n[2], 0], [LENGTH, HEIGHT, 0.0]),
            _ => mesh_gen::box_mesh(self.shape, n, [LENGTH, WIDTH, HEIGHT]),
        }
    }
}

struct Args {
    method: DynamicsMethod,
    element: Element,
    cells: [usize; 3],
    period: f64,
    dt: f64,
    precision: Precision,
}

impl Args {
    fn parse() -> Result<Self> {
        let bad = |m: String| Err(Error::Input(m));
        let mut a = Self {
            method: DynamicsMethod::Explicit,
            element: Element::parse("h8")?,
            cells: [0; 3],
            period: 2e-3,
            dt: 1e-4,
            precision: Precision::F32,
        };
        let (mut cells, mut method) = (Vec::new(), None);
        let mut args = std::env::args().skip(1).peekable();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--explicit" | "--implicit" => {
                    a.method = match arg.as_str() {
                        "--implicit" => DynamicsMethod::Implicit,
                        _ => DynamicsMethod::Explicit,
                    };
                    if method.replace(a.method).is_some_and(|m| m != a.method) {
                        return bad("choose one of --explicit and --implicit".into());
                    }
                }
                "--cells" => cells = mesh_args::counts(&arg, &mut args).map_err(Error::Input)?,
                "--shape" => a.element = Element::parse(&args.next().unwrap_or_default())?,
                "--t" => a.period = positive(&arg, args.next())?,
                "--dt" => a.dt = positive(&arg, args.next())?,
                "--f64" => a.precision = Precision::F64,
                "--out" => _ = args.next(), // read by `output::folder`
                _ => return bad(mesh_args::unknown(&arg, "--cells <nx> <ny> <nz>")),
            }
        }
        a.cells = match cells[..] {
            [nx, ny, nz] => [nx, ny, nz],
            [] if a.element.shape.is_quadratic() => [4, 1, 1],
            [] => [8, 2, 2],
            _ => return bad("--cells needs three numbers, nx ny nz".into()),
        };
        Ok(a)
    }
}

fn positive(option: &str, value: Option<String>) -> Result<f64> {
    (value.and_then(|v| v.parse().ok()))
        .filter(|v: &f64| v.is_finite() && *v > 0.0)
        .ok_or_else(|| Error::Input(format!("{option} needs a positive number")))
}

/// Clamped beam by Euler-Bernoulli with the load `LOAD t / period` at the tip.
struct Beam {
    /// For each mode its angular frequency and its share of the deflection for a unit load.
    modes: Vec<(f64, f64)>,
    rate: f64,
}

impl Beam {
    /// `plane_strain` for 2-D models.
    fn new(plane_strain: bool, period: f64) -> Self {
        let young = match plane_strain {
            true => YOUNG / (1.0 - POISSON * POISSON),
            false => YOUNG,
        };
        let stiffness = young * WIDTH * HEIGHT.powi(3) / 12.0;
        let mass = DENSITY * WIDTH * HEIGHT * LENGTH;
        let modes = (0..20).map(|n| {
            // root of cos(b) + 1 / cosh(b) = 0
            let mut b = (n as f64 + 0.5) * std::f64::consts::PI;
            for _ in 0..50 {
                let slope = -b.sin() - b.tanh() / b.cosh();
                b -= (b.cos() + 1.0 / b.cosh()) / slope;
            }
            let omega = (b / LENGTH).powi(2) * (stiffness * LENGTH / mass).sqrt();
            // the square of a mode is 4 at the tip and 1 on average
            (omega, 4.0 / (mass * omega * omega))
        });
        Self {
            modes: modes.collect(),
            rate: LOAD / period,
        }
    }
    /// Displacement and velocity of the tip.
    fn tip(&self, t: f64) -> (f64, f64) {
        let (mut u, mut v) = (0.0, 0.0);
        for (omega, share) in &self.modes {
            u += self.rate * share * (t - (omega * t).sin() / omega);
            v += self.rate * share * (1.0 - (omega * t).cos());
        }
        (u, v)
    }
    /// The longest period.
    fn period(&self) -> f64 {
        std::f64::consts::TAU / self.modes[0].0
    }
}

fn cantilever_model(
    method: DynamicsMethod,
    element: Element,
    cells: [usize; 3],
    period: f64,
    dt: f64,
) -> Result<(Model, Vec<u32>)> {
    let (coordinates, connectivity) = element.mesh(cells);
    let dim = element.shape.dim();
    let coords: Vec<[f64; 3]> = coordinates
        .chunks_exact(dim)
        .map(|x| [x[0], x[1], if dim == 3 { x[2] } else { 0.0 }])
        .collect();
    let elements: Vec<Vec<u32>> = connectivity
        .chunks_exact(element.shape.num_nodes())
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
    let integration = match element.reduced {
        true => Integration::Reduced,
        false => Integration::Full,
    };
    let element_type = ElementType::solid(element.shape).with_integration(integration);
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
    let args = Args::parse()?;
    let Args {
        method,
        element,
        cells,
        period,
        dt,
        precision,
    } = args;
    let csv_path = output::folder("cantilever_dynamics")?.join("cantilever_dynamics.csv");
    let beam = Beam::new(element.shape.dim() == 2, period);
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
    let divisions = if element.shape.dim() == 2 {
        format!("{}x{} (2D)", cells[0], cells[2])
    } else {
        format!("{}x{}x{}", cells[0], cells[1], cells[2])
    };
    let output = File::create(&csv_path)
        .map_err(|e| Error::Input(format!("cannot create {}: {e}", csv_path.display())))?;
    let mut output = BufWriter::new(output);
    writeln!(output, "time,tip_uy,tip_vy,beam_uy,beam_vy")
        .map_err(|e| Error::Input(format!("cannot write {}: {e}", csv_path.display())))?;

    let options = DynamicsOptions {
        method,
        increments,
        newton: NewtonOptions {
            tol: match precision {
                Precision::F32 => 1e-4,
                Precision::F64 => 1e-8,
            },
            ..NewtonOptions::default()
        },
        ..DynamicsOptions::default()
    };
    println!("device: {} [{precision:?}]", ctx.describe());
    println!(
        "mesh: {} {} elements, {} nodes, {} dofs; divisions {divisions} (GPU setup {:.1} ms)",
        element.name(),
        analysis.data.num_elements(),
        analysis.data.num_nodes(),
        analysis.data.num_dofs(),
        setup_time.as_secs_f64() * 1e3
    );
    println!(
        "load: {LOAD:e} N at the tip, reached at t = {period:e} s; first period of the beam \
         {:.3e} s",
        beam.period()
    );
    println!(
        "\nfor each time step: Newton iterations, how often the line search shortened one, CG \
         iterations;\ntip: mean displacement and velocity along the load, and the displacement \
         by beam theory\n"
    );
    println!("   step     t [s]  Newton  shortened     CG      u [m]    v [m/s]   beam u [m]");
    let start = Instant::now();
    let (mut difference, mut size) = (0.0f64, 0.0f64);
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
        let exact = beam.tip(step.time);
        difference = difference.max((tip_displacement - exact.0).abs());
        size = size.max(exact.0.abs());
        writeln!(
            output,
            "{:.9e},{:.9e},{:.9e},{:.9e},{:.9e}",
            step.time, tip_displacement, tip_velocity, exact.0, exact.1
        )
        .map_err(|e| Error::Input(format!("cannot write {}: {e}", csv_path.display())))?;
        println!(
            "{:7} {:9.3e} {:7} {:10} {:6} {:10.3e} {:10.3e} {:12.3e}",
            step.step,
            step.time,
            step.newton_iterations,
            step.shortened,
            step.linear_iterations,
            tip_displacement,
            tip_velocity,
            exact.0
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
    println!(
        "largest difference from beam theory: {:.1} % of the largest deflection",
        100.0 * difference / size
    );
    if stats.amg_setups > 0 {
        println!(
            "\n{} AMG setups, {:.2} s; hierarchy of the last one:\n{}",
            stats.amg_setups, stats.amg_setup_seconds, stats.amg_report
        );
    }
    let mut memory = MemoryReport::new("Dynamics memory footprint summary");
    memory.extend(analysis.data.memory_report());
    memory.extend(assembler.memory_report());
    println!("\n{memory}");
    println!(
        "persistent GPU buffers: {}\noutput: {}",
        fmt_bytes(assembler.device_bytes()),
        csv_path.display()
    );
    Ok(())
}
