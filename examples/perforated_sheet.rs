//! Ductile tearing of a thin steel sheet with a circular hole in tension: plane stress with
//! the material of Gurson, Tvergaard and Needleman (GTN), at large strain.
//!
//! The sheet is 40 mm wide, 80 mm long and 2 mm thick, the hole has a diameter of 10 mm. Two
//! opposite edges move apart and are free to contract. The hole becomes a long oval. The
//! strain is largest at its sides, where the sheet also becomes thinner, voids open and join,
//! and a crack runs from there to the edges. A quarter of the sheet is modelled.
//!
//! Elasticity and hardening are those of the example `necking`, and the voids those of
//! Tvergaard and Needleman (from memory, please check), not fitted to this steel.
//!
//! * **`--updated-lagrangian`** (default) and **`--total-lagrangian`** are finite strain and
//!   give the same results, but the output `stress` is then the second Piola-Kirchhoff stress,
//!   so `von_mises` is left out.
//! * **`--small-strain`** ignores in the equilibrium that the sheet becomes thinner. The force
//!   is then too large, and the sheet tears later and more slowly. Only for comparison: the
//!   strains exceed 100 %.
//!
//! In plane stress each integration point finds the strain through the thickness by itself,
//! so that there is no stress in this direction. `--shape h20r` is the check of that: half the
//! thickness with one layer of 3-D elements, free to become thinner. The forces agree until the
//! sheet begins to neck locally next to the hole. Such a neck is about as wide as the sheet is
//! thick. Plane stress knows nothing of that length and makes the neck as narrow as one row of
//! elements, so it carries less from there on.
//!
//! # Fracture
//!
//! Failed elements keep 2 % of their strength and are not removed. The crack is as wide as one
//! row of elements, so from the first failure on the results depend on the mesh, and a little
//! on the increments. The run ends when the sheet is torn, at the prescribed elongation, or
//! when also tiny increments fail.
//!
//! # Running
//!
//! `cargo run --release --example perforated_sheet -- [--cells <n>] [--updated-lagrangian | --total-lagrangian | --small-strain] [--shape <name>] [--elongation <mm>] [--steps <n>] [--f0 <porosity>] [--fN <porosity>] [--no-coalescence] [--no-voids] [--amg] [--f32 | --f64] [--cpu] [--out <folder>] [--e <file>]`
//!
//! * `--cells`: along an eighth of the hole, twice as many from the hole to the edge. Default 6,
//!   for linear elements 12, for `t15` 3.
//! * `--shape`: `q8r` (default), `t3`, `t6`, `t15`, `q4`, `q8`, `q9`, `q9r` in plane stress, or `h20r` in 3-D.
//!   `r` is reduced integration.
//! * `--elongation`: of the sheet, default 9 mm, in small strain 6 mm, in 90 increments
//!   (`--steps`).
//! * `--f0`: porosity at the start, default 0. `--fN`: porosity that nucleates, default 0.04.
//!   `--no-coalescence`: voids do not join. `--no-voids`: for comparison.
//!
//! `--e <file>` only exports the model as an Abaqus input file, which `prisma --i <file>` runs.
//!
//! `K` is unsymmetric and, once the sheet softens, indefinite. The linear systems are solved
//! with GMRES on the CPU, preconditioned by an incomplete LU, or with `--amg` by SA-AMG. The
//! assembly runs on the GPU, or with `--cpu` on the CPU.
//!
//! Prints one line for each increment, and at the end the results, a summary of the solver and
//! the memory footprint. Writes `perforated_sheet.csv` and the deformation as a series for
//! ParaView, `steps.vtk.series`, to `output/perforated_sheet` or the folder of `--out`.

#[path = "common/amg_pcg.rs"]
mod amg_pcg;
#[path = "common/export.rs"]
mod export;
#[path = "common/host.rs"]
mod host;
#[path = "common/lagrangian.rs"]
mod lagrangian;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/precision.rs"]
mod precision;
#[path = "common/series.rs"]
mod series;

use amg_pcg::Solver;
use lagrangian::Strain;
use prisma::elements::{Integration, Shape, SolidPlugin, StressState};
use prisma::gpu::{GpuAssembler, Precision};
use prisma::materials::{Gtn, GtnParameters, IsotropicHardening};
use prisma::mesh_gen::{convert, extrude_q4, midpoint, on_circles};
use prisma::model::{ElementType, Increments, Law, Material, Plasticity, Step, StepProcedure};
use prisma::newton::Criterion;
use prisma::statics::{LineSearch, Statics, StaticsOptions};
use prisma::*;
use series::Series;
use std::f64::consts::FRAC_PI_4;
use std::fmt::Write;
use std::time::Instant;

/// mm
const HOLE: f64 = 5.0; // radius
const HALF_WIDTH: f64 = 20.0;
const HALF_LENGTH: f64 = 40.0;
const THICKNESS: f64 = 2.0;
/// The steel of `necking`, MPa.
const YOUNG: f64 = 206_900.0;
const POISSON: f64 = 0.29;
const S0: f64 = 450.0;
const S1: f64 = 715.0;
const H: f64 = 129.24;
const D: f64 = 16.93;
/// Points of the hardening curve, up to where only the linear part is left.
const POINTS: usize = 60;

/// An increment is halved at most this often in a row.
const MAX_CUTS: usize = 10;
/// The sheet counts as torn when the force is this fraction of the largest one.
const TORN: f64 = 0.1;
/// Files of the series, about.
const FILES: usize = 40;

/// Element averages that are printed.
const STRAIN: &str = "equivalent_plastic_strain";
const POROSITY: &str = "porosity";

/// Name, shape and reduced integration.
const SHAPES: [(&str, Shape, bool); 9] = [
    ("q8r", Shape::Q8, true),
    ("t3", Shape::T3, false),
    ("t6", Shape::T6, false),
    ("t15", Shape::T15, false),
    ("q4", Shape::Q4, false),
    ("q8", Shape::Q8, false),
    ("q9", Shape::Q9, false),
    ("q9r", Shape::Q9, true),
    ("h20r", Shape::H20, true),
];

fn yield_stress(p: f64) -> f64 {
    S0 + H * p + (S1 - S0) * (1.0 - (-D * p).exp())
}

fn flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}
fn option(name: &str, default: f64) -> Result<f64> {
    let mut args = std::env::args().skip_while(|a| a != name);
    if args.next().is_none() {
        return Ok(default);
    }
    let value = args.next().and_then(|v| v.parse().ok());
    (value.filter(|v| *v >= 0.0 && f64::is_finite(*v)))
        .ok_or_else(|| Error::Input(format!("{name} needs a number that is not negative")))
}

/// The number of cells, if given. Fails for options that do not exist.
fn cells() -> Result<Option<usize>> {
    let values = [
        "--shape",
        "--elongation",
        "--steps",
        "--f0",
        "--fN",
        "--out",
        "--e",
    ];
    let mut flags = vec!["--no-coalescence", "--no-voids", "--amg", "--cpu"];
    flags.extend(precision::FLAGS);
    flags.extend(Strain::FLAGS);
    let mut cells = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--cells" {
            cells = Some(mesh_args::count(&a, &mut args).map_err(Error::Input)?);
        } else if values.contains(&a.as_str()) {
            args.next();
        } else if !flags.contains(&a.as_str()) {
            return Err(Error::Input(mesh_args::unknown(&a, "--cells <n>")));
        }
    }
    precision::wanted().map_err(Error::Input)?;
    Ok(cells)
}

fn shape() -> Result<(Shape, bool)> {
    let mut args = std::env::args().skip_while(|a| a != "--shape");
    let name = match args.next() {
        None => SHAPES[0].0.to_string(),
        Some(_) => args.next().unwrap_or_default().to_lowercase(),
    };
    let found = SHAPES.iter().find(|s| s.0 == name);
    found.map(|s| (s.1, s.2)).ok_or_else(|| {
        let names = SHAPES.map(|s| s.0).join(", ");
        Error::Input(format!("--shape needs one of {names}; got '{name}'"))
    })
}

fn voids() -> Result<GtnParameters> {
    let defaults = GtnParameters::default();
    let mut voids = GtnParameters {
        initial_porosity: option("--f0", defaults.initial_porosity)?,
        nucleated_porosity: option("--fN", defaults.nucleated_porosity)?,
        ..defaults
    };
    if flag("--no-coalescence") {
        voids.coalescence = None;
    }
    if flag("--no-voids") {
        (voids.initial_porosity, voids.nucleated_porosity) = (0.0, 0.0);
    }
    Ok(voids)
}

/// A quarter of the sheet, with the centre of the hole at the origin and the tension in
/// direction y. Rays from the hole, `n` in each eighth of the circle, to a square, and rows of
/// rectangles from there to the end. The first `2 n` elements of the Q4 mesh, or their
/// successors, lie next to the axis x, where the crack runs.
fn mesh(shape: Shape, n: usize) -> (Vec<f64>, Vec<u32>) {
    let rings = 2 * n;
    let (mut coords, mut conn) = (Vec::new(), Vec::new());
    for i in 0..=2 * n {
        // finer towards the crack
        let t = i as f64 / n as f64;
        let angle = FRAC_PI_4 * if t < 1.0 { t * (0.6 + 0.4 * t) } else { t };
        let (sin, cos) = angle.sin_cos();
        let edge = HALF_WIDTH / sin.max(cos);
        for j in 0..=rings {
            // finer towards the hole
            let s = j as f64 / rings as f64;
            let r = HOLE + (edge - HOLE) * s * (0.6 + 0.4 * s);
            coords.extend([r * cos, r * sin]);
        }
    }
    let id = |i: usize, j: usize| (i * (rings + 1) + j) as u32;
    for i in 0..2 * n {
        for j in 0..rings {
            conn.extend([id(i, j), id(i, j + 1), id(i + 1, j + 1), id(i + 1, j)]);
        }
    }
    // from the upper edge of the square, right to left
    let rows = n;
    let mut below: Vec<u32> = (n..=2 * n).map(|i| id(i, rings)).collect();
    for row in 1..=rows {
        let y = HALF_WIDTH + (HALF_LENGTH - HALF_WIDTH) * row as f64 / rows as f64;
        let above: Vec<u32> = (below.iter())
            .map(|&b| {
                coords.extend([coords[2 * b as usize], y]);
                (coords.len() / 2 - 1) as u32
            })
            .collect();
        for k in 0..n {
            conn.extend([below[k + 1], below[k], above[k], above[k + 1]]);
        }
        below = above;
    }
    let sheet = match shape.dim() {
        2 => (coords, conn),
        _ => extrude_q4(&coords, &conn, 1, 0.5 * THICKNESS),
    };
    convert(shape, sheet, |x| {
        // the hole stays round, also through the thickness
        let on_hole = |x: &&[f64]| (x[0].hypot(x[1]) - HOLE).abs() < 1e-9;
        if !x.iter().all(on_hole) {
            return midpoint(x);
        }
        let plane: Vec<&[f64]> = x.iter().map(|x| &x[..2]).collect();
        let mut at = on_circles(&plane);
        at.extend(&midpoint(x)[2..]);
        at
    })
}

/// Yield stress and plastic strain, as a table. Beyond it the slope is [`H`].
fn curve() -> Vec<(f64, f64)> {
    (0..POINTS)
        .map(|i| (i as f64 / (POINTS - 1) as f64).powi(2))
        .map(|p| (yield_stress(p), p))
        .collect()
}

/// The sheet as a model for an input file (`--e`). `end` are the nodes that move.
fn model(
    data: &GlobalData,
    (shape, reduced): (Shape, bool),
    strain: Strain,
    voids: GtnParameters,
    end: Vec<u32>,
    (elongation, steps): (f64, usize),
) -> Model {
    let dim = shape.dim();
    let mut element = ElementType::solid(shape);
    if reduced {
        element = element.with_integration(Integration::Reduced);
    }
    if dim == 2 {
        element = element.with_stress_state(StressState::PlaneStress);
    }
    // the curve goes on as a straight line after the table
    let far = 10.0;
    let curve = curve().into_iter().chain([(yield_stress(far), far)]);
    let steel = Material {
        law: Some(Law::Elastic {
            young: YOUNG,
            poisson: POISSON,
        }),
        plasticity: Some(Plasticity::Mises(curve.collect())),
        voids: Some(voids),
        ..Default::default()
    };
    let (thickness, part) = match dim {
        2 => (THICKNESS, "A quarter, plane stress. The force is 2 times"),
        _ => (
            1.0,
            "A quarter, half the thickness in 3-D. The force is 4 times",
        ),
    };
    let x = data.coords();
    let (conn, steel) = (&data.connectivity, ("STEEL", steel));
    let mut m = export::model(element, &x.data, conn, "SHEET", steel, thickness);
    for c in 0..dim {
        let on_plane = |i: &u32| x.get(*i as usize, c).abs() < 1e-9;
        let nodes = (0..data.num_nodes() as u32).filter(on_plane).collect();
        export::prescribe(&mut m, &format!("SYMMETRY{}", c + 1), nodes, c, 0.0);
    }
    export::prescribe(&mut m, "END", end, 1, 0.5 * elongation);
    let size = 1.0 / steps as f64;
    Model {
        title: format!(
            "Tearing of a perforated steel sheet, GTN (mm, N, MPa)\n\
             {part} the reaction at the end in direction 2.\n\
             Written by the example perforated_sheet with --e"
        ),
        step: Some(Step {
            name: "STEP-1".into(),
            procedure: StepProcedure::Static,
            fixed_increments: false,
            nlgeom: !strain.is_small(),
            increments: Increments {
                initial: size,
                period: 1.0,
                min: 1e-3 * size,
                max: size,
            },
            load_history: None,
            point_loads: Vec::new(),
            gravity: Vec::new(),
        }),
        ..m
    }
}

fn largest(data: &GlobalData, field: &str) -> Result<f64> {
    let values = &data.field(field)?.data;
    Ok(values.iter().copied().fold(0.0, f64::max))
}

#[path = "common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "Ductile tearing of a thin steel sheet with a circular hole in tension: plane stress with the material of Gurson, Tvergaard and Needleman (GTN), at large strain.",
        "[--cells <n>] [--updated-lagrangian | --total-lagrangian | --small-strain]
         [--shape <name>] [--elongation <mm>] [--steps <n>] [--f0 <porosity>]
         [--fN <porosity>] [--no-coalescence] [--no-voids] [--amg] [--f32 | --f64]
         [--cpu] [--out <folder>] [--e <file>]",
    ) {
        return Ok(());
    }
    let cells = cells()?;
    let strain = Strain::from_args(&[Strain::Updated, Strain::Total, Strain::Small])?;
    let (shape, reduced) = shape()?;
    let n = cells.unwrap_or(match shape {
        Shape::T15 => 3,
        s if s.is_quadratic() => 6,
        _ => 12,
    });
    let elongation = option("--elongation", if strain.is_small() { 6.0 } else { 9.0 })?;
    let steps = option("--steps", 90.0)? as usize;
    if steps == 0 || elongation == 0.0 {
        return Err(Error::Input("no steps or elongation".into()));
    }
    let voids = voids()?;

    // element, mesh and material
    let table = IsotropicHardening::table(POINTS);
    let law = match strain.is_small() {
        true => Gtn::small_strain(table),
        false => Gtn::finite_strain(table),
    };
    let dim = shape.dim();
    let mut element = strain.solid(shape, law)?;
    if reduced {
        element = element.reduced()?;
    }
    if dim == 2 {
        element = element.plane_stress()?;
    }
    let kernel = ElementKernel::name(&element).to_string();
    let commit = format!("{kernel}_commit"); // accepts the history after each increment
    let (coords, conn) = mesh(shape, n);
    let mut data = GlobalData::new(dim, dim, coords)?;
    let mut kernels = vec![kernel.as_str(), &commit];
    // of the Cauchy stress, which the total Lagrangian formulation does not have
    let von_mises = strain != Strain::Total;
    if von_mises {
        kernels.push("von_mises");
    }
    let elems = data.add_block("sheet", shape.num_nodes(), &conn, &kernels)?;
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element))?;
    if von_mises {
        plugins.add(plugins::VonMisesPlugin)?;
    }
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(YOUNG);
    data.field_mut("poisson_ratio")?.fill(POISSON);
    table.set_curve(&mut data, elems.clone(), &curve())?;
    data.field_mut("hardening_modulus")?.fill(H); // beyond the table
    voids.apply(&mut data, elems)?;
    if dim == 2 {
        data.field_mut("thickness")?.fill(THICKNESS);
    }

    // boundary conditions: symmetry, and the moving end
    let on = |c: usize, x: f64| -> Vec<usize> {
        (0..data.num_nodes())
            .filter(|&i| (data.coords().get(i, c) - x).abs() < 1e-9)
            .collect()
    };
    let end: Vec<usize> = on(1, HALF_LENGTH).iter().map(|i| dim * i + 1).collect();
    if let Some(file) = export::file()? {
        let end = end.iter().map(|d| (d / dim) as u32).collect();
        let load = (elongation, steps);
        let model = model(&data, (shape, reduced), strain, voids, end, load);
        return export::write(&model, &file);
    }
    let mut fixed = Vec::new();
    for c in 0..dim {
        fixed.extend(on(c, 0.0).iter().map(|i| (dim * i + c, 0.0)));
    }
    // the model is this fraction of the sheet, seen from the end
    let parts = if dim == 2 { 2.0 } else { 4.0 };
    // points of the hole on the axes, across and along the tension
    let find = |x: f64, y: f64| {
        (0..data.num_nodes()).find(|&i| {
            let at = data.coords();
            (at.get(i, 0) - x).hypot(at.get(i, 1) - y) < 1e-9
        })
    };
    let (Some(side), Some(top)) = (find(HOLE, 0.0), find(0.0, HOLE)) else {
        unreachable!("the mesh has these nodes")
    };
    // elements next to the axis x with their length on it: the way of the crack
    let path: Vec<(usize, f64)> = (0..data.num_elements())
        .filter_map(|e| {
            let nodes = data.element_nodes(e).iter().map(|&n| n as usize);
            let on_axis = nodes.filter(|&n| data.coords().get(n, 1).abs() < 1e-9);
            let x = on_axis.map(|n| data.coords().get(n, 0));
            let (lo, hi) = x.fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
            (hi - lo > 1e-9).then_some((e, hi - lo))
        })
        .collect();

    // device and solver
    let (ctx, precision) = precision::device(flag("--cpu"), precision::Default::F64)?;
    let asm = (ctx.as_ref())
        .map(|c| GpuAssembler::with_precision(c, &data, &plugins, precision))
        .transpose()?;
    let options = StaticsOptions {
        tol: match precision {
            Precision::F64 => 1e-7,
            Precision::F32 => 1e-4,
        },
        line_search: LineSearch::WhenNeeded,
        max_iter: 12,
        max_iter_line_search: 25,
        criterion: Criterion::Residual, // K is unsymmetric, and there is no potential
        ..Default::default()
    };
    let mut solver = Solver::gmres(!flag("--amg"), fixed.len() + end.len());
    let mut series = Series::from_args("perforated_sheet")?;

    let device = (ctx.as_ref()).map_or("CPU".to_string(), |c| c.describe());
    println!("device    : {device} [{precision:?}]");
    host::print(10);
    let (elements, dofs) = (data.num_elements(), data.num_dofs());
    println!("mesh      : {elements} {kernel} elements, {dofs} dofs");
    println!("strain    : {}", strain.describe());
    println!(
        "thickness : {}",
        match dim {
            2 => "plane stress",
            _ => "3-D, half of it with one layer of elements",
        }
    );
    println!(
        "voids     : f0 = {}, nucleation of {} at a strain of {} +- {}, {}",
        voids.initial_porosity,
        voids.nucleated_porosity,
        voids.nucleation_strain,
        voids.nucleation_deviation,
        match voids.coalescence {
            Some((c, f)) => format!("coalescence from {c}, failure at {f}"),
            None => "no coalescence".into(),
        }
    );
    println!(
        "solver    : Newton, line search if needed, {}",
        match flag("--amg") {
            true => "SA-AMG-GMRES on the CPU",
            false => "GMRES with an incomplete LU on the CPU (if that fails, a complete one in 2-D, SA-AMG in 3-D)",
        }
    );
    println!(
        "
  elongation  of the whole sheet, prescribed
  force       at its ends
  hole        length along the tension and width across it, over the initial diameter
  max p, f    largest equivalent plastic strain of the matrix, and porosity (element averages)
  torn        part of the way from the hole to the edge with a porosity beyond that of failure
  Newton      iterations of Newton's method in this increment
  GMRES       iterations of the linear solver, all Newton iterations together
  cuts        how often the increment was halved because there was no convergence

elongation mm  force kN  hole length  width   max p   max f  torn %  Newton  GMRES  cuts"
    );

    let failure = voids.coalescence.map_or(1.0, |c| c.1);
    let mut csv = String::from(
        "elongation_mm,force_kN,hole_length_ratio,hole_width_ratio,max_plastic_strain,\
         max_porosity,torn\n0,0,1,1,0,0,0\n",
    );
    series.write(&data, 0.0)?;
    let (mut peak, mut first_failure, mut torn_apart) = ((0.0f64, 0.0), None, false);
    let time = Instant::now();
    let full = elongation / steps as f64;
    let (mut done, mut increment) = (0.0, full);
    let mut last: Option<(f64, Vec<f64>)> = None; // increment and its displacement
    let (mut increments, mut cuts, mut solves, mut newton) = (0, 0, 0, 0);
    let mut stopped = None;
    let mut written = 0.0;
    'load: while done < elongation * (1.0 - 1e-9) {
        // meet the elongations of the full increments again after a cut
        let step = (done / full + 1e-6).floor() as usize + 1;
        let target = elongation * step as f64 / steps as f64;
        let start = data.field(names::DISPLACEMENT)?.data.clone();
        let mut tries = 0;
        let stats = loop {
            increment = increment.min(target - done);
            // start from the motion of the last increment
            if let Some((size, du)) = &last {
                let u = &mut data.field_mut(names::DISPLACEMENT)?.data;
                (u.iter_mut().zip(du)).for_each(|(u, d)| *u += d * increment / size);
            }
            let mut bc = fixed.clone();
            bc.extend(end.iter().map(|&d| (d, 0.5 * (done + increment))));
            let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
                solves += 1;
                solver.solve(k, d, rhs, du)
            };
            let result = Statics::new(&mut data, &plugins, &bc)
                .gpu(asm.as_ref())
                .linear_solver(&mut linear)
                .solve(&options);
            let e = match result {
                Ok(stats) => break stats.newton,
                Err(e) => e,
            };
            data.field_mut(names::DISPLACEMENT)?.data = start.clone();
            if tries == MAX_CUTS || increment < 1e-4 * full {
                stopped = Some(e);
                break 'load;
            }
            tries += 1;
            cuts += 1;
            increment *= 0.5;
        };
        done = match target - done < 1.001 * increment {
            true => target,
            false => done + increment,
        };
        increments += 1;
        newton += stats.iterations;
        let u = &data.field(names::DISPLACEMENT)?.data;
        let du = u.iter().zip(&start).map(|(u, s)| u - s).collect();
        last = Some((increment, du));

        // force on the end, before the history moves on
        let r = match &asm {
            Some(asm) => {
                asm.assemble();
                for field in ["stress", STRAIN, POROSITY] {
                    asm.download_field(&mut data, field)?;
                }
                let r = asm.download_residual()?;
                asm.run_stage(COMMIT_STATE);
                r
            }
            None => {
                let r = cpu::assemble(&mut data, &plugins)?.1;
                cpu::run_stage(&mut data, &plugins, COMMIT_STATE)?;
                r
            }
        };
        let force = parts * end.iter().map(|&d| r[d]).sum::<f64>() / 1000.0;
        let u = data.field(names::DISPLACEMENT)?;
        let length = 1.0 + u.get(top, 1) / HOLE;
        let width = 1.0 + u.get(side, 0) / HOLE;
        let (p, f) = (largest(&data, STRAIN)?, largest(&data, POROSITY)?);
        let porosity = data.field(POROSITY)?;
        let failed = path.iter().filter(|(e, _)| porosity.get(*e, 0) >= failure);
        let torn = failed.fold(0.0, |sum, (_, l)| sum + l) / (HALF_WIDTH - HOLE);
        if force > peak.0 {
            peak = (force, done);
        }
        if f >= failure && first_failure.is_none() {
            first_failure = Some((done, force));
        }
        println!(
            "{done:13.4}  {force:8.3}  {length:11.4}  {width:5.3}  {p:6.3}  {f:6.4}  {:6.1}  {:6}  {:5}  {tries:4}",
            100.0 * torn,
            stats.iterations,
            stats.linear_iterations,
        );
        writeln!(csv, "{done},{force},{length},{width},{p},{f},{torn}")
            .expect("writing to a string");
        torn_apart = force < TORN * peak.0;
        if done - written >= (elongation / FILES as f64) * (1.0 - 1e-9) || torn_apart {
            cpu::run_stage(&mut data, &plugins, Stage::PostProcess)?;
            series.write(&data, done)?;
            written = done;
        }
        if torn_apart {
            let percent = 100.0 * TORN;
            println!("the sheet is torn: the force is below {percent} % of the largest one");
            break;
        }
        if tries == 0 {
            increment = (2.0 * increment).min(full);
        }
    }
    let time = time.elapsed().as_secs_f64();
    if written < done && !torn_apart {
        cpu::run_stage(&mut data, &plugins, Stage::PostProcess)?;
        series.write(&data, done)?;
    }

    if let Some(e) = &stopped {
        println!("\nSTOPPED at {done:.4} mm, where also tiny increments fail: {e}");
    }
    println!(
        "\nlargest force       : {:.2} kN at {:.2} mm",
        peak.0, peak.1
    );
    match first_failure {
        Some((u, f)) => println!("first failure       : at {u:.2} mm, {f:.2} kN"),
        None => println!("first failure       : none"),
    }
    println!(
        "\nsolve   : {increments} increments, {cuts} cuts, {newton} Newton iterations and {} more \
         in tries that failed, {time:.1} s",
        solves - newton
    );
    solver.print_summary();
    let table = series.path("perforated_sheet.csv");
    std::fs::write(&table, csv)
        .map_err(|e| Error::Input(format!("cannot write the result: {e}")))?;
    println!("output  : {}", table.display());
    series.print("the elongation in mm");
    solver.print_memory(&data, asm.as_ref());
    Ok(())
}
