//! Consolidation of a layer of saturated clay, compared with Terzaghi's solution.
//!
//! A wide load is placed on a layer of clay. Its water cannot leave at once, so at first the
//! water carries the whole load and nothing settles. Then the water is squeezed out through
//! the surface, the load moves to the soil skeleton, and the layer settles, over months or years.
//!
//! The load is wide compared to the layer, so nothing moves sideways and a column of the
//! layer is enough. The base is impermeable and fixed, and the pressure at the top is zero.
//!
//! # Exact solution
//!
//! Terzaghi (1923), with the time factor `T = cv t / H^2`, the coefficient of consolidation
//! `cv = k / (gamma_w (1/Eoed + S))`, the storage `S = n / Kw` of compressible water and
//! `M = pi (m + 1/2)`, `m = 0, 1, ...`:
//!
//! ```text
//! p(z, t) = p0 sum 2/M sin(M z/H) exp(-M^2 T)      excess pressure at the depth z
//! U(t)    = 1 - sum 2/M^2 exp(-M^2 T)              part of the consolidation that is over
//! p0      = q / (1 + S Eoed)                       at the start
//! w(z, t) = (q (H - z) - p0 H sum 2/M^2 cos(M z/H) exp(-M^2 T)) / Eoed      settlement at the depth z
//! ```
//!
//! # Running
//!
//! `cargo run --release --example consolidation -- [options]`
//!
//! | option | | default |
//! |---|---|---|
//! | `--cells <n>` | over the height | 20 |
//! | `--height <m>` | thickness `H` of the layer | 5 |
//! | `--load <kPa>` | load `q` | 100 |
//! | `--young <kPa>`, `--poisson <nu>` | of the skeleton | 5000, 0.3 |
//! | `--permeability <m/s>` | `k` | 1e-9 |
//! | `--bulk-modulus <kPa>` | of the water, `Kw`; about 2.2e6, much less with air in it | incompressible |
//! | `--porosity <n>` | part of the volume that is water, between 0 and 1, for `--bulk-modulus` | 0.4 |
//! | `--time-factor <T>` | when to stop | 2 |
//! | `--steps <n>` | time steps, each longer than the last by the same factor | 60 |
//! | `--shape <name>` | `q8`, `q9`, `t6`, `h20`, `h27`, `t10`; append `r` for reduced integration (not `t6`) | `q8r` |
//! | `--out <folder>` | for all results | `output/consolidation` |
//! | `--e <file>` | only export the problem as an input file for `prisma --i <file>` | |
//! | `--f32`, `--f64`, `--cpu` | assemble on the GPU in this precision, or on the CPU in f64 | GPU, f64 if it can |
//!
//! The first step is `h^2 / (6 cv)` with the cell height `h`: shorter ones make the pressure
//! overshoot below the surface, because the mesh cannot resolve the thin layer that has drained.
//!
//! `K` is indefinite, so the linear systems are solved with GMRES on the CPU, preconditioned by
//! an incomplete LU.
//!
//! All results are written to the folder of `--out`, `output/consolidation` if not given:
//! `consolidation.csv`, the table with the exact solution, `consolidation.vtk`, the state at the
//! end, and `step_*.vtk`, the state after each step. Open `steps.vtk.series` there in ParaView; its
//! time is in days. Step 0 is that before the load, without pressure.
//!
//! # Fields in the VTK files
//!
//! Those that have to do with the water, besides `displacement`:
//!
//! | field | at | |
//! |---|---|---|
//! | `pressure` | nodes | pressure of the water in kPa, positive in compression, in excess of the hydrostatic one: 0 is the state before loading, not soil without water. Smooth, the best one for contours |
//! | `pore_pressure` | elements | the same, average of the element |
//! | `stress` | elements | effective stress, that of the soil skeleton, positive in tension: xx, yy, zz, xy, yz, xz. The total vertical stress is the vertical component (yy, in 3-D zz) minus `pore_pressure`, and equals minus the load once that is placed |
//! | `water_velocity` | elements | Darcy's velocity in m/s, where the water flows to |
//! | `external_flow` | nodes | volume of water supplied, here 0 |
//! | `pore_water` | elements | not a result but the parameters: `k / gamma_w` in x, y and z, the storage `S = n / Kw`, and the weight of the water in x, y and z, here 0 because the pressure is the excess one |
//! | `pore_water_old` | nodes | displacement and pressure at the start of the step, for the time integration |
//! | `terzaghi_pressure` | nodes | exact solution for `pressure` at the time of the file |
//! | `terzaghi_displacement` | nodes | exact solution for `displacement` |
//!
//! To compare, plot `pressure` and `terzaghi_pressure` over the height with *Plot Over Line*, or
//! subtract them with the *Calculator*.

#[path = "common/amg_pcg.rs"]
mod amg_pcg;
#[path = "common/export.rs"]
mod export;
#[path = "common/host.rs"]
mod host;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/precision.rs"]
mod precision;
#[path = "common/series.rs"]
mod series;

use amg_pcg::Solver;
use prisma::elements::pore_water::{begin_step, idle_dofs, interpolate_pressure, pressure_dof};
use prisma::elements::{
    Integration, PoreWater, PoreWaterParameters, PoreWaterPlugin, Shape, Solid, SolidPlugin,
};
use prisma::gpu::{GpuAssembler, Precision};
use prisma::materials::LinearElastic;
use prisma::model::{Amplitude, Law, LoadCurve, Material, Step, StepProcedure, Water};
use prisma::newton::Criterion;
use prisma::statics::{Statics, StaticsOptions};
use prisma::*;
use series::Series;
use std::f64::consts::PI;
use std::time::Instant;

/// kN/m3
const WATER: f64 = 9.81;
const DAY: f64 = 86400.0;

const OPTIONS: [&str; 12] = [
    "--height",
    "--load",
    "--young",
    "--poisson",
    "--permeability",
    "--bulk-modulus",
    "--porosity",
    "--out",
    "--e",
    "--time-factor",
    "--steps",
    "--shape",
];

fn flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}
fn text(name: &str) -> Option<String> {
    let mut args = std::env::args().skip_while(|a| a != name);
    args.next()?;
    Some(args.next().unwrap_or_default())
}
fn option(name: &str, default: f64) -> Result<f64> {
    let Some(v) = text(name) else {
        return Ok(default);
    };
    let value = v.parse().ok().filter(|v: &f64| *v > 0.0 && v.is_finite());
    value.ok_or_else(|| Error::Input(format!("{name} needs a positive number")))
}
/// The number of cells. Fails for options that do not exist.
fn cells() -> Result<usize> {
    let mut cells = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--cells" {
            cells = Some(mesh_args::count(&a, &mut args).map_err(Error::Input)?);
        } else if OPTIONS.contains(&a.as_str()) {
            args.next();
        } else if a != "--cpu" && !precision::FLAGS.contains(&a.as_str()) {
            return Err(Error::Input(mesh_args::unknown(&a, "--cells <n>")));
        }
    }
    precision::wanted().map_err(Error::Input)?;
    Ok(cells.unwrap_or(20))
}
fn element() -> Result<Solid> {
    let name = text("--shape").unwrap_or("q8r".into()).to_lowercase();
    let base = name.trim_end_matches('r');
    let unknown = || Error::Input(format!("--shape: unknown element '{name}'"));
    let shape = (Shape::ALL.into_iter().find(|s| s.name() == base)).ok_or_else(unknown)?;
    let e = Solid::new(shape, LinearElastic);
    match &name[base.len()..] {
        "" => Ok(e),
        "r" => e.reduced(),
        _ => Err(unknown()),
    }
}

/// At the depth `z / H`: excess pressure relative to that at the start, and what is missing of
/// the settlement, relative to `p0 H / Eoed`.
fn terzaghi(z: f64, t: f64) -> (f64, f64) {
    let (mut p, mut left) = (0.0, 0.0);
    for m in (0..500).map(|m| PI * (f64::from(m) + 0.5)) {
        let decay = (-m * m * t).exp();
        p += 2.0 / m * (m * z).sin() * decay;
        left += 2.0 / (m * m) * (m * z).cos() * decay;
    }
    (p, left)
}

/// A copy of the model with the exact solution as further fields at the nodes. `exact` gives the
/// pressure and the settlement at a depth in m.
fn with_exact(
    data: &GlobalData,
    height: f64,
    exact: impl Fn(f64) -> (f64, f64),
) -> Result<GlobalData> {
    let mut out = data.clone();
    let up = data.dim - 1;
    let (mut p, mut u) = (Vec::new(), Vec::new());
    for i in 0..data.num_nodes() {
        let (pressure, settlement) = exact(height - data.coords().get(i, up));
        p.push(pressure);
        u.extend((0..3).map(|c| if c == up { -settlement } else { 0.0 }));
    }
    for (name, ncomp, values) in [("terzaghi_pressure", 1, p), ("terzaghi_displacement", 3, u)] {
        out.register_field(FieldSpec::node(name, ncomp))?;
        out.field_mut(name)?.data = values;
    }
    Ok(out)
}

/// Factor `f` for which `first (1 + f + ... + f^(n-1))` is `total`.
fn growth(first: f64, total: f64, n: i32) -> f64 {
    let sum = |f: f64| (0..n).map(|i| f.powi(i)).sum::<f64>() * first;
    let (mut lo, mut hi) = (0.0, 1.0);
    while sum(hi) < total {
        hi *= 2.0;
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if sum(mid) < total { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

fn main() -> Result<()> {
    let n = cells()?;
    let export = export::file()?;
    let (height, load) = (option("--height", 5.0)?, option("--load", 100.0)?);
    let (young, poisson) = (option("--young", 5000.0)?, option("--poisson", 0.3)?);
    let permeability = option("--permeability", 1e-9)?;
    let mut parameters = PoreWaterParameters::new(permeability, WATER);
    let bulk_modulus = text("--bulk-modulus").map(|_| option("--bulk-modulus", 0.0));
    if let Some(bulk_modulus) = bulk_modulus.transpose()? {
        parameters = parameters.compressible(bulk_modulus, option("--porosity", 0.4)?)?;
    } else if flag("--porosity") {
        return Err(Error::Input("--porosity needs --bulk-modulus".into()));
    }
    let storage = parameters.storage;
    let end = option("--time-factor", 2.0)?;
    let steps = option("--steps", 60.0)?.round().max(1.0) as i32;
    if poisson >= 0.5 {
        return Err(Error::Input("needs --poisson below 0.5".into()));
    }
    let element = element()?;
    let reduced = text("--shape").is_none_or(|s| s.to_lowercase().ends_with('r'));

    // model: a column, one cell wide
    let shape = element.shape();
    let (dim, up) = (shape.dim(), shape.dim() - 1);
    let h = height / n as f64;
    let (mut count, mut size) = ([1; 3], [h; 3]);
    (count[up], size[up]) = (n, height);
    let (coords, conn) = mesh_gen::box_mesh(shape, count, size);
    let mut data = GlobalData::new(dim, dim + 1, coords)?; // displacement and pressure
    let water = PoreWater::new(shape)?;
    let kernel = ElementKernel::name(&element).to_string();
    let kernels = [kernel.as_str(), water.name()];
    let elems = data.add_block("clay", shape.num_nodes(), &conn, &kernels)?;
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element))?;
    plugins.add(PoreWaterPlugin::from(water))?;
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(young);
    data.field_mut("poisson_ratio")?.fill(poisson);
    parameters.apply(&mut data, elems)?;

    // boundary conditions: rollers at the sides, fixed base, drained surface
    let near = |a: f64, b: f64| (a - b).abs() < 1e-9 * height;
    let mut bc = idle_dofs(&data);
    let (mut top, mut base) = (Vec::new(), Vec::new());
    for i in 0..data.num_nodes() {
        let x = data.coords().entity(i);
        (0..up)
            .filter(|&c| near(x[c], 0.0) || near(x[c], h))
            .for_each(|c| bc.push((data.dof(i, c), 0.0)));
        if near(x[up], 0.0) {
            bc.push((data.dof(i, up), 0.0));
            base.push(i);
        }
        if near(x[up], height) {
            bc.push((pressure_dof(&data, i), 0.0));
            top.push(i);
        }
    }
    // The load. A uniform pore pressure pulls at the surface like minus a load, which gives
    // the nodal forces for every shape.
    let u = &mut data.field_mut(names::DISPLACEMENT)?.data;
    u.iter_mut()
        .skip(dim)
        .step_by(dim + 1)
        .for_each(|p| *p = load);
    let forces = cpu::assemble(&mut data, &plugins)?.1;
    data.field_mut(names::DISPLACEMENT)?.fill(0.0);
    cpu::assemble(&mut data, &plugins)?; // the results of the state without load
    for &i in &top {
        let d = data.dof(i, up);
        data.field_mut(names::EXTERNAL_FORCE)?.data[d] = forces[d];
    }

    let eoed = young * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
    let cv = permeability / WATER / (1.0 / eoed + storage);
    let unit = height * height / cv; // time for T = 1
    let first = (h * h / (6.0 * cv)).min(end * unit / f64::from(steps));
    let factor = growth(first, end * unit, steps);
    if let Some(file) = export {
        let integration = match reduced {
            true => Integration::Reduced,
            false => Integration::Full,
        };
        let material = Material {
            law: Some(Law::Elastic { young, poisson }),
            water: Some(Water {
                permeability,
                unit_weight: WATER,
                bulk_modulus: option("--bulk-modulus", f64::INFINITY)?,
            }),
            ..Default::default()
        };
        let body = export::Body {
            name: "CLAY",
            elems: 0..data.num_elements(),
            element: export::solid_type(shape, integration),
            material,
        };
        let mut m = export::bodies(&data, vec![body]);
        m.title = "Consolidation of a layer of clay (m, kN, s, kPa)\n\
                   Written by the example consolidation with --e"
            .into();
        m.pore_pressure = true;
        if storage > 0.0 {
            let porosity = option("--porosity", 0.4)?;
            m.void_ratio = Some(porosity / (1.0 - porosity));
        }
        let own = idle_dofs(&data); // the reader finds them itself
        bc.retain(|b| !own.contains(b));
        export::supports(&mut m, &data, &bc);
        let (mut ends, mut t, mut dt) = (Vec::new(), 0.0, first);
        for _ in 0..steps {
            t += dt;
            dt *= factor;
            ends.push(t);
        }
        // in full from the start
        m.amplitudes
            .insert("ONCE".into(), Amplitude::Tabular(vec![(0.0, 1.0)]));
        let loads = top.iter().map(|&i| (i as u32, up, forces[data.dof(i, up)]));
        m.step = Some(Step {
            procedure: StepProcedure::Consolidation,
            load_curves: vec![LoadCurve {
                amplitude: "ONCE".into(),
                loads: loads.collect(),
            }],
            ..export::step(&ends, false)
        });
        return export::write(&m, &file);
    }

    // device
    let (ctx, precision) = precision::device(flag("--cpu"), precision::Default::F64)?;
    let asm = (ctx.as_ref())
        .map(|c| GpuAssembler::with_precision(c, &data, &plugins, precision))
        .transpose()?;
    let options = StaticsOptions {
        tol: match precision {
            Precision::F64 => 1e-8,
            Precision::F32 => 1e-3,
        },
        criterion: Criterion::Residual,
        ..Default::default()
    };

    let p0 = load / (1.0 + storage * eoed);
    // settlement at once, if the water is compressible, and at the end
    let (s0, s1) = ((load - p0) * height / eoed, load * height / eoed);
    // exact pressure in kPa and settlement in m at the depth z in m
    let exact_at = |z: f64, t: f64| {
        let (p, left) = terzaghi(z / height, t / unit);
        (p0 * p, (load * (height - z) - p0 * height * left) / eoed)
    };

    println!(
        "device    : {} [{precision:?}]",
        (ctx.as_ref()).map_or("CPU".to_string(), |c| c.describe())
    );
    host::print(10);
    println!(
        "mesh      : {} {kernel} elements over {height} m, {} dofs",
        data.num_elements(),
        data.num_dofs()
    );
    println!("skeleton  : E = {young} kPa, nu = {poisson}, Eoed = {eoed:.0} kPa");
    println!("water     : k = {permeability:.2e} m/s, S = {storage:.2e} 1/kPa, cv = {cv:.3e} m2/s");
    println!("load      : {load} kPa, excess pressure at the start {p0:.2} kPa");
    println!(
        "time      : {steps} steps, the first {:.3} days, each {factor:.3} times the last",
        first / DAY
    );
    println!("solver    : Newton; GMRES with an incomplete LU on the CPU");
    println!(
        "
  time        since the load was placed
  T           time factor cv t / H^2
  settlement  of the surface
  U           part of the consolidation that is over, from the settlement
  exact       Terzaghi's solution for the column to its left
  p base      excess pressure of the water at the base, where it is largest
  Newton      iterations of Newton's method in this step; the last one only confirms the result
  GMRES       iterations of the linear solver, all Newton iterations together

step   time days          T  settlement mm        U    exact  p base kPa    exact  Newton  GMRES"
    );

    let mut solver = Solver::gmres(true, bc.len());
    let mut csv = String::from(
        "days,time_factor,settlement_mm,settlement_exact_mm,degree,degree_exact,p_base_kpa,p_base_exact\n",
    );
    let mut series = Series::from_args("consolidation")?;
    series.write(&with_exact(&data, height, |_| (0.0, 0.0))?, 0.0)?; // no load yet
    let clock = Instant::now();
    let (mut t, mut dt) = (0.0, first);
    let (mut newton, mut worst) = (0, [0.0f64; 2]);
    let corner = base[0]; // the first nodes of an element are its corners
    for step in 1..=steps {
        begin_step(&mut data, asm.as_ref(), dt)?;
        let mut linear =
            |k: &CsrMatrix, d: &GlobalData, b: &[f64], x: &mut [f64]| solver.solve(k, d, b, x);
        let stats = Statics::new(&mut data, &plugins, &bc)
            .gpu(asm.as_ref())
            .linear_solver(&mut linear)
            .solve(&options)?
            .newton;
        t += dt;
        dt *= factor;
        newton += stats.iterations;
        if let Some(asm) = &asm {
            for field in ["stress", "pore_pressure", "water_velocity"] {
                asm.download_field(&mut data, field)?;
            }
        }
        let result = with_exact(&data, height, |z| exact_at(z, t))?;
        series.write(&result, t / DAY)?;

        let u = &data.field(names::DISPLACEMENT)?.data;
        let settlement = -u[data.dof(top[0], up)];
        let degree = (settlement - s0) / (s1 - s0);
        let pressure = u[pressure_dof(&data, corner)];
        let (p_exact, settlement_exact) = (exact_at(height, t).0, exact_at(0.0, t).1);
        let exact = (settlement_exact - s0) / (s1 - s0);
        worst = [
            worst[0].max((degree - exact).abs()),
            worst[1].max((pressure - p_exact).abs() / p0),
        ];
        println!(
            "{step:4}  {:10.3}  {:9.5}  {:13.4}  {degree:7.4}  {exact:7.4}  {pressure:10.3}  {:7.3}  {:6}  {:5}",
            t / DAY,
            t / unit,
            1000.0 * settlement,
            p_exact,
            stats.iterations,
            stats.linear_iterations,
        );
        csv += &format!(
            "{},{},{},{},{degree},{exact},{pressure},{p_exact}\n",
            t / DAY,
            t / unit,
            1000.0 * settlement,
            1000.0 * settlement_exact
        );
    }

    println!(
        "\nsettlement when all water has left : {:.3} mm",
        1000.0 * s1
    );
    println!("largest error of U                 : {:.4}", worst[0]);
    println!(
        "largest error of p at the base     : {:.4} of that at the start",
        worst[1]
    );
    println!(
        "\nsolve   : {steps} steps, {newton} Newton iterations, {:.1} s",
        clock.elapsed().as_secs_f64()
    );
    solver.print_summary();
    interpolate_pressure(&mut data)?;
    let io_error = |e: std::io::Error| Error::Input(format!("cannot write the result: {e}"));
    let result = with_exact(&data, height, |z| exact_at(z, t))?;
    io::write_vtk(&result, series.path("consolidation.vtk")).map_err(io_error)?;
    std::fs::write(series.path("consolidation.csv"), csv).map_err(io_error)?;
    println!(
        "output  : {}, {}",
        series.path("consolidation.vtk").display(),
        series.path("consolidation.csv").display()
    );
    series.print("in days");
    solver.print_memory(&data, asm.as_ref());
    Ok(())
}
