//! Necking of a round steel bar in tension, the usual benchmark for plasticity
//! at finite strain: a bar with a free surface that is pulled beyond its largest
//! force stops deforming uniformly and forms a neck.
//!
//! Dimensions and material are those of Simo and co-workers: length 53.334 mm,
//! radius 6.413 mm, reduced by 1.8 % in the middle and linearly in between, so
//! that the neck forms there; the yield stress is
//! `sigma_y = s0 + h p + (s1 - s0) (1 - exp(-d p))`. The mesh is finer
//! towards the neck. The ends move apart and are free to contract.
//!
//! **Material**, one of
//!
//! * `--mises` (default): von Mises plasticity with the hardening above.
//! * `--johnson-cook`: 4340 steel with the constants of Johnson and Cook, as in the example
//!   `upsetting`. `--rate <1/s>` is the speed of the elongation over the length of the bar,
//!   default 1000; it raises the yield stress, and there is no inertia. The plastic work
//!   heats the steel, which softens it (`--isothermal`: not).
//! * `--gtn`: the steel of `--mises` with voids, by the model of Gurson, Tvergaard and
//!   Needleman. Voids open around particles, grow where the mean stress is high, which is
//!   in the middle of the neck, and join. The force then drops steeply and the bar breaks.
//!   The constants of the voids are those of Tvergaard and Needleman for the fracture of
//!   round bars (from memory, please check), not fitted to this steel. See
//!   `common/necking_gtn.rs`, also for its solver. Options: `--porosity <f0>` (initial, 0),
//!   `--nucleation <fN>` (porosity that nucleates, 0.04), `--no-coalescence` (voids do not
//!   join), `--no-voids` (for comparison), `--amg` (instead of an incomplete LU).
//!
//! `--shape` is `q8r` (default), `q4`, `q4i`, `q8`, `q9`, `q9r`, which are axisymmetric,
//! or in 3-D, for a quarter of the bar, `hex8`, `hex8r`, `h8i`, `h20`, `h20r`, `h27`,
//! `h27r`, `t4`, `t10`, `t10r`. `r` is reduced integration and `i` incompatible modes.
//! Fully integrated linear elements (`q4`, `hex8`, `t4`) and `t10r` are too stiff in
//! plastic flow. `q4i` and `h8i` fail when the neck has formed (not in small strain),
//! also with small increments: they solve for their modes from zero every time, which
//! no longer converges where the strain concentrates.
//!
//! `--finite-strain` is the default. `--small-strain` uses small strain. The equilibrium then ignores that the bar
//! becomes thinner, so there is no largest force and no neck, and the force goes on
//! rising with the hardening. With `--mises` the result is compared with a 1-D bar. With
//! `--gtn` the bar necks also in small strain, because the voids soften it.
//!
//! What follows is for `--mises` and `--johnson-cook`.
//!
//! Increments are solved with Newton's method with line search and
//! SA-AMG-preconditioned CG, assembled and solved on the GPU, or with `--cpu` on
//! the CPU. Each starts from the motion of the last one. The deformed shape alone
//! says nothing about where the bar keeps yielding and where it unloads, and with
//! the wrong guess `K` is not positive definite once the neck forms. An increment
//! that fails is halved.
//!
//! The line search shortens steps in the increments where the bar starts to yield
//! and where the neck forms, because most of the bar then changes from yielding to
//! unloading and a full step overshoots. With the default mesh and increments full
//! steps converge as well (`--no-line-search`).
//!
//! Two references are printed in finite strain, the first only with `--mises`:
//!
//! * `CalculiX`: the mesh of the default, 100 `q8r`, and 100 increments in CalculiX
//!   2.21, with `CAX8R` and `NLGEOM`. Its yield stress is the Cauchy stress and not
//!   the Kirchhoff stress, which makes the force about 0.15 % larger.
//! * Considère's criterion for the largest force, where the hardening no longer
//!   makes up for the loss of area, `d sigma_y / d p = sigma_y`. It is exact for
//!   a uniform rigid-plastic bar. With `--johnson-cook` the curve is that for the rate
//!   at the start and includes the heating.
//!
//! Beyond an elongation of about 10 mm the result depends on the size of the
//! increments and on the mesh: with ever smaller increments the force at 14 mm is
//! 23.3 kN (CalculiX: 23.5 kN) instead of 22.5 kN.
//!
//! Literature (quoted from memory, please check): J. C. Simo, CMAME 68, 1-31
//! (1988); J. C. Simo and F. Armero, IJNME 33, 1413-1449 (1992); experiments by
//! D. M. Norris et al., J. Mech. Phys. Solids 26, 1-19 (1978); A. Considère,
//! Annales des Ponts et Chaussées 9, 574-775 (1885).
//!
//! Run: `cargo run --release --example necking -- [cells] [--mises | --johnson-cook | --gtn] [--finite-strain | --small-strain] [--shape <name>] [--elongation <mm>] [--steps <n>] [--no-line-search] [--f32] [--cpu]`
//! and the options of the materials.
//!
//! `cells` along the radius, four times as many along half the length. The default is 5,
//! in 3-D 3, and twice that for linear elements. The default elongation is 14 mm, for
//! `--gtn` in small strain 24 mm, in 100 increments.
//!
//! `--inp <file>` only writes the model as an Abaqus input file, for example
//! `examples/decks/necking_gtn.inp`. Johnson-Cook needs `--isothermal` for that.
//!
//! Prints the residual, the step length and the CG iterations of every Newton
//! iteration, and at the end the results, a summary of the solvers and the memory
//! footprint; `--gtn` prints one line for each increment. Writes `necking.csv`, the force
//! and the neck in every increment, and `necking.vtk`; with the other materials
//! `necking_johnson_cook` and `necking_gtn`.

#[path = "common/amg_pcg.rs"]
mod amg_pcg;
#[path = "common/cylinder.rs"]
mod cylinder;
#[path = "common/necking_gtn.rs"]
mod necking_gtn;
#[path = "common/newton_log.rs"]
mod newton_log;
#[path = "common/steel_bar.rs"]
mod steel_bar;

use amg_pcg::Solver;
use cylinder::Element;
use newton_log::NewtonLog;
use prisma::elements::SolidPlugin;
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{IsotropicHardening, JohnsonCook, JohnsonCookParameters};
use prisma::model::{Increments, Law, Plasticity, Section, Step};
use prisma::statics::{LineSearch, Statics, StaticsOptions};
use prisma::*;
use std::f64::consts::PI;
use std::fmt::Write;
use std::time::Instant;
use steel_bar::*;

const DEFAULT_ELONGATION: f64 = 14.0;
const DEFAULT_STEPS: usize = 100;

/// 4340 steel (Johnson and Cook, 1983) in mm, N, s, K, t; stresses in MPa.
const JC_STEEL: JohnsonCookParameters = JohnsonCookParameters {
    a: 792.0,
    b: 510.0,
    n: 0.26,
    c: 0.014,
    rate0: 1.0,
    m: 1.03,
    reference_temperature: 293.0,
    melting_temperature: 1793.0,
};
const JC_YOUNG: f64 = 200e3;
const DENSITY: f64 = 7.83e-9;
const SPECIFIC_HEAT: f64 = 477e6;
const HEAT_FRACTION: f64 = 0.9;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Material {
    Mises,
    JohnsonCook,
    Gtn,
}

/// Material and number of cells, if given. Fails for options that do not exist, or that
/// the material does not have.
fn arguments() -> Result<(Material, Option<usize>)> {
    let bad = |m: String| Err(Error::Input(m));
    let chosen: Vec<Material> = [
        ("--mises", Material::Mises),
        ("--johnson-cook", Material::JohnsonCook),
        ("--gtn", Material::Gtn),
    ]
    .into_iter()
    .filter(|m| flag(m.0))
    .map(|m| m.1)
    .collect();
    let material = match chosen[..] {
        [] => Material::Mises,
        [m] => m,
        _ => return bad("choose one of --mises, --johnson-cook and --gtn".into()),
    };
    if flag("--small-strain") && flag("--finite-strain") {
        return bad("choose one of --small-strain and --finite-strain".into());
    }
    // options with a value, and those without
    let mut values = vec!["--shape", "--elongation", "--steps", "--inp"];
    let mut flags = vec!["--mises", "--johnson-cook", "--gtn", "--f32", "--cpu"];
    flags.extend(["--small-strain", "--finite-strain"]);
    match material {
        Material::Mises => flags.push("--no-line-search"),
        Material::JohnsonCook => {
            values.push("--rate");
            flags.extend(["--no-line-search", "--isothermal"]);
        }
        Material::Gtn => {
            values.extend(["--porosity", "--nucleation"]);
            flags.extend(["--no-coalescence", "--no-voids", "--amg"]);
        }
    }
    let mut cells = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if values.contains(&a.as_str()) {
            args.next();
        } else if !flags.contains(&a.as_str()) {
            match a.parse() {
                Ok(n) if n > 0 && cells.is_none() => cells = Some(n),
                _ => return bad(format!("unknown argument '{a}', or not for this material")),
            }
        }
    }
    Ok((material, cells))
}

/// Strain and stress, by Considère's criterion, at the largest force: the first strain at
/// which the stress `curve` no longer rises faster than its value. `curve` is called with
/// rising strains.
fn considere(mut curve: impl FnMut(f64) -> f64) -> (f64, f64) {
    let dp = 1e-5;
    let (mut p, mut sigma) = (dp, curve(dp));
    loop {
        let next = curve(p + dp);
        if (next - sigma) / dp <= sigma {
            return (p, sigma);
        }
        (p, sigma) = (p + dp, next);
    }
}
/// Johnson-Cook stress for rising strains at a constant rate, with the heating.
fn johnson_cook_curve(rate: f64, heat_fraction: f64) -> impl FnMut(f64) -> f64 {
    let s = JC_STEEL;
    let speed = 1.0 + s.c * (rate / s.rate0).max(1.0).ln();
    let (mut last, mut rise) = (0.0, 0.0f64);
    move |p| {
        let heat = 1.0 - (rise / (s.melting_temperature - s.reference_temperature)).powf(s.m);
        let sigma = (s.a + s.b * p.powf(s.n)) * speed * heat;
        rise += heat_fraction * sigma * (p - last) / (DENSITY * SPECIFIC_HEAT);
        last = p;
        sigma
    }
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

fn max(data: &GlobalData, field: &str) -> f64 {
    data.field(field)
        .map_or(0.0, |f| f.data.iter().copied().fold(0.0, f64::max))
}

/// The bar as a model for an input file (`--inp`): `n` cells along the radius, pulled to
/// `elongation` in `steps` increments. `rate` is that of Johnson-Cook.
fn model(
    shape: Element,
    n: usize,
    material: Material,
    [elongation, rate]: [f64; 2],
    steps: usize,
) -> Result<Model> {
    let johnson_cook = material == Material::JohnsonCook;
    if johnson_cook && !flag("--isothermal") {
        let m = "--inp: input files have no heating; add --isothermal";
        return Err(Error::Input(m.into()));
    }
    let (rows, dim) = (4 * n, shape.dim());
    let up = dim - 1; // direction of the bar
    let (coords, conn) = shape.mesh(n, rows, |row| height(row / rows as f64), initial_radius);
    let data = GlobalData::new(dim, dim, coords)?;
    let nodes = |keep: &dyn Fn(usize) -> bool| -> Vec<u32> {
        (0..data.num_nodes())
            .filter(|&i| keep(i))
            .map(|i| i as u32)
            .collect()
    };
    let at = |x: f64| nodes(&|i| (data.coords().get(i, up) - x).abs() < 1e-9);
    let symmetry = shape.symmetry(&data);

    // sets with their direction and displacement
    let mut sets = vec![
        ("MIDDLE".to_string(), at(0.0), up, 0.0),
        ("END".to_string(), at(HALF_LENGTH), up, 0.5 * elongation),
    ];
    for c in 0..up {
        let nodes = nodes(&|i| symmetry.contains(&(dim * i + c)));
        sets.push((format!("SYMMETRY{}", c + 1), nodes, c, 0.0));
    }
    let constraints = (sets.iter())
        .flat_map(|(_, nodes, c, u)| nodes.iter().map(|&i| (i, *c, *u)))
        .collect();

    let steel = match johnson_cook {
        true => model::Material {
            law: Some(Law::Elastic {
                young: JC_YOUNG,
                poisson: POISSON,
            }),
            // no effect of temperature
            plasticity: Some(Plasticity::JohnsonCook(JohnsonCookParameters {
                m: 1.0,
                reference_temperature: 0.0,
                melting_temperature: 0.0,
                ..JC_STEEL
            })),
            ..Default::default()
        },
        false => {
            // the curve goes on as a straight line after the table
            let far = 10.0;
            let curve = curve().into_iter().chain([(yield_stress(far), far)]);
            model::Material {
                law: Some(Law::Elastic {
                    young: YOUNG,
                    poisson: POISSON,
                }),
                plasticity: Some(Plasticity::Mises(curve.collect())),
                voids: (material == Material::Gtn)
                    .then(necking_gtn::voids)
                    .transpose()?,
                ..Default::default()
            }
        }
    };
    let period = match johnson_cook {
        true => elongation / (2.0 * HALF_LENGTH * rate),
        false => 1.0,
    };
    let size = period / steps as f64;
    let (name, option) = match material {
        Material::Mises => ("von Mises plasticity", "--mises"),
        Material::JohnsonCook => ("Johnson-Cook plasticity", "--johnson-cook"),
        Material::Gtn => ("plasticity with voids (GTN)", "--gtn"),
    };
    let part = match dim {
        2 => "Upper half, axisymmetric. The force is the vertical reaction at the end.",
        _ => "A quarter of the upper half. The force is 4 times the vertical reaction at the end.",
    };
    let elements: Vec<Vec<u32>> = conn
        .chunks(shape.num_nodes())
        .map(<[u32]>::to_vec)
        .collect();
    let count = elements.len();
    Ok(Model {
        title: format!(
            "Necking of a round steel bar, {name} (mm, N, s, MPa)\n{part}\n\
             Written by the example necking with {option} --inp"
        ),
        coords: (0..data.num_nodes())
            .map(|i| {
                [0, 1, 2].map(|c| {
                    if c < dim {
                        data.coords().get(i, c)
                    } else {
                        0.0
                    }
                })
            })
            .collect(),
        node_labels: (1..=data.num_nodes() as u32).collect(),
        elements,
        elem_types: vec![shape.element_type(); count],
        elem_labels: (1..=count as u32).collect(),
        elem_sets: [("BAR".to_string(), (0..count as u32).collect())].into(),
        node_sets: sets.into_iter().map(|s| (s.0, s.1)).collect(),
        materials: [("STEEL".to_string(), steel)].into(),
        sections: vec![Section {
            elem_set: "BAR".into(),
            material: "STEEL".into(),
            thickness: 1.0,
        }],
        constraints,
        step: Some(Step {
            name: "STEP-1".into(),
            nlgeom: !shape.small_strain,
            increments: Increments {
                initial: size,
                period,
                min: 1e-3 * size,
                max: size,
            },
            point_loads: Vec::new(),
            gravity: Vec::new(),
        }),
        warnings: Vec::new(),
    })
}

fn main() -> Result<()> {
    let (material, cells) = arguments()?;
    let shape = Element::from_args()?;
    let n = cells.unwrap_or(shape.default_cells());
    let default = match material == Material::Gtn && shape.small_strain {
        true => 24.0,
        false => DEFAULT_ELONGATION,
    };
    let elongation = option("--elongation", default)?;
    let steps = option("--steps", DEFAULT_STEPS as f64)? as usize;
    if steps == 0 || elongation == 0.0 {
        return Err(Error::Input("no steps or elongation".into()));
    }
    let rate = option("--rate", 1000.0)?;
    if rate == 0.0 {
        return Err(Error::Input("--rate must be positive".into()));
    }
    let mut args = std::env::args().skip_while(|a| a != "--inp");
    if args.next().is_some() {
        let file = (args.next().filter(|f| !f.starts_with("--")))
            .ok_or_else(|| Error::Input("--inp needs a file name".into()))?;
        let model = model(shape, n, material, [elongation, rate], steps)?;
        io::abaqus::write(&model, &file)?;
        println!("wrote {file}: {} elements", model.elements.len());
        return Ok(());
    }
    if material == Material::Gtn {
        return necking_gtn::run(shape, n, elongation, steps);
    }
    let johnson_cook = material == Material::JohnsonCook;
    let heat_fraction = if flag("--isothermal") {
        0.0
    } else {
        HEAT_FRACTION
    };

    // element, mesh and material
    let table = IsotropicHardening::table(POINTS);
    let element = match johnson_cook {
        true => shape.build(JohnsonCook)?,
        false => shape.build(table)?,
    };
    let kernel = ElementKernel::name(&element).to_string();
    let commit = format!("{kernel}_commit"); // accepts the plastic strain after each step
    let (rows, dim) = (4 * n, shape.dim());
    let (coords, conn) = shape.mesh(n, rows, |row| height(row / rows as f64), initial_radius);
    let mut data = GlobalData::new(dim, dim, coords)?;
    let elems = data.add_block(
        "bar",
        shape.num_nodes(),
        &conn,
        &[&kernel, &commit, "von_mises"],
    )?;
    let mut plugins = PluginManager::new();
    plugins
        .add(SolidPlugin::from(element))?
        .add(plugins::VonMisesPlugin)?;
    plugins.setup(&mut data)?;
    if johnson_cook {
        JC_STEEL.apply(&mut data, elems)?;
        for (field, value) in [
            ("youngs_modulus", JC_YOUNG),
            ("poisson_ratio", POISSON),
            ("temperature", JC_STEEL.reference_temperature),
            ("density", DENSITY),
            ("specific_heat", SPECIFIC_HEAT),
            ("inelastic_heat_fraction", heat_fraction),
        ] {
            data.field_mut(field)?.fill(value);
        }
    } else {
        set_steel(&table, &mut data, elems)?;
    }

    // device
    let ctx = match flag("--cpu") {
        true => None,
        false => GpuContext::new()
            .inspect_err(|e| println!("{e}; using the CPU"))
            .ok(),
    };
    let precision = match &ctx {
        Some(c) if !c.supports_f64() || flag("--f32") => Precision::F32,
        _ => Precision::F64,
    };
    let asm = (ctx.as_ref())
        .map(|c| GpuAssembler::with_precision(c, &data, &plugins, precision))
        .transpose()?;
    let device = (ctx.as_ref()).map_or("CPU".to_string(), |c| c.describe());
    println!("device    : {device} [{precision:?}]");
    let (elements, dofs) = (data.num_elements(), data.num_dofs());
    println!("mesh      : {elements} {kernel} elements, {dofs} dofs");
    if johnson_cook {
        let heat = if heat_fraction > 0.0 {
            "adiabatic"
        } else {
            "isothermal"
        };
        println!("material  : 4340 steel, Johnson-Cook, elongation at {rate} 1/s, {heat}");
    }
    if let Some(note) = shape.note() {
        println!("note      : {note}");
    }
    let line_search = match flag("--no-line-search") {
        true => LineSearch::Never,
        false => LineSearch::Always,
    };
    let options = StaticsOptions {
        tol: if precision == Precision::F64 {
            1e-8
        } else {
            1e-4
        },
        line_search,
        ..Default::default()
    };

    // middle and end of the bar, and the surface of the neck
    let on = |c: usize, x: f64| -> Vec<usize> {
        let coords = data.coords();
        (0..data.num_nodes())
            .filter(|&i| (coords.get(i, c) - x).abs() < 1e-9)
            .collect()
    };
    let up = dim - 1; // direction of the bar
    let symmetry = shape.symmetry(&data);
    let (middle, end) = (on(up, 0.0), on(up, HALF_LENGTH));
    let radius = |data: &GlobalData, i: usize| -> f64 {
        data.coords().get(i, 0) + data.field(names::DISPLACEMENT).unwrap().get(i, 0)
    };
    let surface = *(middle.iter())
        .max_by(|&&a, &&b| radius(&data, a).total_cmp(&radius(&data, b)))
        .expect("the mesh has nodes in the middle");

    println!(
        "solver    : Newton, line search {}, SA-AMG-PCG on the {}",
        if line_search == LineSearch::Never {
            "off"
        } else {
            "on"
        },
        if ctx.is_some() {
            "GPU (AMG setup on the CPU)"
        } else {
            "CPU"
        }
    );
    let num_bc = symmetry.len() + middle.len() + end.len();
    let mut solver = Solver::new(ctx.as_ref().map(|c| (c, precision)), num_bc);
    let mut newton = NewtonLog::default();

    let mut csv = String::from("elongation_mm,force_kN,neck_radius_ratio,max_plastic_strain\n");
    let mut table = Vec::new(); // printed at the end
    let mut largest = (0.0, 0.0);
    let time = Instant::now();
    let mut u = 0.0; // elongation reached
    let mut last = vec![0.0; data.num_dofs()]; // displacement in the last increment
    let mut last_du = 0.0;
    for step in 1..=steps {
        let target = elongation * step as f64 / steps as f64;
        let mut du = target - u;
        // Newton iterations and shortest step for this line of the table
        let (mut iterations, mut shortest) = (0, 1.0f64);
        while target - u > 1e-9 * elongation {
            let next = if target - u < 1.001 * du {
                target
            } else {
                u + du
            };
            let bc: Vec<(usize, f64)> = (symmetry.iter().map(|&d| (d, 0.0)))
                .chain(middle.iter().map(|&i| (dim * i + up, 0.0)))
                .chain(end.iter().map(|&i| (dim * i + up, 0.5 * next)))
                .collect();
            // start from the motion of the last increment
            let now = data.field(names::DISPLACEMENT)?.data.clone();
            if last_du > 0.0 {
                let ratio = (next - u) / last_du;
                let x = &mut data.field_mut(names::DISPLACEMENT)?.data;
                (x.iter_mut().zip(&last)).for_each(|(x, d)| *x += ratio * d);
            }
            newton.start(&format!("elongation {next:.2} mm"));
            if johnson_cook {
                let dt = (next - u) / (2.0 * HALF_LENGTH * rate);
                data.field_mut("time_increment")?.fill(dt);
                if let Some(asm) = &asm {
                    asm.upload_field(&data, "time_increment")?;
                }
            }
            let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
                newton.solve(rhs, || solver.solve(k, d, rhs, du))
            };
            let result = Statics::new(&mut data, &plugins, &bc)
                .gpu(asm.as_ref())
                .linear_solver(&mut linear)
                .solve(&options);
            let stats = match result {
                Ok(stats) => stats.newton,
                Err(e) => {
                    newton.failed(&e, last_du == 0.0);
                    println!("{:>20}  retry with half the increment", "");
                    data.field_mut(names::DISPLACEMENT)?.data = now;
                    du *= 0.5;
                    if du < 1e-3 * elongation / steps as f64 {
                        return Err(Error::Solver("the increment became too small".into()));
                    }
                    continue;
                }
            };
            iterations += stats.iterations;
            shortest = stats.steps.iter().copied().fold(shortest, f64::min);
            newton.converged(&stats);
            let x = &data.field(names::DISPLACEMENT)?.data;
            last = x.iter().zip(&now).map(|(x, now)| x - now).collect();
            last_du = next - u;
            u = next;

            // force on the end, before the history moves on
            let r = match &asm {
                Some(asm) => {
                    asm.assemble();
                    for field in ["equivalent_plastic_strain", "stress", "temperature_rise"] {
                        if data.fields.contains(field) {
                            asm.download_field(&mut data, field)?;
                        }
                    }
                    asm.download_residual()?
                }
                None => cpu::assemble(&mut data, &plugins)?.1,
            };
            match &asm {
                Some(asm) => asm.run_stage(COMMIT_STATE),
                None => cpu::run_stage(&mut data, &plugins, COMMIT_STATE).map(|_| ())?,
            }
            let force =
                shape.sectors() * end.iter().map(|&i| r[dim * i + up]).sum::<f64>() / 1000.0;
            let neck = radius(&data, surface) / RADIUS;
            let p = max(&data, "equivalent_plastic_strain");
            if force > largest.0 {
                largest = (force, u);
            }
            writeln!(csv, "{u},{force},{neck},{p}").expect("writing to a string");
            if u == target && (step % steps.div_ceil(10) == 0 || step == steps) {
                let mut row = format!(
                    "{u:7.2} mm  {force:8.3}  {neck:8.4}  {p:6.3}  {iterations:6}  {shortest:6.3}"
                );
                if johnson_cook {
                    write!(row, "    {:8.1}", max(&data, "temperature_rise"))
                        .expect("writing to a string");
                } else if shape.small_strain {
                    write!(row, "    {:8.3}", small_strain_force(u)).expect("writing to a string");
                } else if let Some(c) = CALCULIX.iter().find(|c| (c[0] - u).abs() < 1e-9) {
                    write!(row, "    {:8.3}  {:8.4}", c[1], c[2]).expect("writing to a string");
                }
                table.push(row);
            }
        }
    }
    let time = time.elapsed().as_secs_f64();
    cpu::run_stage(&mut data, &plugins, Stage::PostProcess)?;

    let [title, columns] = match shape.small_strain {
        _ if johnson_cook => ["heating", " max K"],
        true => ["1-D bar", "force kN"],
        false => ["CalculiX, CAX8R", "force kN  neck r/R"],
    };
    println!("\n                                              shortest    {title}");
    println!("elongation  force kN  neck r/R   max p  Newton    step    {columns}");
    table.iter().for_each(|row| println!("{row}"));
    println!(
        "\nlargest force       : {:.2} kN at {:.2} mm",
        largest.0, largest.1
    );
    if !shape.small_strain {
        let (p, sigma) = match johnson_cook {
            true => considere(johnson_cook_curve(rate, heat_fraction)),
            false => considere(yield_stress),
        };
        let area = PI * (NECK * RADIUS).powi(2);
        println!(
            "Considère, thinnest : {:.2} kN at a strain of {p:.3}",
            sigma * area * (-p).exp() / 1000.0
        );
    }
    println!("\nsolve   : {time:.1} s");
    newton.print_summary();
    solver.print_summary();
    let write = |e: std::io::Error| Error::Input(e.to_string());
    let name = match johnson_cook {
        true => "necking_johnson_cook",
        false => "necking",
    };
    std::fs::write(format!("{name}.csv"), csv).map_err(write)?;
    io::write_vtk(&data, format!("{name}.vtk")).map_err(write)?;
    println!("output  : {name}.csv, {name}.vtk");
    solver.print_memory(&data, asm.as_ref());
    Ok(())
}
