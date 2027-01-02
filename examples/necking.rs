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
//!   round bars (from memory, please check), not fitted to this steel. Options:
//!   `--f0 <porosity>` at the start, default 0; `--fN <porosity>` that nucleates, default
//!   0.04 (`--porosity` and `--nucleation` mean the same); `--no-coalescence` (voids do not
//!   join), `--no-voids` (for comparison), `--amg` (instead of an incomplete LU).
//!   `--q1`, `--q2`, `--q3` are the GTN factors, default 1.5, 1, 2.25; `q3` must not
//!   exceed `q1^2`. `--eN` and `--sN` set the mean and standard deviation of nucleation strain,
//!   default 0.3 and 0.1.
//!   `--length <mm>` is the internal length of the nonlocal version by gradient theory, see
//!   `materials::gurson`; the fracture then does not depend on the mesh. Without it the model
//!   is local.
//!
//! `--shape` is `q8r` (default), `t3`, `t6`, `t6m`, `t15`, `q4`, `q4i`, `q8`, `q9`, `q9r`, which are axisymmetric,
//! or in 3-D, for a quarter of the bar, `h8`, `h8r`, `h8i`, `h20`, `h20r`, `h27`,
//! `h27r`, `t4`, `t10`, `t10r`, `t10m`, `w6`, `w15`, `p5`, `p13`. `r` is reduced integration, `i` incompatible modes and
//! `m` modified for contact (`Solid::modified`).
//! Fully integrated linear elements (`t3`, `q4`, `h8`, `t4`, `w6`, `p5`) and `t10r` are too stiff in
//! plastic flow. `q4i` and `h8i` fail when the neck has formed (not in small strain),
//! also with small increments: they solve for their modes from zero every time, which
//! no longer converges where the strain concentrates.
//!
//! `--fbar`, or `--bbar` with `--small-strain`, cures `q4` (then the default) and `h8` of
//! being too stiff in plastic flow: all points get the average volume change of the element.
//!
//! Finite strain is the default, as `--updated-lagrangian`. `--total-lagrangian` gives the
//! same results, but the output `stress` is then the second Piola-Kirchhoff stress, so
//! `von_mises` is left out.
//!
//! `--small-strain` uses small strain. The equilibrium then ignores that the bar becomes
//! thinner, so there is no largest force and no neck, and the force goes on rising with the hardening. With `--mises` the result is compared with a 1-D bar. With
//! `--gtn` the bar necks also in small strain, because the voids soften it.
//!
//! # Solution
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
//! With `--gtn`, `K` is unsymmetric and, once the bar softens, indefinite. The linear
//! systems are then solved with GMRES on the CPU, preconditioned by an incomplete LU, and
//! the line search is only used if full steps fail.
//!
//! # Fracture
//!
//! With `--gtn` the strain concentrates in the row of elements in the middle, so after the
//! first failure its height decides how fast the force drops. Before that the results do
//! not depend on the mesh. The size of the increments shifts the fracture a little, too.
//!
//! With `--length 0.5` the height of the elements no longer matters, if the row in the middle is
//! not higher than about half of the length.
//! `python3 scripts/plot/necking.py --cells 5 8 10` runs both versions on several meshes and plots
//! force against elongation; `--compare <folders>` plots runs that are there already.
//!
//! The run ends when the bar is broken, at the prescribed elongation, or when also tiny
//! increments fail. In small strain the last is usual during the fracture itself, probably
//! because the bar, which shortens elastically by about 0.2 mm when it breaks, then has no
//! equilibrium close by at the prescribed elongation. How far it gets then already
//! changes with round-off.
//!
//! # References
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
//! # Running
//!
//! `cargo run --release --example necking -- [--cells <n>] [--mises | --johnson-cook | --gtn] [--updated-lagrangian | --total-lagrangian | --small-strain] [--fbar | --bbar] [--shape <name>] [--elongation <mm>] [--steps <n>] [--no-line-search] [--f32 | --f64] [--cpu | --matrix-free] [--out <folder>]`
//! and the options of the materials.
//!
//! `--cells` are those along the radius, four times as many along half the length. The default is 5,
//! in 3-D 3, and twice that for linear elements. The default elongation is 14 mm, for
//! `--gtn` in small strain 24 mm, in 100 increments.
//!
//! `--matrix-free` solves on the GPU without the stiffness matrix, which needs a fraction of
//! the memory; not for `--gtn`, whose matrix is unsymmetric.
//!
//! `--e <file>` only writes the model as an Abaqus input file (with `--fbar` or `--bbar` for
//! the program `prisma` only), for example
//! `examples/decks/necking_gtn.inp`. Johnson-Cook needs `--isothermal` for that.
//!
//! Prints the residual, the step length and the CG iterations of every Newton
//! iteration, and at the end the results, a summary of the solvers and the memory
//! footprint; `--gtn` prints one line for each increment. Writes `necking.csv`, the force
//! and the neck in every increment, and `necking.vtk`; with the other materials
//! `necking_johnson_cook` and `necking_gtn`, with `--length` `necking_gtn_nonlocal`. They go to `output/necking` or the folder of
//! `--out`.

#[path = "common/amg_pcg.rs"]
mod amg_pcg;
#[path = "common/cylinder.rs"]
mod cylinder;
#[path = "common/export.rs"]
mod export;
#[path = "common/host.rs"]
mod host;
#[path = "common/lagrangian.rs"]
mod lagrangian;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/newton_log.rs"]
mod newton_log;
#[path = "common/output.rs"]
mod output;
#[path = "common/precision.rs"]
mod precision;

use amg_pcg::Solver;
use cylinder::Element;
use lagrangian::Strain;
use newton_log::NewtonLog;
use prisma::elements::{SolidPlugin, implicit_gradient};
use prisma::gpu::{GpuAssembler, GpuMatrixFree, Precision};
use prisma::materials::{
    Gtn, GtnParameters, IsotropicHardening, JohnsonCook, JohnsonCookParameters,
};
use prisma::model::{Increments, Law, Plasticity, Step};
use prisma::newton::Criterion;
use prisma::statics::{LineSearch, Statics, StaticsOptions};
use prisma::*;
use std::f64::consts::PI;
use std::fmt::Write;
use std::ops::Range;
use std::time::Instant;

/// mm; the radius in the middle is `NECK * RADIUS`.
const HALF_LENGTH: f64 = 26.667;
const RADIUS: f64 = 6.413;
const NECK: f64 = 0.982;
/// MPa
const YOUNG: f64 = 206_900.0;
const POISSON: f64 = 0.29;
const S0: f64 = 450.0;
const S1: f64 = 715.0;
const H: f64 = 129.24;
const D: f64 = 16.93;
/// Points of the hardening curve, up to where only the linear part is left.
const POINTS: usize = 60;
const SATURATED: f64 = 1.0;

/// CalculiX: elongation (mm), force (kN) and radius of the neck over `RADIUS`.
const CALCULIX: [[f64; 3]; 10] = [
    [1.4, 66.760, 0.9684],
    [2.8, 72.906, 0.9550],
    [4.2, 76.133, 0.9404],
    [5.6, 77.376, 0.9191],
    [7.0, 75.213, 0.8694],
    [8.4, 69.177, 0.7983],
    [9.8, 60.787, 0.7113],
    [11.2, 50.142, 0.6084],
    [12.6, 36.977, 0.4880],
    [14.0, 22.803, 0.3508],
];

const DEFAULT_ELONGATION: f64 = 14.0;
const DEFAULT_STEPS: usize = 100;
/// An increment is halved at most this often in a row.
const MAX_CUTS: usize = 10;
/// The bar counts as broken when the force is this fraction of the largest one.
const BROKEN: f64 = 0.05;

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
    // options with a value, and those without
    let mut values = vec!["--shape", "--elongation", "--steps", "--e", "--out"];
    let mut flags = vec!["--mises", "--johnson-cook", "--gtn", "--cpu"];
    flags.extend(precision::FLAGS);
    flags.extend(Strain::FLAGS);
    flags.extend(Strain::MEAN_DILATATION_FLAGS);
    match material {
        Material::Mises => flags.extend(["--no-line-search", "--matrix-free"]),
        Material::JohnsonCook => {
            values.push("--rate");
            flags.extend(["--no-line-search", "--isothermal", "--matrix-free"]);
        }
        Material::Gtn => {
            values.extend([
                "--f0",
                "--fN",
                "--porosity",
                "--nucleation",
                "--q1",
                "--q2",
                "--q3",
                "--eN",
                "--sN",
                "--length",
            ]);
            flags.extend(["--no-coalescence", "--no-voids", "--amg"]);
        }
    }
    let mut cells = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--cells" {
            cells = Some(mesh_args::count(&a, &mut args).map_err(Error::Input)?);
        } else if values.contains(&a.as_str()) {
            args.next();
        } else if !flags.contains(&a.as_str()) {
            return bad(match a.starts_with("--") {
                true => format!("unknown argument '{a}', or not for this material"),
                false => mesh_args::unknown(&a, "--cells <n>"),
            });
        }
    }
    precision::wanted().map_err(Error::Input)?;
    Ok((material, cells))
}

fn yield_stress(p: f64) -> f64 {
    S0 + H * p + (S1 - S0) * (1.0 - (-D * p).exp())
}

/// Position of a row of nodes in half the bar, `t` from 0 to 1. The last row of elements is
/// about seven times as high as the first.
fn height(t: f64) -> f64 {
    HALF_LENGTH * t * (0.25 + 0.75 * t)
}

/// Radius of the undeformed bar at the distance `z` from the middle.
fn initial_radius(z: f64) -> f64 {
    RADIUS * (NECK + (1.0 - NECK) * z / HALF_LENGTH)
}

/// Force (kN) for an elongation of the bar in small strain, if every cross-section
/// is under uniform tension: the elongation for a given force follows from the
/// stress `F / A` along the bar, and the force by bisection.
fn small_strain_force(elongation: f64) -> f64 {
    let bisect = |mut lo: f64, mut hi: f64, below: &dyn Fn(f64) -> bool| {
        for _ in 0..60 {
            let x = 0.5 * (lo + hi);
            if below(x) {
                lo = x;
            } else {
                hi = x;
            }
        }
        lo
    };
    let strain = |sigma: f64| {
        let plastic = match sigma > S0 {
            true => bisect(0.0, 10.0, &|p| yield_stress(p) < sigma),
            false => 0.0,
        };
        sigma / YOUNG + plastic
    };
    let elongation_at = |force: f64| {
        let n = 100;
        let z = (0..n).map(|i| HALF_LENGTH * (i as f64 + 0.5) / n as f64);
        let stress = z.map(|z| force / (PI * initial_radius(z).powi(2)));
        2.0 * HALF_LENGTH / n as f64 * stress.map(strain).sum::<f64>()
    };
    let largest = 2.0 * S1 * PI * RADIUS * RADIUS;
    bisect(0.0, largest, &|force| elongation_at(force) < elongation) / 1000.0
}

/// The hardening curve as a table of yield stress and plastic strain.
fn curve() -> Vec<(f64, f64)> {
    (0..POINTS)
        .map(|i| SATURATED * (i as f64 / (POINTS - 1) as f64).powi(2))
        .map(|p| (yield_stress(p), p))
        .collect()
}

/// Set the elastic constants and the hardening curve.
fn set_steel(table: &IsotropicHardening, data: &mut GlobalData, elems: Range<usize>) -> Result<()> {
    data.field_mut("youngs_modulus")?.fill(YOUNG);
    data.field_mut("poisson_ratio")?.fill(POISSON);
    table.set_curve(data, elems, &curve())?;
    data.field_mut("hardening_modulus")?.fill(H); // beyond the table
    Ok(())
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

/// Element averages that are printed or written.
const STRAIN: &str = "equivalent_plastic_strain";
const POROSITY: &str = "porosity";
const HEATING: &str = "temperature_rise";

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

/// The voids chosen on the command line.
fn voids() -> Result<GtnParameters> {
    let porosity = |name: &str, long: &str, default: f64| {
        if flag(name) && flag(long) {
            let m = format!("{name} and {long} are the same option");
            return Err(Error::Input(m));
        }
        option(if flag(long) { long } else { name }, default)
    };
    let defaults = GtnParameters::default();
    let mut voids = GtnParameters {
        q1: option("--q1", defaults.q1)?,
        q2: option("--q2", defaults.q2)?,
        q3: option("--q3", defaults.q3)?,
        initial_porosity: porosity("--f0", "--porosity", defaults.initial_porosity)?,
        nucleated_porosity: porosity("--fN", "--nucleation", defaults.nucleated_porosity)?,
        nucleation_strain: option("--eN", defaults.nucleation_strain)?,
        nucleation_deviation: option("--sN", defaults.nucleation_deviation)?,
        ..defaults
    };
    if voids.q1 == 0.0 || voids.q2 == 0.0 {
        return Err(Error::Input("--q1 and --q2 must be positive".into()));
    }
    if voids.q3 > voids.q1 * voids.q1 * (1.0 + 1e-12) {
        return Err(Error::Input("--q3 must not exceed --q1 squared".into()));
    }
    if voids.initial_porosity + voids.nucleated_porosity >= 1.0 {
        return Err(Error::Input(
            "--f0 and --fN must add up to less than 1".into(),
        ));
    }
    if flag("--no-coalescence") {
        voids.coalescence = None;
    }
    if flag("--no-voids") {
        (voids.initial_porosity, voids.nucleated_porosity) = (0.0, 0.0);
    }
    if voids.nucleated_porosity > 0.0 && voids.nucleation_deviation == 0.0 {
        return Err(Error::Input(
            "--sN must be positive when --fN is positive".into(),
        ));
    }
    Ok(voids)
}

/// The bar as a model for an input file (`--e`): `n` cells along the radius, pulled to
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
        let m = "--e: input files have no heating; add --isothermal";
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
                voids: (material == Material::Gtn).then(voids).transpose()?,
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
    let bar = ("STEEL", steel);
    let mut m = export::model(
        shape.element_type(),
        &data.coords().data,
        &conn,
        "BAR",
        bar,
        1.0,
    );
    export::prescribe(&mut m, "MIDDLE", at(0.0), up, 0.0);
    export::prescribe(&mut m, "END", at(HALF_LENGTH), up, 0.5 * elongation);
    for c in 0..up {
        let nodes = nodes(&|i| symmetry.contains(&(dim * i + c)));
        export::prescribe(&mut m, &format!("SYMMETRY{}", c + 1), nodes, c, 0.0);
    }
    Ok(Model {
        title: format!(
            "Necking of a round steel bar, {name} (mm, N, s, MPa)\n{part}\n\
             Written by the example necking with {option} --e"
        ),
        step: Some(Step {
            name: "STEP-1".into(),
            procedure: model::StepProcedure::Static,
            fixed_increments: false,
            nlgeom: !shape.strain.is_small(),
            increments: Increments {
                initial: size,
                period,
                min: 1e-3 * size,
                max: size,
            },
            load_history: None,
            point_loads: Vec::new(),
            gravity: Vec::new(),
        }),
        ..m
    })
}

#[path = "common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "Simulate necking of a round steel bar in tension.",
        "[--cells <n>] [--mises | --johnson-cook | --gtn]
         [--updated-lagrangian | --total-lagrangian | --small-strain] [--fbar | --bbar]
         [--shape <name>] [--elongation <mm>] [--steps <n>] [--no-line-search]
         [--f32 | --f64] [--cpu | --matrix-free] [--out <folder>] [--amg] [--e <file>]
         [--length <mm>] [--rate <1/s>] [--isothermal] [--f0 <fraction>]
         [--fN <fraction>] [--no-coalescence] [--no-voids] [--q1 <value>] [--q2 <value>]
         [--q3 <value>] [--eN <value>] [--sN <value>]",
    ) {
        return Ok(());
    }
    let shape = Element::from_args()?;
    let (material, cells) = arguments()?;
    let n = cells.unwrap_or(shape.default_cells());
    let default = match material == Material::Gtn && shape.strain.is_small() {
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
    // internal length of the nonlocal version of GTN
    let length = match flag("--length") {
        true => Some(option("--length", 0.0)?),
        false => None,
    };
    if let Some(file) = export::file()? {
        if length.is_some() {
            let m = "--e: input files have no nonlocal materials; leave out --length";
            return Err(Error::Input(m.into()));
        }
        let model = model(shape, n, material, [elongation, rate], steps)?;
        return export::write(&model, &file);
    }
    let folder = output::folder("necking")?;
    let [johnson_cook, gtn] = [Material::JohnsonCook, Material::Gtn].map(|m| m == material);
    let heat_fraction = if flag("--isothermal") {
        0.0
    } else {
        HEAT_FRACTION
    };
    let voids = gtn.then(voids).transpose()?;

    // element, mesh and material
    let table = IsotropicHardening::table(POINTS);
    let element = match material {
        Material::Mises => shape.build(table)?,
        Material::JohnsonCook => shape.build(JohnsonCook)?,
        Material::Gtn => {
            let law = match shape.strain.is_small() {
                true => Gtn::small_strain(table),
                false => Gtn::finite_strain(table),
            };
            shape.build_with(if length.is_some() {
                law.nonlocal()
            } else {
                law
            })?
        }
    };
    let kernel = ElementKernel::name(&element).to_string();
    let commit = format!("{kernel}_commit"); // accepts the history after each increment
    let (rows, dim) = (4 * n, shape.dim());
    let (coords, conn) = shape.mesh(n, rows, |row| height(row / rows as f64), initial_radius);
    // the nonlocal variable is one more dof
    let mut data = GlobalData::new(dim, dim + usize::from(length.is_some()), coords)?;
    let mut kernels = vec![kernel.as_str(), &commit];
    // of the Cauchy stress, which the total Lagrangian formulation does not have
    let von_mises = shape.strain != Strain::Total;
    if von_mises {
        kernels.push("von_mises");
    }
    let elems = data.add_block("bar", shape.num_nodes(), &conn, &kernels)?;
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element))?;
    if von_mises {
        plugins.add(plugins::VonMisesPlugin)?;
    }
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
        set_steel(&table, &mut data, elems.clone())?;
        if let Some(voids) = &voids {
            voids.apply(&mut data, elems.clone())?;
            if let Some(length) = length {
                implicit_gradient::set_length(&mut data, elems, length)?;
                implicit_gradient::set_value(&mut data, voids.initial_nonlocal_value())?;
            }
        }
    }

    // middle and end of the bar, and the surface of the neck
    let up = dim - 1; // direction of the bar
    let on = |x: f64| -> Vec<usize> {
        let coords = data.coords();
        (0..data.num_nodes())
            .filter(|&i| (coords.get(i, up) - x).abs() < 1e-9)
            .collect()
    };
    let (middle, end) = (on(0.0), on(HALF_LENGTH));
    let mut fixed: Vec<(usize, f64)> = (shape.symmetry(&data).iter().map(|&d| (d, 0.0))).collect();
    fixed.extend(middle.iter().map(|&i| (data.dof(i, up), 0.0)));
    if length.is_some() {
        fixed.extend(implicit_gradient::idle_dofs(&data));
    }
    let radius = |data: &GlobalData, i: usize| -> f64 {
        data.coords().get(i, 0) + data.field(names::DISPLACEMENT).unwrap().get(i, 0)
    };
    let surface = *(middle.iter())
        .max_by(|&&a, &&b| radius(&data, a).total_cmp(&radius(&data, b)))
        .expect("the mesh has nodes in the middle");

    // device and solvers
    let (ctx, precision) = precision::device(flag("--cpu"), precision::Default::F64)?;
    let matrix_free = flag("--matrix-free");
    if matrix_free && ctx.is_none() {
        return Err(Error::Input("--matrix-free needs a GPU".into()));
    }
    let asm = (ctx.as_ref())
        .map(|c| match matrix_free {
            true => GpuAssembler::matrix_free(c, &data, &plugins, precision),
            false => GpuAssembler::with_precision(c, &data, &plugins, precision),
        })
        .transpose()?;
    let tol = |f64: f64| match precision {
        Precision::F64 => f64,
        Precision::F32 => 1e-4,
    };
    let options = match gtn {
        true => StaticsOptions {
            tol: tol(1e-7),
            line_search: LineSearch::WhenNeeded,
            max_iter: 12,
            max_iter_line_search: 25,
            criterion: Criterion::Residual, // K is unsymmetric, and there is no potential
            ..Default::default()
        },
        false => StaticsOptions {
            tol: tol(1e-8),
            line_search: match flag("--no-line-search") {
                true => LineSearch::Never,
                false => LineSearch::Always,
            },
            ..Default::default()
        },
    };
    let num_bc = fixed.len() + end.len();
    let mut solver = match gtn {
        true => Solver::gmres(!flag("--amg"), num_bc),
        false => Solver::new(ctx.as_ref().map(|c| (c, precision)), num_bc),
    };
    solver.shared = asm.as_ref().map(|a| a.stiffness_buffer());
    let mut free = match &asm {
        Some(asm) if matrix_free => {
            let ctx = ctx.as_ref().expect("the assembler has a device");
            let pre = solver.free_preconditioner();
            Some(GpuMatrixFree::new(ctx, asm, &data, &plugins, pre)?)
        }
        _ => None,
    };

    let device = (ctx.as_ref()).map_or("CPU".to_string(), |c| c.describe());
    println!("device    : {device} [{precision:?}]");
    host::print(10);
    let (elements, dofs) = (data.num_elements(), data.num_dofs());
    println!("mesh      : {elements} {kernel} elements, {dofs} dofs");
    println!("strain    : {}", shape.strain.describe());
    if johnson_cook {
        let heat = if heat_fraction > 0.0 {
            "adiabatic"
        } else {
            "isothermal"
        };
        println!("material  : 4340 steel, Johnson-Cook, elongation at {rate} 1/s, {heat}");
    }
    if let Some(v) = &voids {
        println!(
            "voids     : f0 = {}, nucleation of {} at a strain of {} +- {}, {}",
            v.initial_porosity,
            v.nucleated_porosity,
            v.nucleation_strain,
            v.nucleation_deviation,
            match v.coalescence {
                Some((c, f)) => format!("coalescence from {c}, failure at {f}"),
                None => "no coalescence".into(),
            }
        );
    }
    if let Some(l) = length {
        let row = height(0.25 / n as f64);
        println!(
            "nonlocal  : gradient theory, internal length {l} mm; elements in the neck {row:.3} mm high"
        );
    }
    if let Some(note) = shape.note() {
        println!("note      : {note}");
    }
    println!(
        "solver    : Newton, line search {}, {}",
        match options.line_search {
            LineSearch::Never => "off",
            LineSearch::WhenNeeded => "if needed",
            LineSearch::Always => "on",
        },
        match &ctx {
            _ if gtn && flag("--amg") => "SA-AMG-GMRES on the CPU",
            _ if gtn => "GMRES with an incomplete LU on the CPU (if that fails, a complete one in 2-D, SA-AMG in 3-D)",
            Some(_) if matrix_free => "SA-AMG-PCG on the GPU, matrix-free (AMG setup on the CPU)",
            Some(_) => "SA-AMG-PCG on the GPU (AMG setup on the CPU)",
            None => "SA-AMG-PCG on the CPU",
        }
    );
    if gtn {
        print_gtn_header(shape.strain.is_small());
    }

    let mut log = NewtonLog::default(); // not for GTN, which has a line for each increment
    let mut csv = String::from("elongation_mm,force_kN,neck_radius_ratio,max_plastic_strain");
    csv += if gtn {
        ",max_porosity\n0,0,1,0,0\n"
    } else {
        "\n"
    };
    let mut rows = Vec::new(); // printed at the end
    let (mut largest, mut first_failure) = ((0.0f64, 0.0), None);
    let time = Instant::now();
    let full = elongation / steps as f64;
    let (mut done, mut increment) = (0.0, full);
    let mut last: Option<(f64, Vec<f64>)> = None; // increment and its displacement
    let (mut increments, mut cuts, mut solves, mut newton) = (0, 0, 0, 0);
    // Newton iterations and shortest step since the last full increment
    let (mut iterations, mut shortest) = (0, 1.0f64);
    let mut stopped = None;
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
            let u = 0.5 * (done + increment);
            bc.extend(end.iter().map(|&i| (data.dof(i, up), u)));
            if johnson_cook {
                let dt = increment / (2.0 * HALF_LENGTH * rate);
                data.field_mut("time_increment")?.fill(dt);
                if let Some(asm) = &asm {
                    asm.upload_field(&data, "time_increment")?;
                }
            }
            if !gtn {
                log.start(&format!("elongation {:.2} mm", done + increment));
            }
            let result = if let Some(operator) = &mut free {
                let mut linear =
                    |d: &GlobalData, rhs: &[f64], bc: &[(usize, f64)], du: &mut [f64]| {
                        solves += 1;
                        log.solve(rhs, || solver.solve_free(operator, d, rhs, bc, du))
                    };
                Statics::new(&mut data, &plugins, &bc)
                    .gpu(asm.as_ref())
                    .matrix_free(&mut linear)
                    .solve(&options)
            } else {
                let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
                    solves += 1;
                    match gtn {
                        true => solver.solve(k, d, rhs, du),
                        false => log.solve(rhs, || solver.solve(k, d, rhs, du)),
                    }
                };
                Statics::new(&mut data, &plugins, &bc)
                    .gpu(asm.as_ref())
                    .linear_solver(&mut linear)
                    .solve(&options)
            };
            let e = match result {
                Ok(stats) => break stats.newton,
                Err(e) => e,
            };
            data.field_mut(names::DISPLACEMENT)?.data = start.clone();
            if !gtn {
                log.failed(&e, last.is_none());
            }
            if tries == MAX_CUTS || increment < 1e-4 * full {
                stopped = Some(e);
                break 'load;
            }
            if !gtn {
                println!("{:>20}  retry with half the increment", "");
            }
            tries += 1;
            cuts += 1;
            increment *= 0.5;
        };
        if !gtn {
            log.converged(&stats);
        }
        done = match target - done < 1.001 * increment {
            true => target,
            false => done + increment,
        };
        increments += 1;
        newton += stats.iterations;
        iterations += stats.iterations;
        shortest = stats.steps.iter().copied().fold(shortest, f64::min);
        let u = &data.field(names::DISPLACEMENT)?.data;
        let du = u.iter().zip(&start).map(|(u, s)| u - s).collect();
        last = Some((increment, du));

        // force on the end, before the history moves on
        let r = match &asm {
            Some(asm) => {
                asm.assemble();
                for field in ["stress", STRAIN, POROSITY, HEATING] {
                    if data.fields.contains(field) {
                        asm.download_field(&mut data, field)?;
                    }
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
        let force = shape.sectors() * end.iter().map(|&i| r[data.dof(i, up)]).sum::<f64>() / 1000.0;
        let neck = radius(&data, surface) / RADIUS;
        let p = max(&data, STRAIN);
        if force > largest.0 {
            largest = (force, done);
        }
        write!(csv, "{done},{force},{neck},{p}").expect("writing to a string");
        let calculix = CALCULIX.iter().find(|c| (c[0] - done).abs() < 1e-9);
        if let Some(v) = &voids {
            let f = max(&data, POROSITY);
            writeln!(csv, ",{f}").expect("writing to a string");
            let failure = v.coalescence.map_or(1.0, |c| c.1);
            let porosity = &data.field(POROSITY)?.data;
            let failed = porosity.iter().filter(|&&f| f >= failure).count();
            let reference = match shape.strain.is_small() {
                true => format!("  {:8.3}", small_strain_force(done)),
                false => calculix.map_or(String::new(), |c| format!("  {:8.3}", c[1])),
            };
            println!(
                "{done:13.4}  {force:8.3}  {neck:8.4}  {p:6.3}  {f:6.4}  {failed:6}  {:6}  {:5}  {tries:4}{reference}",
                stats.iterations, stats.linear_iterations,
            );
            if failed > 0 && first_failure.is_none() {
                first_failure = Some((done, force));
            }
            if force < BROKEN * largest.0 {
                let percent = 100.0 * BROKEN;
                println!("the bar is broken: the force is below {percent} % of the largest one");
                break;
            }
        } else {
            csv.push('\n');
        }
        if done == target {
            if !gtn && (step.is_multiple_of(steps.div_ceil(10)) || step == steps) {
                let reference = match calculix {
                    _ if johnson_cook => format!("{:8.1}", max(&data, HEATING)),
                    _ if shape.strain.is_small() => format!("{:8.3}", small_strain_force(done)),
                    Some(c) => format!("{:8.3}  {:8.4}", c[1], c[2]),
                    None => String::new(),
                };
                rows.push(format!(
                    "{done:7.2} mm  {force:8.3}  {neck:8.4}  {p:6.3}  {iterations:6}  {shortest:6.3}    {reference}"
                ));
            }
            (iterations, shortest) = (0, 1.0);
        }
        if tries == 0 {
            increment = (2.0 * increment).min(full);
        }
    }
    let time = time.elapsed().as_secs_f64();
    cpu::run_stage(&mut data, &plugins, Stage::PostProcess)?;

    if !gtn {
        let [title, columns] = match shape.strain.is_small() {
            _ if johnson_cook => ["heating", " max K"],
            true => ["1-D bar", "force kN"],
            false => ["CalculiX, CAX8R", "force kN  neck r/R"],
        };
        println!("\n                                              shortest    {title}");
        println!("elongation  force kN  neck r/R   max p  Newton    step    {columns}");
        rows.iter().for_each(|row| println!("{}", row.trim_end()));
    }
    if let Some(e) = &stopped {
        println!("\nSTOPPED at {done:.4} mm, where also tiny increments fail: {e}");
    }
    let (force, at) = largest;
    println!("\nlargest force       : {force:.2} kN at {at:.2} mm");
    if gtn {
        match first_failure {
            Some((u, f)) => println!("first failure       : at {u:.2} mm, {f:.2} kN"),
            None => println!("first failure       : none"),
        }
    } else if !shape.strain.is_small() {
        let (p, sigma) = match johnson_cook {
            true => considere(johnson_cook_curve(rate, heat_fraction)),
            false => considere(yield_stress),
        };
        let force = sigma * PI * (NECK * RADIUS).powi(2) * (-p).exp() / 1000.0;
        println!("Considère, thinnest : {force:.2} kN at a strain of {p:.3}");
    }
    println!(
        "\nsolve   : {increments} increments, {cuts} cuts, {newton} Newton iterations and {} more \
         in tries that failed, {time:.1} s",
        solves - newton
    );
    if !gtn {
        log.print_summary();
    }
    solver.print_summary();
    let write = |e: std::io::Error| Error::Input(format!("cannot write the result: {e}"));
    let name = match material {
        Material::Mises => "necking",
        Material::JohnsonCook => "necking_johnson_cook",
        Material::Gtn if length.is_some() => "necking_gtn_nonlocal",
        Material::Gtn => "necking_gtn",
    };
    let [table, vtk] = ["csv", "vtk"].map(|e| folder.join(format!("{name}.{e}")));
    std::fs::write(&table, csv).map_err(write)?;
    if length.is_some() {
        implicit_gradient::interpolate(&mut data)?;
    }
    io::write_vtk(&data, &vtk).map_err(write)?;
    println!("output  : {}, {}", table.display(), vtk.display());
    solver.print_memory(&data, asm.as_ref());
    match stopped {
        // that is how the fracture can end
        Some(_) if !gtn => Err(Error::Solver("the increment became too small".into())),
        _ => Ok(()),
    }
}

/// Explains the lines that `--gtn` prints for each increment.
fn print_gtn_header(small_strain: bool) {
    let reference = match small_strain {
        true => "force of a 1-D bar in small strain",
        false => "force without voids, by CalculiX (CAX8R, NLGEOM)",
    };
    println!(
        "
  elongation  of the whole bar, prescribed
  force       at its ends
  neck r/R    radius in the middle over the initial one of the bar
  max p, f    largest equivalent plastic strain of the matrix, and porosity (element averages)
  failed      elements with a porosity beyond that of failure
  Newton      iterations of Newton's method in this increment
  GMRES       iterations of the linear solver, all Newton iterations together
  cuts        how often the increment was halved because there was no convergence
  no voids    {reference}

elongation mm  force kN  neck r/R   max p   max f  failed  Newton  GMRES  cuts  no voids"
    );
}
