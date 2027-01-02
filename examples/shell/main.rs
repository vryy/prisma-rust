//! The three shells of the "obstacle course" of Belytschko et al. (1985) with three
//! theories. The Reissner-Mindlin and NURBS Kirchhoff-Love elements assemble on the
//! GPU in f64 when available, including both shapes of the discrete Kirchhoff element.
//!
//! | | element | |
//! |---|---|---|
//! | `--reissner-mindlin` (default) | [`prisma::elements::Shell`], four nodes, or three with `--shape t3` | transverse shear, six dofs per node |
//! | `--kirchhoff-love` | [`prisma::elements::KirchhoffLove`], NURBS | no transverse shear, no rotations, three dofs per node |
//! | `--discrete-kirchhoff` | [`prisma::elements::DiscreteKirchhoff`], flat-facet Q4 or T3 | no transverse shear, six dofs per node |
//!
//! | `--problem` | | model | deflection |
//! |---|---|---|---|
//! | `roof` (default) | Scordelis-Lo roof under self-weight, on diaphragms | 1/4 | 0.3024, middle of the free edge |
//! | `cylinder` | pinched cylinder with diaphragms at the ends | 1/8 | 1.8248e-5, under the load |
//! | `hemisphere` | hemisphere with a hole of 18 degrees, two pairs of opposite forces | 1/4 | 0.094, under the load |
//!
//! They test different things: the roof mostly the membrane strains, the cylinder
//! bending together with localised membrane strains, and the hemisphere bending
//! almost without strain of the surface while large parts of it rotate rigidly.
//! An element that locks fails at least one. The reference values are those usually
//! quoted; those of the roof and the hemisphere are known to about 1 %.
//! At 16 x 16 cells, the discrete Kirchhoff Q4 gives ratios 0.988 for the roof and
//! 1.014 for the pinched cylinder. With `--shape t3`, each Q4 cell is split into
//! two DKT triangles; at the same mesh density the ratios are 0.959 and 0.984.
//!
//! It first prints the problem, the element, the mesh and the devices, and at the end a
//! summary of the result, the solver and the memory.
//!
//! # Finite strain and plasticity
//!
//! With Reissner-Mindlin and NURBS Kirchhoff-Love, the same shells can be loaded far
//! beyond the linear range:
//!
//! | | |
//! |---|---|
//! | `--small-strain` (default) | small displacement and rotation |
//! | `--total-lagrangian` | finite strain and any rotation, output of the second Piola-Kirchhoff stress |
//! | `--updated-lagrangian` | the same displacements and forces, output of the Cauchy stress |
//! | `--yield <stress>` | von Mises plasticity, multiplicative in finite strain |
//! | `--hardening <modulus>` | with linear hardening, by default none |
//! | `--load <factor>` | on the loads of the linear problem; by default 10 for the roof, 5e5 for the cylinder and 100 for the hemisphere |
//! | `--step <part>` | of the load in the first step, by default 0.02 |
//! | `--minres` | MINRES with SA-AMG instead of the direct solver |
//!
//! The load is raised with the arc-length method. There are no reference values for these.
//!
//! Run: `cargo run --release --example shell -- [--cells <n>] [--reissner-mindlin | --kirchhoff-love | --discrete-kirchhoff] [--shape <q4 | t3>] [--degree <p>] [--problem <name>] [--total-lagrangian | --updated-lagrangian] [--yield <stress>] [--f32 | --f64] [--cpu] [--jacobi] [--gpu-solve] [--out <folder>] [--e <file>]`
//!
//! `--shape` is `q4` (default) or `t3`, two triangles for each quadrilateral. On the same
//! nodes they are a little stiffer. The discrete Kirchhoff option supports both Q4
//! and T3.
//!
//! `--cells` is the number of elements along each side, by default 64, 32 with
//! `--kirchhoff-love`, or 16 with finite strain or plasticity. `--degree` is that of the
//! NURBS, 2 to 4, by default 3; it needs `--kirchhoff-love`. `--cpu` assembles on the CPU, which also happens without a GPU or without f64 on it. `--f64` is the default; `--f32` assembles
//! on the GPU in f32 to show why: the bending stiffness of a thin shell is a small
//! difference of large numbers, and the hemisphere is wrong by a factor of two.
//! `--jacobi` replaces the SA-AMG preconditioner, and `--gpu-solve` runs the PCG
//! iteration on the GPU.
//!
//! `--discrete-kirchhoff` is a small-strain flat-facet formulation. It assembles on the
//! GPU in f64 when available, or on the CPU with `--cpu` or without a suitable GPU. Its
//! curved benchmark surfaces are approximated by planar Q4 or T3 facets.
//! `--e <file>` writes the problem as an Abaqus input file for the program `prisma`
//! instead of solving it: `S4` for Reissner-Mindlin,
//! `*NURBS SURFACE, TYPE=KIRCHHOFF-LOVE` for the NURBS element; the discrete Kirchhoff
//! element has no matching Abaqus export, see
//! [`prisma::io::abaqus::shell`].
//! The arc-length method ends a little beyond `--load`, the file exactly there. With plasticity
//! the results also depend a little on the increments, which the program chooses differently.
//!
//! Writes the VTK file for the selected element, with the NURBS version having
//! points of the surface instead of the control points, and prints a scale for
//! *Warp By Vector* in ParaView. The folder is `output/shell` or that of `--out`.

mod discrete_kirchhoff;
#[path = "../common/host.rs"]
mod host;
mod kirchhoff_love;
#[path = "../common/lagrangian.rs"]
mod lagrangian;
#[path = "../common/mesh_args.rs"]
mod mesh_args;
mod nonlinear;
#[path = "../common/output.rs"]
mod output;
#[path = "../common/precision.rs"]
mod precision;
mod reissner_mindlin;
mod solve;

use prisma::io::abaqus;
use prisma::model::{Law, Material, Plasticity};
use prisma::nurbs::NurbsMesh;
use prisma::*;
use solve::{Model, Options, Theory, run};

/// For `--e`: the problem as an Abaqus input file.
fn write_deck(
    opts: &Options,
    shell: &Model,
    surface: Option<&NurbsMesh>,
    file: &str,
) -> Result<()> {
    let [young, poisson, _] = opts.problem.section();
    let plasticity = opts.plasticity.map(|[yield_stress, hardening]| {
        let mut curve = vec![(yield_stress, 0.0)];
        if hardening > 0.0 {
            curve.push((yield_stress + hardening, 1.0));
        }
        Plasticity::Mises(curve)
    });
    let material = Material {
        law: Some(Law::Elastic { young, poisson }),
        plasticity,
        ..Default::default()
    };
    let mut m = abaqus::shell::model(&shell.data, surface, material, &shell.bc, &shell.ties)?;
    m.title = opts.problem.title().to_string();
    let step = m.step.as_mut().expect("has the loads");
    step.nlgeom = !opts.strain.is_small();
    if opts.nonlinear() {
        step.increments.initial = opts.first_load;
    }
    for (_, _, force) in &mut step.point_loads {
        *force *= opts.load.unwrap_or(1.0);
    }
    abaqus::write(&m, file)?;
    let (elements, nodes) = (m.elements.len(), m.coords.len());
    println!("wrote {file}: {elements} elements, {nodes} nodes");
    Ok(())
}

#[path = "../common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "Compare shell theories on the three benchmark problems of Belytschko et al. (1985).",
        "[--cells <n>] [--reissner-mindlin | --kirchhoff-love | --discrete-kirchhoff]
         [--shape <q4 | t3>] [--degree <p>] [--problem <name>]
         [--total-lagrangian | --updated-lagrangian] [--yield <stress>] [--f32 | --f64]
         [--cpu] [--jacobi] [--gpu-solve] [--out <folder>] [--e <file>]",
    ) {
        return Ok(());
    }
    let opts = Options::from_args()?;
    let path = output::folder("shell")?.join(opts.theory.file());
    let solve = |model| match opts.nonlinear() {
        true => nonlinear::run(&opts, model),
        false => run(&opts, model),
    };
    let written = match opts.theory {
        Theory::ReissnerMindlin => {
            let model = reissner_mindlin::model(&opts)?;
            if let Some(file) = &opts.export {
                return write_deck(&opts, &model, None, file);
            }
            let data = solve(model)?;
            reissner_mindlin::write(&data, &path)
        }
        Theory::KirchhoffLove { degree } => {
            let mesh = kirchhoff_love::mesh(opts.problem, degree, opts.n)?;
            let model = kirchhoff_love::model(&opts, degree, &mesh)?;
            if let Some(file) = &opts.export {
                return write_deck(&opts, &model, Some(&mesh), file);
            }
            let data = solve(model)?;
            kirchhoff_love::write(&mesh, &data, &path)
        }
        Theory::DiscreteKirchhoff => {
            let model = discrete_kirchhoff::model(&opts)?;
            let data = solve(model)?;
            discrete_kirchhoff::write(&data, &path)
        }
    };
    let path = path.display();
    let surface = written.map_err(|e| Error::Input(format!("cannot write {path}: {e}")))?;
    println!(
        "\nwrote {path}; to see the deformation, use Warp By Vector with scale {}",
        surface.warp_scale()
    );
    Ok(())
}
