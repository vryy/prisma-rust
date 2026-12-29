//! The three shells of the "obstacle course" of Belytschko et al. (1985) with two
//! theories, assembled in f64 on the GPU, or on the CPU if the GPU has no f64.
//!
//! | | element | |
//! |---|---|---|
//! | `--reissner-mindlin` (default) | [`prisma::elements::Shell`], four nodes, or three with `--shape t3` | transverse shear, six dofs per node |
//! | `--kirchhoff-love` | [`prisma::elements::KirchhoffLove`], NURBS | no transverse shear, no rotations, three dofs per node |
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
//!
//! It first prints the problem, the element, the mesh and the devices, and at the end a
//! summary of the result, the solver and the memory.
//!
//! # Finite strain and plasticity
//!
//! With both elements the same shells can be loaded far beyond the linear range:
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
//! Run: `cargo run --release --example shell [n] [--reissner-mindlin | --kirchhoff-love] [--shape <q4 | t3>] [--degree <p>] [--problem <name>] [--total-lagrangian | --updated-lagrangian] [--yield <stress>] [--cpu] [--f32] [--jacobi] [--gpu-solve] [--out <folder>]`
//!
//! `--shape` is `q4` (default) or `t3`, two triangles for each quadrilateral. On the same
//! nodes they are a little stiffer.
//!
//! `n` is the number of elements along each side, by default 64, 32 with
//! `--kirchhoff-love`, or 16 with finite strain or plasticity. `--degree` is that of the
//! NURBS, 2 to 4, by default 3; it needs `--kirchhoff-love`. `--cpu` assembles on the CPU, which also happens without a GPU or without f64 on it. `--f32` assembles
//! on the GPU in f32 to show why: the bending stiffness of a thin shell is a small
//! difference of large numbers, and the hemisphere is wrong by a factor of two.
//! `--jacobi` replaces the SA-AMG preconditioner, and `--gpu-solve` runs the PCG
//! iteration on the GPU.
//!
//! Writes `shell_reissner_mindlin.vtk` or `shell_kirchhoff_love.vtk`, the latter with
//! points of the surface instead of the control points, and prints a scale for
//! *Warp By Vector* in ParaView. The folder is `output/shell` or that of `--out`.

mod kirchhoff_love;
#[path = "../common/lagrangian.rs"]
mod lagrangian;
mod nonlinear;
#[path = "../common/output.rs"]
mod output;
mod reissner_mindlin;
mod solve;

use prisma::*;
use solve::{Options, Theory, run};

fn main() -> Result<()> {
    let opts = Options::from_args()?;
    let path = output::folder("shell")?.join(opts.theory.file());
    let solve = |model| match opts.nonlinear() {
        true => nonlinear::run(&opts, model),
        false => run(&opts, model),
    };
    let written = match opts.theory {
        Theory::ReissnerMindlin => {
            let data = solve(reissner_mindlin::model(&opts)?)?;
            reissner_mindlin::write(&data, &path)
        }
        Theory::KirchhoffLove { degree } => {
            let mesh = kirchhoff_love::mesh(opts.problem, degree, opts.n)?;
            let data = solve(kirchhoff_love::model(&opts, degree, &mesh)?)?;
            kirchhoff_love::write(&mesh, &data, &path)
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
