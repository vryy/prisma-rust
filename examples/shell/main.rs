//! The three shells of the "obstacle course" of Belytschko et al. (1985) with two
//! theories, assembled in f64 on the GPU, or on the CPU if the GPU has no f64.
//!
//! | | element | |
//! |---|---|---|
//! | `--reissner-mindlin` (default) | [`prisma::elements::Shell`], four nodes | transverse shear, six dofs per node |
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
//! Run: `cargo run --release --example shell [n] [--reissner-mindlin | --kirchhoff-love] [--degree <p>] [--problem <name>] [--cpu] [--f32] [--jacobi] [--gpu-solve]`
//!
//! `n` is the number of elements along each side, by default 64, or 32 with
//! `--kirchhoff-love`. `--degree` is that of the NURBS, 2 to 4, by default 3; it needs
//! `--kirchhoff-love`. `--cpu` assembles
//! on the CPU, which also happens without a GPU or without f64 on it. `--f32` assembles
//! on the GPU in f32 to show why: the bending stiffness of a thin shell is a small
//! difference of large numbers, and the hemisphere becomes far too soft.
//! `--jacobi` replaces the SA-AMG preconditioner, and `--gpu-solve` runs the PCG
//! iteration on the GPU.
//!
//! Writes `shell_reissner_mindlin.vtk` or `shell_kirchhoff_love.vtk`, the latter with
//! points of the surface instead of the control points, and prints a scale for
//! *Warp By Vector* in ParaView.

mod kirchhoff_love;
mod reissner_mindlin;
mod solve;

use prisma::*;
use solve::{Options, Theory, run};

fn main() -> Result<()> {
    let opts = Options::from_args()?;
    let path = opts.theory.file();
    let written = match opts.theory {
        Theory::ReissnerMindlin => {
            let data = run(&opts, reissner_mindlin::model(opts.problem, opts.n)?)?;
            reissner_mindlin::write(&data, path)
        }
        Theory::KirchhoffLove { degree } => {
            let mesh = kirchhoff_love::mesh(opts.problem, degree, opts.n)?;
            let model = kirchhoff_love::model(opts.problem, degree, &mesh)?;
            let data = run(&opts, model)?;
            kirchhoff_love::write(&mesh, &data, path)
        }
    };
    let surface = written.map_err(|e| Error::Input(format!("cannot write {path}: {e}")))?;
    println!(
        "\nwrote {path}; to see the deformation, use Warp By Vector with scale {}",
        surface.warp_scale()
    );
    Ok(())
}
