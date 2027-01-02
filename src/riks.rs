//! `*STATIC, RIKS`: loads and prescribed displacements are followed with the arc-length method.

use crate::{Assembler, max_abs};
use prisma::arc_length::ArcLengthOptions;
use prisma::contact::shell::ShellSelfContact;
use prisma::model::Step;
use prisma::statics::{LoadPath, solve_direct};
use prisma::*;

/// The path until the load factor is 1, or until the step has no increments left. Returns the
/// reactions, with the forces of the contact. The history of the last step is not accepted, so
/// that the results can be evaluated again. `on_step` gets the factor, the reactions
/// and the data of each step.
pub fn follow(
    data: &mut GlobalData,
    plugins: &PluginManager,
    prescribed: &[(usize, f64)],
    ties: &[(usize, usize)],
    contact: Option<ShellSelfContact>,
    (asm, tol): (&Assembler, f64),
    step: &Step,
    mut on_step: impl FnMut(f64, &[f64], &mut GlobalData) -> Result<()>,
) -> Result<Vec<f64>> {
    let i = step.increments;
    let options = ArcLengthOptions {
        first_load: i.initial / i.period,
        tol,
        min_step: i.min / i.initial,
        max_step: i.max / i.initial,
        ..Default::default()
    };
    let most = step.max_increments.unwrap_or(usize::MAX);
    let (dim, ndof) = (data.dim, data.ndof_per_node);
    let moved: Vec<usize> = (prescribed.iter())
        .filter(|(d, v)| *v != 0.0 && d % ndof < dim)
        .map(|p| p.0)
        .collect();
    println!(
        "path    : arc-length method, direct solver (LDL)
  factor       on the loads and prescribed displacements
  max |u|      largest displacement
  corrections  of Newton's method until the last one is below {tol:.0e} of the displacement
  negative     negative eigenvalues of K: 1 or more is unstable
  contacts     points at which the shell touches itself or a plate
  force        sum over the {} dofs with a prescribed displacement other than zero, in each direction

 step       factor      max |u|  corrections  negative  contacts  force",
        moved.len()
    );
    // shared, to count the contacts after each step
    let contact = contact.map(std::cell::RefCell::new);
    let mut shared = contact.as_ref();
    let mut path = LoadPath::new(data, plugins, prescribed)?
        .ties(ties)?
        .gpu(asm.gpu());
    let mut solver = solve_direct;
    path = path.linear_solver(&mut solver);
    if let Some(contact) = &mut shared {
        path = path.interaction(contact);
    }
    let mut steps = 0;
    while path.load() < 1.0 && steps < most {
        if steps > 0 {
            asm.commit(path.data_mut(), plugins)?;
        }
        let s = path.step(&options)?;
        steps += 1;
        let reactions = path.reactions().to_vec();
        on_step(s.load, &reactions, path.data_mut())?;
        let mut force = vec![0.0; dim];
        (moved.iter()).for_each(|&d| force[d % ndof] += path.reactions()[d]);
        let force: Vec<String> = force.iter().map(|f| format!("{f:.6e}")).collect();
        let u = &path.data().field(names::DISPLACEMENT)?.data;
        let largest = (u.chunks(ndof)).fold(0.0, |m: f64, u| m.max(max_abs(&u[..dim])));
        println!(
            "{steps:5}  {:11.6}  {largest:11.4e}  {:11}  {:>8}  {:8}  {}",
            s.load,
            s.iterations,
            s.negative.map_or("-".into(), |n| n.to_string()),
            contact.as_ref().map_or(0, |c| c.borrow().contacts()),
            force.join(" ")
        );
    }
    println!();
    if path.load() < 1.0 {
        println!(
            "warning : stopped after {most} steps (INC on *STEP) at the factor {:.6}",
            path.load()
        );
    }
    Ok(path.reactions().to_vec())
}
