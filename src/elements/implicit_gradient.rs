//! Implicit gradient enhancement: softening whose results do not depend on the mesh.
//!
//! Material that softens strains further where it is already weakest, until all of the strain is
//! in one row of elements, however thin these are. Force and energy then depend on the mesh. The
//! remedy here is the implicit gradient enhancement (Peerlings, de Borst, Brekelmans and
//! de Vree, IJNME 39, 1996; quoted from memory). What softens the material is not the local variable `f`
//! of a point, for example its porosity, but the solution `phi` of
//!
//! ```text
//! phi - l^2 div(grad(phi)) = f        in the body
//! grad(phi) . n = 0                   on its whole surface
//! ```
//!
//! `phi` follows `f`, but cannot change over distances much shorter than the **internal
//! length** `l`, a parameter of the material. There is no search for neighbours and no integral
//! over them: this is one more partial differential equation, solved together with the equilibrium,
//! and `K` stays sparse.
//!
//! The gradient is that in the **undeformed** body, also in finite strain. So `l` is
//! a length in the undeformed material, and failed material that is stretched without end does
//! not widen the zone.
//!
//! # Scope
//!
//! Nothing here knows what `f` is: any law can supply **one scalar** per point, with one constant
//! length per element. [`Gtn`](crate::materials::Gtn) supplies its logarithmic porosity. Several
//! variables, an anisotropic or variable length and other nonlocal theories (integral averages,
//! gradient plasticity, phase field) are not covered; they belong in modules of their own, and the
//! name `nonlocal` is left free for what they will have in common.
//!
//! # Elements
//!
//! A [`Solid`](super::Solid) with a law for which
//! [`ConstitutiveLaw::nonlocal`](crate::ConstitutiveLaw::nonlocal) is true, such as
//! [`Gtn::nonlocal`](crate::materials::Gtn::nonlocal), adds
//!
//! ```text
//! R_phi_a = E integral( N_a (phi - f) + l^2 grad(N_a) . grad(phi) ) dV
//! ```
//!
//! and both couplings to the displacements, so Newton's method converges quadratically. The
//! factor `E`, a stress that the law chooses, makes `R_phi` comparable with the forces. `K` is
//! unsymmetric.
//!
//! `phi` is interpolated linearly between the **corners** of the element, one order less than the
//! displacements of a quadratic element, as strains are. In linear elements the
//! corners are all nodes. Plane strain, plane stress, axisymmetry and 3-D, in small and finite
//! strain, with full or reduced integration. Not for the reduced H8, whose single point cannot
//! control `phi`, and not with incompatible modes or mean dilatation.
//!
//! # Use
//!
//! The model has one more dof per node than coordinates, `GlobalData::new(dim, dim + 1, coords)`,
//! and [`nonlocal_dof`] is the last one, in the field `displacement`.
//!
//! 1. [`set_length`] after `setup`. The elements must be smaller than `l`, at most about half of
//!    it, where the material fails.
//! 2. [`set_value`] sets `phi` at the start, for example to the initial porosity.
//! 3. Prescribe [`idle_dofs`] in every increment: nodes between the corners have no `phi`.
//! 4. [`interpolate`] before output gives them the value that the element has there.
//!
//! [`Statics`](crate::statics::Statics) scales the equations and stops when both the
//! displacements and `phi` have converged. Use
//! [`solve_ilu_gmres`](crate::statics::solve_ilu_gmres) and
//! [`Criterion::Residual`](crate::newton::Criterion::Residual).
//!
//! Not together with [pore water](super::pore_water), which uses the same dof.

use super::shape::Shape;
use crate::constitutive::NONLOCAL_SUFFIX;
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use std::ops::Range;

/// Element field with the internal length.
pub(crate) const LENGTH: &str = "nonlocal_length";

/// Dof of the nonlocal variable at a node, the last one of the node.
pub fn nonlocal_dof(data: &GlobalData, node: usize) -> usize {
    data.dof(node, data.dim)
}

/// Whether the model has elements with a nonlocal law.
pub fn is_nonlocal(data: &GlobalData) -> bool {
    !blocks(data).is_empty()
}

/// Set the internal length of some elements.
pub fn set_length(data: &mut GlobalData, elems: Range<usize>, length: f64) -> Result<()> {
    if !(length > 0.0 && length.is_finite()) {
        let m = format!("the internal length must be positive, not {length}");
        return Err(Error::Input(m));
    }
    let field = data.field_mut(LENGTH)?;
    elems.for_each(|e| field.entity_mut(e)[0] = length);
    Ok(())
}

/// Set the nonlocal variable at all nodes.
pub fn set_value(data: &mut GlobalData, value: f64) -> Result<()> {
    let dim = data.dim;
    let u = &mut data.field_mut(names::DISPLACEMENT)?.data;
    u.chunks_mut(dim + 1).for_each(|u| u[dim] = value);
    Ok(())
}

/// Dofs of the nonlocal variable without an equation, each with its present value, to be
/// prescribed: those of nodes that are not a corner of a nonlocal element.
pub fn idle_dofs(data: &GlobalData) -> Vec<(usize, f64)> {
    let mut used = vec![false; data.num_nodes()];
    for (shape, elems) in blocks(data) {
        let corners = shape.corners().num_nodes();
        for e in elems {
            (data.element_nodes(e)[..corners].iter()).for_each(|&n| used[n as usize] = true);
        }
    }
    let u = &data.field(names::DISPLACEMENT).expect("always there").data;
    (0..data.num_nodes())
        .filter(|&n| !used[n])
        .map(|n| nonlocal_dof(data, n))
        .map(|d| (d, u[d]))
        .collect()
}

/// Give the nodes between the corners the nonlocal variable that the elements have there, for
/// output.
pub fn interpolate(data: &mut GlobalData) -> Result<()> {
    let mut values = Vec::new();
    let u = data.field(names::DISPLACEMENT)?;
    for (shape, elems) in blocks(data) {
        let weights = corner_weights(shape);
        let corners = shape.corners().num_nodes();
        for e in elems {
            let nodes = data.element_nodes(e);
            for (b, &n) in nodes.iter().enumerate().skip(corners) {
                let at = |a: usize| u.get(nodes[a] as usize, data.dim);
                let v = (0..corners).map(|a| weights[a][b] * at(a)).sum::<f64>();
                values.push((nonlocal_dof(data, n as usize), v));
            }
        }
    }
    let u = &mut data.field_mut(names::DISPLACEMENT)?.data;
    values.into_iter().for_each(|(d, v)| u[d] = v);
    Ok(())
}

/// `[corner a][node b]`: linear shape function of the corner at the node. As every shape
/// contains the linear functions, `N_a(linear) = sum_b w[a][b] N_b`, also for the gradients.
pub(crate) fn corner_weights(shape: Shape) -> Vec<Vec<f64>> {
    let linear = shape.corners();
    let at: Vec<Vec<f64>> = (shape.node_coords().iter())
        .map(|&x| linear.eval(x).0)
        .collect();
    (0..linear.num_nodes())
        .map(|a| at.iter().map(|n| n[a]).collect())
        .collect()
}

/// Shape and elements of the blocks with a nonlocal law.
fn blocks(data: &GlobalData) -> Vec<(Shape, Range<usize>)> {
    // no name of a shape is the start of another
    let shape_of = |kernel: &String| {
        kernel.strip_suffix(NONLOCAL_SUFFIX)?;
        (Shape::ALL.into_iter()).find(|s| kernel.starts_with(s.name()))
    };
    (data.blocks.iter())
        .filter_map(|b| Some((b.kernels.iter().find_map(shape_of)?, b.elems.clone())))
        .collect()
}
