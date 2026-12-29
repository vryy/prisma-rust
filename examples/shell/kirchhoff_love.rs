//! The shells with the Kirchhoff-Love element, on NURBS.
//!
//! Arcs of circles are exact in NURBS, so the geometry is the same on any mesh. There
//! are no rotations: in planes of symmetry the tangent across the edge must stay
//! normal to the plane, which ties two components of the first row of control points
//! to the second row.

use crate::lagrangian::Strain;
use crate::solve::{Model, Options, Problem, Surface};
use prisma::elements::{KirchhoffLove, KirchhoffLovePlugin};
use prisma::materials::{IsotropicHardening, LinearElastic, MetalPlasticity, StVenantKirchhoff};
use prisma::nurbs::{NurbsMesh, Patch, arc};
use prisma::*;
use std::f64::consts::FRAC_PI_2;

/// Quadrilaterals along the side of an element in the output.
const SPLIT: usize = 2;

pub fn mesh(problem: Problem, degree: usize, n: usize) -> Result<NurbsMesh> {
    let (radius, length, angle) = problem.geometry();
    let v = arc(angle);
    let patch = if problem == Problem::Hemisphere {
        let u = arc(FRAC_PI_2);
        Patch::new([2, 2], |i, j| {
            let ([ux, uy, uw], [r, z, w]) = (u[i], v[j]);
            [radius * r * ux, radius * r * uy, radius * z * uw, w * uw]
        })
    } else {
        Patch::new([1, 2], |i, j| {
            let [z, y, w] = v[j];
            [i as f64 * length * w, radius * y, radius * z, w]
        })
    };
    patch.refine(degree, [n, n])
}

/// Element for the strain and the material of the options.
fn element(opts: &Options, degree: usize) -> Result<KirchhoffLove> {
    let hardening = IsotropicHardening::linear();
    let shell = match (opts.strain.is_small(), opts.plasticity.is_some()) {
        (true, false) => KirchhoffLove::with_law(degree, LinearElastic),
        (true, true) => KirchhoffLove::with_law(degree, MetalPlasticity::small_strain(hardening)),
        (false, false) => KirchhoffLove::finite_strain(degree, StVenantKirchhoff::Material),
        (false, true) => {
            KirchhoffLove::finite_strain(degree, MetalPlasticity::finite_strain(hardening))
        }
    }?;
    Ok(match opts.strain {
        Strain::Updated => shell.updated_lagrangian(),
        _ => shell,
    })
}

pub fn model(opts: &Options, degree: usize, mesh: &NurbsMesh) -> Result<Model> {
    let problem = opts.problem;
    let shell = element(opts, degree)?;
    let mut plugins = PluginManager::new();
    plugins.add(KirchhoffLovePlugin::from(shell.clone()))?;
    let mut data = GlobalData::new(3, 3, mesh.coords.clone())?;
    let elems = shell.add_block(&mut data, "shell", mesh)?;
    plugins.setup(&mut data)?;
    shell.init_block(&mut data, elems.clone(), mesh)?;
    let names = ["youngs_modulus", "poisson_ratio", "thickness"];
    for (name, value) in names.into_iter().zip(problem.section()) {
        data.field_mut(name)?.fill(value);
    }
    if let Some([yield_stress, hardening]) = opts.plasticity {
        data.field_mut("yield_stress")?.fill(yield_stress);
        data.field_mut("hardening_modulus")?.fill(hardening);
    }
    if problem.area_load() != [0.0; 3] {
        shell.add_area_load(&mut data, elems, problem.area_load())?;
    }
    let size = mesh.size();
    let corner = |[i, j]: [usize; 2]| mesh.node(i * (size[0] - 1), j * (size[1] - 1));
    for (at, c, force) in problem.point_loads() {
        data.field_mut(names::EXTERNAL_FORCE)?.data[3 * corner(at) + c] += force;
    }

    let (mut bc, mut ties) = (Vec::new(), Vec::new());
    for (dir, side, normal) in problem.symmetry() {
        let last = size[dir] - 1;
        let (edge, next) = if side == 0 { (0, 1) } else { (last, last - 1) };
        for i in 0..size[1 - dir] {
            let node = |row: usize| match dir {
                0 => mesh.node(row, i),
                _ => mesh.node(i, row),
            };
            for c in 0..3 {
                if c == normal {
                    bc.push((3 * node(edge) + c, 0.0));
                } else {
                    ties.push((3 * node(edge) + c, 3 * node(next) + c));
                }
            }
        }
    }
    if problem.diaphragm() {
        bc.extend((0..size[1]).flat_map(|j| [1, 2].map(|c| (3 * mesh.node(0, j) + c, 0.0))));
    } else {
        bc.push((3 * mesh.node(0, 0) + 2, 0.0));
    }
    // A support holds the dofs tied to it as well, and a corner has supports of two
    // edges.
    for _ in 0..2 {
        for &(a, b) in &ties {
            for (from, to) in [(a, b), (b, a)] {
                if bc.contains(&(from, 0.0)) {
                    bc.push((to, 0.0));
                }
            }
        }
        bc.sort_by_key(|b| b.0);
        bc.dedup_by_key(|b| b.0);
    }
    // At a corner a dof can be tied along both edges. One tie is enough, as the dofs
    // it leads to are tied along the other edge.
    ties.sort();
    ties.dedup_by_key(|t| t.0);

    let (at, c, _) = problem.deflection();
    Ok(Model {
        data,
        plugins,
        element: format!(
            "{}, Kirchhoff-Love, NURBS of degree {degree}, {} nodes, 3 dofs per node",
            shell.name(),
            mesh.nodes_per_element()
        ),
        bc,
        ties,
        monitor: 3 * corner(at) + c,
        monitors: problem.monitors(|at, c| 3 * corner(at) + c),
    })
}

/// Points on the surface, with the displacement at them and the stresses of the
/// elements.
pub fn write(
    mesh: &NurbsMesh,
    data: &GlobalData,
    path: &std::path::Path,
) -> std::io::Result<Surface> {
    let n = mesh.n.map(|n| n * SPLIT);
    let mut u = Vec::new();
    let displacement = &data.field(names::DISPLACEMENT).unwrap().data;
    let (points, quads) = mesh_gen::surface_q4(n, |r, s| mesh.eval(&mesh.coords, r, s));
    for j in 0..=n[1] {
        for i in 0..=n[0] {
            let (r, s) = (i as f64 / n[0] as f64, j as f64 / n[1] as f64);
            u.extend(mesh.eval::<3>(displacement, r, s));
        }
    }
    let mut cells = Vec::new();
    for name in ["stress_top", "stress_bottom"] {
        let stress = data.field(name).unwrap();
        let element = |q: usize| q % n[0] / SPLIT + q / n[0] / SPLIT * mesh.n[0];
        let values = (0..n[0] * n[1]).flat_map(|q| stress.entity(element(q)).to_vec());
        cells.push((name, 6, values.collect()));
    }
    let fields = [("displacement", 3, u)];
    io::write_vtk_surface(&points, &quads, &fields, &cells, path)?;
    let [(_, _, displacement)] = fields;
    Ok(Surface {
        points,
        displacement,
    })
}
