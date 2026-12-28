//! The shells with the Reissner-Mindlin elements, four nodes or three.

use crate::lagrangian::Strain;
use crate::solve::{Model, Options, Problem, Surface};
use prisma::elements::shell::reissner_mindlin::add_area_load;
use prisma::elements::{Shell, ShellPlugin};
use prisma::materials::{IsotropicHardening, LinearElastic, MetalPlasticity, StVenantKirchhoff};
use prisma::*;
use std::f64::consts::FRAC_PI_2;

/// Element for the strain and the material of the options.
fn element(opts: &Options) -> Result<Shell> {
    let hardening = IsotropicHardening::linear();
    let shell = match (opts.strain.is_small(), opts.plasticity.is_some()) {
        (true, false) => Shell::new(LinearElastic),
        (true, true) => Shell::new(MetalPlasticity::small_strain(hardening)),
        (false, false) => Shell::finite_strain(StVenantKirchhoff::Material)?,
        (false, true) => Shell::finite_strain(MetalPlasticity::finite_strain(hardening))?,
    };
    let shell = if opts.triangles {
        shell.triangle()
    } else {
        shell
    };
    Ok(match opts.strain {
        Strain::Updated => shell.updated_lagrangian(),
        _ => shell,
    })
}

/// Mesh of `n x n` cells, each a quadrilateral or two triangles, with its supports and loads.
pub fn model(opts: &Options) -> Result<Model> {
    let (problem, n) = (opts.problem, opts.n);
    let (radius, length, angle) = problem.geometry();
    let sphere = problem == Problem::Hemisphere;
    let (coords, conn) = mesh_gen::surface_q4([n, n], |u, v| {
        let (sin, cos) = (v * angle).sin_cos();
        if sphere {
            let (sin_az, cos_az) = (u * FRAC_PI_2).sin_cos();
            [cos * cos_az, cos * sin_az, sin].map(|x| radius * x)
        } else {
            [u * length, radius * sin, radius * cos]
        }
    });
    let (nodes, conn) = match opts.triangles {
        true => (3, mesh_gen::triangles(&conn)),
        false => (4, conn),
    };
    // the exact normals instead of the averages from `setup`
    let directors = (conn.iter())
        .flat_map(|&a| {
            let x = &coords[3 * a as usize..];
            [if sphere { x[0] } else { 0.0 }, x[1], x[2]].map(|x| x / radius)
        })
        .collect();

    let mut plugins = PluginManager::new();
    let shell = element(opts)?;
    let name = shell.name().to_string();
    // the second one commits the history of the material
    let kernels = [vec![name.clone()], shell.required_kernels()].concat();
    let kernels: Vec<&str> = kernels.iter().map(String::as_str).collect();
    plugins.add(ShellPlugin::from(shell))?;
    let mut data = GlobalData::new(3, 6, coords)?;
    let elems = data.add_block("shell", nodes, &conn, &kernels)?;
    plugins.setup(&mut data)?;
    let names = ["youngs_modulus", "poisson_ratio", "thickness"];
    for (name, value) in names.into_iter().zip(problem.section()) {
        data.field_mut(name)?.fill(value);
    }
    if let Some([yield_stress, hardening]) = opts.plasticity {
        data.field_mut("yield_stress")?.fill(yield_stress);
        data.field_mut("hardening_modulus")?.fill(hardening);
    }
    data.field_mut("director")?.data = directors;
    add_area_load(&mut data, elems, problem.area_load())?;
    let node = |i: usize, j: usize| i + j * (n + 1);
    let corner = |[i, j]: [usize; 2]| node(i * n, j * n);
    for (at, c, force) in problem.point_loads() {
        data.field_mut(names::EXTERNAL_FORCE)?.data[6 * corner(at) + c] += force;
    }

    let mut bc = Vec::new();
    for (dir, side, normal) in problem.symmetry() {
        // no displacement along the normal, no rotation about the other axes
        for i in 0..=n {
            let a = match dir {
                0 => node(side * n, i),
                _ => node(i, side * n),
            };
            let fixed = |c: &usize| {
                if *c < 3 {
                    *c == normal
                } else {
                    *c != 3 + normal
                }
            };
            bc.extend((0..6).filter(fixed).map(|c| (6 * a + c, 0.0)));
        }
    }
    if problem.diaphragm() {
        bc.extend((0..=n).flat_map(|j| [1, 2].map(|c| (6 * node(0, j) + c, 0.0))));
    } else {
        bc.push((6 * node(0, 0) + 2, 0.0));
    }
    // supports that share a corner
    bc.sort_by_key(|b| b.0);
    bc.dedup_by_key(|b| b.0);

    let (at, c, _) = problem.deflection();
    let monitor = 6 * corner(at) + c;
    let monitors = match problem {
        Problem::Hemisphere => vec![
            (
                "outward",
                monitor,
                1.0,
                "deflection under the outward force",
            ),
            (
                "inward",
                6 * corner([1, 0]) + 1,
                -1.0,
                "deflection under the inward force",
            ),
        ],
        Problem::Roof => vec![(
            "down",
            monitor,
            -1.0,
            "deflection in the middle of the free edge",
        )],
        Problem::Cylinder => vec![("down", monitor, -1.0, "deflection under the force")],
    };
    Ok(Model {
        data,
        plugins,
        element: format!("{name}, Reissner-Mindlin, {nodes} nodes, 6 dofs per node"),
        bc,
        ties: vec![],
        monitor,
        monitors,
    })
}

pub fn write(data: &GlobalData, path: &str) -> std::io::Result<Surface> {
    io::write_vtk(data, path)?;
    let u = &data.field(names::DISPLACEMENT).unwrap().data;
    Ok(Surface {
        points: data.coords().data.clone(),
        displacement: u.chunks(6).flat_map(|u| u[..3].to_vec()).collect(),
    })
}
