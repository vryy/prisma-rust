//! Four-node discrete Kirchhoff shell on a faceted Q4 surface.

use crate::solve::{Model, Options, Problem, Surface};
use prisma::elements::shell::reissner_mindlin::add_area_load;
use prisma::elements::{DiscreteKirchhoff, DiscreteKirchhoffPlugin};
use prisma::*;
use std::f64::consts::FRAC_PI_2;

/// Build one of the shell benchmarks with the Q4 discrete Kirchhoff element.
pub fn model(opts: &Options) -> Result<Model> {
    let problem = opts.problem;
    let (radius, length, angle) = problem.geometry();
    let sphere = problem == Problem::Hemisphere;
    let (coords, quads) = mesh_gen::surface_q4([opts.n, opts.n], |u, v| {
        let (sin, cos) = (v * angle).sin_cos();
        if sphere {
            let (sin_az, cos_az) = (u * FRAC_PI_2).sin_cos();
            [cos * cos_az, cos * sin_az, sin].map(|x| radius * x)
        } else {
            [u * length, radius * sin, radius * cos]
        }
    });

    let shell = match opts.triangles {
        true => DiscreteKirchhoff::new().triangle(),
        false => DiscreteKirchhoff::new(),
    };
    let conn = match opts.triangles {
        true => mesh_gen::triangles(&quads),
        false => quads,
    };
    let mut plugins = PluginManager::new();
    plugins.add(DiscreteKirchhoffPlugin::from(shell.clone()))?;
    let mut data = GlobalData::new(3, 6, coords)?;
    let elems = shell.add_block(&mut data, "shell", &conn)?;
    plugins.setup(&mut data)?;
    for (name, value) in ["youngs_modulus", "poisson_ratio", "thickness"]
        .into_iter()
        .zip(problem.section())
    {
        data.field_mut(name)?.fill(value);
    }
    add_area_load(&mut data, elems, problem.area_load())?;

    let n = opts.n;
    let node = |i: usize, j: usize| i + j * (n + 1);
    let corner = |[i, j]: [usize; 2]| node(i * n, j * n);
    for (at, c, force) in problem.point_loads() {
        data.field_mut(names::EXTERNAL_FORCE)?.data[6 * corner(at) + c] += force;
    }

    let mut bc = Vec::new();
    for (dir, side, normal) in problem.symmetry() {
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
    bc.sort_by_key(|v| v.0);
    bc.dedup_by_key(|v| v.0);

    let (at, c, _) = problem.deflection();
    Ok(Model {
        data,
        plugins,
        element: format!("{}, discrete Kirchhoff, 6 dofs per node", shell.name()),
        bc,
        ties: vec![],
        monitor: 6 * corner(at) + c,
        monitors: problem.monitors(|at, c| 6 * corner(at) + c),
    })
}

pub fn write(data: &GlobalData, path: &std::path::Path) -> std::io::Result<Surface> {
    crate::reissner_mindlin::write(data, path)
}
