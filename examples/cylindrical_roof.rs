//! Snap-through and snap-back in 3-D: a shallow cylindrical roof under a point load at
//! its centre, followed with the arc-length method. For a slender frame, see
//! `snap_through`.
//!
//! The classic benchmark for shells, see [1] and [2]: the two straight edges are
//! hinged, the curved ones are free.
//!
//! ```text
//!                  | P
//!              _.--v--._            radius 2540 mm     length 508 mm
//!          .-'           '-.        half angle 0.1     E = 3102.75 MPa   nu = 0.3
//!         o                 o       thickness 12.7 mm
//!       hinge             hinge
//! ```
//!
//! At the limit load the roof becomes unstable and snaps through until it hangs. Under
//! a given load it would jump there. The arc-length method finds the unstable states in
//! between, on which the load falls.
//!
//! With half the thickness, `--thickness 6.35`, the same roof also snaps *back*: the
//! centre moves up again while the load falls, even below zero.
//!
//! A quarter of the roof is modelled, with finite rotation (total Lagrangian, or with
//! `--updated-lagrangian` updated Lagrangian, which gives the same path). The hinges are at
//! mid-surface.
//!
//! | `--shape` | | elements per edge |
//! |---|---|---|
//! | `h27` (default), `h20`, `t10` | one layer of solid elements, St. Venant-Kirchhoff; `t10` has six tetrahedra in each cell | 8 |
//! | `q4` | Reissner-Mindlin shell with four nodes, St. Venant-Kirchhoff | 8 |
//! | `t3` | the same with three nodes, two triangles in each cell | 16 |
//!
//! With 8 elements per edge `h20` is still too stiff at the lower limit load, 625 N instead of
//! 524 N with `h27`. Linear solid elements are far too stiff for so thin a roof.
//!
//! [1] Sabir and Lock, The application of finite elements to the large deflection
//!     geometrically nonlinear behaviour of cylindrical shells, (1972)
//! [2] Sze, Liu and Lo, Popular benchmark problems for geometric nonlinear analysis of
//!     shells, (2004)
//!
//! Run: `cargo run --release --example cylindrical_roof -- [--cells <n>]
//! [--shape <name>] [--thickness <mm>] [--step <first load>] [--total-lagrangian | --updated-lagrangian] [--f32 | --f64] [--cpu] [--minres] [--vtk] [--out <folder>]`
//!
//! `--cells` is the number of elements per edge.
//!
//! Assembly is on the GPU in f64 (`--f64`), or on the CPU if the GPU has none or with `--cpu`.
//! `--f32` is enough for the default problem, with the same limit loads to 0.1 %, but less
//! accurate the thinner the roof.
//!
//! Writes `output/cylindrical_roof/path.csv`, with the load and the deflection of the centre,
//! and `path.vtk`, or with `--vtk` a file for every step. `--out` sets another folder.

#[path = "common/path.rs"]
mod path;

use path::{Args, follow};
use prisma::arc_length::ArcLengthOptions;
use prisma::elements::{Shape, ShellPlugin, SolidPlugin};
use prisma::*;

const SHAPES: [Shape; 5] = [Shape::H27, Shape::H20, Shape::T10, Shape::Q4, Shape::T3];
const RADIUS: f64 = 2540.0;
const HALF_ANGLE: f64 = 0.1;
const HALF_LENGTH: f64 = 254.0;
/// The path ends at this load, in N on the whole roof.
const LOAD: f64 = 3000.0;

#[path = "common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "Snap-through and snap-back in 3-D: a shallow cylindrical roof under a point load at its centre, followed with the arc-length method.",
        "[--cells <n>] [--shape <name>] [--thickness <mm>] [--step <first load>]
         [--total-lagrangian | --updated-lagrangian] [--f32 | --f64] [--cpu] [--minres]
         [--vtk] [--out <folder>]",
    ) {
        return Ok(());
    }
    let (mut thickness, mut first) = (12.7, 100.0);
    let args = Args::parse(&SHAPES, |name, v| {
        match name {
            "--thickness" => thickness = v,
            "--step" => first = v,
            _ => return false,
        }
        true
    });

    let n = match (args.cells, args.shape) {
        (0, Shape::T3) => 16,
        (0, _) => 8,
        (n, _) => n,
    };
    let Model {
        mut data,
        plugins,
        fixed,
        centre,
    } = match args.shape {
        Shape::Q4 | Shape::T3 => shell(&args, n, thickness)?,
        _ => solid(&args, n, thickness)?,
    };
    data.field_mut("youngs_modulus")?.fill(3102.75);
    data.field_mut("poisson_ratio")?.fill(0.3);
    let load = data.dof(centre, 2);
    data.field_mut(names::EXTERNAL_FORCE)?.data[load] = -LOAD / 4.0;

    let opts = ArcLengthOptions {
        first_load: first / LOAD,
        max_step: 5.0,
        ..Default::default()
    };
    println!("roof      : thickness {thickness} mm, quarter model, load on the whole roof in N");
    let dofs = [("down", load, -1.0)];
    follow(
        "cylindrical_roof",
        &args,
        &mut data,
        &plugins,
        &fixed,
        LOAD,
        &dofs,
        &opts,
    )?;
    Ok(())
}

struct Model {
    data: GlobalData,
    plugins: PluginManager,
    /// Dofs that are held.
    fixed: Vec<(usize, f64)>,
    /// Node under the load.
    centre: usize,
}

/// One layer of solid elements.
fn solid(args: &Args, n: usize, thickness: f64) -> Result<Model> {
    // angle from the crown, position along the axis, distance from the inner surface
    let size = [HALF_ANGLE, HALF_LENGTH, thickness];
    let (mut coords, conn) = mesh_gen::box_mesh(args.shape, [n, n, 1], size);
    let mut fixed = Vec::new();
    let mut centre = None;
    for (i, x) in coords.chunks_mut(3).enumerate() {
        let (angle, y, r) = (x[0], x[1], x[2] - thickness / 2.0);
        let middle = r.abs() < 1e-9 * thickness;
        if angle < 1e-9 {
            fixed.push((3 * i, 0.0)); // symmetry
        }
        if y < 1e-9 {
            fixed.push((3 * i + 1, 0.0)); // symmetry
        }
        if angle < 1e-9 && y < 1e-9 && middle {
            centre = Some(i);
        }
        if angle > HALF_ANGLE - 1e-9 && middle {
            fixed.retain(|f| f.0 / 3 != i);
            fixed.extend([0, 1, 2].map(|c| (3 * i + c, 0.0))); // hinge
        }
        x[0] = (RADIUS + r) * angle.sin();
        x[2] = (RADIUS + r) * angle.cos() - RADIUS;
    }
    let centre = centre.expect("node at the centre");

    let plugin = SolidPlugin::from(args.solid()?);
    let kernel = plugin.name().to_string();
    let mut plugins = PluginManager::new();
    plugins.add(plugin)?;
    let mut data = GlobalData::new(3, 3, coords)?;
    data.add_block("roof", args.shape.num_nodes(), &conn, &[&kernel])?;
    plugins.setup(&mut data)?;
    Ok(Model {
        data,
        plugins,
        fixed,
        centre,
    })
}

/// Shell elements in the middle surface, with six dofs at each node.
fn shell(args: &Args, n: usize, thickness: f64) -> Result<Model> {
    let (coords, conn) = mesh_gen::surface_q4([n, n], |u, v| {
        let (sin, cos) = (u * HALF_ANGLE).sin_cos();
        [RADIUS * sin, v * HALF_LENGTH, RADIUS * (cos - 1.0)]
    });
    let conn = match args.shape {
        Shape::T3 => mesh_gen::triangles(&conn),
        _ => conn,
    };
    // the exact normals instead of the averages from `setup`
    let directors = (conn.iter())
        .flat_map(|&a| {
            let x = &coords[3 * a as usize..];
            [x[0] / RADIUS, 0.0, 1.0 + x[2] / RADIUS]
        })
        .collect();
    let mut fixed = Vec::new();
    for i in 0..=n {
        // numbers of the nodes: first around the roof, then along it
        let (crown, middle, edge) = (i * (n + 1), i, i * (n + 1) + n);
        // symmetry: no displacement normal to the plane, and rotation only about its normal
        fixed.extend([0, 4, 5].map(|c| 6 * crown + c));
        fixed.extend([1, 3, 5].map(|c| 6 * middle + c));
        fixed.extend([0, 1, 2].map(|c| 6 * edge + c)); // hinge
    }
    fixed.sort_unstable();
    fixed.dedup();

    let shell = args.shell()?;
    let kernel = shell.name().to_string();
    let mut plugins = PluginManager::new();
    plugins.add(ShellPlugin::from(shell))?;
    let mut data = GlobalData::new(3, 6, coords)?;
    data.add_block("roof", args.shape.num_nodes(), &conn, &[&kernel])?;
    plugins.setup(&mut data)?;
    data.field_mut("director")?.data = directors;
    data.field_mut("thickness")?.fill(thickness);
    Ok(Model {
        data,
        plugins,
        fixed: fixed.into_iter().map(|d| (d, 0.0)).collect(),
        centre: 0,
    })
}
