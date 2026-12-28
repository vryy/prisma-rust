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
//! A quarter of the roof is modelled with one layer of 27-node hexahedra, with finite
//! rotation (St. Venant-Kirchhoff; total Lagrangian, or with `--updated-lagrangian`
//! updated Lagrangian, which gives the same path). The hinges are at mid-surface.
//!
//! [1] Sabir and Lock, The application of finite elements to the large deflection
//!     geometrically nonlinear behaviour of cylindrical shells, (1972)
//! [2] Sze, Liu and Lo, Popular benchmark problems for geometric nonlinear analysis of
//!     shells, (2004)
//!
//! Run: `cargo run --release --example cylindrical_roof [elements per edge]
//! [--thickness <mm>] [--step <first load>] [--total-lagrangian | --updated-lagrangian] [--cpu] [--minres] [--vtk]`
//!
//! Writes `target/cylindrical_roof/path.csv`, with the load and the deflection of the centre,
//! and `path.vtk`, or with `--vtk` a file for every step.

#[path = "common/path.rs"]
mod path;

use path::{Args, follow};
use prisma::arc_length::ArcLengthOptions;
use prisma::elements::{Shape, SolidPlugin};
use prisma::*;

const RADIUS: f64 = 2540.0;
const HALF_ANGLE: f64 = 0.1;
const HALF_LENGTH: f64 = 254.0;
/// The path ends at this load, in N on the whole roof.
const LOAD: f64 = 3000.0;

fn main() -> Result<()> {
    let (mut thickness, mut first) = (12.7, 100.0);
    let args = Args::parse(8, |name, v| {
        match name {
            "--thickness" => thickness = v,
            "--step" => first = v,
            _ => return false,
        }
        true
    });

    // angle from the crown, position along the axis, distance from the inner surface
    let n = args.cells;
    let size = [HALF_ANGLE, HALF_LENGTH, thickness];
    let (mut coords, conn) = mesh_gen::box_mesh(Shape::H27, [n, n, 1], size);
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

    let plugin = SolidPlugin::from(args.solid(Shape::H27)?);
    let kernel = plugin.name().to_string();
    let mut plugins = PluginManager::new();
    plugins.add(plugin)?;
    let mut data = GlobalData::new(3, 3, coords)?;
    data.add_block("roof", 27, &conn, &[&kernel])?;
    plugins.setup(&mut data)?;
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
