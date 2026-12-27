//! Snap-back: Lee's frame, followed with the arc-length method.
//!
//! Two slender bars with a rigid corner, hinged at both ends, under a vertical force. A
//! common benchmark for path following, after [1]; used with these values in [2].
//!
//! ```text
//!            24      96
//!           | P
//!         +-v--------------o  hinge     section: height 2, width 3
//!         |                             E = 720   nu = 0.3
//!         |
//!     120 |
//!         |
//!         o  hinge
//! ```
//!
//! The force reaches a maximum. The frame then snaps through, and on the way the point
//! under the force goes *back up* while the force falls. Neither load control nor
//! displacement control gets past that, but the arc-length method does.
//!
//! The mesh has 8-node elements in plane stress, with finite rotation (total Lagrangian,
//! St. Venant-Kirchhoff). For comparison the program prints the limit points of a
//! geometrically exact beam. They come from integrating the beam's differential equations
//! numerically, independent of this library.
//!
//! [1] Lee, Manuel and Rossow, Large deflections and stability of elastic frames, (1968)
//! [2] Schweizerhof and Wriggers, Consistent linearization for path following methods in
//!     nonlinear FE analysis, (1986)
//!
//! Run: `cargo run --release --example snap_back [elements per bar, a multiple of 5]
//! [--step <first load>] [--cpu] [--minres] [--vtk]`
//!
//! Prints down as y (factor: -1) displacement of the loading point, and right as x (factor: 1)
//! displacement of the point at x = LEN + LOAD_AT and HEIGHT / 2.0
//!
//! Writes `target/snap_back/path.csv`, with the load and the displacement of its point,
//! and `path.vtk`, or with `--vtk` a file for every step.

#[path = "common/path.rs"]
mod path;

use path::{Args, follow};
use prisma::arc_length::ArcLengthOptions;
use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::materials::StVenantKirchhoff;
use prisma::*;

const LEN: f64 = 120.0;
const LOAD_AT: f64 = 24.0;
const HEIGHT: f64 = 2.0;
const WIDTH: f64 = 3.0;
/// The path ends when the load has this value for the last time.
const LOAD: f64 = 2.0;
/// Of the exact beam: load, and displacement of its point down, at the limits of the
/// load and at those of the displacement.
const BEAM_LOAD: [(f64, f64); 2] = [(1.8557, 48.73), (-0.9414, 58.22)];
const BEAM_DISPLACEMENT: [(f64, f64); 2] = [(1.1944, 61.00), (-0.4380, 50.75)];

fn main() -> Result<()> {
    let mut first = 0.1;
    let args = Args::parse(40, |name, v| {
        let known = name == "--step";
        if known {
            first = v;
        }
        known
    });
    let n = args.cells;
    if !n.is_multiple_of(5) {
        return Err(Error::Input(
            "there must be a node under the load: use a multiple of 5".into(),
        ));
    }

    // one row of elements along both bars, with a mitred corner
    let (mut coords, conn) = mesh_gen::box_mesh(Shape::Q8, [2 * n, 1, 0], [2.0 * LEN, HEIGHT, 0.0]);
    let find = |coords: &[f64], s: f64| {
        let at = |x: &[f64]| (x[0] - s).abs() + (x[1] - HEIGHT / 2.0).abs() < 1e-9;
        coords.chunks(2).position(at).expect("node on the axis")
    };
    let hinges = [find(&coords, 0.0), find(&coords, 2.0 * LEN)];
    let loaded = find(&coords, LEN + LOAD_AT);
    for x in coords.chunks_mut(2) {
        // position along the axis, and distance from it to the outside
        let (s, d) = (x[0], x[1] - HEIGHT / 2.0);
        let scale = (LEN + d) / LEN;
        (x[0], x[1]) = match s < LEN {
            true => (-d, s * scale),
            false => ((s - LEN) * scale - d, LEN + d),
        };
    }
    let solid = Solid::with_kinematics(Shape::Q8, TotalLagrangian, StVenantKirchhoff::Material)?;
    let plugin = SolidPlugin::from(solid.plane_stress()?);
    let kernel = plugin.name().to_string();
    let mut plugins = PluginManager::new();
    plugins.add(plugin)?;
    let mut data = GlobalData::new(2, 2, coords)?;
    data.add_block("frame", 8, &conn, &[&kernel])?;
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(720.0);
    data.field_mut("poisson_ratio")?.fill(0.3);
    data.field_mut("thickness")?.fill(WIDTH);
    let load = data.dof(loaded, 1);
    data.field_mut(names::EXTERNAL_FORCE)?.data[load] = -LOAD;
    let fixed: Vec<(usize, f64)> = (hinges.iter())
        .flat_map(|&n| [(2 * n, 0.0), (2 * n + 1, 0.0)])
        .collect();

    let opts = ArcLengthOptions {
        first_load: first / LOAD,
        max_step: 20.0,
        ..Default::default()
    };
    let dofs = [("down", load, -1.0), ("right", data.dof(loaded, 0), 1.0)];
    let points = follow(
        "snap_back",
        &args,
        &mut data,
        &plugins,
        &fixed,
        LOAD,
        &dofs,
        &opts,
    )?;

    // the points where the displacement turns back, to compare with the beam
    println!(
        "\nbeam theory: limit loads {} and {}",
        BEAM_LOAD[0].0, BEAM_LOAD[1].0
    );
    let turns = (points.windows(3))
        .filter(|p| (p[1].u[0] - p[0].u[0]) * (p[2].u[0] - p[1].u[0]) < 0.0)
        .map(|p| (p[1].load, p[1].u[0]));
    for ((load, u), beam) in turns.zip(BEAM_DISPLACEMENT) {
        println!(
            "displacement turns back near {u:.2} at a load of {load:.2}; \
             beam theory: {:.2} at {:.2}",
            beam.1, beam.0
        );
    }
    Ok(())
}
