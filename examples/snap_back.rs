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
//! The mesh has elements in plane stress, with finite rotation (St.
//! Venant-Kirchhoff; total Lagrangian, or with `--updated-lagrangian` updated Lagrangian,
//! which gives the same path). For comparison the program prints the limit points of a
//! geometrically exact beam. They come from integrating the beam's differential equations
//! numerically, independent of this library.
//!
//! `--shape` is `q8` (default), `q9`, `t6`, `q4` or `t3`. The default is one row of 40 quadratic
//! elements for each bar. The linear ones are much too stiff in bending unless they are
//! small, so they get 480 cells in each of 8 rows; a cell has two triangles. `--rows` sets the
//! number of rows, which has to be even for `q4` and `t3`.
//!
//! [1] Lee, Manuel and Rossow, Large deflections and stability of elastic frames, (1968)
//! [2] Schweizerhof and Wriggers, Consistent linearization for path following methods in
//!     nonlinear FE analysis, (1986)
//!
//! Run: `cargo run --release --example snap_back -- [--cells <n>]
//! [--shape <name>] [--rows <n>] [--step <first load>] [--total-lagrangian | --updated-lagrangian] [--f32 | --f64] [--cpu] [--minres] [--vtk] [--out <folder>]`
//!
//! `--cells` is the number of elements per bar, a multiple of 5.
//!
//! Assembly is on the GPU in f64 (`--f64`), or on the CPU if the GPU has none or with `--cpu`.
//! `--f32` is inaccurate for such slender bars: the path is rough and shows limit loads that
//! do not exist.
//!
//! Prints down as y (factor: -1) displacement of the loading point, and right as x (factor: 1)
//! displacement of the point at x = LEN + LOAD_AT and HEIGHT / 2.0
//!
//! Writes `output/snap_back/path.csv`, with the load and the displacement of its point,
//! and `path.vtk`, or with `--vtk` a file for every step. `--out` sets another folder.

#[path = "common/path.rs"]
mod path;

use path::{Args, follow};
use prisma::arc_length::ArcLengthOptions;
use prisma::elements::{Shape, SolidPlugin};
use prisma::*;

const SHAPES: [Shape; 5] = [Shape::Q8, Shape::Q9, Shape::T6, Shape::Q4, Shape::T3];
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

#[path = "common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "Snap-back: Lee's frame, followed with the arc-length method.",
        "[--cells <n>] [--shape <name>] [--rows <n>] [--step <first load>]
         [--total-lagrangian | --updated-lagrangian] [--f32 | --f64] [--cpu] [--minres]
         [--vtk] [--out <folder>]",
    ) {
        return Ok(());
    }
    let (mut first, mut rows) = (0.1, None);
    let args = Args::parse(&SHAPES, |name, v| {
        match name {
            "--step" => first = v,
            "--rows" => rows = Some(v as usize),
            _ => return false,
        }
        true
    });
    let (shape, linear) = (args.shape, !args.shape.is_quadratic());
    let rows = rows.unwrap_or(if linear { 8 } else { 1 });
    if linear && rows % 2 == 1 {
        return Err(Error::Input(
            "there must be nodes on the axis: use an even number of --rows".into(),
        ));
    }
    let n = match (args.cells, linear) {
        (0, false) => 40,
        (0, true) => 480,
        (n, _) => n,
    };
    if !n.is_multiple_of(5) {
        return Err(Error::Input(
            "there must be a node under the load: use a multiple of 5".into(),
        ));
    }

    // rows of elements along both bars, with a mitred corner
    let (mut coords, conn) = mesh_gen::box_mesh(shape, [2 * n, rows, 0], [2.0 * LEN, HEIGHT, 0.0]);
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
    let plugin = SolidPlugin::from(args.solid()?.plane_stress()?);
    let kernel = plugin.name().to_string();
    let mut plugins = PluginManager::new();
    plugins.add(plugin)?;
    let mut data = GlobalData::new(2, 2, coords)?;
    data.add_block("frame", shape.num_nodes(), &conn, &[&kernel])?;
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
