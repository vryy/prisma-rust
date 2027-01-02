//! Snap-through: Williams' toggle frame, followed with the arc-length method.
//!
//! Two slender bars that meet at a shallow angle, clamped at both ends, under a vertical
//! force at the crown. A common benchmark for path following, after [1].
//!
//! ```text
//!                  | P
//!              _.--v--._                 rise 0.5 in (0.386 in [1])
//!      ||__.--'         '--.__||         section: height 0.243 in, width 0.753 in
//!      ||                     ||         E = 1.03e7 psi   nu = 0.3
//!        12.943 in   12.943 in
//! ```
//!
//! The force reaches a maximum, where the frame becomes unstable. Under a given load it
//! would jump from there to a state in which it hangs. The arc-length method finds the
//! states in between, in which the force falls while the crown goes on moving down. In
//! `snap_back` the displacement turns back as well.
//!
//! With the rise of the original, `--rise 0.386`, the force falls only by 8 %; the default
//! makes the snap-through clearer. From a rise of about 0.55 the frame would buckle
//! sideways before it snaps through. The number of negative eigenvalues shows that: it
//! gets 1 while the load still rises. The path itself stays symmetric, as nothing pushes
//! the frame sideways.
//!
//! The mesh has elements in plane stress, with finite rotation (St.
//! Venant-Kirchhoff; total Lagrangian, or with `--updated-lagrangian` updated Lagrangian,
//! which gives the same path). For comparison the program prints the limit points of a
//! geometrically exact beam. They come from integrating the beam's differential equations
//! numerically, independent of this library.
//!
//! `--shape` is `q8` (default), `q9`, `t6`, `q4` or `t3`. The default is one row of 40 quadratic
//! elements for each bar. The linear ones are much too stiff in bending unless they are
//! small, so they get 400 cells in each of 8 rows; a cell has two triangles. `--rows` sets the
//! number of rows, which has to be even for `q4` and `t3`.
//!
//! [1] Williams, An approach to the non-linear behaviour of the members of a rigid
//!     jointed plane framework with finite deflections, (1964)
//!
//! Run: `cargo run --release --example snap_through -- [--cells <n>] [--rise <in>]
//! [--shape <name>] [--rows <n>] [--step <first load>] [--total-lagrangian | --updated-lagrangian] [--f32 | --f64] [--cpu] [--minres] [--vtk] [--out <folder>]`
//!
//! `--cells` is the number of elements per bar.
//!
//! Assembly is on the GPU in f64 (`--f64`), or on the CPU if the GPU has none or with `--cpu`.
//! `--f32` is too inaccurate for such a slender frame: the default problem stops with an error
//! soon after the first limit load.
//!
//! Prints sideways and down as x (factor: 1) and y (factor: -1) displacement of the loading point
//!
//! Writes `output/snap_through/path.csv`, with the load and the deflection of the crown,
//! and `path.vtk`, or with `--vtk` a file for every step. `--out` sets another folder.

#[path = "common/path.rs"]
mod path;

use path::{Args, follow};
use prisma::arc_length::ArcLengthOptions;
use prisma::elements::{Shape, SolidPlugin};
use prisma::*;

const SHAPES: [Shape; 5] = [Shape::Q8, Shape::Q9, Shape::T6, Shape::Q4, Shape::T3];
/// Horizontal length of one bar.
const SPAN: f64 = 12.943;
const HEIGHT: f64 = 0.243;
const WIDTH: f64 = 0.753;
/// Of the exact beam: rise, and load and deflection of the crown at the two limits.
const BEAM: [(f64, [(f64, f64); 2]); 2] = [
    (0.386, [(33.87, 0.232), (31.28, 0.392)]),
    (0.5, [(54.33, 0.232), (30.69, 0.567)]),
];

#[path = "common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "Snap-through: Williams' toggle frame, followed with the arc-length method.",
        "[--cells <n>] [--rise <in>] [--shape <name>] [--rows <n>] [--step <first load>]
         [--total-lagrangian | --updated-lagrangian] [--f32 | --f64] [--cpu] [--minres]
         [--vtk] [--out <folder>]",
    ) {
        return Ok(());
    }
    let (mut rise, mut first, mut rows) = (0.5, None, None);
    let args = Args::parse(&SHAPES, |name, v| {
        match name {
            "--rise" => rise = v,
            "--step" => first = Some(v),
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
        (0, true) => 400,
        (n, _) => n,
    };
    // the path ends at about twice the first limit load
    let end = 120.0 * (rise / 0.5f64).powi(2);

    // rows of elements along both bars, with vertical end sections
    let size = [2.0 * SPAN, HEIGHT, 0.0];
    let (mut coords, conn) = mesh_gen::box_mesh(shape, [2 * n, rows, 0], size);
    let slope = rise / SPAN;
    let mut fixed = Vec::new();
    let mut crown = None;
    for (i, x) in coords.chunks_mut(2).enumerate() {
        let from_crown = (x[0] - SPAN).abs();
        let d = x[1] - HEIGHT / 2.0;
        if from_crown > SPAN - 1e-9 {
            fixed.extend([(2 * i, 0.0), (2 * i + 1, 0.0)]);
        }
        if from_crown + d.abs() < 1e-9 {
            crown = Some(i);
        }
        x[1] = rise - slope * from_crown + d * slope.hypot(1.0);
    }
    let crown = crown.expect("node at the crown");

    let plugin = SolidPlugin::from(args.solid()?.plane_stress()?);
    let kernel = plugin.name().to_string();
    let mut plugins = PluginManager::new();
    plugins.add(plugin)?;
    let mut data = GlobalData::new(2, 2, coords)?;
    data.add_block("frame", shape.num_nodes(), &conn, &[&kernel])?;
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(1.03e7);
    data.field_mut("poisson_ratio")?.fill(0.3);
    data.field_mut("thickness")?.fill(WIDTH);
    let load = data.dof(crown, 1);
    data.field_mut(names::EXTERNAL_FORCE)?.data[load] = -end;

    let opts = ArcLengthOptions {
        first_load: first.map_or(0.03, |f| f / end),
        max_step: 4.0,
        ..Default::default()
    };
    println!("frame     : rise {rise} in, load in lb, deflection in in");
    let dofs = [("down", load, -1.0), ("sideways", data.dof(crown, 0), 1.0)];
    follow(
        "snap_through",
        &args,
        &mut data,
        &plugins,
        &fixed,
        end,
        &dofs,
        &opts,
    )?;
    if let Some((_, [a, b])) = BEAM.iter().find(|b| (b.0 - rise).abs() < 1e-9) {
        println!(
            "\nbeam theory: limit loads {} and {}, at deflections of {} and {}",
            a.0, b.0, a.1, b.1
        );
    }
    Ok(())
}
