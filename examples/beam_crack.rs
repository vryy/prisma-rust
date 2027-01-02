//! Fracture of a notched concrete beam in three-point bending with T4 (SKON), without
//! crack tracking.
//!
//! ```text
//!                      u
//!                      v
//!   200  +-----------------------------+     depth 200 mm, width 50 mm, notch 100 mm
//!        |                             |     E = 30000 MPa    nu = 0.2
//!   100  |             | |             |     f_t = 3.33 MPa   G_f = 0.124 N/mm
//!        |             | | notch       |
//!     0  +-------------+ +-------------+
//!        ^                             o
//!        0            1000            2000 mm
//! ```
//!
//! The dimensions are those of the beams of Petersson (1981).
//!
//! Run: `cargo run --release --example beam_crack -- [--size <mm>]
//! [--crack rotating|fixed|plane] [--shape t4|t3|q4|h8] [--limit <l>] [--distort <d>]
//! [--width <w>] [--end <u>] [--step <du>] [--shear <b>] [--out <folder>] [--f32 | --f64] [--cpu]
//! [--no-line-search] [--verbose]`
//!
//! The defaults are `--size 10`, the size of the elements in mm, `--crack rotating`, `--shape t4`, `--limit 0.2`,
//! `--distort 0.15`, `--width 50`, `--end 0.8`, `--step 0.02` and `--shear 1`. The size has
//! to divide the notch and the width. Assembly and linear solver run on the GPU, in f64 if
//! it can (`--f32`, `--f64` choose). Without a GPU, or with `--cpu`, the CPU does both.
//!
//! # Cracks
//!
//! `--crack plane` puts a crack into all elements on the vertical plane above the notch,
//! before the load. It is closed until the stress reaches the strength. This is the
//! reference: here the path is known. It works for all shapes; `t3` and `q4`, which are in
//! plane stress, and `h8` need it.
//!
//! With `--crack rotating` nothing is known in advance, and nothing follows a crack path.
//! Every T4 decides from the state around it whether it cracks and in which direction.
//!
//! 1. **When.** After each equilibrium, an element cracks if the traction on the plane
//!    perpendicular to the largest principal stress is above the strength. Elements with
//!    nearly the highest traction crack first, then the equilibrium is computed again,
//!    until no more crack.
//! 2. **Average.** That stress is an average over the elements that share a node with it.
//!    The stress in a single T4 scatters so much that elements beside the crack would
//!    crack too.
//! 3. **Sides.** A T4 does not need to know where in it the crack is, only which nodes are
//!    on which side ([`orient`]). The first cracked element at a node decides, and all
//!    others there follow. If an element cannot, it does not crack. Without this rule most
//!    neighbours contradict each other, and the crack locks. A crack without cracked
//!    neighbours takes the sign of its normal from the nearest one.
//! 4. **Rotation.** After each step, the crack turns perpendicular to the largest principal
//!    strain, as long as it has not opened more than `--limit` times `G_f / f_t`. The
//!    strain is averaged like the stress and includes the opening. The stress would not
//!    do: when a crack softens, the stress across it is soon no longer the largest, and
//!    the crack would turn away.
//!
//! `--crack fixed` is the same without the rotation. To let an element turn its crack while
//! it is small is the idea of Sancho et al. (2007).
//!
//! # Accuracy
//!
//! The crack follows the plane, although nothing tells it to. The force is too high,
//! because the average delays the cracks, by an amount that shrinks with the elements.
//! The end is the least accurate: below the load, tension turns into compression within
//! a few elements, and the crack becomes two elements wide. See the README for numbers.
//!
//! Many elements can crack or unload in one step. If Newton's method then fails, the step is
//! repeated with half its size.
//!
//! # Newton's method
//!
//! Each step starts from the last two states, continued along a straight line. As long as
//! nothing cracks the body is linear elastic, so this is already the solution, and the
//! table shows 0 Newton and 0 GMRES iterations.
//!
//! The line search is on. A full Newton step is tried first, and shortened only if it does
//! not lower the residual; each shortening is a backtrack. `--no-line-search` turns it
//! off, and `--verbose` prints every iteration.
//!
//! # Output
//!
//! In `output/beam_crack`: `load.csv` with the force and the opening of the notch over `u`,
//! and `beam_*.vtk` for ParaView. To see the crack, use *Threshold* on
//! `crack_max_opening`, or *Warp By Vector* with `displacement`.

#[path = "common/crack.rs"]
mod crack;
#[path = "common/host.rs"]
mod host;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/precision.rs"]
mod precision;

use crack::{Problem, largest_opening, print_memory, print_search, print_solver};
use prisma::elements::embedded_crack::{alignment, commit, insert, orient, principal};
use prisma::elements::{EmbeddedCrackPlugin, Shape};
use prisma::gpu::GpuContext;
use prisma::newton::NewtonStats;
use prisma::*;
use std::io::Write;
use std::time::Instant;

type V3 = [f64; 3];

const SPAN: f64 = 2000.0;
const DEPTH: f64 = 200.0;
const NOTCH: f64 = 100.0;
const YOUNG: f64 = 30_000.0;
const POISSON: f64 = 0.2;
const STRENGTH: f64 = 3.33;
const ENERGY: f64 = 0.124;
/// Length of the part in the middle with small elements.
const FINE: f64 = 110.0;
/// Largest element length elsewhere.
const COARSE: f64 = 60.0;
/// Elements with a traction of at least this part of the largest one crack together.
const BATCH: f64 = 0.95;
/// Least `cos^2` between the normal of a crack and `grad phi`. It has to be above
/// Poisson's ratio.
const LEAST: f64 = 0.3;

#[derive(Clone, Copy, PartialEq)]
enum Rule {
    Rotating,
    Fixed,
    Plane,
}

struct Args {
    h: f64,
    rule: Rule,
    shape: Shape,
    limit: f64,
    distort: f64,
    width: f64,
    end: f64,
    step: f64,
    shear: f64,
    out: std::path::PathBuf,
    line_search: bool,
    verbose: bool,
    cpu: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        h: 10.0,
        rule: Rule::Rotating,
        shape: Shape::T4,
        limit: 0.2,
        distort: 0.15,
        width: 50.0,
        end: 0.8,
        step: 0.02,
        shear: 1.0,
        out: "output/beam_crack".into(),
        line_search: true,
        verbose: false,
        cpu: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        let number = |v: String| match v.parse::<f64>() {
            Ok(x) if x >= 0.0 && x.is_finite() => Ok(x),
            _ => Err(format!("{v}: not a positive number")),
        };
        match arg.as_str() {
            "--crack" => {
                a.rule = match value()?.as_str() {
                    "rotating" => Rule::Rotating,
                    "fixed" => Rule::Fixed,
                    "plane" => Rule::Plane,
                    v => return Err(format!("--crack needs rotating, fixed or plane, not {v}")),
                }
            }
            "--shape" => {
                a.shape = match value()?.to_lowercase().as_str() {
                    "t4" => Shape::T4,
                    "t3" => Shape::T3,
                    "q4" => Shape::Q4,
                    "h8" => Shape::H8,
                    v => return Err(format!("--shape needs t4, t3, q4 or h8, not {v}")),
                }
            }
            "--limit" => a.limit = number(value()?)?,
            "--distort" => a.distort = number(value()?)?,
            "--width" => a.width = number(value()?)?,
            "--end" => a.end = number(value()?)?,
            "--step" => a.step = number(value()?)?,
            "--shear" => a.shear = number(value()?)?,
            "--out" => a.out = value()?.into(),
            flag if precision::FLAGS.contains(&flag) => _ = precision::wanted()?,
            "--no-line-search" => a.line_search = false,
            "--verbose" => a.verbose = true,
            "--cpu" => a.cpu = true,
            "--size" => a.h = number(value()?)?,
            _ => return Err(mesh_args::unknown(&arg, "--size <mm>")),
        }
    }
    if a.end <= 0.0 || a.step <= 0.0 || a.shear <= 0.0 || a.h <= 0.0 || a.width <= 0.0 {
        return Err("size, --end, --step and --shear must be positive".into());
    }
    let fits = |l: f64| l >= a.h && (l / a.h - (l / a.h).round()).abs() < 1e-9;
    if a.h > 20.0 || !fits(NOTCH) || !(fits(a.width) || a.shape.dim() == 2) {
        return Err("the size must divide the notch, 100 mm, and the width".into());
    }
    if a.shape != Shape::T4 && a.rule != Rule::Plane {
        return Err("only t4 can crack without a given plane; use --crack plane".into());
    }
    Ok(a)
}

/// Deterministic pseudo random number in [-1, 1).
fn random(i: usize) -> f64 {
    let mut z = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// Planes of nodes along the beam: small distances in the middle, growing outwards. The
/// notch is one of an odd number of cells.
fn stations(h: f64) -> Vec<f64> {
    let n = 2 * (0.5 * FINE / h) as usize + 1;
    let half = 0.5 * n as f64 * h;
    let mut outer = vec![0.0];
    let mut d = h;
    while outer[outer.len() - 1] < 0.5 * SPAN - half {
        d = (1.25 * d).min(COARSE);
        outer.push(outer[outer.len() - 1] + d);
    }
    let scale = (0.5 * SPAN - half) / outer[outer.len() - 1];
    let left = outer.iter().rev().map(|x| 0.5 * SPAN - half - scale * x);
    let middle = (1..n).map(|i| 0.5 * SPAN - half + i as f64 * h);
    let right = outer.iter().map(|x| 0.5 * SPAN + half + scale * x);
    left.chain(middle).chain(right).collect()
}

/// The beam without the notch, which is as wide as an element. Nodes inside of the
/// middle part are moved by up to `distort` times the element size, so that no plane of
/// the mesh is a path for the crack.
fn mesh(a: &Args) -> (Vec<f64>, Vec<u32>) {
    let dim = a.shape.dim();
    let along = stations(a.h);
    let (ny, nz) = (
        (DEPTH / a.h).round() as usize,
        (a.width / a.h).round() as usize,
    );
    let n = [along.len() - 1, ny, nz];
    let (grid, cells) = mesh_gen::box_mesh(a.shape, n, n.map(|n| n as f64));
    let place = |x: &[f64]| -> V3 {
        [
            along[x[0].round() as usize],
            x[1] * DEPTH / ny as f64,
            x.get(2).map_or(0.0, |z| z * a.width / nz as f64),
        ]
    };
    let position: Vec<V3> = grid.chunks(dim).map(place).collect();
    let in_notch = |x: V3| (x[0] - 0.5 * SPAN).abs() < 0.5 * a.h && x[1] < NOTCH;
    let (mut coords, mut conn) = (Vec::new(), Vec::new());
    let mut id = vec![u32::MAX; position.len()];
    for cell in cells.chunks(a.shape.num_nodes()) {
        let centre = [0, 1, 2].map(|i| {
            cell.iter().map(|&c| position[c as usize][i]).sum::<f64>() / cell.len() as f64
        });
        if in_notch(centre) {
            continue;
        }
        for &c in cell {
            let c = c as usize;
            if id[c] == u32::MAX {
                id[c] = (coords.len() / dim) as u32;
                let mut x = position[c];
                let off = (x[0] - 0.5 * SPAN).abs();
                let notch = off < 0.51 * a.h && x[1] < NOTCH + 1e-9;
                if off < 0.5 * FINE - a.h && !notch {
                    let size = [f64::INFINITY, DEPTH, a.width];
                    for i in 0..dim {
                        // nodes on the surface stay on it
                        if x[i] > 1e-9 && x[i] < size[i] - 1e-9 {
                            x[i] += a.distort * a.h * random(3 * c + i);
                        }
                    }
                }
                coords.extend(&x[..dim]);
            }
            conn.push(id[c]);
        }
    }
    (coords, conn)
}

/// Corners opposite of each corner of a T4, so that the face points inwards.
const FACES: [[usize; 3]; 4] = [[1, 3, 2], [0, 2, 3], [0, 3, 1], [0, 1, 2]];

/// Volume of a T4, and the volume times the gradient of each shape function.
fn geometry(data: &GlobalData, e: usize) -> (f64, [V3; 4]) {
    let nodes = data.element_nodes(e);
    let x = [0, 1, 2, 3]
        .map(|a| -> V3 { std::array::from_fn(|i| data.coords().get(nodes[a] as usize, i)) });
    let sub = |a: V3, b: V3| [0, 1, 2].map(|i| a[i] - b[i]);
    let g = FACES.map(|[a, b, c]| {
        let (p, q) = (sub(x[b], x[a]), sub(x[c], x[a]));
        [
            p[1] * q[2] - p[2] * q[1],
            p[2] * q[0] - p[0] * q[2],
            p[0] * q[1] - p[1] * q[0],
        ]
        .map(|v| v / 6.0)
    });
    // the gradients reproduce the coordinate x
    let volume = (0..4).map(|a| x[a][0] * g[a][0]).sum();
    (volume, g)
}

/// The part of the crack surface that an element stands for: volume times `|grad phi|`.
fn crack_area(data: &GlobalData, e: usize) -> f64 {
    let (_, g) = geometry(data, e);
    let side = data.field("crack_side").unwrap().entity(e);
    let sum = [0, 1, 2].map(|i| (0..4).map(|a| side[a] * g[a][i]).sum::<f64>());
    sum.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// A value of the elements, averaged over all that share a node with each, with their
/// volume as weight.
fn average(data: &GlobalData, value: impl Fn(usize) -> [f64; 6]) -> Vec<[f64; 6]> {
    let mut nodes = vec![([0.0; 6], 0.0); data.num_nodes()];
    for e in 0..data.num_elements() {
        let (volume, v) = (geometry(data, e).0, value(e));
        for &n in data.element_nodes(e) {
            let (sum, weight) = &mut nodes[n as usize];
            (0..6).for_each(|i| sum[i] += volume * v[i]);
            *weight += volume;
        }
    }
    let at = |n: u32, i: usize| nodes[n as usize].0[i] / nodes[n as usize].1;
    (0..data.num_elements())
        .map(|e| {
            let nodes = data.element_nodes(e);
            std::array::from_fn(|i| 0.25 * nodes.iter().map(|&n| at(n, i)).sum::<f64>())
        })
        .collect()
}

/// Strain of an element, with the crack in it, as a tensor in Voigt order.
fn strain(data: &GlobalData, e: usize) -> [f64; 6] {
    let (volume, g) = geometry(data, e);
    let u = data.field("displacement").unwrap();
    let nodes = data.element_nodes(e);
    let h = |i: usize, j: usize| -> f64 {
        let sum: f64 = (0..4).map(|a| u.get(nodes[a] as usize, i) * g[a][j]).sum();
        sum / volume
    };
    [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)].map(|(i, j)| 0.5 * (h(i, j) + h(j, i)))
}

fn cracked(data: &GlobalData) -> Vec<usize> {
    let normal = data.field("crack_normal").unwrap();
    (0..data.num_elements())
        .filter(|&e| normal.entity(e).iter().any(|&n| n != 0.0))
        .collect()
}

/// The side of the crack on which the nodes of cracked elements are. The first element
/// decides, the others follow.
#[derive(Clone)]
struct Sides(Vec<Option<bool>>);

impl Sides {
    fn of(&self, data: &GlobalData, e: usize) -> [Option<bool>; 4] {
        let nodes = data.element_nodes(e);
        [0, 1, 2, 3].map(|a| self.0[nodes[a] as usize])
    }
    /// Normal of the crack closest to an element.
    fn nearest(&self, data: &GlobalData, e: usize) -> Option<V3> {
        let normal = data.field("crack_normal").unwrap();
        let centre = |e: usize| -> V3 {
            let x = |n: &u32, i: usize| data.coords().get(*n as usize, i);
            std::array::from_fn(|i| data.element_nodes(e).iter().map(|n| x(n, i)).sum::<f64>())
        };
        let c = centre(e);
        let distance = |&f: &usize| (0..3).map(|i| (centre(f)[i] - c[i]).powi(2)).sum::<f64>();
        (cracked(data).into_iter())
            .min_by(|f, g| distance(f).total_cmp(&distance(g)))
            .map(|f| std::array::from_fn(|i| normal.get(f, i)))
    }
    fn add(&mut self, data: &GlobalData, e: usize) {
        let side = data.field("crack_side").unwrap().entity(e);
        for (&n, &s) in data.element_nodes(e).iter().zip(side) {
            self.0[n as usize].get_or_insert(s > 0.5);
        }
    }
}

/// Equivalent traction on the plane with normal `n`, to compare with the strength.
fn traction(s: &[f64], n: V3, shear: f64) -> f64 {
    let t = [
        s[0] * n[0] + s[3] * n[1] + s[5] * n[2],
        s[3] * n[0] + s[1] * n[1] + s[4] * n[2],
        s[5] * n[0] + s[4] * n[1] + s[2] * n[2],
    ];
    let tn: f64 = (0..3).map(|i| t[i] * n[i]).sum();
    let ts2 = t.iter().map(|t| t * t).sum::<f64>() - tn * tn;
    (tn.max(0.0).powi(2) + ts2.max(0.0) / (shear * shear)).sqrt()
}

/// New cracks, see the top of the file. Returns their number.
fn crack_more(data: &mut GlobalData, sides: &mut Sides, shear: f64) -> Result<usize> {
    let stress = average(data, |e| {
        std::array::from_fn(|i| data.field("stress").unwrap().get(e, i))
    });
    let normal = data.field("crack_normal")?;
    let mut over: Vec<(f64, usize, V3)> = (0..data.num_elements())
        .filter(|&e| normal.entity(e).iter().all(|&n| n == 0.0))
        .map(|e| {
            let n = principal(&stress[e])[0].1;
            (traction(&stress[e], n, shear), e, n)
        })
        .filter(|o| o.0 > STRENGTH)
        .collect();
    over.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (mut count, mut highest) = (0, 0.0);
    for (value, e, n) in over {
        if value < BATCH * highest {
            break;
        }
        // Both signs of the normal are the same crack. The sides that are known decide
        // which one fits, or else the nearest crack, so that they agree when they meet.
        let known = sides.of(data, e);
        let n = match sides.nearest(data, e) {
            Some(m) if n.iter().zip(m).map(|(n, m)| n * m).sum::<f64>() < 0.0 => n.map(|n| -n),
            _ => n,
        };
        let plus = orient(data, e, &n, known, LEAST)?;
        let minus = match known.iter().any(|k| k.is_some()) {
            true => orient(data, e, &n.map(|n| -n), known, plus.unwrap_or(LEAST))?,
            false => None,
        };
        if plus.or(minus).is_some() {
            sides.add(data, e);
            count += 1;
            highest = value.max(highest);
        }
    }
    Ok(count)
}

/// Turn the cracks that have opened little, see the top of the file.
fn rotate(data: &mut GlobalData, sides: &Sides, limit: f64) -> Result<()> {
    let strain = average(data, |e| strain(data, e));
    for e in cracked(data) {
        if largest_opening(data, e) < limit * ENERGY / STRENGTH {
            let n = principal(&strain[e])[0].1;
            let old = data.field("crack_normal")?.entity(e);
            let along: f64 = n.iter().zip(old).map(|(n, o)| n * o).sum();
            let n = n.map(|n| n * if along < 0.0 { -1.0 } else { 1.0 });
            orient(data, e, &n, sides.of(data, e), LEAST)?;
        }
    }
    Ok(())
}

#[path = "common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "Fracture of a notched concrete beam in three-point bending with T4 (SKON), without crack tracking.",
        "[--size <mm>] [--crack rotating|fixed|plane] [--shape t4|t3|q4|h8]
         [--limit <l>] [--distort <d>] [--width <w>] [--end <u>] [--step <du>]
         [--shear <b>] [--out <folder>] [--f32 | --f64] [--cpu] [--no-line-search]
         [--verbose]",
    ) {
        return Ok(());
    }
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let timer = Instant::now();
    let dim = args.shape.dim();
    let (coords, conn) = mesh(&args);
    let mut data = GlobalData::new(dim, dim, coords)?;
    let kernel = format!("{}_embedded_crack", args.shape.name());
    data.add_block("beam", args.shape.num_nodes(), &conn, &[&kernel])?;
    let mut plugins = PluginManager::new();
    plugins.add(EmbeddedCrackPlugin::new(args.shape)?)?;
    plugins.setup(&mut data)?;
    for (name, v) in [
        ("youngs_modulus", YOUNG),
        ("poisson_ratio", POISSON),
        ("thickness", args.width),
        ("tensile_strength", STRENGTH),
        ("fracture_energy", ENERGY),
        ("shear_ratio", args.shear),
    ] {
        if let Ok(field) = data.field_mut(name) {
            field.fill(v);
        }
    }
    if args.rule == Rule::Plane {
        let point = [0.5 * SPAN, 0.0, 0.0];
        for e in 0..data.num_elements() {
            insert(
                &mut data,
                args.shape,
                e,
                &point[..dim],
                &[1.0, 0.0, 0.0][..dim],
            )?;
        }
    }

    let near = |v: f64, w: f64| (v - w).abs() < 1e-6;
    let (mut fixed, mut load, mut mouth) = (Vec::new(), Vec::new(), Vec::new());
    for n in 0..data.num_nodes() {
        let x = data.coords().entity(n);
        let bottom = near(x[1], 0.0);
        if bottom && (near(x[0], 0.0) || near(x[0], SPAN)) {
            fixed.push((data.dof(n, 1), 0.0));
            if near(x[0], 0.0) {
                fixed.push((data.dof(n, 0), 0.0));
                if dim == 3 && near(x[2], 0.0) {
                    fixed.push((data.dof(n, 2), 0.0));
                }
            } else if dim == 3 && near(x[2], 0.0) {
                fixed.push((data.dof(n, 2), 0.0));
            }
        }
        if near(x[1], DEPTH) && (x[0] - 0.5 * SPAN).abs() < 0.8 * args.h {
            load.push(data.dof(n, 1));
        }
        if bottom && (x[0] - 0.5 * SPAN).abs() < 0.51 * args.h {
            mouth.push((data.dof(n, 0), (x[0] - 0.5 * SPAN).signum()));
        }
    }
    fixed.extend(load.iter().map(|&d| (d, 0.0)));

    let (ctx, precision) = precision::device(args.cpu, precision::Default::F64)?;
    let name = ctx.as_ref().map_or("CPU".into(), GpuContext::describe);
    println!("device    : {name}  [{precision:?}]");
    host::print(10);
    println!(
        "model     : notched beam, h = {} mm, {} {}, {} dofs",
        args.h,
        data.num_elements(),
        args.shape.name().to_uppercase(),
        data.num_dofs()
    );
    let dir = &args.out;
    let io_error = |e: std::io::Error| Error::Input(format!("{}: {e}", dir.display()));
    std::fs::create_dir_all(dir).map_err(io_error)?;
    let mut csv = std::fs::File::create(dir.join("load.csv")).map_err(io_error)?;
    writeln!(
        csv,
        "u_mm,force_N,mouth_mm,cracked,newton,gmres\n0,0,0,0,0,0"
    )
    .map_err(io_error)?;

    let mut beam = Problem::new(ctx.as_ref(), precision, data, &plugins, fixed, load.clone())?;
    beam.line_search = args.line_search;
    beam.verbose = args.verbose;
    let mut x = vec![0.0; beam.data.num_dofs()];
    let mut before = x.clone();
    let mut sides = Sides(vec![None; beam.data.num_nodes()]);
    let (mut last_u, mut last_du) = (0.0, 0.0);
    let (mut work, mut last_force, mut peak, mut newton) = (0.0, 0.0, (0.0, 0.0), 0);
    let (mut size, mut step, mut frame, mut gmres) = (args.step, 0, 0, (0, 0));
    let mut shown = 0;
    println!(
        "\n   step   u [mm]   force [N]  mouth [mm]   cracked      open  Newton  GMRES  backtracks"
    );
    while last_u < args.end - 1e-9 {
        // end at the multiples of the given step, also after smaller ones
        let next = ((last_u / args.step + 1e-6).floor() + 1.0) * args.step;
        let u = (last_u + size).min(next).min(args.end);
        let u = if next - u < 1e-9 {
            next.min(args.end)
        } else {
            u
        };
        let du = u - last_u;
        let saved = (beam.data.clone(), sides.clone(), x.clone());
        let scale = if last_du > 0.0 { du / last_du } else { 0.0 };
        (x.iter_mut().zip(&before)).for_each(|(x, b)| *x += scale * (*x - b));
        load.iter().for_each(|&d| x[d] = -u);

        let mut stats = NewtonStats::default();
        let (mut its, mut lin) = (0, 0);
        let mut solve = || -> Result<()> {
            loop {
                beam.equilibrium(&mut x, &mut stats)?;
                its += stats.iterations;
                lin += stats.linear_iterations;
                if args.rule == Rule::Plane
                    || crack_more(&mut beam.data, &mut sides, args.shear)? == 0
                {
                    return Ok(());
                }
                stats = NewtonStats::default();
            }
        };
        if let Err(error) = solve() {
            // again from the last state with half the step
            (beam.data, sides, x) = saved;
            size = 0.5 * du;
            if size < args.step / 64.0 {
                println!("stopped at u = {last_u:.4} mm: {error}");
                break;
            }
            continue;
        }
        step += 1;
        size = (2.0 * size).min(args.step);
        before = saved.2;
        (last_u, last_du) = (u, du);
        commit(&mut beam.data)?;
        if args.rule == Rule::Rotating {
            rotate(&mut beam.data, &sides, args.limit)?;
        }
        newton += its;
        gmres = (gmres.0 + its, gmres.1 + lin);
        let force = -beam.force;
        work += 0.5 * (force + last_force) * du;
        last_force = force;
        if force > peak.1 {
            peak = (u, force);
        }
        let opening =
            mouth.iter().map(|&(d, s)| s * x[d]).sum::<f64>() / (0.5 * mouth.len() as f64);
        let all = cracked(&beam.data);
        let wide = |&&e: &&usize| largest_opening(&beam.data, e) > 0.1 * ENERGY / STRENGTH;
        let open = all.iter().filter(wide).count();
        writeln!(csv, "{u},{force},{opening},{},{its},{lin}", all.len()).map_err(io_error)?;
        if u * 20.0 / args.end > f64::from(frame + 1) - 1e-6 {
            frame = (u * 20.0 / args.end + 1e-6) as i32;
            println!(
                "{step:7}  {u:7.4}  {force:10.1}  {opening:10.4}  {:8}  {open:8}  {:6}  {:5}  {:10}",
                all.len(),
                gmres.0,
                gmres.1,
                beam.search.backtracks - shown
            );
            gmres = (0, 0);
            shown = beam.search.backtracks;
            let file = dir.join(format!("beam_{frame:03}.vtk"));
            io::write_vtk(&beam.data, file).map_err(io_error)?;
        }
    }

    let data = &beam.data;
    let (mut taken, mut worst) = (0.0, 1.0f64);
    for e in cracked(data) {
        let k = largest_opening(data, e);
        if args.shape == Shape::T4 {
            taken += ENERGY * (1.0 - (-STRENGTH * k / ENERGY).exp()) * crack_area(data, e);
        }
        worst = worst.min(alignment(data, args.shape, e)?.unwrap_or(1.0));
    }
    let seconds = timer.elapsed().as_secs_f64();
    let rule = match args.rule {
        Rule::Rotating => format!("rotating cracks, up to {} G_f / f_t", args.limit),
        Rule::Fixed => "cracks with a fixed direction".into(),
        Rule::Plane => "a given plane".into(),
    };
    println!("\nFracture with {rule}");
    let line = |name: &str, value: String| println!("  {name:<26}{value}");
    line(
        "largest force",
        format!("{:10.1} N    at u = {:.4} mm", peak.1, peak.0),
    );
    line(
        "force at the end",
        format!("{last_force:10.1} N    at u = {last_u:.4} mm"),
    );
    line("work of the load", format!("{work:10.1} N mm"));
    line(
        "G_f times ligament",
        format!("{:10.1} N mm", ENERGY * args.width * (DEPTH - NOTCH)),
    );
    if args.shape == Shape::T4 {
        line("cohesive law", format!("{taken:10.1} N mm"));
    }
    line("worst fit, cos^2", format!("{worst:10.3}"));
    line(
        "Newton iterations",
        format!(
            "{newton:10}      {:.1} per step",
            newton as f64 / step.max(1) as f64
        ),
    );
    print_search(&beam);
    print_solver(&beam, seconds);
    println!("\nResults in {}:", dir.display());
    println!("  beam_*.vtk  a series for ParaView");
    println!("  load.csv    force and opening of the notch over u");
    print_memory(&beam);
    Ok(())
}
