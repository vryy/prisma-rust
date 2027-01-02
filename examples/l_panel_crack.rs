//! Fracture of an L-shaped concrete panel with an embedded crack (SKON).
//!
//! The test of [1] and [2]: the lower edge is clamped, and the right arm is pushed
//! upwards 30 mm from its end. A crack starts at the inner corner and curves through
//! the left part of the panel.
//!
//! ```text
//!    500  +-----------------------+      thickness 100 mm, plane stress
//!         |                       |      E = 25850 MPa   nu = 0.18
//!         |                       |      f_t = 2.7 MPa   G_f = 0.065 N/mm
//!    250  |           +--------^--+
//!         |           |        u at x = 470
//!         |           |
//!      0  +-----------+
//!        ///////////////
//!         0          250         500 mm
//! ```
//!
//! [1] Winkler, Hofstetter and Niederwanger, Experimental verification of a constitutive
//!     model for concrete cracking, (2001)
//! [2] Winkler et al, Application of a constitutive model for concrete to the analysis
//!     of a precast segmental tunnel lining, (2024)
//!
//! Run: `cargo run --release --example l_panel_crack -- [--size <mm>]
//! [--shape t3|q4] [--end <u>] [--step <du>] [--shear <b>] [--energy <G_f>]
//! [--out <folder>] [--f32 | --f64] [--cpu]
//! [--no-line-search] [--verbose]`
//!
//! The defaults are `--size 10`, the size of the elements in mm, `--shape t3`, `--end 1`, `--step 0.005` and `--shear 1`. The size has to
//! divide 10 mm, so that there is a node under the load. Assembly and
//! linear solver run on the GPU, in f64 if it can (`--f32`, `--f64` choose). Without a
//! GPU, or with `--cpu`, the CPU does both.
//!
//! # Method
//!
//! * **Element:** triangles, or squares with `--shape q4`, of
//!   [`prisma::elements::embedded_crack`]. The mesh does not change when the
//!   crack grows, and no dofs are added. The opening is constant in a triangle, while in
//!   a square the two parts can also turn against each other. The triangles are nearly
//!   equilateral, because the opening of a crack that cuts a right triangle at a bad
//!   angle need not be unique.
//! * **Crack path:** one continuous line that grows element by element, see
//!   [Crack tracking](#crack-tracking).
//! * **Solution:** the displacement `u` is prescribed in steps. In each, Newton's
//!   method finds the equilibrium, then the crack may grow by an element, and so on
//!   until it stops. Histories are committed after that. `K` is not symmetric, so
//!   GMRES solves the linear systems. On the GPU the preconditioner is the multigrid
//!   method of [`GpuGmres`], set up for each `K`, which never leaves the device. On
//!   the CPU it is AMG for a symmetric approximation, a panel with soft elements in
//!   place of the crack.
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
//! The line search cannot help where there is no equilibrium close by: the panel can snap
//! while the crack passes an element, above all a square of which it cuts off a flat
//! corner. If Newton's method fails, the load step is repeated from its start with half
//! the size, down to 1/64 of `--step`. The crack may then enter the next element already
//! at 95 % of the strength. The summary has the number of both.
//!
//! # Crack tracking
//!
//! The elements do not decide where a crack goes. `Path` does, on the host, for both
//! shapes. It is a local tracking algorithm: it knows the tip, the direction of the last
//! segment and the element that the crack enters next, and looks only at the stress
//! near the tip.
//!
//! **Start.** The place is given, not found: the vertical boundary just below the inner
//! corner (`Path::new`).
//!
//! **Growth** (`Path::grow`). It is tried after each equilibrium. If the crack enters an
//! element, the equilibrium is computed again at the same `u`, and so on until it
//! stops. One step can thus crack several elements, but always one at a time.
//!
//! 1. The crack in the last element must have opened. Otherwise it stops here.
//! 2. Find the direction beyond the tip, as below. If it does not lead into the next
//!    element, keep the old one.
//! 3. With the stress of the next element, compute the traction on the plane with this
//!    direction. Stop if `sqrt(<t_n>^2 + t_s^2 / b^2) <= f_t`, with `b` from `--shear`.
//! 4. Put a straight crack into the element, from the tip to the edge through which it
//!    leaves. Its normal never changes again.
//! 5. The tip moves to that edge. The element on the other side is the next one. If
//!    there is none, the crack has cut through the panel.
//!
//! **Direction** (`Path::direct`). The crack turns to where the stress across its path,
//! the hoop stress around the tip, is largest (Erdogan and Sih 1963):
//!
//! ```text
//! hoop(a) = sum_e w_e n(a) . sigma_e n(a) / sum_e w_e        a: angle from straight on
//! w_e     = area_e (r/R)^2 exp(-4 (r/R)^2) exp(-(a_e - a)^2 / (2 S^2))
//! turn    = a_max (1 - exp(-l / R))                          l: length of the last segment
//! ```
//!
//! over the elements ahead of the tip whose centre, at the distance `r` and the angle
//! `a_e`, is closer than `R` = 20 mm (`RADIUS`), with `S` = 25 degrees (`SPREAD`).
//!
//! * `a_max` is searched in steps of 1 degree up to 45 degrees (`LIMIT`) to each side.
//!   A maximum at the end of this range is none, and the crack goes straight on. That
//!   happens where the two principal stresses ahead of the tip are nearly equal, here
//!   to the left of about x = 140 mm.
//! * The factor `(r/R)^2` keeps the element next to the tip from drawing the crack to its
//!   own centre.
//! * The crack turns over the length `R`, not at once in each element. Otherwise a finer
//!   mesh would follow the noise of the stress more closely.
//! * The first element has no crack to turn from. There the crack is perpendicular to the
//!   largest principal stress of the average ahead.
//!
//! **Limits.** One crack, which cannot branch, and a segment in the wrong direction is
//! never corrected. Where the crack goes straight on, its path depends on the direction
//! it had before, so that part differs between meshes. In 3-D the plane segments of
//! neighbouring elements would not fit together, so this algorithm is for 2-D only.
//!
//! # Output
//!
//! In `output/l_panel_crack`, or `output/l_panel_crack_q4`:
//!
//! * `load.csv`: the force over `u`;
//! * `panel_*.vtk`: the panel with all fields, a series for ParaView;
//! * `crack_*.vtk`: the crack line at the same times. Its segments have the opening and
//!   the traction, normal and along the crack, the largest opening, and the normal;
//!   In ParaView, *Warp By Vector* with `displacement` and a factor of about 50
//!   deforms both series. The mesh is not cut, so cracked elements look stretched;
//! * `crack.csv`: the same line and its state at the end.
//!
//! At the end it prints a summary of the fracture, of the linear solver with the time
//! that each part took, and the memory on the host and the GPU.
//!
//! The energy balance is a check of the whole analysis. The work of the
//! load minus the elastic energy is what the crack took. The second number is the
//! same from the cohesive law, `integral f(k) dk` over the crack surface. SKON has no
//! potential, so they need not agree exactly.

#[path = "common/crack.rs"]
mod crack;
#[path = "common/host.rs"]
mod host;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/precision.rs"]
mod precision;

use crack::{Problem, largest_opening, print_memory, print_search, print_solver};
use prisma::elements::embedded_crack::{commit, faces, insert};
use prisma::elements::{EmbeddedCrackPlugin, Shape};
use prisma::gpu::GpuContext;
use prisma::newton::NewtonStats;
use prisma::*;
use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

type P2 = [f64; 2];

const SIZE: f64 = 500.0;
const CORNER: f64 = 250.0;
const LOAD_X: f64 = 470.0;
const THICKNESS: f64 = 100.0;
const YOUNG: f64 = 25_850.0;
const POISSON: f64 = 0.18;
const STRENGTH: f64 = 2.7;
/// The stress ahead of the tip is averaged over a half disc of this radius, and
/// the crack turns over this length.
const RADIUS: f64 = 20.0;
/// Width of the average over the angle around the tip.
const SPREAD: f64 = 25.0 * std::f64::consts::PI / 180.0;
/// Largest angle at which the crack looks for a new direction, in degrees.
const LIMIT: i32 = 45;

struct Args {
    h: f64,
    q4: bool,
    end: f64,
    step: f64,
    shear: f64,
    energy: f64,
    out: std::path::PathBuf,
    cpu: bool,
    line_search: bool,
    verbose: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        h: 10.0,
        q4: false,
        end: 1.0,
        step: 0.005,
        shear: 1.0,
        energy: 0.065,
        out: std::path::PathBuf::new(),
        cpu: false,
        line_search: true,
        verbose: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        let number = |v: String| match v.parse::<f64>() {
            Ok(x) if x > 0.0 && x.is_finite() => Ok(x),
            _ => Err(format!("{v}: not a positive number")),
        };
        match arg.as_str() {
            "--shape" => {
                a.q4 = match value()?.to_lowercase().as_str() {
                    "t3" => false,
                    "q4" => true,
                    other => return Err(format!("--shape needs t3 or q4, not {other}")),
                }
            }
            "--end" => a.end = number(value()?)?,
            "--step" => a.step = number(value()?)?,
            "--shear" => a.shear = number(value()?)?,
            "--energy" => a.energy = number(value()?)?,
            "--out" => a.out = value()?.into(),
            "--cpu" => a.cpu = true,
            flag if precision::FLAGS.contains(&flag) => _ = precision::wanted()?,
            "--no-line-search" => a.line_search = false,
            "--verbose" => a.verbose = true,
            "--size" => a.h = number(value()?)?,
            _ => return Err(mesh_args::unknown(&arg, "--size <mm>")),
        }
    }
    if a.out.as_os_str().is_empty() {
        a.out = match a.q4 {
            true => "output/l_panel_crack_q4".into(),
            false => "output/l_panel_crack".into(),
        };
    }
    let n = 10.0 / a.h;
    if n < 0.999 || (n - n.round()).abs() > 1e-9 {
        return Err("the element size has to divide 10 mm".into());
    }
    Ok(a)
}

/// Squares.
fn squares(h: f64) -> (Vec<f64>, Vec<u32>) {
    let half = (CORNER / h).round() as usize;
    let n = 2 * half;
    let (mut coords, mut ids) = (Vec::new(), vec![u32::MAX; (n + 1) * (n + 1)]);
    for j in 0..=n {
        for i in (0..=n).filter(|&i| i <= half || j >= half) {
            ids[j * (n + 1) + i] = (coords.len() / 2) as u32;
            coords.extend([i as f64 * h, j as f64 * h]);
        }
    }
    let mut conn = Vec::new();
    for j in 0..n {
        for i in (0..n).filter(|&i| i < half || j >= half) {
            let a = j * (n + 1) + i;
            conn.extend([a, a + 1, a + n + 2, a + n + 1].map(|a| ids[a]));
        }
    }
    (coords, conn)
}

/// Triangles. Rows of nodes a little less than `h` apart. Every other row is shifted by
/// `h / 2`, except for its ends.
fn triangles(h: f64) -> (Vec<f64>, Vec<u32>) {
    let half = 2 * (CORNER / (h * 3f64.sqrt())).round() as usize; // even: no shift at the corner
    let row = |j: usize, width: f64| -> Vec<f64> {
        let n = (width / h).round() as usize;
        if j.is_multiple_of(2) {
            (0..=n).map(|i| i as f64 * h).collect()
        } else {
            let inner = (0..n).map(|i| (i as f64 + 0.5) * h);
            [0.0].into_iter().chain(inner).chain([width]).collect()
        }
    };
    let (mut coords, mut conn) = (Vec::new(), Vec::new());
    let mut ids: Vec<Vec<u32>> = Vec::new();
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for j in 0..=2 * half {
        let xs = row(j, if j < half { CORNER } else { SIZE });
        let y = j as f64 * CORNER / half as f64;
        let first = (coords.len() / 2) as u32;
        ids.push((first..first + xs.len() as u32).collect());
        coords.extend(xs.iter().flat_map(|&x| [x, y]));
        rows.push(xs);
    }
    for j in 0..2 * half {
        // zip the two rows, always advancing along the one that is behind
        let width = if j < half { CORNER } else { SIZE };
        let count = |xs: &Vec<f64>| xs.iter().filter(|&&x| x <= width + 1e-9).count();
        let (below, above) = (&rows[j], &rows[j + 1]);
        let (nb, na) = (count(below), count(above));
        let (mut b, mut a) = (0, 0);
        while b + 1 < nb || a + 1 < na {
            let (p, q) = (ids[j][b], ids[j + 1][a]);
            if a + 1 == na || (b + 1 < nb && below[b + 1] + below[b] <= above[a + 1] + above[a]) {
                conn.extend([p, ids[j][b + 1], q]);
                b += 1;
            } else {
                conn.extend([p, ids[j + 1][a + 1], q]);
                a += 1;
            }
        }
    }
    (coords, conn)
}

/// One element of the crack, from where it enters to where it leaves.
#[derive(Clone)]
struct Segment {
    elem: usize,
    from: P2,
    to: P2,
}

impl Segment {
    fn length(&self) -> f64 {
        let d = sub(self.to, self.from);
        dot(d, d).sqrt()
    }
}

/// Part of the strength at which the crack enters an element after Newton's method has
/// failed.
const EARLY: f64 = 0.95;

/// The crack path, which grows element by element.
#[derive(Clone)]
struct Path {
    segments: Vec<Segment>,
    /// The element the crack enters next, and where. `None` after the crack has
    /// cut through the panel.
    next: Option<(usize, P2)>,
    direction: P2,
    /// Elements at an edge.
    edges: HashMap<(u32, u32), Vec<usize>>,
}

fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}
fn dot(a: P2, b: P2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn node(data: &GlobalData, n: u32) -> P2 {
    let x = data.coords().entity(n as usize);
    [x[0], x[1]]
}
fn corners(data: &GlobalData, e: usize) -> Vec<P2> {
    let nodes = data.element_nodes(e).iter();
    nodes.map(|&n| node(data, n)).collect()
}
fn shape(data: &GlobalData, e: usize) -> Shape {
    match data.element_nodes(e).len() {
        3 => Shape::T3,
        _ => Shape::Q4,
    }
}
fn area(x: &[P2]) -> f64 {
    let next = x.iter().cycle().skip(1);
    0.5 * (x.iter().zip(next))
        .map(|(a, b)| a[0] * b[1] - a[1] * b[0])
        .sum::<f64>()
}
fn centre(x: &[P2]) -> P2 {
    [0, 1].map(|i| x.iter().map(|x| x[i]).sum::<f64>() / x.len() as f64)
}
/// Pairs of neighbouring corners.
fn sides(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).map(move |i| (i, (i + 1) % n))
}
fn edge(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

/// Normal of a crack with this direction. The positive side is on the right.
fn normal(direction: P2) -> P2 {
    [direction[1], -direction[0]]
}

/// How a crack from `from` on the boundary of element `e` cuts it: where and
/// through which edge it leaves. `None` if it does not lead into the element.
fn cut(data: &GlobalData, e: usize, from: P2, direction: P2) -> Option<(P2, (u32, u32))> {
    let nodes = data.element_nodes(e);
    let x = corners(data, e);
    let level: Vec<f64> = (x.iter())
        .map(|&x| dot(sub(x, from), normal(direction)))
        .collect();
    let size = area(&x).sqrt();
    // of the two edges on its line, the crack leaves through the one further on
    let exit = sides(x.len())
        .filter(|&(a, b)| (level[a] > 0.0) != (level[b] > 0.0))
        .map(|(a, b)| {
            let s = level[a] / (level[a] - level[b]);
            let p = [0, 1].map(|i| x[a][i] + s * (x[b][i] - x[a][i]));
            (dot(sub(p, from), direction), p, edge(nodes[a], nodes[b]))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .filter(|c| c.0 > 1e-6 * size);
    exit.map(|(_, p, through)| (p, through))
}

impl Path {
    /// A crack that starts on the vertical boundary just below the inner corner,
    /// so that the corner is on its upper side.
    fn new(data: &GlobalData, h: f64) -> Result<Self> {
        let mut edges: HashMap<_, Vec<usize>> = HashMap::new();
        for e in 0..data.num_elements() {
            let n = data.element_nodes(e);
            for (a, b) in sides(n.len()) {
                edges.entry(edge(n[a], n[b])).or_default().push(e);
            }
        }
        let start = [CORNER, CORNER - 0.02 * h];
        let first = edges.iter().find(|((a, b), e)| {
            let (a, b) = (node(data, *a), node(data, *b));
            let at = |p: P2| (p[0] - CORNER).abs() < 1e-9;
            e.len() == 1 && at(a) && at(b) && (a[1] - start[1]) * (b[1] - start[1]) < 0.0
        });
        let first = first
            .ok_or(Error::Mesh("no edge below the corner".into()))?
            .1[0];
        Ok(Self {
            segments: Vec::new(),
            next: Some((first, start)),
            direction: [-1.0, 0.0],
            edges,
        })
    }

    /// Direction of the crack beyond the tip.
    fn direct(&self, data: &GlobalData, tip: P2) -> Result<P2> {
        let stress = data.field("stress")?;
        let ahead = self.direction;
        // elements ahead: angle from the direction, weight, stress
        let mut near: Vec<(f64, f64, [f64; 3])> = Vec::new();
        for e in 0..data.num_elements() {
            let x = corners(data, e);
            let d = sub(centre(&x), tip);
            let r2 = dot(d, d) / (RADIUS * RADIUS);
            if r2 < 1.0 && dot(d, ahead) > 0.0 {
                let angle = (ahead[0] * d[1] - ahead[1] * d[0]).atan2(dot(d, ahead));
                // The factor r2 is there because the crack would otherwise follow the
                // centre of the element next to the tip.
                let w = area(&x) * r2 * (-4.0 * r2).exp();
                let v = stress.entity(e);
                near.push((angle, w, [v[0], v[1], v[3]]));
            }
        }
        if self.segments.is_empty() {
            // no crack yet: perpendicular to the largest principal stress
            let s = [0, 1, 2].map(|i| near.iter().map(|n| n.1 * n.2[i]).sum::<f64>());
            let angle = 0.5 * (2.0 * s[2]).atan2(s[0] - s[1]);
            let d = [-angle.sin(), angle.cos()];
            let sign = dot(d, ahead).signum();
            return Ok([sign * d[0], sign * d[1]]);
        }
        let rotated = |angle: f64| {
            let (sin, cos) = angle.sin_cos();
            [
                cos * ahead[0] - sin * ahead[1],
                sin * ahead[0] + cos * ahead[1],
            ]
        };
        // stress across the ray at this angle, from the elements around it
        let hoop = |angle: f64| {
            let n = normal(rotated(angle));
            let (mut sum, mut weight) = (0.0, 0.0);
            for (a, w, s) in &near {
                let w = w * (-0.5 * ((a - angle) / SPREAD).powi(2)).exp();
                sum += w * (n[0] * n[0] * s[0] + n[1] * n[1] * s[1] + 2.0 * n[0] * n[1] * s[2]);
                weight += w;
            }
            sum / weight
        };
        let best = (-LIMIT..=LIMIT)
            .map(|i| (i, hoop(f64::from(i).to_radians())))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |b| b.0);
        // At the end of the range there is no maximum ahead: nothing turns the crack.
        // This happens where the two principal stresses are equal.
        let full = match best.abs() {
            LIMIT => 0.0,
            _ => f64::from(best).to_radians(),
        };
        // The crack turns there over the length RADIUS, whatever the element size.
        Ok(rotated(full * (1.0 - (-self.grown() / RADIUS).exp())))
    }

    /// Let the crack enter the next element if the traction there is above `strength`.
    fn grow(&mut self, data: &mut GlobalData, shear: f64, strength: f64) -> Result<bool> {
        let Some((e, from)) = self.next else {
            return Ok(false);
        };
        let last_is_closed =
            (self.segments.last()).is_some_and(|s| largest_opening(data, s.elem) == 0.0);
        if last_is_closed {
            return Ok(false);
        }
        // straight on if the new direction does not lead into the element
        let turned = self.direct(data, from)?;
        let cut = [turned, self.direction]
            .into_iter()
            .find_map(|d| cut(data, e, from, d).map(|c| (d, c)));
        let Some((direction, (to, through))) = cut else {
            return Err(Error::Solver(format!("the crack is stuck at {from:.1?}")));
        };
        let n = normal(direction);
        let s = data.field("stress")?.entity(e);
        let t = [s[0] * n[0] + s[3] * n[1], s[3] * n[0] + s[1] * n[1]];
        let (tn, ts) = (dot(t, n), dot(t, direction));
        if tn.max(0.0).hypot(ts / shear) <= strength {
            return Ok(false);
        }
        insert(data, shape(data, e), e, &from, &n)?;
        self.segments.push(Segment { elem: e, from, to });
        self.direction = direction;
        self.next = (self.edges[&through].iter())
            .find(|&&i| i != e)
            .map(|&i| (i, to));
        Ok(true)
    }

    /// Displacement of the crack at the point `p` of a segment: the mean of its two
    /// faces.
    fn displacement(data: &GlobalData, s: &Segment, p: P2) -> P2 {
        let f = faces(data, shape(data, s.elem), s.elem, &p).expect("a cracked element");
        [0, 1].map(|i| 0.5 * (f[0][i] + f[1][i]))
    }

    /// The crack line with its state.
    fn write_vtk(&self, data: &GlobalData, file: std::path::PathBuf) -> std::io::Result<()> {
        let point = |p: P2| [p[0], p[1], 0.0];
        let first = self.segments.first().map(|s| point(s.from));
        let points: Vec<_> = (first.into_iter())
            .chain(self.segments.iter().map(|s| point(s.to)))
            .collect();
        let values = |name: &str| -> Vec<f64> {
            let field = data.field(name).expect("a field of the element");
            (self.segments.iter())
                .flat_map(|s| field.entity(s.elem).to_vec())
                .collect()
        };
        let largest = self
            .segments
            .iter()
            .map(|s| largest_opening(data, s.elem))
            .collect();
        let normals = values("crack_normal");
        let normals = normals.chunks(2).flat_map(|n| [n[0], n[1], 0.0]).collect();
        // the mean of the two segments at a point
        let displacement = (0..points.len())
            .flat_map(|i| {
                let before = i.checked_sub(1).map(|i| &self.segments[i]);
                let after = self.segments.get(i);
                let p = [points[i][0], points[i][1]];
                let u: Vec<P2> = (before.into_iter().chain(after))
                    .map(|s| Self::displacement(data, s, p))
                    .collect();
                let mean = |c: usize| u.iter().map(|u| u[c]).sum::<f64>() / u.len() as f64;
                [mean(0), mean(1), 0.0]
            })
            .collect();
        let fields = [
            ("crack_opening", 2, values("crack_opening")),
            ("crack_traction", 2, values("crack_traction")),
            ("crack_max_opening", 1, largest),
            ("crack_normal", 3, normals),
        ];
        io::write_vtk_line(&points, &[("displacement", 3, displacement)], &fields, file)
    }

    fn length(&self) -> f64 {
        self.segments.iter().fold(0.0, |l, s| l + s.length())
    }
    /// Length of the last segment.
    fn grown(&self) -> f64 {
        self.segments.last().map_or(0.0, Segment::length)
    }
}

/// Elastic energy, and the work the cohesive tractions took.
fn energies(data: &GlobalData, path: &Path, energy: f64) -> Result<(f64, f64)> {
    let mut elastic = 0.0;
    for e in 0..data.num_elements() {
        let s = data.field("stress")?.entity(e);
        let (x, y, xy) = (s[0], s[1], s[3]);
        let density = x * x + y * y - 2.0 * POISSON * x * y + 2.0 * (1.0 + POISSON) * xy * xy;
        elastic += 0.5 * density / YOUNG * area(&corners(data, e)) * THICKNESS;
    }
    let mut crack = 0.0;
    for s in &path.segments {
        // mean over the points on the crack
        let k = data.field("crack_max_opening")?.entity(s.elem);
        let taken = |k: &f64| energy * (1.0 - (-STRENGTH * k / energy).exp());
        crack += k.iter().map(taken).sum::<f64>() / k.len() as f64 * s.length() * THICKNESS;
    }
    Ok((elastic, crack))
}

#[path = "common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "Fracture of an L-shaped concrete panel with an embedded crack (SKON).",
        "[--size <mm>] [--shape t3|q4] [--end <u>] [--step <du>] [--shear <b>]
         [--energy <G_f>] [--out <folder>] [--f32 | --f64] [--cpu] [--no-line-search]
         [--verbose]",
    ) {
        return Ok(());
    }
    let args = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let timer = Instant::now();
    let (shape, elements) = match args.q4 {
        true => (Shape::Q4, "squares"),
        false => (Shape::T3, "triangles"),
    };
    let (coords, conn) = match args.q4 {
        true => squares(args.h),
        false => triangles(args.h),
    };
    let mut data = GlobalData::new(2, 2, coords)?;
    let kernel = format!("{}_embedded_crack", shape.name());
    data.add_block("panel", shape.num_nodes(), &conn, &[&kernel])?;
    let mut plugins = PluginManager::new();
    plugins.add(EmbeddedCrackPlugin::new(shape)?)?;
    plugins.setup(&mut data)?;
    for (name, v) in [
        ("youngs_modulus", YOUNG),
        ("poisson_ratio", POISSON),
        ("thickness", THICKNESS),
        ("tensile_strength", STRENGTH),
        ("fracture_energy", args.energy),
        ("shear_ratio", args.shear),
    ] {
        data.field_mut(name)?.fill(v);
    }

    let find = |x: P2| {
        let near = |&n: &usize| {
            let d = sub(node(&data, n as u32), x);
            dot(d, d) < 1e-12 * SIZE * SIZE
        };
        (0..data.num_nodes()).find(near)
    };
    let load = find([LOAD_X, CORNER]).ok_or(Error::Mesh("no node under the load".into()))?;
    let load = data.dof(load, 1);
    let mut fixed: Vec<(usize, f64)> = (0..data.num_nodes())
        .filter(|&n| node(&data, n as u32)[1] < 1e-9)
        .flat_map(|n| [(2 * n, 0.0), (2 * n + 1, 0.0)])
        .collect();
    fixed.push((load, 0.0));

    let (ctx, precision) = precision::device(args.cpu, precision::Default::F64)?;
    let device = ctx.as_ref().map_or("CPU".into(), GpuContext::describe);
    println!("device    : {device}  [{precision:?}]");
    host::print(10);
    println!(
        "model     : L-shaped panel, h = {} mm, {} {elements}, {} dofs",
        args.h,
        data.num_elements(),
        data.num_dofs()
    );

    let dir = &args.out;
    let io_error = |e: std::io::Error| Error::Input(format!("{}: {e}", dir.display()));
    std::fs::create_dir_all(dir).map_err(io_error)?;
    // files of a longer earlier run would continue the series of this one
    for entry in std::fs::read_dir(dir).map_err(io_error)? {
        let path = entry.map_err(io_error)?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let ours = name.starts_with("panel_") || name.starts_with("crack_");
        if ours && name.ends_with(".vtk") {
            std::fs::remove_file(&path).map_err(io_error)?;
        }
    }
    let mut csv = std::fs::File::create(dir.join("load.csv")).map_err(io_error)?;
    writeln!(csv, "u_mm,force_N,crack_length_mm,newton,gmres").map_err(io_error)?;
    writeln!(csv, "0,0,0,0,0").map_err(io_error)?;

    let mut path = Path::new(&data, args.h)?;
    let mut panel = Problem::new(ctx.as_ref(), precision, data, &plugins, fixed, vec![load])?;
    panel.line_search = args.line_search;
    panel.verbose = args.verbose;
    let mut x = vec![0.0; panel.data.num_dofs()];
    let mut before = x.clone();
    let (mut work, mut last_force, mut peak) = (0.0, 0.0, (0.0, 0.0));
    let (mut newton, mut step, mut halved, mut early) = (0, 0, 0, 0);
    let (mut last_u, mut last_du, mut size) = (0.0, 0.0, args.step);
    let steps = (args.end / args.step - 1e-9).ceil() as usize;
    let frames = steps.div_ceil(20);
    let mut searched = 0;
    println!("\n   step   u [mm]   force [N]  crack [mm]  elements  Newton  GMRES  backtracks");
    while last_u < args.end - 1e-9 {
        // the steps end at multiples of the given one, also after smaller ones
        let done = (last_u / args.step + 1e-6).floor() as usize;
        let next = ((done + 1) as f64 * args.step).min(args.end);
        let whole = last_u + size > next - 1e-9;
        let u = if whole { next } else { last_u + size };
        let du = u - last_u;
        let saved = (panel.data.clone(), path.clone(), x.clone());
        // start from the last state, moved on as in the step before
        let scale = if last_du > 0.0 { du / last_du } else { 0.0 };
        (x.iter_mut().zip(&before)).for_each(|(x, b)| *x += scale * (*x - b));
        x[load] = u;

        let (mut its, mut lin) = (0, 0);
        let mut solve = || -> Result<()> {
            loop {
                let mut stats = NewtonStats::default();
                panel.equilibrium(&mut x, &mut stats)?;
                its += stats.iterations;
                lin += stats.linear_iterations;
                if !path.grow(&mut panel.data, args.shear, STRENGTH)? {
                    return Ok(());
                }
            }
        };
        if let Err(error) = solve() {
            // again from the last state with half the step, and the next element cracked
            // if it was about to
            (panel.data, path, x) = saved;
            early += usize::from(path.grow(&mut panel.data, args.shear, EARLY * STRENGTH)?);
            size = 0.5 * du;
            halved += 1;
            if size < args.step / 64.0 {
                println!("stopped at u = {last_u:.4} mm");
                return Err(error);
            }
            continue;
        }
        size = (2.0 * size).min(args.step);
        before = saved.2;
        (last_u, last_du) = (u, du);
        commit(&mut panel.data)?;
        newton += its;
        let force = panel.force;
        work += 0.5 * (force + last_force) * du;
        last_force = force;
        if force > peak.1 {
            peak = (u, force);
        }
        let length = path.length();
        writeln!(csv, "{u},{force},{length},{its},{lin}").map_err(io_error)?;
        if !whole {
            continue;
        }
        let backtracks = panel.search.backtracks - searched;
        searched = panel.search.backtracks;
        step += 1;
        if step % frames == 0 || step == steps {
            println!(
                "{step:7}  {u:7.4}  {force:10.1}  {length:10.1}  {:8}  {its:6}  {lin:5}  {:10}",
                path.segments.len(),
                backtracks
            );
            let frame = step.div_ceil(frames);
            let file = |name: &str| dir.join(format!("{name}_{frame:03}.vtk"));
            io::write_vtk(&panel.data, file("panel")).map_err(io_error)?;
            path.write_vtk(&panel.data, file("crack"))
                .map_err(io_error)?;
        }
    }

    let mut csv = std::fs::File::create(dir.join("crack.csv")).map_err(io_error)?;
    writeln!(csv, "x0,y0,x1,y1,opening_n,opening_s,traction_n,traction_s").map_err(io_error)?;
    for s in &path.segments {
        let w = panel.data.field("crack_opening")?.entity(s.elem);
        let t = panel.data.field("crack_traction")?.entity(s.elem);
        let ([a, b], [c, d]) = (s.from, s.to);
        writeln!(csv, "{a},{b},{c},{d},{},{},{},{}", w[0], w[1], t[0], t[1]).map_err(io_error)?;
    }

    let (elastic, crack) = energies(&panel.data, &path, args.energy)?;
    let tip = path.segments.last().map_or([CORNER; 2], |s| s.to);
    let mouth = path.segments.first().map_or(0.0, |s| {
        let w = panel.data.field("crack_opening").unwrap().entity(s.elem);
        w[0]
    });
    let taken = work - elastic;
    let seconds = timer.elapsed().as_secs_f64();
    let state = match path.next {
        Some(_) => "",
        None => ", through the panel",
    };
    println!("\nFracture");
    let line = |name: &str, value: String| println!("  {name:<26}{value}");
    line(
        "largest force",
        format!("{:10.1} N    at u = {:.4} mm", peak.1, peak.0),
    );
    line(
        "force at the end",
        format!("{last_force:10.1} N    at u = {:.4} mm", x[load]),
    );
    line(
        "crack length",
        format!(
            "{:10.1} mm   in {} elements{state}",
            path.length(),
            path.segments.len()
        ),
    );
    line("crack tip at x", format!("{:10.1} mm", tip[0]));
    line("             y", format!("{:10.1} mm", tip[1]));
    line("opening at the corner", format!("{mouth:10.4} mm"));
    line("work of the load", format!("{work:10.1} N mm"));
    line("elastic energy", format!("{elastic:10.1} N mm"));
    line(
        "  difference",
        format!("{taken:10.1} N mm taken by the crack"),
    );
    line(
        "  from the cohesive law",
        format!(
            "{crack:10.1} N mm ({:+.1} %)",
            100.0 * (crack / taken - 1.0)
        ),
    );
    line(
        "load steps",
        format!("{steps:10}      halved {halved} times, crack let in early {early} times"),
    );
    line(
        "Newton iterations",
        format!(
            "{newton:10}      {:.1} per step",
            newton as f64 / steps as f64
        ),
    );
    print_search(&panel);
    print_solver(&panel, seconds);
    println!("\nResults in {}:", dir.display());
    println!("  panel_*.vtk, crack_*.vtk  panel and crack line, two series for ParaView");
    println!("  load.csv, crack.csv       force over u, crack line at the end");
    print_memory(&panel);
    Ok(())
}
