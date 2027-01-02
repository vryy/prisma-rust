//! Fluid dynamics with the Navier-Stokes equations: liquids and gases, Newtonian or
//! not, at low and high Mach numbers, all with the same element and solver.
//!
//! Run: `cargo run --release --example navier_stokes -- [--case <name>] [--domain box]
//! [--dim 3] [--shape <name>] [--mach <M>] [--re <Re>] [--fluid <name>] [--index <n>]
//! [--bingham <Bn>] [--time <lambda>] [--cells <nx> <ny> [<nz>]] [--end <t>] [--dt <step>] [--f32 | --f64]
//! [--cpu] [--verbose] [--out <folder>]`
//!
//! | `--case` | flow | compared with | cells |
//! |---|---|---|---|
//! | `cylinder` (default) | around a cylinder: vortex street, bow shock | stagnation pressure | 80x60, around and away from it |
//! | `tunnel` | around a cylinder in a channel with walls | benchmark of Schaefer and Turek | 64x10, around it and to the square mesh |
//! | `cavity` | driven by a sliding lid | – | 64x64 |
//! | `channel` | between plates, driven by pressure | exact profile, any fluid | 8x32 |
//! | `wedge` | supersonic, turned by 15 degrees, no friction | exact oblique shock | 90x60 |
//!
//! The domain is a rectangle, except for `cylinder`: there it is a circle of 40
//! diameters, or with `--domain box` the rectangle from (-8, -8) to (20, 8), whose sides
//! have no friction, with the cylinder at (0, 0) and 64x10 cells as in `tunnel`.
//!
//! With `--dim 3` the cylinder becomes a sphere, by default with 6x10x10 cells around
//! it and 16 away from it (the two numbers of `--cells` are the 10 and the 16), and the cavity a cube of
//! 20x20x20 cells. The others, and the cylinder with `--domain box`, are extruded in the
//! direction z in `nz` layers, the third of `--cells`. The sides there have no friction, but are walls in
//! `tunnel`, whose section is a square.
//!
//! | `--shape` | element |
//! |---|---|
//! | `q4` (default), `q8`, `q9` | quadrilaterals |
//! | `t3`, `t6` | triangles, two for each quadrilateral |
//! | `h8` (default with `--dim 3`), `h20`, `h27` | hexahedra |
//! | `t4`, `t10` | tetrahedra, six for each hexahedron |
//! | `w6`, `w15` | wedges, two for each hexahedron |
//! | `p5`, `p13` | pyramids, six for each hexahedron |
//!
//! The shape implies `--dim`. The quadratic ones (`t6`, `q8`, `q9`, `h20`, `h27`, `t10`, `w15` and `p13`) have by
//! default half as many cells in each direction, so about as many nodes. They are more
//! accurate in smooth flow, but overshoot more at a shock.
//!
//! `--mach 0` (default, but 2.5 for `wedge`) is an incompressible liquid. Everything
//! above is an ideal gas with `gamma = 1.4` and the Prandtl number 0.72.
//!
//! | `--fluid` | viscosity at the shear rate `g` | |
//! |---|---|---|
//! | `newtonian` (default) | `1 / Re` | |
//! | `sutherland` | rises with the temperature like that of air at 273 K | needs `--mach` |
//! | `power-law` | `g^(n-1) / Re` | `--index`, default 0.5: shear thinning; above 1: thickening |
//! | `carreau` | `(1 + (lambda g)^2)^((n-1)/2) / Re` | `--index` and `--time`, default 1 |
//! | `bingham` | `(Bn / g + 1) / Re`: solid below the yield stress `Bn / Re`, or almost: it creeps at `g < 0.01` | `--bingham`, default 1 |
//!
//! Some flows to try:
//!
//! ```text
//! -- --re 100                                     vortex street in a liquid, drag 1.35, Strouhal number 0.166
//! -- --re 100 --mach 0.2                          nearly the same in a gas
//! -- --re 500 --mach 3                            bow shock
//! -- --re 100 --domain box                        vortex street in a rectangle
//! -- --case tunnel                                drag 5.5795 in the benchmark
//! -- --case tunnel --shape q9                     the same with quadratic elements
//! -- --case tunnel --re 100                       vortex street between walls
//! -- --re 500 --mach 3 --fluid power-law          the same in a shear thinning gas
//! -- --re 40 --fluid carreau --index 0.4          shear thinning reduces the drag
//! -- --case channel --fluid bingham --bingham 4   a plug that moves like a solid
//! -- --case cavity --re 1000
//! -- --dim 3 --re 100                             sphere, drag about 1.09
//! -- --dim 3 --re 100 --mach 2                    bow shock of a sphere
//! -- --dim 3 --case cavity --re 400
//! -- --case tunnel --dim 3
//! -- --case wedge --mach 4
//! ```
//!
//! # Units
//!
//! The density and temperature of the stream, its speed (or that of the lid, the
//! largest one in the channel, or the mean one in the tunnel) and the size of the body or domain are 1. So the viscosity is `1 / Re`, the sound speed
//! `1 / M`, and the forces on the cylinder are `Cd / 2` and `Cl / 2`. `p` is relative
//! to the stream.
//!
//! # Output
//!
//! `output/navier_stokes/<case>_*.vtk` with pressure, velocity, temperature, density,
//! Mach number, shear rate and viscosity; ParaView opens the files as a series.
//! `<case>.csv` has the forces over time, or the profile of the channel. Results of
//! an earlier run of the same case are replaced. `--out` sets another folder.
//!
//! Newton's method always has a line search; the column `shortened` counts how often it
//! shortened a step. If a time step still fails, it is divided.
//!
//! At the end it prints a summary of the linear solver, with the time that each part
//! took, and the memory on the host and the GPU.
//!
//! The GPU assembles and solves the linear systems, in f32 (`--f32`) or with `--f64` in f64;
//! without one, or with `--cpu`, the
//! CPU does both, with another solver.

#[path = "common/host.rs"]
mod host;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/precision.rs"]
mod precision;

use prisma::elements::{FlowPlugin, Shape};
use prisma::flow::*;
use prisma::materials::{CarreauYasuda, HerschelBulkley, Newtonian, Sutherland, ViscosityLaw};
use prisma::memory::{MemSpace, MemoryReport, fmt_bytes, process_rss};
use prisma::*;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

const GAMMA: f64 = 1.4;
/// Outer radius of the mesh around the cylinder, in diameters.
const FAR: f64 = 20.0;
const TURN: f64 = 15.0;

#[derive(Clone, Copy, PartialEq)]
enum Case {
    Cylinder,
    Tunnel,
    Cavity,
    Channel,
    Wedge,
}
#[derive(Clone, Copy, PartialEq)]
enum Fluid {
    Newtonian,
    Sutherland,
    PowerLaw,
    Carreau,
    Bingham,
}

struct Args {
    case: Case,
    /// Rectangular domain around the cylinder.
    boxed: bool,
    dim: usize,
    shape: Shape,
    name: String,
    fluid: Fluid,
    mach: f64,
    re: f64,
    index: f64,
    bingham: f64,
    lambda: f64,
    cells: [usize; 3],
    end: f64,
    dt: Option<f64>,
    out: PathBuf,
    cpu: bool,
    verbose: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        case: Case::Cylinder,
        boxed: false,
        dim: 2,
        shape: Shape::Q4,
        name: "cylinder".into(),
        fluid: Fluid::Newtonian,
        mach: 0.0,
        re: 40.0,
        index: 0.5,
        bingham: 1.0,
        lambda: 1.0,
        cells: [0; 3],
        end: 120.0,
        dt: None,
        out: "output/navier_stokes".into(),
        cpu: false,
        verbose: false,
    };
    let (mut cells, mut mach, mut re) = (Vec::new(), None, None);
    let (mut dim, mut shape, mut domain) = (None, None, None);
    let mut args = std::env::args().skip(1).peekable();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        let number = |v: String| match v.parse::<f64>() {
            Ok(v) if v.is_finite() && v >= 0.0 => Ok(v),
            _ => Err(format!("{v}: not a number of at least 0")),
        };
        match arg.as_str() {
            "--case" => {
                a.name = value()?;
                a.case = match a.name.as_str() {
                    "cylinder" => Case::Cylinder,
                    "tunnel" => Case::Tunnel,
                    "cavity" => Case::Cavity,
                    "channel" => Case::Channel,
                    "wedge" => Case::Wedge,
                    s => return Err(format!("unknown case {s}")),
                }
            }
            "--fluid" => {
                a.fluid = match value()?.as_str() {
                    "newtonian" => Fluid::Newtonian,
                    "sutherland" => Fluid::Sutherland,
                    "power-law" => Fluid::PowerLaw,
                    "carreau" => Fluid::Carreau,
                    "bingham" => Fluid::Bingham,
                    s => return Err(format!("unknown fluid {s}")),
                }
            }
            "--dim" => {
                dim = match value()?.as_str() {
                    "2" => Some(2),
                    "3" => Some(3),
                    s => return Err(format!("--dim {s}: must be 2 or 3")),
                }
            }
            "--shape" => {
                let name = value()?.replace("hex8", "h8");
                let found = (Shape::ALL.into_iter()).find(|s| s.name().eq_ignore_ascii_case(&name));
                shape = Some(found.ok_or_else(|| {
                    let names = Shape::ALL.map(|s| s.name()).join(", ");
                    format!("unknown shape {name}, there are {names}")
                })?);
            }
            "--domain" => {
                domain = match value()?.as_str() {
                    "round" => Some(false),
                    "box" => Some(true),
                    s => return Err(format!("--domain {s}: must be round or box")),
                }
            }
            "--cells" => cells = mesh_args::counts(&arg, &mut args)?,
            "--mach" => mach = Some(number(value()?)?),
            "--re" => re = Some(number(value()?)?),
            "--index" => a.index = number(value()?)?,
            "--bingham" => a.bingham = number(value()?)?,
            "--time" => a.lambda = number(value()?)?,
            "--end" => a.end = number(value()?)?,
            "--dt" => a.dt = Some(number(value()?)?),
            "--out" => a.out = value()?.into(),
            flag if precision::FLAGS.contains(&flag) => _ = precision::wanted()?,
            "--cpu" => a.cpu = true,
            "--verbose" => a.verbose = true,
            _ => return Err(mesh_args::unknown(&arg, "--cells <nx> <ny> [<nz>]")),
        }
    }
    a.dim = dim.or(shape.map(Shape::dim)).unwrap_or(2);
    a.shape = shape.unwrap_or(if a.dim == 3 { Shape::H8 } else { Shape::Q4 });
    if a.shape.dim() != a.dim {
        return Err(format!("{} is not a shape in {}-D", a.shape.name(), a.dim));
    }
    if domain.is_some() && a.case != Case::Cylinder {
        return Err("--domain is for the case cylinder; the others are rectangles".into());
    }
    a.boxed = domain == Some(true) || a.case == Case::Tunnel;
    let solid = a.dim == 3;
    let sphere = solid && a.case == Case::Cylinder && !a.boxed;
    let (default_mach, default_re, default_cells) = match a.case {
        Case::Cylinder if sphere => (0.0, 40.0, [10, 16, 0]),
        Case::Cylinder if solid => (0.0, 40.0, [32, 6, 4]),
        Case::Cylinder if a.boxed => (0.0, 40.0, [64, 10, 0]),
        Case::Cylinder => (0.0, 40.0, [80, 60, 0]),
        Case::Tunnel if solid => (0.0, 20.0, [32, 6, 12]),
        Case::Tunnel => (0.0, 20.0, [64, 10, 0]),
        Case::Cavity if solid => (0.0, 100.0, [20; 3]),
        Case::Cavity => (0.0, 100.0, [64, 64, 0]),
        Case::Channel => (0.0, 10.0, [8, 32, 2]),
        Case::Wedge if solid => (2.5, 1.0, [60, 40, 2]),
        Case::Wedge => (2.5, 1.0, [90, 60, 0]),
    };
    a.mach = mach.unwrap_or(default_mach);
    a.re = re.unwrap_or(default_re);
    let default_cells = match a.shape.is_quadratic() {
        true => default_cells.map(|n| n / 2),
        false => default_cells,
    };
    a.cells = match cells[..] {
        [] => default_cells,
        [nx, ny] if a.case == Case::Cavity => [nx, ny, nx],
        [nx, ny] => [nx, ny, default_cells[2]],
        [nx, ny, nz] if solid && !sphere => [nx, ny, nz],
        _ if solid && !sphere => return Err("--cells needs two or three numbers here".into()),
        _ => return Err("--cells needs two numbers here".into()),
    };
    if a.re <= 0.0 || a.index <= 0.0 || a.lambda <= 0.0 || a.dt == Some(0.0) {
        return Err("--re, --index, --time and --dt must be positive".into());
    }
    if matches!(a.case, Case::Channel | Case::Tunnel) && a.mach > 0.0 {
        return Err(format!("the {} is for a liquid, --mach 0", a.name));
    }
    if matches!(a.case, Case::Cylinder | Case::Tunnel) {
        let [around, away, _] = a.cells;
        let least = if sphere { 2 } else { 8 };
        if around < least || away < 2 {
            return Err(format!("the body needs at least {least}x2 cells"));
        }
        if a.boxed && !around.is_multiple_of(4) {
            return Err("the number of cells around the body must be a multiple of 4".into());
        }
    }
    if solid {
        a.name = match a.case {
            Case::Cylinder if sphere => "sphere".into(),
            Case::Cavity => "cube".into(),
            _ => format!("{}_3d", a.name),
        };
    }
    if a.case == Case::Wedge {
        if a.fluid != Fluid::Newtonian || re.is_some() {
            return Err("the wedge has no friction: --fluid and --re do not apply".into());
        }
        if oblique_shock(a.mach).is_none() {
            return Err(format!("at Mach {} the shock is detached", a.mach));
        }
    }
    if a.fluid == Fluid::Sutherland && a.mach == 0.0 {
        return Err("sutherland is a law for gases, give --mach".into());
    }
    Ok(a)
}

/// Exact oblique shock for the turning angle: its angle in radians and the pressure
/// ratio. `None` if the shock is detached.
fn oblique_shock(mach: f64) -> Option<(f64, f64)> {
    let turn = TURN.to_radians();
    let deflection = |b: f64| {
        let normal = (mach * b.sin()).powi(2);
        (2.0 / b.tan() * (normal - 1.0) / (mach * mach * (GAMMA + (2.0 * b).cos()) + 2.0)).atan()
    };
    // the weak shock is the first solution
    let steps = 100_000;
    let angle = |i: usize| i as f64 / steps as f64 * std::f64::consts::FRAC_PI_2;
    let first = (1..steps).find(|&i| deflection(angle(i)) >= turn)?;
    let normal = (mach * angle(first).sin()).powi(2);
    let jump = 1.0 + 2.0 * GAMMA / (GAMMA + 1.0) * (normal - 1.0);
    Some((angle(first), jump))
}

/// Pressure at the stagnation point relative to the stream, without friction: Bernoulli,
/// isentropic compression, or Rayleigh's formula behind a normal shock.
fn stagnation_pressure(mach: f64) -> f64 {
    let (g, m2) = (GAMMA, mach * mach);
    let isentropic = |m2: f64| (1.0 + 0.5 * (g - 1.0) * m2).powf(g / (g - 1.0));
    if mach == 0.0 {
        0.5
    } else if mach <= 1.0 {
        (isentropic(m2) - 1.0) / (g * m2)
    } else {
        let jump = 1.0 + 2.0 * g / (g + 1.0) * (m2 - 1.0);
        let behind = (1.0 + 0.5 * (g - 1.0) * m2) / (g * m2 - 0.5 * (g - 1.0));
        (jump * isentropic(behind) - 1.0) / (g * m2)
    }
}

/// Shear rate at the stress `s`, by bisection.
fn shear_rate(a: &Args, s: f64) -> f64 {
    let stress = |g: f64| match a.fluid {
        Fluid::Newtonian | Fluid::Sutherland => g / a.re,
        Fluid::PowerLaw => g.powf(a.index) / a.re,
        Fluid::Carreau => g * (1.0 + (a.lambda * g).powi(2)).powf(0.5 * (a.index - 1.0)) / a.re,
        Fluid::Bingham => (a.bingham + g) / a.re,
    };
    let (mut low, mut high) = (0.0, 1.0);
    while stress(high) < s {
        high *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (low + high);
        if stress(mid) < s {
            low = mid;
        } else {
            high = mid;
        }
    }
    low
}

/// Speed in the channel at the distance `y` from the middle, for the pressure
/// gradient `g`.
fn channel_speed(a: &Args, g: f64, y: f64) -> f64 {
    let n = 400;
    let h = (0.5 - y.abs()) / n as f64;
    (0..n)
        .map(|i| h * shear_rate(a, g * (y.abs() + (i as f64 + 0.5) * h)))
        .sum()
}

/// Rectangle around the cylinder: the ranges of x and y, and the depth in 3-D.
fn domain(a: &Args) -> ([f64; 2], [f64; 2], f64) {
    match (a.case, a.dim) {
        (Case::Tunnel, 2) => ([-2.0, 20.0], [-2.0, 2.1], 0.0),
        (Case::Tunnel, _) => ([-5.0, 20.0], [-2.0, 2.1], 4.1),
        _ => ([-8.0, 20.0], [-8.0, 8.0], 2.0),
    }
}

fn mesh(a: &Args) -> (Vec<f64>, Vec<u32>) {
    let [nx, ny, nz] = a.cells;
    if a.boxed {
        let (x, y, depth) = domain(a);
        let growth = if a.case == Case::Tunnel { 1.0 } else { 1.2 };
        let mesh = mesh_gen::CylinderInBox {
            radius: 0.5,
            half: 1.0,
            x,
            y,
            n_around: nx,
            n_radial: ny,
            growth: [1.04, growth],
        };
        return mesh.mesh(a.shape, nz, depth);
    }
    let size = match a.case {
        Case::Cylinder | Case::Tunnel => {
            // elements next to the body a third as long as they are wide
            let around = if a.dim == 3 { 4 * nx } else { nx };
            let first = std::f64::consts::PI / around as f64 / 3.0;
            let length = |g: f64| first * (0..ny).map(|j| g.powi(j as i32)).sum::<f64>();
            let (mut low, mut high) = (1.0, 1e3);
            for _ in 0..60 {
                let mid = 0.5 * (low + high);
                if length(mid) < FAR - 0.5 {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            let corners = match a.dim {
                3 => mesh_gen::shell_h8(nx, ny, [0.5, FAR], low),
                _ => mesh_gen::ring_q4(nx, ny, [0.5, FAR], low),
            };
            return mesh_gen::convert(a.shape, corners, mesh_gen::on_circles);
        }
        Case::Cavity => [1.0; 3],
        Case::Channel => [2.0, 1.0, nz as f64 / ny as f64],
        Case::Wedge => [1.5, 1.0, nz as f64 / ny as f64],
    };
    mesh_gen::box_mesh(a.shape, a.cells, size)
}

struct Output {
    dir: PathBuf,
    name: String,
    frame: usize,
}

impl Output {
    fn new(dir: PathBuf, name: &str) -> Result<Self> {
        let out = Self {
            dir,
            name: name.into(),
            frame: 0,
        };
        std::fs::create_dir_all(&out.dir).map_err(|e| out.error(e))?;
        // files of a longer earlier run would continue the series of this one
        for entry in std::fs::read_dir(&out.dir).map_err(|e| out.error(e))? {
            let path = entry.map_err(|e| out.error(e))?.path();
            let file = path.file_name().unwrap_or_default().to_string_lossy();
            let number =
                (file.strip_prefix(&format!("{name}_"))).and_then(|n| n.strip_suffix(".vtk"));
            if number.is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit())) {
                std::fs::remove_file(&path).map_err(|e| out.error(e))?;
            }
        }
        Ok(out)
    }
    fn error(&self, e: std::io::Error) -> Error {
        Error::Input(format!("{}: {e}", self.dir.display()))
    }
    fn vtk(&mut self, ns: &NavierStokes) -> Result<()> {
        let file = format!("{}_{:03}.vtk", self.name, self.frame);
        self.frame += 1;
        ns.write_vtk(self.dir.join(file))
    }
    fn csv(&self, header: &str, rows: &[Vec<f64>]) -> Result<()> {
        let path = self.dir.join(format!("{}.csv", self.name));
        let mut text = format!("{header}\n");
        for row in rows {
            let row: Vec<String> = row.iter().map(f64::to_string).collect();
            text += &(row.join(",") + "\n");
        }
        let mut f = std::fs::File::create(path).map_err(|e| self.error(e))?;
        f.write_all(text.as_bytes()).map_err(|e| self.error(e))
    }
}

fn steady(ns: &mut NavierStokes, dt: f64) -> Result<()> {
    let s = ns.steady(&SteadyOptions::new(dt))?;
    println!(
        "steady after {} time steps ({} repeated), {} Newton and {} GMRES iterations",
        s.steps, s.rejected, s.newton_iterations, s.linear_iterations
    );
    Ok(())
}

/// All components; those not in `u` are zero.
fn prescribe_velocity(ns: &mut NavierStokes, nodes: &[usize], u: [f64; 2]) -> Result<()> {
    let u = [u[0], u[1], 0.0];
    for (c, u) in u.into_iter().enumerate().take(ns.data().dim) {
        ns.prescribe(nodes, Unknown::Velocity(c), |_| u)?;
    }
    Ok(())
}

/// `a == b` for coordinates.
fn at(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

/// Largest coordinate in the direction z, 0 in 2-D.
fn depth(ns: &NavierStokes) -> f64 {
    let x = ns.data().coords();
    (x.data.chunks(ns.data().dim)).fold(0.0, |m: f64, x| m.max(x.get(2).map_or(0.0, |z| *z)))
}

/// In 3-D, no flow through the sides at the lowest and highest z, and no friction.
fn slip_sides(ns: &mut NavierStokes) -> Result<()> {
    if ns.data().dim == 3 {
        let end = depth(ns);
        let sides = ns.nodes_where(|x| at(x[2], 0.0) || at(x[2], end));
        ns.prescribe(&sides, Unknown::Velocity(2), |_| 0.0)?;
    }
    Ok(())
}

/// Nodes with the coordinates x and, in 3-D, z, and their y, ascending.
fn column(ns: &NavierStokes, x: f64, z: f64) -> Vec<(f64, usize)> {
    let coords = ns.data().coords();
    let on = |p: &[f64]| at(p[0], x) && p.get(2).is_none_or(|p| at(*p, z));
    let mut nodes: Vec<(f64, usize)> = (ns.nodes_where(on).into_iter())
        .map(|i| (coords.get(i, 1), i))
        .collect();
    nodes.sort_by(|a, b| a.0.total_cmp(&b.0));
    nodes
}

/// Around a cylinder or a sphere, in a round or rectangular domain or between walls.
fn cylinder(ns: &mut NavierStokes, a: &Args, out: &mut Output) -> Result<()> {
    let tunnel = a.case == Case::Tunnel;
    let ([left, right], [bottom, top], deep) = domain(a);
    // the axis of a cylinder has the direction z
    let axes = if a.boxed { 2 } else { a.dim };
    let radius = |x: &[f64]| x[..axes].iter().map(|x| x * x).sum::<f64>().sqrt();
    let body = ns.nodes_where(|x| at(radius(x), 0.5));
    // area seen from the front
    let front = match (a.boxed, a.dim) {
        (_, 2) => 1.0,
        (true, _) => deep,
        _ => std::f64::consts::FRAC_PI_4,
    };
    let (inflow, outflow) = if a.boxed {
        let inflow = ns.nodes_where(|x| at(x[0], left));
        (inflow, ns.nodes_where(|x| at(x[0], right)))
    } else {
        // at the sides the stream runs along the boundary; that must not be an outflow,
        // as fluid could enter there without a prescribed temperature
        let end = if a.mach > 1.0 { 0.0 } else { 0.5 * FAR };
        let far = |x: &[f64]| (radius(x) - FAR).abs() < 1e-6;
        let inflow = ns.nodes_where(|x| far(x) && x[0] < end);
        (inflow, ns.nodes_where(|x| far(x) && x[0] >= end))
    };
    let stream = |x: &[f64]| {
        let part = |x: f64, size: f64| 6.0 * x * (size - x) / (size * size);
        match tunnel {
            true => part(x[1] - bottom, top - bottom) * x.get(2).map_or(1.0, |z| part(*z, deep)),
            false => 1.0,
        }
    };
    // a small asymmetry starts the vortex street sooner
    ns.set_state(|x| FlowState {
        velocity: [
            stream(x),
            0.2 * (-(x[0] - 1.5).powi(2) - x[1..].iter().map(|x| x * x).sum::<f64>()).exp(),
            0.0,
        ],
        temperature: 1.0,
        ..Default::default()
    })?;
    if a.boxed {
        let sides = ns.nodes_where(|x| at(x[1], bottom) || at(x[1], top));
        ns.prescribe(&sides, Unknown::Velocity(1), |_| 0.0)?;
        slip_sides(ns)?;
    }
    prescribe_velocity(ns, &inflow, [1.0, 0.0])?;
    ns.prescribe(&inflow, Unknown::Velocity(0), stream)?;
    if tunnel {
        let walls = ns.nodes_where(|x| {
            let side = |z: &f64| at(*z, 0.0) || at(*z, deep);
            at(x[1], bottom) || at(x[1], top) || x.get(2).is_some_and(side)
        });
        prescribe_velocity(ns, &walls, [0.0; 2])?;
    }
    prescribe_velocity(ns, &body, [0.0; 2])?;
    ns.prescribe(&inflow, Unknown::Temperature, |_| 1.0)?;
    let p_nodes = if a.mach > 1.0 { &inflow } else { &outflow };
    ns.prescribe(p_nodes, Unknown::Pressure, |_| 0.0)?;

    let coefficients = |ns: &NavierStokes| ns.force(&body).map(|f| 2.0 * f / front);
    // the wake of a liquid becomes unsteady at Re = 47, that of a sphere at about 270
    let sphere = axes == 3;
    let critical = if sphere { 250.0 } else { 45.0 };
    if a.mach > 1.0 || a.re <= critical {
        steady(ns, a.dt.unwrap_or(0.05))?;
        out.vtk(ns)?;
        let c = coefficients(ns);
        println!("drag coefficient {:.4}, lift coefficient {:.4}", c[0], c[1]);
        if sphere && a.mach == 0.0 && a.fluid == Fluid::Newtonian {
            let fit = 24.0 / a.re * (1.0 + 0.15 * a.re.powf(0.687));
            println!("drag of a sphere after Schiller and Naumann {fit:.4}");
        }
        out.csv("t,cd,cl", &[vec![ns.time(), c[0], c[1]]])?;
    } else {
        ns.second_order = true;
        let dt = a.dt.unwrap_or(0.2);
        let steps = (a.end / dt).ceil() as usize;
        let mut history: Vec<Vec<f64>> = Vec::new();
        let every = (steps / 60).max(1);
        let mut divided = 0;
        println!("\n   step        t  Newton  shortened  GMRES        cd        cl");
        for i in 1..=steps {
            let (parts, s) = ns.advance(dt)?;
            let s = s.newton;
            divided += usize::from(parts > 1);
            let c = coefficients(ns);
            history.push(vec![ns.time(), c[0], c[1]]);
            if a.verbose || i % (4 * every) == 0 || i == steps {
                println!(
                    "{i:7} {:8.2}  {:6}  {:9}  {:5}  {:8.4}  {:8.4}",
                    ns.time(),
                    s.iterations,
                    s.backtracks,
                    s.linear_iterations,
                    c[0],
                    c[1]
                );
            }
            if i % every == 0 {
                out.vtk(ns)?;
            }
        }
        out.csv("t,cd,cl", &history)?;
        if divided > 0 {
            println!("{divided} steps were divided, because Newton's method failed");
        }
        // over the last periods: from one rising zero of the lift to another
        let last = &history[steps / 2..];
        let zeros: Vec<(usize, f64)> = (1..last.len())
            .filter(|&i| last[i - 1][2] < 0.0 && last[i][2] >= 0.0)
            .map(|i| {
                let (l, r) = (&last[i - 1], &last[i]);
                (i, r[0] - (r[0] - l[0]) * r[2] / (r[2] - l[2]))
            })
            .collect();
        let lift = last.iter().fold(0.0, |m: f64, h| m.max(h[2].abs()));
        println!();
        match zeros[..] {
            [first, .., end] if lift > 0.01 => {
                let whole = &last[first.0..end.0];
                let mean = whole.iter().map(|h| h[1]).sum::<f64>() / whole.len() as f64;
                let frequency = (zeros.len() - 1) as f64 / (end.1 - first.1);
                println!(
                    "vortex street: mean drag coefficient {mean:.3}, lift coefficient \
                     +-{lift:.3}, Strouhal number {frequency:.4}"
                );
            }
            _ => println!("no vortex street so far; a longer --end may show one"),
        }
    }
    // at the nodes in front of the body and behind it, if there are some
    let state = ns.state();
    let middle = depth(ns) / 2.0;
    let pressure = |x: f64| {
        let on = |p: &[f64]| {
            let z = p.get(2).copied().unwrap_or(0.0);
            at(p[0], x) && at(p[1], 0.0) && (sphere || at(z, middle))
        };
        ns.nodes_where(on).first().map(|i| state[*i].pressure)
    };
    if tunnel {
        if let (Some(front), Some(back)) = (pressure(-0.5), pressure(0.5)) {
            println!("pressure difference from front to back {:.4}", front - back);
        }
        if a.re == 20.0 && a.fluid == Fluid::Newtonian {
            let known = match a.dim {
                2 => "drag 5.5795, lift 0.0106, pressure difference 2.9380",
                _ => "drag 6.1853, lift 0.0094",
            };
            println!("benchmark: {known}");
        }
    } else if let Some(front) = pressure(-0.5) {
        println!(
            "pressure at the front {front:.4}, without friction {:.4}",
            stagnation_pressure(a.mach)
        );
    }
    if a.mach > 0.0 {
        let largest = ns.mach_number().iter().fold(0.0, |m: f64, v| m.max(*v));
        println!("largest Mach number {largest:.3}");
    }
    Ok(())
}

fn cavity(ns: &mut NavierStokes, a: &Args, out: &mut Output) -> Result<()> {
    ns.set_state(|_| FlowState {
        temperature: 1.0,
        ..Default::default()
    })?;
    let walls = ns.nodes_where(|x| x.iter().any(|&x| at(x, 0.0) || at(x, 1.0)));
    // without the edges, where fluid would leak
    let lid = ns.nodes_where(|x| {
        let edge = |x: f64| at(x, 0.0) || at(x, 1.0);
        at(x[1], 1.0) && !edge(x[0]) && !x.get(2).is_some_and(|z| edge(*z))
    });
    prescribe_velocity(ns, &walls, [0.0; 2])?;
    prescribe_velocity(ns, &lid, [1.0, 0.0])?;
    ns.prescribe(&walls, Unknown::Temperature, |_| 1.0)?;
    if a.mach == 0.0 {
        ns.prescribe(&[0], Unknown::Pressure, |_| 0.0)?;
    }
    steady(ns, a.dt.unwrap_or(0.2))?;
    out.vtk(ns)?;
    let [x, z] = [a.cells[0], a.cells[2]].map(|n| (n / 2) as f64 / n.max(1) as f64);
    let state = ns.state();
    let rows: Vec<Vec<f64>> = (column(ns, x, z).into_iter())
        .map(|(y, i)| vec![y, state[i].velocity[0], state[i].velocity[1]])
        .collect();
    out.csv("y,u,v", &rows)?;
    let lowest = rows.iter().min_by(|a, b| a[1].total_cmp(&b[1]));
    let lowest = lowest.expect("the mesh has nodes");
    println!(
        "on the vertical line at x = {x}{}: lowest u {:.4} at y = {:.3}",
        if a.dim == 3 {
            format!(", z = {z}")
        } else {
            String::new()
        },
        lowest[1],
        lowest[0]
    );
    println!("force on the lid {:.5}", ns.force(&lid)[0]);
    Ok(())
}

fn channel(ns: &mut NavierStokes, a: &Args, out: &mut Output) -> Result<()> {
    // the pressure gradient for which the largest speed is 1
    let (mut low, mut high) = (0.0, 1.0 / a.re);
    while channel_speed(a, high, 0.0) < 1.0 {
        high *= 2.0;
    }
    for _ in 0..40 {
        let mid = 0.5 * (low + high);
        if channel_speed(a, mid, 0.0) < 1.0 {
            low = mid;
        } else {
            high = mid;
        }
    }
    let gradient = high;
    ns.set_state(|_| FlowState {
        temperature: 1.0,
        ..Default::default()
    })?;
    let walls = ns.nodes_where(|x| at(x[1], 0.0) || at(x[1], 1.0));
    let inlet = ns.nodes_where(|x| at(x[0], 0.0));
    let outlet = ns.nodes_where(|x| at(x[0], 2.0));
    for ends in [&inlet, &outlet] {
        ns.prescribe(ends, Unknown::Velocity(1), |_| 0.0)?;
    }
    prescribe_velocity(ns, &walls, [0.0; 2])?;
    slip_sides(ns)?;
    ns.prescribe(&inlet, Unknown::Pressure, |_| 2.0 * gradient)?;
    ns.prescribe(&outlet, Unknown::Pressure, |_| 0.0)?;
    ns.prescribe(&inlet, Unknown::Temperature, |_| 1.0)?;
    steady(ns, a.dt.unwrap_or(0.5))?;
    out.vtk(ns)?;
    let middle = 2.0 * (a.cells[0] / 2) as f64 / a.cells[0] as f64;
    let state = ns.state();
    let rows: Vec<Vec<f64>> = (column(ns, middle, 0.0).into_iter())
        .map(|(y, i)| vec![y, state[i].velocity[0], channel_speed(a, gradient, y - 0.5)])
        .collect();
    out.csv("y,u,exact", &rows)?;
    println!("\n      y         u     exact");
    for r in rows.iter().step_by((rows.len() / 16).max(1)) {
        println!("{:7.4}  {:8.5}  {:8.5}", r[0], r[1], r[2]);
    }
    let error = (rows.iter()).fold(0.0, |m: f64, r| m.max((r[1] - r[2]).abs()));
    println!(
        "\nlargest error {:.2} % of the largest speed",
        100.0 * error
    );
    println!(
        "friction on the walls {:.5}, driving force {:.5}",
        ns.force(&walls)[0],
        2.0 * gradient * if a.dim == 3 { depth(ns) } else { 1.0 }
    );
    Ok(())
}

/// The mesh is parallel to the wall, and the stream comes in at an angle.
fn wedge(ns: &mut NavierStokes, a: &Args, out: &mut Output) -> Result<()> {
    let (sin, cos) = TURN.to_radians().sin_cos();
    let stream = [cos, -sin];
    ns.set_state(|_| FlowState {
        velocity: [stream[0], stream[1], 0.0],
        temperature: 1.0,
        ..Default::default()
    })?;
    let wall = ns.nodes_where(|x| at(x[1], 0.0));
    let inflow = ns.nodes_where(|x| at(x[0], 0.0) || at(x[1], 1.0));
    ns.prescribe(&wall, Unknown::Velocity(1), |_| 0.0)?;
    slip_sides(ns)?;
    prescribe_velocity(ns, &inflow, stream)?;
    ns.prescribe(&inflow, Unknown::Pressure, |_| 0.0)?;
    ns.prescribe(&inflow, Unknown::Temperature, |_| 1.0)?;
    steady(ns, a.dt.unwrap_or(0.05))?;
    out.vtk(ns)?;
    let (angle, jump) = oblique_shock(a.mach).expect("checked with the arguments");
    // a column of nodes that crosses the shock
    let x = 1.5 * (5 * a.cells[0] / 6) as f64 / a.cells[0] as f64;
    let state = ns.state();
    let reference = 1.0 / (GAMMA * a.mach * a.mach);
    let rows: Vec<Vec<f64>> = (column(ns, x, 0.0).into_iter())
        .map(|(y, i)| vec![y, 1.0 + state[i].pressure / reference])
        .collect();
    out.csv("y,p", &rows)?;
    let half = 0.5 * (1.0 + jump);
    let crossing = (rows.windows(2)).find(|r| r[0][1] >= half && r[1][1] < half);
    let Some([l, r]) = crossing else {
        println!("no shock at x = {x}");
        return Ok(());
    };
    let y = l[0] + (r[0] - l[0]) * (l[1] - half) / (l[1] - r[1]);
    let found = (y / x).atan().to_degrees();
    let behind = rows[rows.partition_point(|r| r[0] < 0.25 * y)][1];
    println!(
        "shock angle to the stream {:.2} degrees, exact {:.2}",
        found + TURN,
        angle.to_degrees()
    );
    println!("pressure ratio {behind:.4}, exact {jump:.4}");
    Ok(())
}

/// What the linear solver did, and where the time went.
fn print_solver(ns: &NavierStokes, seconds: f64) {
    let l = ns.linear_stats();
    let on_gpu = l.setups > 0;
    println!(
        "\nsolve     : {} GMRES with {}, {} linear systems, {} iterations ({:.1} per system)",
        if on_gpu { "GPU" } else { "CPU" },
        if on_gpu { "multigrid" } else { "block ILU" },
        l.solves,
        l.iterations,
        l.iterations as f64 / l.solves.max(1) as f64
    );
    let other = seconds - l.assembly_seconds - l.setup_seconds - l.iteration_seconds;
    println!(
        "            {seconds:.2} s: {} assemblies {:.2} s, solver setup {:.2} s, iterations \
         {:.2} s, other {:.2} s",
        l.assemblies,
        l.assembly_seconds,
        l.setup_seconds,
        l.iteration_seconds,
        other.max(0.0)
    );
    if on_gpu {
        println!(
            "            {} multigrid setups, {} systems left to the CPU",
            l.setups, l.fallbacks
        );
    }
    if let Some(reason) = &l.unavailable {
        println!("            multigrid not used any more: {reason}");
    }
    if let Some(fill) = ns.ilu_fill() {
        println!("            block ILU({fill}) on the CPU");
    }
    for line in l.hierarchy.lines() {
        println!("            {line}");
    }
}

/// Where the host and device memory goes.
fn print_memory(ns: &NavierStokes) {
    println!("\n================ memory footprint ================\n");
    let data = ns.data();
    let host = data.memory_report();
    let gpu = ns
        .assembler()
        .map(|a| (a.memory_report(), a.device_bytes()));
    let solver = ns.solver_memory();
    println!("{host}");
    if let Some((m, _)) = &gpu {
        println!("{m}");
    }
    println!("{solver}");
    if let Some(m) = ns.gpu_solver_memory() {
        println!("{m}");
    }

    let mut all = MemoryReport::new("Summary");
    let persistent = gpu.as_ref().map_or(0, |g| g.1);
    let total = |space| gpu.as_ref().map_or(0, |g| g.0.total(space));
    let solver_gpu = ns
        .gpu_solver_memory()
        .map_or(0, |m| m.total(MemSpace::Device));
    for (name, space, bytes) in [
        ("global data", MemSpace::Host, host.total(MemSpace::Host)),
        (
            "assembler (host side)",
            MemSpace::Host,
            total(MemSpace::Host),
        ),
        (
            "linear systems + solver",
            MemSpace::Host,
            solver.total(MemSpace::Host),
        ),
        ("persistent GPU buffers", MemSpace::Device, persistent),
        ("GPU solver buffers", MemSpace::Device, solver_gpu),
        (
            "transient staging (peak)",
            MemSpace::Device,
            total(MemSpace::Device) - persistent,
        ),
    ] {
        if bytes > 0 {
            all.add(name, space, bytes, "");
        }
    }
    print!("{all}");
    let per = |count: usize| {
        let host = fmt_bytes(all.total(MemSpace::Host) / count);
        match all.total(MemSpace::Device) {
            0 => format!("host {host}"),
            device => format!("host {host} | GPU {}", fmt_bytes(device / count)),
        }
    };
    println!(
        "  per element: {}    per dof: {}",
        per(data.num_elements()),
        per(data.num_dofs())
    );
    if let Some((rss, peak)) = process_rss() {
        let driver = if gpu.is_some() {
            "  (includes the GPU driver)"
        } else {
            ""
        };
        println!(
            "  process RSS: current {}, peak {}{driver}",
            fmt_bytes(rss),
            fmt_bytes(peak)
        );
    }
}

#[path = "common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "Fluid dynamics with the Navier-Stokes equations: liquids and gases, Newtonian or not, at low and high Mach numbers, all with the same element and solver.",
        "[--case <name>] [--domain box] [--dim 3] [--shape <name>] [--mach <M>]
         [--re <Re>] [--fluid <name>] [--index <n>] [--bingham <Bn>] [--time <lambda>]
         [--cells <nx> <ny> [<nz>]] [--end <t>] [--dt <step>] [--f32 | --f64] [--cpu]
         [--verbose] [--out <folder>]",
    ) {
        return Ok(());
    }
    let a = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let mu = if a.case == Case::Wedge {
        0.0
    } else {
        1.0 / a.re
    };

    let shape = a.shape;
    let mut plugins = PluginManager::new();
    let mut values = Vec::new();
    let mut add = |law: Box<dyn ViscosityLaw>, v: &[(&'static str, f64)]| {
        values.extend_from_slice(v);
        plugins.add(FlowPlugin::from_box(shape, law))?;
        Ok::<_, Error>(())
    };
    let law = match a.fluid {
        Fluid::Newtonian => {
            add(Box::new(Newtonian), &[("viscosity", mu)])?;
            "newtonian"
        }
        Fluid::Sutherland => {
            let s = 110.4 / 273.15;
            let v = [
                ("viscosity", mu),
                ("sutherland_reference", 1.0),
                ("sutherland_temperature", s),
            ];
            add(Box::new(Sutherland), &v)?;
            "sutherland"
        }
        Fluid::Carreau => {
            let v = [
                ("viscosity", mu),
                ("relaxation_time", a.lambda),
                ("flow_index", a.index),
            ];
            add(Box::new(CarreauYasuda), &v)?;
            "carreau"
        }
        Fluid::PowerLaw => {
            let v = [("consistency", mu), ("flow_index", a.index)];
            add(Box::new(HerschelBulkley), &v)?;
            "herschel_bulkley"
        }
        Fluid::Bingham => {
            let v = [
                ("consistency", mu),
                ("yield_stress", a.bingham * mu),
                ("regularization_rate", 1e-2),
            ];
            add(Box::new(HerschelBulkley), &v)?;
            "herschel_bulkley"
        }
    };
    let kernel = format!("{}_flow_{law}", shape.name());
    let (coords, conn) = mesh(&a);
    let mut data = GlobalData::new(a.dim, a.dim + 2, coords)?;
    data.add_block("fluid", shape.num_nodes(), &conn, &[&kernel])?;
    plugins.setup(&mut data)?;
    if a.mach > 0.0 {
        let rt = 1.0 / (GAMMA * a.mach * a.mach);
        values.extend([
            ("gas_constant", rt),
            ("heat_capacity", rt / (GAMMA - 1.0)),
            ("reference_pressure", rt),
            ("prandtl_number", 0.72),
        ]);
    }
    for (name, v) in values {
        data.field_mut(name)?.fill(v);
    }

    let (ctx, precision) = precision::device(a.cpu, precision::Default::F32)?;
    match &ctx {
        Some(ctx) => println!("device    : {}  [{precision:?}]", ctx.describe()),
        None => println!("device    : CPU  [F64]"),
    }
    host::print(10);
    println!(
        "model     : {} at Mach {}{}, {kernel}, {} elems, {} dofs",
        a.name,
        a.mach,
        match a.case {
            Case::Wedge => String::new(),
            _ => format!(", Reynolds number {}", a.re),
        },
        data.num_elements(),
        data.num_dofs()
    );
    let mut out = Output::new(a.out.clone(), &a.name)?;
    let mut ns = NavierStokes::new(data, plugins, ctx.as_ref().map(|c| (c, precision)))?;
    let timer = Instant::now();
    match a.case {
        Case::Cylinder | Case::Tunnel => cylinder(&mut ns, &a, &mut out)?,
        Case::Cavity => cavity(&mut ns, &a, &mut out)?,
        Case::Channel => channel(&mut ns, &a, &mut out)?,
        Case::Wedge => wedge(&mut ns, &a, &mut out)?,
    }
    let seconds = timer.elapsed().as_secs_f64();
    print_solver(&ns, seconds);
    println!("results   : {}", out.dir.display());
    print_memory(&ns);
    Ok(())
}
