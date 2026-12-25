//! Fluid dynamics with the Navier-Stokes equations: liquids and gases, Newtonian or
//! not, at low and high Mach numbers, all with the same element and solver.
//!
//! Run: `cargo run --release --example navier_stokes [--case <name>] [--dim 3]
//! [--mach <M>] [--re <Re>] [--fluid <name>] [--index <n>] [--bingham <Bn>]
//! [--time <lambda>] [nx ny] [--end <t>] [--dt <step>] [--f64] [--cpu] [--verbose]`
//!
//! | `--case` | flow | compared with | cells |
//! |---|---|---|---|
//! | `cylinder` (default) | around a cylinder: vortex street, bow shock | stagnation pressure | 80x60, around and away from it |
//! | `cavity` | driven by a sliding lid | – | 64x64 |
//! | `channel` | between plates, driven by pressure | exact profile, any fluid | 8x32 |
//! | `wedge` | supersonic, turned by 15 degrees, no friction | exact oblique shock | 90x60 |
//!
//! With `--dim 3` the cylinder becomes a sphere, by default with 6x10x10 cells around
//! it and 16 away from it (`nx ny` are the 10 and the 16), and the cavity a cube of
//! 20x20x20 cells. The others are 2-D.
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
//! -- --re 500 --mach 3 --fluid power-law          the same in a shear thinning gas
//! -- --re 40 --fluid carreau --index 0.4          shear thinning reduces the drag
//! -- --case channel --fluid bingham --bingham 4   a plug that moves like a solid
//! -- --case cavity --re 1000
//! -- --dim 3 --re 100                             sphere, drag about 1.09
//! -- --dim 3 --re 100 --mach 2                    bow shock of a sphere
//! -- --dim 3 --case cavity --re 400
//! -- --case wedge --mach 4
//! ```
//!
//! # Units
//!
//! The density and temperature of the stream, its speed (or that of the lid, or the
//! largest one in the channel) and the size of the body or domain are 1. So the viscosity is `1 / Re`, the sound speed
//! `1 / M`, and the forces on the cylinder are `Cd / 2` and `Cl / 2`. `p` is relative
//! to the stream.
//!
//! # Output
//!
//! `target/navier_stokes/<case>_*.vtk` with pressure, velocity, temperature, density,
//! Mach number, shear rate and viscosity; ParaView opens the files as a series.
//! `<case>.csv` has the forces over time, or the profile of the channel. Results of
//! an earlier run of the same case are replaced.
//!
//! The GPU assembles and solves the linear systems; without one, or with `--cpu`, the
//! CPU does both, with another solver.

use prisma::elements::{FlowPlugin, Shape};
use prisma::flow::*;
use prisma::gpu::{GpuContext, Precision};
use prisma::materials::{CarreauYasuda, HerschelBulkley, Newtonian, Sutherland, ViscosityLaw};
use prisma::*;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const GAMMA: f64 = 1.4;
/// Outer radius of the mesh around the cylinder, in diameters.
const FAR: f64 = 20.0;
const TURN: f64 = 15.0;

#[derive(Clone, Copy, PartialEq)]
enum Case {
    Cylinder,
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
    dim: usize,
    name: String,
    fluid: Fluid,
    mach: f64,
    re: f64,
    index: f64,
    bingham: f64,
    lambda: f64,
    cells: [usize; 2],
    end: f64,
    dt: Option<f64>,
    f64: bool,
    cpu: bool,
    verbose: bool,
}

fn parse_args() -> std::result::Result<Args, String> {
    let mut a = Args {
        case: Case::Cylinder,
        dim: 2,
        name: "cylinder".into(),
        fluid: Fluid::Newtonian,
        mach: 0.0,
        re: 40.0,
        index: 0.5,
        bingham: 1.0,
        lambda: 1.0,
        cells: [0; 2],
        end: 120.0,
        dt: None,
        f64: false,
        cpu: false,
        verbose: false,
    };
    let (mut cells, mut mach, mut re) = (Vec::new(), None, None);
    let mut args = std::env::args().skip(1);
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
                a.dim = match value()?.as_str() {
                    "2" => 2,
                    "3" => 3,
                    s => return Err(format!("--dim {s}: must be 2 or 3")),
                }
            }
            "--mach" => mach = Some(number(value()?)?),
            "--re" => re = Some(number(value()?)?),
            "--index" => a.index = number(value()?)?,
            "--bingham" => a.bingham = number(value()?)?,
            "--time" => a.lambda = number(value()?)?,
            "--end" => a.end = number(value()?)?,
            "--dt" => a.dt = Some(number(value()?)?),
            "--f64" => a.f64 = true,
            "--cpu" => a.cpu = true,
            "--verbose" => a.verbose = true,
            _ => match arg.parse() {
                Ok(n) if n > 0 => cells.push(n),
                _ => return Err(format!("unknown argument {arg}")),
            },
        }
    }
    if a.dim == 3 && !matches!(a.case, Case::Cylinder | Case::Cavity) {
        return Err("--dim 3 is for the cases cylinder and cavity".into());
    }
    let (default_mach, default_re, default_cells) = match a.case {
        Case::Cylinder if a.dim == 3 => (0.0, 40.0, [10, 16]),
        Case::Cylinder => (0.0, 40.0, [80, 60]),
        Case::Cavity if a.dim == 3 => (0.0, 100.0, [20, 20]),
        Case::Cavity => (0.0, 100.0, [64, 64]),
        Case::Channel => (0.0, 10.0, [8, 32]),
        Case::Wedge => (2.5, 1.0, [90, 60]),
    };
    a.mach = mach.unwrap_or(default_mach);
    a.re = re.unwrap_or(default_re);
    a.cells = match cells[..] {
        [] => default_cells,
        [nx, ny] => [nx, ny],
        _ => return Err("give two numbers of cells".into()),
    };
    if a.re <= 0.0 || a.index <= 0.0 || a.lambda <= 0.0 || a.dt == Some(0.0) {
        return Err("--re, --index, --time and --dt must be positive".into());
    }
    if a.case == Case::Channel && a.mach > 0.0 {
        return Err("the exact profile of the channel is for a liquid, --mach 0".into());
    }
    let least = if a.dim == 3 { 2 } else { 8 };
    if a.case == Case::Cylinder && (a.cells[0] < least || a.cells[1] < 4) {
        return Err(format!("the body needs at least {least}x4 cells"));
    }
    if a.dim == 3 && a.case == Case::Cylinder {
        a.name = "sphere".into();
    }
    if a.dim == 3 && a.case == Case::Cavity {
        a.name = "cube".into();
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

fn mesh(a: &Args) -> (Vec<f64>, Vec<u32>) {
    let [nx, ny] = a.cells;
    let size = match a.case {
        Case::Cylinder => {
            // elements next to the body a third as long as they are wide
            let around = if a.dim == 3 { 4 * nx } else { nx };
            let first = std::f64::consts::PI / around as f64 / 3.0;
            let length = |g: f64| first * (0..ny).map(|j| g.powi(j as i32)).sum::<f64>();
            let (mut low, mut high) = (1.0, 3.0);
            for _ in 0..60 {
                let mid = 0.5 * (low + high);
                if length(mid) < FAR - 0.5 {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            return match a.dim {
                3 => mesh_gen::shell_h8(nx, ny, [0.5, FAR], low),
                _ => mesh_gen::ring_q4(nx, ny, [0.5, FAR], low),
            };
        }
        Case::Cavity if a.dim == 3 => {
            return mesh_gen::box_mesh(Shape::H8, [nx, ny, nx], [1.0; 3]);
        }
        Case::Cavity => [1.0, 1.0, 0.0],
        Case::Channel => [2.0, 1.0, 0.0],
        Case::Wedge => [1.5, 1.0, 0.0],
    };
    mesh_gen::box_mesh(Shape::Q4, [nx, ny, 0], size)
}

struct Output {
    dir: PathBuf,
    name: String,
    frame: usize,
}

impl Output {
    fn new(name: &str) -> Result<Self> {
        let dir = Path::new("target/navier_stokes").to_path_buf();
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
            if file.starts_with(&format!("{name}_")) && file.ends_with(".vtk") {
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

/// Or a sphere.
fn cylinder(ns: &mut NavierStokes, a: &Args, out: &mut Output) -> Result<()> {
    // nodes on the body, and its area seen from the front
    let (n, front) = match a.dim {
        3 => (6 * a.cells[0].pow(2) + 2, std::f64::consts::FRAC_PI_4),
        _ => (a.cells[0], 1.0),
    };
    let body: Vec<usize> = (0..n).collect();
    let far = a.cells[1] * n..(a.cells[1] + 1) * n;
    let x = |i: usize| ns.data().coords().get(i, 0);
    // at the sides the stream runs along the boundary; that must not be an outflow,
    // as fluid could enter there without a prescribed temperature
    let end = if a.mach > 1.0 { 0.0 } else { 0.5 * FAR };
    let (inflow, outflow): (Vec<usize>, Vec<usize>) = far.partition(|&i| x(i) < end);
    // a small asymmetry starts the vortex street sooner
    ns.set_state(|x| FlowState {
        velocity: [
            1.0,
            0.2 * (-(x[0] - 1.5).powi(2) - x[1..].iter().map(|x| x * x).sum::<f64>()).exp(),
            0.0,
        ],
        temperature: 1.0,
        ..Default::default()
    })?;
    prescribe_velocity(ns, &body, [0.0; 2])?;
    prescribe_velocity(ns, &inflow, [1.0, 0.0])?;
    ns.prescribe(&inflow, Unknown::Temperature, |_| 1.0)?;
    let p_nodes = if a.mach > 1.0 { &inflow } else { &outflow };
    ns.prescribe(p_nodes, Unknown::Pressure, |_| 0.0)?;

    let coefficients = |ns: &NavierStokes| ns.force(&body).map(|f| 2.0 * f / front);
    // the wake of a liquid becomes unsteady at Re = 47, that of a sphere at about 270
    let critical = if a.dim == 3 { 250.0 } else { 45.0 };
    if a.mach > 1.0 || a.re <= critical {
        steady(ns, a.dt.unwrap_or(0.05))?;
        out.vtk(ns)?;
        let c = coefficients(ns);
        println!("drag coefficient {:.4}, lift coefficient {:.4}", c[0], c[1]);
        if a.dim == 3 && a.mach == 0.0 && a.fluid == Fluid::Newtonian {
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
        println!("\n   step        t  Newton  GMRES        cd        cl");
        for i in 1..=steps {
            let s = ns.step(dt)?.newton;
            let c = coefficients(ns);
            history.push(vec![ns.time(), c[0], c[1]]);
            if a.verbose || i % (4 * every) == 0 || i == steps {
                println!(
                    "{i:7} {:8.2}  {:6}  {:5}  {:8.4}  {:8.4}",
                    ns.time(),
                    s.iterations,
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
    // the node that faces the stream, if there is one
    let ahead = |x: &[f64]| x[0] < 0.0 && x[1..].iter().all(|x| x.abs() < 1e-9);
    if let Some(i) = ns.nodes_where(ahead).into_iter().find(|i| *i < n) {
        println!(
            "pressure at the front {:.4}, without friction {:.4}",
            ns.state()[i].pressure,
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
    let walls = ns.nodes_where(|x| x.iter().any(|&x| x == 0.0 || x == 1.0));
    // without the edges, where fluid would leak
    let lid = ns.nodes_where(|x| {
        let edge = |x: f64| x == 0.0 || x == 1.0;
        x[1] == 1.0 && !edge(x[0]) && !x.get(2).is_some_and(|z| edge(*z))
    });
    prescribe_velocity(ns, &walls, [0.0; 2])?;
    prescribe_velocity(ns, &lid, [1.0, 0.0])?;
    ns.prescribe(&walls, Unknown::Temperature, |_| 1.0)?;
    if a.mach == 0.0 {
        ns.prescribe(&[0], Unknown::Pressure, |_| 0.0)?;
    }
    steady(ns, a.dt.unwrap_or(0.2))?;
    out.vtk(ns)?;
    let [nx, ny] = a.cells;
    let state = ns.state();
    let rows: Vec<Vec<f64>> = (0..=ny)
        .map(|j| {
            let plane = if a.dim == 3 {
                nx / 2 * (nx + 1) * (ny + 1)
            } else {
                0
            };
            let s = state[plane + nx / 2 + (nx + 1) * j];
            vec![j as f64 / ny as f64, s.velocity[0], s.velocity[1]]
        })
        .collect();
    out.csv("y,u,v", &rows)?;
    let lowest = rows.iter().min_by(|a, b| a[1].total_cmp(&b[1]));
    let lowest = lowest.expect("the mesh has nodes");
    println!(
        "on the vertical line at {} = {}: lowest u {:.4} at y = {:.3}",
        if a.dim == 3 { "x = z" } else { "x" },
        (nx / 2) as f64 / nx as f64,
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
    let walls = ns.nodes_where(|x| x[1] == 0.0 || x[1] == 1.0);
    let inlet = ns.nodes_where(|x| x[0] == 0.0);
    let outlet = ns.nodes_where(|x| x[0] == 2.0);
    for ends in [&inlet, &outlet] {
        ns.prescribe(ends, Unknown::Velocity(1), |_| 0.0)?;
    }
    prescribe_velocity(ns, &walls, [0.0; 2])?;
    ns.prescribe(&inlet, Unknown::Pressure, |_| 2.0 * gradient)?;
    ns.prescribe(&outlet, Unknown::Pressure, |_| 0.0)?;
    ns.prescribe(&inlet, Unknown::Temperature, |_| 1.0)?;
    steady(ns, a.dt.unwrap_or(0.5))?;
    out.vtk(ns)?;
    let [nx, ny] = a.cells;
    let state = ns.state();
    let rows: Vec<Vec<f64>> = (0..=ny)
        .map(|j| {
            let y = j as f64 / ny as f64;
            let u = state[nx / 2 + (nx + 1) * j].velocity[0];
            vec![y, u, channel_speed(a, gradient, y - 0.5)]
        })
        .collect();
    out.csv("y,u,exact", &rows)?;
    println!("\n      y         u     exact");
    for r in rows.iter().step_by((ny / 16).max(1)) {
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
        2.0 * gradient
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
    let wall = ns.nodes_where(|x| x[1] == 0.0);
    let inflow = ns.nodes_where(|x| x[0] == 0.0 || x[1] == 1.0);
    ns.prescribe(&wall, Unknown::Velocity(1), |_| 0.0)?;
    prescribe_velocity(ns, &inflow, stream)?;
    ns.prescribe(&inflow, Unknown::Pressure, |_| 0.0)?;
    ns.prescribe(&inflow, Unknown::Temperature, |_| 1.0)?;
    steady(ns, a.dt.unwrap_or(0.05))?;
    out.vtk(ns)?;
    let (angle, jump) = oblique_shock(a.mach).expect("checked with the arguments");
    let [nx, ny] = a.cells;
    let i = 5 * nx / 6; // a column of nodes that crosses the shock
    let state = ns.state();
    let reference = 1.0 / (GAMMA * a.mach * a.mach);
    let rows: Vec<Vec<f64>> = (0..=ny)
        .map(|j| {
            let p = 1.0 + state[i + (nx + 1) * j].pressure / reference;
            vec![j as f64 / ny as f64, p]
        })
        .collect();
    out.csv("y,p", &rows)?;
    let half = 0.5 * (1.0 + jump);
    let crossing = (rows.windows(2)).find(|r| r[0][1] >= half && r[1][1] < half);
    let Some([l, r]) = crossing else {
        println!("no shock at x = {}", 1.5 * i as f64 / nx as f64);
        return Ok(());
    };
    let y = l[0] + (r[0] - l[0]) * (l[1] - half) / (l[1] - r[1]);
    let found = (y / (1.5 * i as f64 / nx as f64)).atan().to_degrees();
    let behind = rows[(0.25 * y * ny as f64) as usize][1];
    println!(
        "shock angle to the stream {:.2} degrees, exact {:.2}",
        found + TURN,
        angle.to_degrees()
    );
    println!("pressure ratio {behind:.4}, exact {jump:.4}");
    Ok(())
}

fn main() -> Result<()> {
    let a = parse_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let mu = if a.case == Case::Wedge {
        0.0
    } else {
        1.0 / a.re
    };

    let shape = if a.dim == 3 { Shape::H8 } else { Shape::Q4 };
    let mut plugins = PluginManager::new();
    let mut values = Vec::new();
    let mut add = |law: Box<dyn ViscosityLaw>, v: &[(&'static str, f64)]| {
        values.extend_from_slice(v);
        plugins.add(FlowPlugin::from_box(shape, law)?)?;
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

    let ctx = match a.cpu {
        true => None,
        false => GpuContext::new()
            .inspect_err(|e| println!("warning   : {e}; using the CPU"))
            .ok(),
    };
    let precision = match a.f64 {
        true => Precision::F64,
        false => Precision::F32,
    };
    match &ctx {
        Some(ctx) => println!("device    : {}  [{precision:?}]", ctx.describe()),
        None => println!("device    : CPU  [F64]"),
    }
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
    let mut out = Output::new(&a.name)?;
    let mut ns = NavierStokes::new(data, plugins, ctx.as_ref().map(|c| (c, precision)))?;
    let timer = Instant::now();
    match a.case {
        Case::Cylinder => cylinder(&mut ns, &a, &mut out)?,
        Case::Cavity => cavity(&mut ns, &a, &mut out)?,
        Case::Channel => channel(&mut ns, &a, &mut out)?,
        Case::Wedge => wedge(&mut ns, &a, &mut out)?,
    }
    let l = ns.linear_stats();
    if let Some(reason) = &l.unavailable {
        println!("multigrid not available: {reason}");
    }
    match l.setups {
        0 => println!(
            "linear solver: GMRES with ILU on the CPU, {} systems",
            l.solves
        ),
        _ => println!(
            "linear solver: GMRES with multigrid on the GPU, levels of {:?} nodes; {} systems, \
             {:.1} iterations each, {} setups, {} left to the CPU",
            l.levels,
            l.solves,
            l.iterations as f64 / l.solves as f64,
            l.setups,
            l.fallbacks
        ),
    }
    println!(
        "{:.1} s; results in {}",
        timer.elapsed().as_secs_f64(),
        out.dir.display()
    );
    Ok(())
}
