//! A clamped beam that bends under its own weight or under a load at its tip, in small or
//! finite strain, assembled on the GPU. With `--dynamics` it swings under the load.
//!
//! # Load
//!
//! * `--load weight` (default): steel under its own weight. It deflects by only 1/2000 of
//!   its length, so all strain measures agree. A *user-defined plugin* (`BodyForcePlugin`)
//!   applies the weight. Without touching the core library, it
//!     * adds a global field `gravity` and an elemental field `density`,
//!     * contributes a second assembly kernel on the same element block, and
//!     * fills tables with the shape functions, so that one kernel serves all shapes.
//! * `--load tip`: a soft beam under a dead load at the tip of `P L^2 / (E I) = 10`, spread
//!   evenly over the end face. It bends by 0.8 of its length. In small strain, which knows
//!   no large rotation, it would be 3.3.
//!
//! # Kinematics
//!
//! * `--small-strain` (default): linear elasticity, so a single linear solve is exact.
//! * `--updated-lagrangian`: finite strain with the neo-Hookean material.
//! * `--total-lagrangian`: the same model with the same results, but the output `stress` is
//!   the second Piola-Kirchhoff stress, so `von_mises` is left out.
//!
//! `--bbar` with small strain, `--fbar` with finite strain: all points of an `h8` or `q4` get
//! the average volume change of the element, which cures locking near incompressibility.
//!
//! The result is compared with beam theory: Euler-Bernoulli, which is linear, and in finite
//! strain the elastica, the exact solution for an inextensible beam without shear. This beam
//! also stretches and shears, so under the full tip load it deflects 1 to 2 % further.
//!
//! # Load steps in finite strain
//!
//! `prisma::statics` solves the nonlinear problem: load steps that grow while Newton's
//! method converges fast, and a line search in steps where full Newton steps fail (inverted
//! element, indefinite `K`, no convergence). If that fails too, the load step is halved.
//! `--no-line-search` always halves it.
//!
//! Every run ends at the full load. With `--load tip` it is reached in about ten load steps,
//! starting at 0.25. `--one-step` tries the full load in the first step, from the straight
//! beam, which succeeds thanks to the line search. Should that step fail, as it does with
//! `--no-line-search`, it is halved like any other. The weight is always a single step.
//!
//! Load steps with line search also list their Newton iterations: the length of the step
//! taken (1 is a full Newton step), the CG iterations, the norm of the residual and the tip
//! displacement afterwards. Only the last of these states is in equilibrium with the load.
//!
//! # Dynamics
//!
//! `--dynamics` solves the equation of motion with either load and any kinematics.
//!
//! **Initial condition.** At `t = 0` the beam is at rest in its undeformed, straight shape:
//! displacement and velocity are zero. The acceleration follows from the load at that time.
//!
//! **Load over time**, `--load-history <step | ramp>`:
//!
//! * `step`, the default for `--load weight`: all of the load acts from `t = 0` and stays, as
//!   if supports below the beam were taken away at once. Every free node starts with the
//!   acceleration of gravity, and the tip swings between zero and about twice the static
//!   deflection.
//! * `ramp`, the default for `--load tip`: the load grows from zero in proportion to time and is
//!   complete at the end, `--t`. The acceleration is zero at the start. The beam follows the
//!   load and swings about the static deflection of the current load, the less the slower
//!   the load grows.
//!
//! * `--newmark` (default): Newmark's method, implicit, with `--beta` and `--gamma`.
//!   `--gamma` is 0.5 by default, without damping; up to 1 it damps the swinging, at the cost
//!   of accuracy. `--beta` is `(gamma + 1/2)^2 / 4` by default, which is 0.25 (average
//!   acceleration) for `--gamma 0.5`. It is stable for any step if `beta >= gamma / 2`.
//! * `--explicit`: central difference. The stability limit gives very small steps.
//! * `--t`: end of the time in s, by default two periods of the first bending mode.
//! * `--dt`: first and largest time step, by default 1/100 of this period. Steps are cut back
//!   where Newton's method fails or, with `--explicit`, to the stability limit.
//!
//! The mass is lumped at the nodes, and the weight acts there as mass times gravity.
//! Small deflections are compared with the exact solution of Euler-Bernoulli beam theory for
//! this load, a sum over the modes; those in finite strain under `--load tip` only with the
//! static solution. Linear systems are always solved with SA-AMG-PCG on the CPU. The default
//! mesh is coarser than in statics, 40 x 4 x 4 cells or 10 x 1 x 1 quadratic ones. The
//! quadratic ones are more accurate and faster: use `--shape h20`.
//!
//! * `--vtk`: a file for every step, `step_000.vtk` (the start) and so on, with displacement,
//!   velocity, acceleration, load and stress. Open `steps.vtk.series` in ParaView, which knows
//!   the times. With `--explicit` about 100 files at equal distances in time.
//! * `--vtk-every <n>`: the same, only for every n-th step and the last one.
//!
//! Also writes `cantilever.csv` with the tip over time, which
//! `python3 scripts/plot/cantilever.py` plots for both methods.
//!
//! # Linear solver
//!
//! CG with SA-AMG, or with `--jacobi` the point-Jacobi preconditioner. `--cpu-solve` runs it
//! on the CPU, the default in small strain, and `--gpu-solve` on the GPU, the default in
//! finite strain. The AMG setup is always on the CPU; the iteration runs on the device in
//! the assembly precision, `--f32` (default) or `--f64`, with f64 iterative refinement in f32
//! mode.
//!
//! `--matrix-free` solves on the GPU without `K`: products with `K` are computed element by
//! element, and the finest level of the multigrid has no matrix. It needs a fraction of the
//! memory, with as many iterations. Use it with `--f64`, because there is no refinement.
//!
//! # Running
//!
//! `cargo run --release --example cantilever -- [--cells <nx> <ny> <nz>] [--load <weight | tip>] [--small-strain | --updated-lagrangian | --total-lagrangian] [--bbar | --fbar] [--shape <name>] [--f32 | --f64] [--jacobi] [--cpu-solve | --gpu-solve | --matrix-free] [--no-line-search] [--one-step] [--out <folder>] [--e <file>]`
//!
//! `cargo run --release --example cantilever -- --dynamics [--newmark [--beta <b>] [--gamma <g>] | --explicit] [--load-history <step | ramp>] [--t <s>] [--dt <s>] [--vtk | --vtk-every <n>] [...]`
//!
//! `--shape` is `h8` (default), `h20`, `h27`, `t4`, `t10`, `t10m`, `w6`, `w15` (wedges), `p5`,
//! `p13` (pyramids), or in plane strain `t3`, `t6`, `t6m`, `q4`, `q8`, `q9`; `h8r`, `h20r`,
//! `h27r`, `t10r`, `q8r` and `q9r` use reduced integration. `--cells` are those along the
//! length, width and height; a cell has six tetrahedra or pyramids, or two wedges or triangles,
//! and 2-D ignores `ny`. `t3`, `t4`, `w6` and `p5` are too stiff in bending. `t6m` and `t10m` are
//! the modified elements for contact (`Solid::modified`); `t10m` is a little too soft in
//! bending. Writes `cantilever.vtk` to `output/cantilever` or the folder of `--out`.
//!
//! `--e <file>` only exports the model as an Abaqus input file, which `prisma --i <file>` runs.
//! `--total-lagrangian` gives the same file as `--updated-lagrangian`. In dynamics the weight is
//! exported as the forces at the nodes that the example uses, and `--beta` and `--gamma` cannot
//! be exported.

#[path = "common/amg_pcg.rs"]
mod amg_pcg;
#[path = "common/export.rs"]
mod export;
#[path = "common/host.rs"]
mod host;
#[path = "common/lagrangian.rs"]
mod lagrangian;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/output.rs"]
mod output;
#[path = "common/precision.rs"]
mod precision;
#[path = "common/series.rs"]
mod series;

use amg_pcg::Solver;
use lagrangian::Strain;
use prisma::dynamics::{Dynamics, DynamicsMethod, DynamicsOptions, LoadHistory, Newmark};
use prisma::elements::{Integration, Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, GpuMatrixFree, Precision};
use prisma::materials::{LinearElastic, NeoHookean};
use prisma::memory::{MemSpace, MemoryReport, fmt_bytes, process_rss};
use prisma::model::{ElementType, Gravity, Increments, Law, Material, Step, StepProcedure};
use prisma::newton::NewtonOptions;
use prisma::statics::{LineSearch, Statics, StaticsOptions};
use prisma::*;
use series::Series;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const LEN: f64 = 10.0;
const WIDTH: f64 = 1.0;
const HEIGHT: f64 = 1.0;
const POISSON: f64 = 0.3;
const DENSITY: f64 = 7850.0;
const GRAVITY: f64 = 9.81;
/// First load step in finite strain, as `P L^2 / (E I)`; later ones adapt.
const FIRST_STEP: f64 = 0.25;
/// Iterations without line search.
const MAX_NEWTON: usize = 12;

// ----------------------------------------------------------- command line ---
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Load {
    Weight,
    Tip,
}

impl Load {
    fn young(self) -> f64 {
        match self {
            Self::Weight => 210e9,
            Self::Tip => 1e6,
        }
    }
    /// The whole load for a beam with this `E I / L^2`.
    fn force(self, bending: f64) -> f64 {
        match self {
            Self::Weight => DENSITY * GRAVITY * LEN * WIDTH * HEIGHT,
            Self::Tip => 10.0 * bending,
        }
    }
    /// The load `P` at the distance `s L` from the clamp and beyond.
    fn beyond(self, s: f64) -> f64 {
        match self {
            Self::Weight => 1.0 - s,
            Self::Tip => 1.0,
        }
    }
    /// Euler-Bernoulli: deflection of the tip over `L` for `P L^2 / (E I) = 1`.
    fn deflection(self) -> f64 {
        match self {
            Self::Weight => 1.0 / 8.0,
            Self::Tip => 1.0 / 3.0,
        }
    }
    fn cells(self) -> [usize; 3] {
        match self {
            Self::Weight => [80, 6, 6],
            Self::Tip => [80, 4, 4],
        }
    }
}

struct Args {
    load: Load,
    strain: Strain,
    element: Element,
    cells: [usize; 3],
    precision: Precision,
    gpu_solve: bool,
    jacobi: bool,
    matrix_free: bool,
    line_search: bool,
    one_step: bool,
    dynamics: Option<TimeStepping>,
}

/// The options of `--dynamics`.
#[derive(Clone, Copy, Debug)]
struct TimeStepping {
    method: DynamicsMethod,
    newmark: Newmark,
    /// `--t` and `--dt`, if given
    end: Option<f64>,
    dt: Option<f64>,
    vtk: Option<Frames>,
    /// `--load-history`, if given
    history: Option<LoadHistory>,
}

/// Which steps get a VTK file.
#[derive(Clone, Copy, Debug)]
enum Frames {
    /// Every n-th step
    Steps(usize),
    /// So many files at equal distances in time
    Count(usize),
}

impl TimeStepping {
    const FLAGS: [&'static str; 3] = ["--newmark", "--explicit", "--vtk"];
    const VALUES: [&'static str; 5] = ["--beta", "--gamma", "--t", "--dt", "--vtk-every"];

    /// From the options given, with their values.
    fn new(given: &[(String, f64)]) -> Result<Self> {
        let bad = |m: &str| Err(Error::Input(m.into()));
        let value = |name: &str| given.iter().rev().find(|g| g.0 == name).map(|g| g.1);
        let explicit = value("--explicit").is_some();
        if explicit && value("--newmark").is_some() {
            return bad("choose one of --newmark and --explicit");
        }
        let (beta, gamma) = (value("--beta"), value("--gamma"));
        if explicit && (beta.is_some() || gamma.is_some()) {
            return bad("--beta and --gamma are for --newmark, not --explicit");
        }
        let mut newmark = Newmark::damped(gamma.unwrap_or(0.5));
        newmark.beta = beta.unwrap_or(newmark.beta);
        newmark.check()?;
        let (end, dt) = (value("--t"), value("--dt"));
        if [end, dt].iter().flatten().any(|t| *t <= 0.0) {
            return bad("--t and --dt need a positive number");
        }
        let vtk = match value("--vtk-every") {
            Some(n) if n >= 1.0 && n.fract() == 0.0 => Some(Frames::Steps(n as usize)),
            Some(_) => return bad("--vtk-every needs a whole number of steps, at least 1"),
            None if value("--vtk").is_none() => None,
            None if explicit => Some(Frames::Count(100)),
            None => Some(Frames::Steps(1)),
        };
        Ok(Self {
            vtk,
            history: value("--load-history").map(|v| match v == 0.0 {
                true => LoadHistory::Step,
                false => LoadHistory::Ramp,
            }),
            method: match explicit {
                true => DynamicsMethod::Explicit,
                false => DynamicsMethod::Implicit,
            },
            newmark,
            end,
            dt,
        })
    }
}

impl TimeStepping {
    fn increments(&self, vibration: &Vibration) -> Increments {
        let period = self.end.unwrap_or(2.0 * vibration.period());
        let dt = (self.dt.unwrap_or(0.01 * vibration.period())).min(period);
        Increments {
            initial: dt,
            period,
            min: 1e-6 * dt,
            max: dt,
        }
    }
    fn load_history(&self, load: Load) -> LoadHistory {
        self.history.unwrap_or(match load {
            Load::Weight => LoadHistory::Step,
            Load::Tip => LoadHistory::Ramp,
        })
    }
}

impl Args {
    fn parse() -> Result<Self> {
        let bad = |m: String| Err(Error::Input(m));
        let strain = Strain::from_args(&[Strain::Small, Strain::Updated, Strain::Total])?;
        let mut a = Self {
            load: Load::Weight,
            strain,
            element: Element::parse("h8")?,
            cells: [0; 3],
            precision: Precision::F32,
            gpu_solve: !strain.is_small(),
            jacobi: false,
            matrix_free: false,
            line_search: true,
            one_step: false,
            dynamics: None,
        };
        let (mut cells, mut device) = (Vec::new(), None);
        let (mut dynamics, mut stepping) = (false, Vec::new());
        let mut args = std::env::args().skip(1).peekable();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--load" => {
                    a.load = match args.next().as_deref() {
                        Some("weight") => Load::Weight,
                        Some("tip") => Load::Tip,
                        _ => return bad("--load needs weight or tip".into()),
                    }
                }
                "--cells" => {
                    cells = mesh_args::counts(&arg, &mut args).map_err(Error::Input)?;
                }
                "--shape" => a.element = Element::parse(&args.next().unwrap_or_default())?,
                "--out" | "--e" => _ = args.next(), // read by `output::folder`, `export::file`
                flag if precision::FLAGS.contains(&flag) => {
                    let wanted = precision::wanted().map_err(Error::Input)?;
                    a.precision = wanted.unwrap_or_default();
                }
                "--jacobi" => a.jacobi = true,
                "--matrix-free" => a.matrix_free = true,
                "--cpu-solve" | "--gpu-solve" => {
                    a.gpu_solve = arg == "--gpu-solve";
                    if device.replace(a.gpu_solve) == Some(!a.gpu_solve) {
                        return bad("choose one of --cpu-solve and --gpu-solve".into());
                    }
                }
                "--dynamics" => dynamics = true,
                "--load-history" => match args.next().as_deref() {
                    Some("step") => stepping.push((arg, 0.0)),
                    Some("ramp") => stepping.push((arg, 1.0)),
                    _ => return bad("--load-history needs step or ramp".into()),
                },
                flag if TimeStepping::FLAGS.contains(&flag) => stepping.push((arg, 0.0)),
                flag if TimeStepping::VALUES.contains(&flag) => {
                    let value = args.next().and_then(|v| v.parse().ok());
                    match value.filter(|v: &f64| v.is_finite()) {
                        Some(v) => stepping.push((arg, v)),
                        None => return bad(format!("{arg} needs a number")),
                    }
                }
                "--no-line-search" | "--one-step" if strain.is_small() => {
                    return bad(format!(
                        "{arg} is for finite strain: add --updated-lagrangian or --total-lagrangian"
                    ));
                }
                "--no-line-search" => a.line_search = false,
                "--one-step" => a.one_step = true,
                flag if Strain::FLAGS.contains(&flag) => {} // read above
                flag if Strain::MEAN_DILATATION_FLAGS.contains(&flag) => {}
                _ => return bad(mesh_args::unknown(&arg, "--cells <nx> <ny> <nz>")),
            }
        }
        if strain.mean_dilatation()? {
            if a.element.reduced
                || a.element.modified
                || !matches!(a.element.shape, Shape::H8 | Shape::Q4)
            {
                return Strain::no_mean_dilatation(&a.element.name(), "h8 or q4");
            }
            a.element.mean_dilatation = true;
        }
        if a.matrix_free {
            if dynamics || device == Some(false) {
                return bad("--matrix-free is not for --dynamics and --cpu-solve".into());
            }
            a.gpu_solve = true;
        }
        if dynamics {
            if a.jacobi || device == Some(true) || a.one_step || !a.line_search {
                return bad(
                    "--jacobi, --gpu-solve, --one-step and --no-line-search are not for --dynamics"
                        .into(),
                );
            }
            a.gpu_solve = false;
            a.dynamics = Some(TimeStepping::new(&stepping)?);
        } else if let Some((option, _)) = stepping.first() {
            return bad(format!("{option} is for --dynamics"));
        }
        a.cells = match cells[..] {
            [nx, ny, nz] => [nx, ny, nz],
            // coarser for the many steps
            // one modified tetrahedron through the height is too soft
            [] if dynamics && a.element.modified && a.element.shape == Shape::T10 => [20, 2, 2],
            [] if dynamics && a.element.shape.is_quadratic() => [10, 1, 1],
            [] if dynamics => [40, 4, 4],
            // as many nodes with quadratic elements
            [] if a.element.shape.is_quadratic() => a.load.cells().map(|n| n / 2),
            [] => a.load.cells(),
            _ => return bad("--cells needs three numbers, nx ny nz".into()),
        };
        Ok(a)
    }
}

// ---------------------------------------------------------------- element ---
#[derive(Clone, Copy, Debug)]
struct Element {
    shape: Shape,
    reduced: bool,
    /// `t6m`, `t10m`
    modified: bool,
    /// `--bbar` or `--fbar`
    mean_dilatation: bool,
}

impl Element {
    /// `h8`, `h20`, `h20r`, ...
    fn parse(name: &str) -> Result<Self> {
        use Shape::*;
        let full =
            [H8, H20, H27, W6, W15, P5, P13, T4, T10, T3, T6, Q4, Q8, Q9].map(|s| (s, false));
        let reduced = [H8, H20, H27, T10, Q8, Q9].map(|s| (s, true));
        let all = (full.into_iter().chain(reduced)).map(|(shape, reduced)| Self {
            shape,
            reduced,
            modified: false,
            mean_dilatation: false,
        });
        let modified = [T6, T10].map(|shape| Self {
            shape,
            reduced: false,
            modified: true,
            mean_dilatation: false,
        });
        let mut all = all.chain(modified);
        let names = || all.clone().map(Self::name).collect::<Vec<_>>().join(", ");
        let message = format!("--shape needs one of {}; got '{name}'", names());
        (all.find(|e| e.name() == name.to_lowercase())).ok_or(Error::Input(message))
    }
    /// The value of `--shape`.
    fn name(self) -> String {
        format!(
            "{}{}",
            self.shape.name(),
            match (self.reduced, self.modified) {
                (true, _) => "r",
                (_, true) => "m",
                _ => "",
            }
        )
    }
    /// The element for a [`Model`].
    fn element_type(self) -> ElementType {
        match (self.shape, self.reduced, self.mean_dilatation) {
            (s, ..) if self.modified => {
                ElementType::solid(s).with_integration(Integration::Modified)
            }
            (Shape::H8, true, _) => ElementType::Hex8Reduced,
            (Shape::H8, _, false) => ElementType::Hex8,
            (s, true, _) => ElementType::solid(s).with_integration(Integration::Reduced),
            (s, _, true) => ElementType::solid(s).mean_dilatation(),
            (s, ..) => ElementType::solid(s),
        }
    }
    fn build(self, strain: Strain) -> Result<Solid> {
        let s = self.shape;
        let solid = match strain {
            Strain::Small => Solid::new(s, LinearElastic),
            Strain::Updated => Solid::with_kinematics(s, UpdatedLagrangian, NeoHookean::Spatial)?,
            Strain::Total => Solid::with_kinematics(s, TotalLagrangian, NeoHookean::Material)?,
        };
        if self.reduced {
            solid.reduced()
        } else if self.modified {
            solid.modified()
        } else if self.mean_dilatation {
            solid.mean_dilatation()
        } else {
            Ok(solid)
        }
    }
    /// Beam along x; the last coordinate is the height. In 2-D the width is the thickness,
    /// not part of the mesh.
    fn mesh(self, n: [usize; 3]) -> (Vec<f64>, Vec<u32>) {
        match self.shape.dim() {
            2 => mesh_gen::box_mesh(self.shape, [n[0], n[2], 0], [LEN, HEIGHT, 0.0]),
            _ => mesh_gen::box_mesh(self.shape, n, [LEN, WIDTH, HEIGHT]),
        }
    }
    /// `E I / L^2`; a 2-D model is in plane strain.
    fn bending(self, young: f64) -> f64 {
        let young = match self.shape.dim() {
            2 => young / (1.0 - POISSON * POISSON),
            _ => young,
        };
        young * WIDTH * HEIGHT.powi(3) / 12.0 / (LEN * LEN)
    }
}

// ------------------------------------------------------------ user plugin ---
/// Self-weight for any element: `f_a = integral(N_a rho g) dV`.
struct BodyForce {
    name: String,
    dim: usize,
    nen: usize,
    /// At each integration point: weight, and for each node the shape function
    /// followed by its derivatives in natural coordinates.
    points: Vec<(f64, Vec<[f64; 4]>)>,
}

impl BodyForce {
    fn new(element: Element) -> Self {
        let points = match element.modified {
            true => (element.shape.composite(false).into_iter())
                .map(|p| (p.weight, (p.n, p.dn)))
                .collect::<Vec<_>>(),
            false => (element.shape.quadrature().into_iter())
                .map(|(x, w)| (w, element.shape.eval(x)))
                .collect(),
        };
        let points = (points.into_iter())
            .map(|(w, (n, d))| {
                let rows = n.iter().zip(&d).map(|(n, d)| [*n, d[0], d[1], d[2]]);
                (w, rows.collect())
            })
            .collect();
        Self {
            name: format!("{}_body_force", element.name()),
            dim: element.shape.dim(),
            nen: element.shape.num_nodes(),
            points,
        }
    }
}

impl ElementKernel for BodyForce {
    fn name(&self) -> &str {
        &self.name
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some(self.nen)
    }
    fn dim(&self) -> Option<usize> {
        Some(self.dim)
    }
    fn fields(&self) -> Vec<FieldSpec> {
        let nqp = self.points.len();
        let mut fields = vec![
            FieldSpec::element("density", 1),
            FieldSpec::global("gravity", self.dim),
            FieldSpec::global("bf_weight", nqp),
            FieldSpec::global("bf_shape", nqp * self.nen * 4),
        ];
        if self.dim == 2 {
            fields.push(FieldSpec::element("thickness", 1).with_default(1.0));
        }
        fields
    }
    fn init_fields(&self, data: &mut GlobalData) -> Result<()> {
        data.field_mut("bf_weight")?.data = self.points.iter().map(|p| p.0).collect();
        let shape = self.points.iter().flat_map(|p| p.1.as_flattened().to_vec());
        data.field_mut("bf_shape")?.data = shape.collect();
        Ok(())
    }
    fn wgsl(&self) -> String {
        let thickness = match self.dim {
            2 => "thickness_get(e, 0u)",
            _ => "1.0",
        };
        // the load is external, so it is subtracted from R
        format!(
            "const NEN: u32 = {}u;\nconst NQP: u32 = {}u;\n{}",
            self.nen,
            self.points.len(),
            r#"
fn element_kernel(e: u32) {
    var x: array<vec3<real>, NEN>;
    for (var a = 0u; a < NEN; a++) {
        let n = node_of(e, a);
        for (var c = 0u; c < DIM; c++) { x[a][c] = coords_get(n, c); }
    }
    var wn: array<real, NEN>;   // integral(N_a) dV
    for (var q = 0u; q < NQP; q++) {
        var c0 = vec3<real>(0.0); var c1 = vec3<real>(0.0); var c2 = vec3<real>(0.0);
        if (DIM == 2u) { c2.z = 1.0; }
        for (var a = 0u; a < NEN; a++) {
            let i = 4u * (q * NEN + a);
            c0 += x[a] * bf_shape_get(0u, i + 1u);
            c1 += x[a] * bf_shape_get(0u, i + 2u);
            c2 += x[a] * bf_shape_get(0u, i + 3u);
        }
        let dv = dot(c0, cross(c1, c2)) * bf_weight_get(0u, q);
        for (var a = 0u; a < NEN; a++) { wn[a] += bf_shape_get(0u, 4u * (q * NEN + a)) * dv; }
    }
    let rho = density_get(e, 0u) * THICKNESS;
    for (var a = 0u; a < NEN; a++) {
        for (var i = 0u; i < DIM; i++) { add_r(e, DIM * a + i, -rho * gravity_get(0u, i) * wn[a]); }
    }
}
"#
            .replace("THICKNESS", thickness)
        )
    }
}

struct BodyForcePlugin(Element);
impl Plugin for BodyForcePlugin {
    fn name(&self) -> &str {
        "body-force"
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![Arc::new(BodyForce::new(self.0))]
    }
}

// ------------------------------------------------------------- beam theory ---
/// Tip `(deflection, shortening) / L` of the elastica for `k = P L^2 / (E I)`:
/// `theta'' = -k p(s) cos(theta)`, `theta(0) = 0`, `theta'(1) = 0`, by shooting, where
/// `p` is [`Load::beyond`].
fn elastica(load: Load, k: f64) -> (f64, f64) {
    let shoot = |curvature: f64| {
        let n = 1000;
        let h = 1.0 / n as f64;
        let f = |s: f64, y: [f64; 4]| {
            let bend = -k * load.beyond(s) * y[0].cos();
            [y[1], bend, y[0].sin(), 1.0 - y[0].cos()]
        };
        let step = |y: [f64; 4], d: [f64; 4], s: f64| [0, 1, 2, 3].map(|i| y[i] + s * d[i]);
        let mut y = [0.0, curvature, 0.0, 0.0];
        for i in 0..n {
            let s = i as f64 * h;
            let a = f(s, y);
            let b = f(s + h / 2.0, step(y, a, h / 2.0));
            let c = f(s + h / 2.0, step(y, b, h / 2.0));
            let d = f(s + h, step(y, c, h));
            y = [0, 1, 2, 3].map(|i| y[i] + h / 6.0 * (a[i] + 2.0 * b[i] + 2.0 * c[i] + d[i]));
        }
        y
    };
    // theta' <= sqrt(2 k) at the clamp, since p <= 1 and sin(theta) <= 1 at the tip
    let (mut lo, mut hi) = (0.0, (2.0 * k).sqrt());
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if shoot(mid)[1] > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let y = shoot(lo);
    (y[2], y[3])
}

/// Small vibrations of a clamped beam from rest by Euler-Bernoulli: `m q'' + m w^2 q = F(t)`
/// for each mode, where `F` is constant or grows from zero in proportion to time.
struct Vibration {
    /// For each mode the angular frequency, and the deflection of the tip under the full load
    /// if it were static.
    modes: Vec<(f64, f64)>,
}

impl Vibration {
    fn new(load: Load, bending: f64) -> Self {
        let mass = DENSITY * LEN * WIDTH * HEIGHT;
        let modes = (0..20).map(|n| {
            // root of cos(b) + 1 / cosh(b) = 0
            let mut b = (n as f64 + 0.5) * std::f64::consts::PI;
            for _ in 0..50 {
                let slope = -b.sin() - b.tanh() / b.cosh();
                b -= (b.cos() + 1.0 / b.cosh()) / slope;
            }
            let omega = b * b * (bending / (mass * LEN)).sqrt();
            // the mode, whose square is 1 on average, at the tip and on average
            let tip = if n % 2 == 0 { 2.0 } else { -2.0 };
            let mean = 2.0 / b * (b.sinh() - b.sin()) / (b.cosh() + b.cos());
            let share = match load {
                Load::Weight => tip * mean,
                Load::Tip => tip * tip,
            };
            (omega, share * load.force(bending) / (mass * omega * omega))
        });
        Self {
            modes: modes.collect(),
        }
    }
    /// The longest period.
    fn period(&self) -> f64 {
        std::f64::consts::TAU / self.modes[0].0
    }
    /// Deflection and velocity of the tip at `t`; a growing load is complete at `end`.
    fn tip(&self, history: LoadHistory, t: f64, end: f64) -> (f64, f64) {
        let modes = self.modes.iter().map(|(omega, u)| {
            let (sin, cos) = (omega * t).sin_cos();
            match history {
                LoadHistory::Step => (u * (1.0 - cos), u * omega * sin),
                LoadHistory::Ramp => (u / end * (t - sin / omega), u / end * (1.0 - cos)),
            }
        });
        modes.fold((0.0, 0.0), |sum, m| (sum.0 + m.0, sum.1 + m.1))
    }
}

// ---------------------------------------------------------- load and tip ---
/// Shares of a load spread evenly over the end face, as `(node, share)`. They
/// follow from integrating the shape functions, so with midside nodes they
/// are not equal, and can be zero or negative at the corners.
fn end_face(data: &GlobalData, element: Element, cells: [usize; 3]) -> Vec<(usize, f64)> {
    // shares of the corners, midside nodes and centre of one element's face
    let (count, corners, [corner, mid, centre]) = match element.shape {
        // linear between neighbouring nodes
        Shape::T6 if element.modified => (3, 2, [0.25, 0.5, 0.0]),
        Shape::T10 if element.modified => (6, 3, [1.0 / 12.0, 0.25, 0.0]),
        Shape::T3 | Shape::Q4 => (2, 2, [0.5, 0.0, 0.0]),
        Shape::T6 | Shape::Q8 | Shape::Q9 => (3, 2, [1.0 / 6.0, 4.0 / 6.0, 0.0]),
        Shape::T4 => (3, 3, [1.0 / 3.0, 0.0, 0.0]),
        Shape::T10 => (6, 3, [0.0, 1.0 / 3.0, 0.0]),
        Shape::H20 | Shape::W15 | Shape::P13 => (8, 4, [-1.0 / 12.0, 1.0 / 3.0, 0.0]),
        Shape::H27 => (9, 4, [1.0 / 36.0, 1.0 / 9.0, 4.0 / 9.0]),
        // H8, W6, P5; --shape takes no shape that is not in this list
        _ => (4, 4, [0.25, 0.0, 0.0]),
    };
    let faces = match element.shape {
        Shape::T4 | Shape::T10 => 2 * cells[1] * cells[2],
        _ if data.dim == 2 => cells[2],
        _ => cells[1] * cells[2],
    };
    let mut share = std::collections::BTreeMap::new();
    for e in 0..data.num_elements() {
        // in the element's order: corners, midside nodes, centre of the face
        let nodes: Vec<usize> = (data.element_nodes(e).iter().map(|&n| n as usize))
            .filter(|&n| data.coords().get(n, 0) > LEN - 1e-9)
            .collect();
        if nodes.len() != count {
            continue; // not at the end, or touches it only with an edge
        }
        for (i, n) in nodes.into_iter().enumerate() {
            let s = match i {
                _ if i < corners => corner,
                8 => centre,
                _ => mid,
            };
            *share.entry(n).or_insert(0.0) += s / faces as f64;
        }
    }
    share.into_iter().collect()
}

/// What the solution needs besides the model.
struct Beam<'a> {
    load: Load,
    asm: &'a GpuAssembler<'a>,
    /// Clamped dofs.
    bc: Vec<(usize, f64)>,
    /// Nodes of the end face with their share of a load that is spread evenly.
    tip: Vec<(usize, f64)>,
    /// `E I / L^2`
    bending: f64,
}

impl Beam<'_> {
    /// The full load as `P L^2 / (E I)`.
    fn full(&self) -> f64 {
        self.load.force(self.bending) / self.bending
    }
    /// Apply the load `k = P L^2 / (E I)`.
    fn set_load(&self, data: &mut GlobalData, k: f64) -> Result<()> {
        let up = data.dim - 1;
        let field = match self.load {
            Load::Weight => {
                data.field_mut("gravity")?.data[up] = -GRAVITY * k / self.full();
                "gravity"
            }
            Load::Tip => {
                for &(n, share) in &self.tip {
                    let dof = data.dof(n, up);
                    data.field_mut(names::EXTERNAL_FORCE)?.data[dof] = -share * k * self.bending;
                }
                names::EXTERNAL_FORCE
            }
        };
        self.asm.upload_field(data, field)
    }
    /// Mean `(deflection, shortening) / L` of the end face.
    fn tip_of(&self, data: &GlobalData) -> (f64, f64) {
        let u = data.field(names::DISPLACEMENT).unwrap();
        let mean = |c| 0.0 - self.tip.iter().map(|&(n, w)| w * u.get(n, c)).sum::<f64>() / LEN;
        (mean(data.dim - 1), mean(0))
    }

    /// Small strain: one linear solve, `K du = -R`.
    fn solve_linear(
        &self,
        data: &mut GlobalData,
        solver: &mut Solver,
        free: Option<&mut GpuMatrixFree>,
    ) -> Result<()> {
        self.set_load(data, self.full())?;
        self.asm.assemble();
        if let Some(operator) = free {
            let rhs: Vec<f64> = self.asm.download_residual()?.iter().map(|r| -r).collect();
            let mut du = vec![0.0; rhs.len()];
            let t = Instant::now();
            let its = solver.solve_free(operator, data, &rhs, &self.bc, &mut du)?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            println!("\nsolve   : {its} CG iterations in {ms:.0} ms (incl. setup), without K");
            data.field_mut(names::DISPLACEMENT)?.data = du;
            return Ok(());
        }
        let mut k = self.asm.download_stiffness()?;
        let mut rhs: Vec<f64> = self.asm.download_residual()?.iter().map(|r| -r).collect();
        solver::apply_dirichlet(&mut k, &mut rhs, &self.bc);
        let mut du = vec![0.0; rhs.len()];
        let t = Instant::now();
        let its = solver.solve(&k, data, &rhs, &mut du)?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let mut error = vec![0.0; rhs.len()];
        k.spmv(&du, &mut error);
        error.iter_mut().zip(&rhs).for_each(|(e, b)| *e -= b);
        let norm = |v: &[f64]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
        println!(
            "\nsolve   : {its} CG iterations in {ms:.0} ms (incl. setup), true |r|/|b| = {:.1e}",
            norm(&error) / norm(&rhs)
        );
        data.field_mut(names::DISPLACEMENT)?.data = du;
        Ok(())
    }

    /// Finite strain: load steps with Newton's method.
    fn solve_nonlinear(
        &self,
        data: &mut GlobalData,
        plugins: &PluginManager,
        solver: &mut Solver,
        mut free: Option<&mut GpuMatrixFree>,
        options: &StaticsOptions,
        one_step: bool,
    ) -> Result<()> {
        let full = self.full();
        // small numbers need another format
        let num = |v: f64| match full < 0.1 {
            true => format!("{v:9.2e}"),
            false => format!("{v:9.4}"),
        };
        let k = |v: f64| match full < 0.1 {
            true => format!("{v:7.4}"),
            false => format!("{v:7.3}"),
        };
        println!("\n                                      deflection / L        shortening / L");
        println!("PL^2/EI  Newton    CG  shortest         FE   elastica         FE   elastica");
        let t = Instant::now();
        let (mut load, mut step) = (0.0, FIRST_STEP);
        if one_step {
            // the full load at once; halved below if that fails
            step = full;
        }
        while load < full * (1.0 - 1e-9) {
            let next = (load + step).min(full);
            self.set_load(data, next)?;
            // every linear solve: tip before it, CG iterations
            let mut solves = Vec::new();
            let result = if let Some(operator) = free.as_deref_mut() {
                let mut linear =
                    |d: &GlobalData, rhs: &[f64], bc: &[(usize, f64)], du: &mut [f64]| {
                        let its = solver.solve_free(operator, d, rhs, bc, du)?;
                        solves.push((self.tip_of(d), its));
                        Ok(its)
                    };
                Statics::new(data, plugins, &self.bc)
                    .gpu(Some(self.asm))
                    .matrix_free(&mut linear)
                    .solve(options)
            } else {
                let mut linear = |k: &CsrMatrix, d: &GlobalData, rhs: &[f64], du: &mut [f64]| {
                    let its = solver.solve(k, d, rhs, du)?;
                    solves.push((self.tip_of(d), its));
                    Ok(its)
                };
                Statics::new(data, plugins, &self.bc)
                    .gpu(Some(self.asm))
                    .linear_solver(&mut linear)
                    .solve(options)
            };
            match result {
                Ok(stats) => {
                    let newton = &stats.newton;
                    if stats.line_search {
                        println!(
                            "{}  full steps failed after {} iterations: line search",
                            k(next),
                            stats.discarded
                        );
                        println!(
                            "         iteration  step length    CG       |R|  deflection  shortening"
                        );
                        // without those of the failed attempt
                        let solves = &solves[solves.len() - newton.iterations..];
                        let start = solves[0].0;
                        println!(
                            "         {:9}  {:11}  {:4}  {:8.1e}  {:10.4}  {:10.4}",
                            "start", "", "", newton.residuals[0], start.0, start.1
                        );
                        for (i, &(_, cg)) in solves.iter().enumerate() {
                            let (w, s) =
                                (solves.get(i + 1)).map_or_else(|| self.tip_of(data), |s| s.0);
                            println!(
                                "         {:9}  {:11.4}  {cg:4}  {:8.1e}  {w:10.4}  {s:10.4}",
                                i + 1,
                                newton.steps[i],
                                newton.residuals[i + 1]
                            );
                        }
                        println!(
                            "         steps shortened {} times in total",
                            newton.backtracks
                        );
                    }
                    load = next;
                    if newton.iterations <= 6 {
                        step *= 1.5;
                    }
                    let (fe_w, fe_s) = self.tip_of(data);
                    let (w, s) = elastica(self.load, load);
                    println!(
                        "{}  {:6}  {:4}  {:8.3}  {}  {}  {}  {}",
                        k(load),
                        newton.iterations,
                        newton.linear_iterations,
                        newton.steps.iter().copied().fold(1.0, f64::min),
                        num(fe_w),
                        num(w),
                        num(fe_s),
                        num(s)
                    );
                }
                Err(why) => {
                    step = 0.5 * (next - load);
                    println!("{}  {why}: retry with half the step", k(next));
                    if step < 1e-3 * FIRST_STEP.min(full) {
                        return Err(Error::Solver("load step too small".into()));
                    }
                }
            }
        }
        println!("\nsolve   : {:.1} s", t.elapsed().as_secs_f64());
        Ok(())
    }
}

// --------------------------------------------------------------- dynamics ---
/// HRZ-lumped mass for each dof.
fn lumped_mass(data: &GlobalData, element: Element) -> Result<Vec<f64>> {
    let area = if data.dim == 2 { WIDTH } else { 1.0 };
    let mut mass = vec![0.0; data.num_dofs()];
    for e in 0..data.num_elements() {
        let nodes = data.element_nodes(e);
        let x: Vec<[f64; 3]> = (nodes.iter())
            .map(|&n| {
                [0, 1, 2].map(|c| {
                    if c < data.dim {
                        data.coords().get(n as usize, c)
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        let weights = match element.modified {
            true => element.shape.composite_volumes(&x, false),
            false => element.shape.lumped_mass_weights(&x, false),
        };
        let weights = weights.ok_or_else(|| Error::Mesh(format!("element {e} is inverted")))?;
        for (&n, w) in nodes.iter().zip(weights) {
            for c in 0..data.dim {
                mass[data.dof(n as usize, c)] += DENSITY * area * w;
            }
        }
    }
    Ok(mass)
}

impl Beam<'_> {
    /// From rest at `t = 0`.
    fn solve_dynamics(
        &self,
        data: &mut GlobalData,
        plugins: &PluginManager,
        element: Element,
        strain: Strain,
        stepping: TimeStepping,
        tol: f64,
        csv: &Path,
    ) -> Result<()> {
        let io = |e: std::io::Error| Error::Input(format!("cannot write {}: {e}", csv.display()));
        let vibration = Vibration::new(self.load, self.bending);
        let increments = stepping.increments(&vibration);
        let (dt, end) = (increments.initial, increments.period);
        let explicit = stepping.method == DynamicsMethod::Explicit;
        // beam theory is linear
        let small = strain.is_small() || self.load == Load::Weight;
        // the static deflection for each percent of the load
        let statics: Vec<f64> = (0..=100)
            .map(|i| {
                let k = 0.01 * i as f64 * self.full();
                match strain.is_small() {
                    true => LEN * self.load.deflection() * k,
                    false => LEN * elastica(self.load, k).0,
                }
            })
            .collect();
        let history = stepping.load_history(self.load);
        let static_at = |t: f64| {
            let x = 100.0 * history.factor(t, end);
            let i = (x as usize).min(99);
            statics[i] + (x - i as f64) * (statics[i + 1] - statics[i])
        };

        let mass = lumped_mass(data, element)?;
        let up = data.dim - 1;
        match self.load {
            Load::Tip => self.set_load(data, self.full())?,
            // Mass times gravity at the nodes, without the plugin, whose `gravity` stays 0. So
            // the forces agree with the lumped mass, and in free fall no node would move
            // relative to another.
            Load::Weight => {
                let dim = data.dim;
                let force = &mut data.field_mut(names::EXTERNAL_FORCE)?.data;
                for (dof, m) in mass.iter().enumerate().filter(|m| m.0 % dim == up) {
                    force[dof] = -GRAVITY * m;
                }
            }
        }
        let mut series = match stepping.vtk {
            None => None,
            Some(frames) => {
                let mut series = Series::from_args("cantilever")?;
                // at rest, with the load and the acceleration of this time
                let mut start = data.clone();
                let factor = history.factor(0.0, end);
                let force = &mut start.field_mut(names::EXTERNAL_FORCE)?.data;
                force.iter_mut().for_each(|f| *f *= factor);
                let mut acceleration: Vec<f64> =
                    force.iter().zip(&mass).map(|(f, m)| f / m).collect();
                self.bc.iter().for_each(|b| acceleration[b.0] = 0.0);
                start.field_mut("acceleration")?.data = acceleration;
                series.write(&start, 0.0)?;
                Some((series, frames))
            }
        };
        let mut results = vec!["stress"];
        if data.field("von_mises").is_ok() {
            results.push("von_mises");
        }
        println!(
            "\nstart   : at rest in the undeformed shape, displacement and velocity 0\n\
             history : {}",
            match history {
                LoadHistory::Step => "step, the full load acts from t = 0 on".to_string(),
                LoadHistory::Ramp => format!(
                    "ramp, the load grows from 0 in proportion to time until t = {end:.4e} s"
                ),
            }
        );
        println!(
            "time    : steps of at most {dt:.3e} s; first bending mode of the beam {:.4e} s",
            vibration.period()
        );
        match explicit {
            true => println!("method  : explicit, central difference"),
            false => {
                let Newmark { beta, gamma } = stepping.newmark;
                println!(
                    "method  : Newmark, beta = {beta:.4}, gamma = {gamma:.4}: {}, {}",
                    match gamma > 0.5 {
                        true => "damps the motion",
                        false => "no damping",
                    },
                    match stepping.newmark.is_unconditionally_stable() {
                        true => "stable for any step",
                        false => "stable only for small steps (beta < gamma / 2)",
                    }
                );
            }
        }
        println!(
            "mass    : {:.4e} kg",
            mass.iter().sum::<f64>() / data.dim as f64
        );

        println!(
            "\nw, v: mean deflection and velocity of the end face, positive along the load{}",
            match small {
                true => "; beam w: beam theory",
                false => "",
            }
        );
        println!("static w: deflection if the load of this time were at rest");
        match explicit {
            true => println!("only some of the steps are listed; the file has all\n"),
            false => println!(
                "Newton: iterations; short: how often the line search shortened one; CG: iterations\n"
            ),
        }
        println!(
            "   step      t [s]{}      w [m]    v [m/s]{}  static w [m]",
            if explicit {
                ""
            } else {
                "  Newton  short    CG"
            },
            if small { "  beam w [m]" } else { "" }
        );

        let mut file = std::io::BufWriter::new(std::fs::File::create(csv).map_err(io)?);
        writeln!(
            file,
            "time,deflection,velocity,beam_deflection,beam_velocity,static_deflection"
        )
        .map_err(io)?;
        let tip: Vec<(usize, f64)> = (self.tip.iter())
            .map(|&(n, share)| (data.dof(n, up), share))
            .collect();
        let mean = |v: &[f64]| 0.0 - tip.iter().map(|&(d, share)| share * v[d]).sum::<f64>();
        let (mut difference, mut largest, mut printed) = (0.0f64, 0.0f64, 0.0);
        let mut frame = 1;

        let options = DynamicsOptions {
            method: stepping.method,
            newmark: stepping.newmark,
            load: history,
            increments,
            newton: NewtonOptions {
                tol,
                ..Default::default()
            },
            ..Default::default()
        };
        let clock = Instant::now();
        let stats = Dynamics::new(data, plugins, &mass, &self.bc)?
            .gpu(self.asm)
            .solve_with_state(&options, |state| {
                let step = state.stats;
                let t = step.time;
                if let Some((series, frames)) = &mut series {
                    let due = match *frames {
                        Frames::Steps(n) => step.step % n == 0,
                        Frames::Count(n) => t >= end * frame as f64 / n as f64,
                    };
                    if due || t == end {
                        series.write(state.results(&results)?, t)?;
                        if let Frames::Count(n) = *frames {
                            frame = (t / end * n as f64) as usize + 1;
                        }
                    }
                }
                let field = |name| state.data().field(name).map(|f| mean(&f.data));
                let (w, v) = (field(names::DISPLACEMENT)?, field("velocity")?);
                let (beam_w, beam_v) = vibration.tip(history, t, end);
                difference = difference.max((w - beam_w).abs());
                largest = largest.max(beam_w.abs());
                let beam = match small {
                    true => format!("{beam_w:.9e},{beam_v:.9e}"),
                    false => ",".into(),
                };
                writeln!(file, "{t:.9e},{w:.9e},{v:.9e},{beam},{:.9e}", static_at(t))
                    .map_err(io)?;
                if explicit && t < end && t - printed < 0.02 * end {
                    return Ok(());
                }
                printed = t;
                print!("{:7}  {t:9.3e}", step.step);
                if !explicit {
                    print!(
                        "  {:6}  {:5}  {:4}",
                        step.newton_iterations, step.shortened, step.linear_iterations
                    );
                }
                print!("  {w:9.3e}  {v:9.2e}");
                if small {
                    print!("  {beam_w:10.3e}");
                }
                println!("  {:12.3e}", static_at(t));
                Ok(())
            })?;
        file.flush().map_err(io)?;

        println!(
            "\nsolve   : {} time steps of {:.3e} to {:.3e} s, {} rejected, {:.1} s",
            stats.steps,
            stats.smallest_step,
            stats.largest_step,
            stats.rejected_steps,
            clock.elapsed().as_secs_f64()
        );
        if !explicit {
            println!(
                "Newton  : {} iterations, at most {} in a step",
                stats.newton_iterations, stats.max_newton_iterations
            );
            println!(
                "AMG     : {} linear solves, {} PCG iterations; {} setups, {:.2} s",
                stats.linear_solves,
                stats.linear_iterations,
                stats.amg_setups,
                stats.amg_setup_seconds
            );
            println!("          hierarchy of the last solve:");
            for line in stats.amg_report.lines() {
                println!("          {line}");
            }
        }
        if small {
            println!(
                "compare : largest difference from beam theory {:.1} % of the largest deflection",
                100.0 * difference / largest
            );
        }
        println!("wrote {} (the tip over time)", csv.display());
        if let Some((series, _)) = &series {
            series.print("in s");
        }

        println!("\n================ memory footprint ================\n");
        let (host, gpu) = (data.memory_report(), self.asm.memory_report());
        println!("{host}\n{gpu}");
        let mut all = MemoryReport::new("Summary");
        let work = match explicit {
            true => "stiffness for the stability limit, residual",
            false => "linear system, AMG and work vectors",
        };
        for (name, space, bytes, detail) in [
            (
                "global data",
                MemSpace::Host,
                host.total(MemSpace::Host),
                "",
            ),
            (
                "assembler (host side)",
                MemSpace::Host,
                gpu.total(MemSpace::Host),
                "",
            ),
            (
                "solver (peak)",
                MemSpace::Host,
                stats.peak_solver_bytes,
                work,
            ),
            (
                "GPU buffers (peak)",
                MemSpace::Device,
                gpu.total(MemSpace::Device),
                "",
            ),
        ] {
            all.add(name, space, bytes, detail);
        }
        println!("{all}");
        if let Some((rss, peak)) = process_rss() {
            println!(
                "  process RSS: current {}, peak {}  (includes the GPU driver)\n",
                fmt_bytes(rss),
                fmt_bytes(peak)
            );
        }
        Ok(())
    }
}

// ----------------------------------------------------------- input file ---
/// The beam as a model for an input file (`--e`).
fn model(args: &Args, data: &GlobalData) -> Result<Model> {
    let Args { load, element, .. } = *args;
    let (dim, small, bending) = (
        data.dim,
        args.strain.is_small(),
        element.bending(load.young()),
    );
    let up = dim - 1;
    let (young, poisson) = (load.young(), POISSON);
    let material = Material {
        law: Some(match small {
            true => Law::Elastic { young, poisson },
            false => Law::NeoHooke { young, poisson },
        }),
        density: (load == Load::Weight || args.dynamics.is_some()).then_some(DENSITY),
        ..Default::default()
    };
    let (x, conn) = (data.coords(), &data.connectivity);
    let material = ("MATERIAL", material);
    let mut m = export::model(
        element.element_type(),
        &x.data,
        conn,
        "BEAM",
        material,
        WIDTH,
    );
    let clamped: Vec<u32> = (0..data.num_nodes() as u32)
        .filter(|&n| x.get(n as usize, 0) < 1e-9)
        .collect();
    for c in 0..dim {
        export::prescribe(&mut m, "CLAMP", clamped.clone(), c, 0.0);
    }

    let mut procedure = StepProcedure::Static;
    let mut load_history = None;
    let (mut point_loads, mut gravity) = (Vec::new(), Vec::new());
    // the weight, and all in small strain, in one increment
    let first = match load.force(bending) / bending {
        k if small || args.one_step || k <= FIRST_STEP => 1.0,
        _ => 0.1,
    };
    let mut increments = Increments {
        initial: first,
        period: 1.0,
        min: 1e-3 * first,
        max: first,
    };
    if let Some(stepping) = args.dynamics {
        if stepping.newmark != Newmark::default() {
            let m = "--e: input files have no --beta and --gamma";
            return Err(Error::Input(m.into()));
        }
        procedure = match stepping.method {
            DynamicsMethod::Implicit => StepProcedure::DynamicImplicit,
            DynamicsMethod::Explicit => StepProcedure::DynamicExplicit,
        };
        load_history = Some(stepping.load_history(load));
        increments = stepping.increments(&Vibration::new(load, bending));
    }
    match load {
        Load::Tip => {
            let tip = end_face(data, element, args.cells).into_iter();
            let force = load.force(bending);
            point_loads.extend(tip.map(|(n, share)| (n as u32, up, -share * force)));
        }
        // as in `solve_dynamics`: `GRAV` would spread it differently in quadratic elements
        Load::Weight if args.dynamics.is_some() => {
            let mass = lumped_mass(data, element)?.into_iter().enumerate();
            let vertical = mass.filter(|(dof, _)| dof % dim == up);
            point_loads.extend(vertical.map(|(dof, m)| ((dof / dim) as u32, up, -GRAVITY * m)));
        }
        Load::Weight => {
            let mut acceleration = [0.0; 3];
            acceleration[up] = -GRAVITY;
            gravity.push(Gravity {
                elements: (0..data.num_elements() as u32).collect(),
                acceleration,
            });
        }
    }
    point_loads.retain(|p| p.2 != 0.0);
    Ok(Model {
        title: format!(
            "Cantilever under {} (m, N, s, kg)\n\
             Written by the example cantilever with --e",
            match load {
                Load::Weight => "its own weight",
                Load::Tip => "a load at its tip",
            }
        ),
        step: Some(Step {
            name: "LOAD".into(),
            procedure,
            fixed_increments: false,
            nlgeom: !small,
            increments,
            load_history,
            point_loads,
            gravity,
        }),
        ..m
    })
}

// ------------------------------------------------------------------- main ---
#[path = "common/help.rs"]
mod help;

fn main() -> Result<()> {
    if help::requested(
        "A clamped beam that bends under its own weight or under a load at its tip, in small or finite strain, assembled on the GPU.",
        "[--cells <nx> <ny> <nz>] [--load <weight | tip>]
         [--small-strain | --updated-lagrangian | --total-lagrangian] [--bbar | --fbar]
         [--shape <name>] [--f32 | --f64] [--jacobi]
         [--cpu-solve | --gpu-solve | --matrix-free] [--no-line-search] [--one-step]
         [--out <folder>] [--e <file>] --dynamics [--newmark [--beta <b>]
         [--gamma <g>] | --explicit] [--load-history <step | ramp>] [--t <s>] [--dt <s>]
         [--vtk | --vtk-every <n>]",
    ) {
        return Ok(());
    }
    let args = Args::parse()?;
    let export = export::file()?;
    let (load, strain, element, precision) = (args.load, args.strain, args.element, args.precision);
    // of the Cauchy stress, which the total Lagrangian formulation does not have
    let von_mises = strain != Strain::Total;

    // model; the height is the last coordinate
    let dim = element.shape.dim();
    let up = dim - 1;
    let solid = element.build(strain)?;
    let kernel = ElementKernel::name(&solid).to_string();
    let body_force = format!("{}_body_force", element.name());
    let mut kernels = vec![kernel.as_str()];
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(solid))?;
    if load == Load::Weight {
        kernels.push(&body_force);
        plugins.add(BodyForcePlugin(element))?;
    }
    if von_mises {
        kernels.push("von_mises");
        plugins.add(plugins::VonMisesPlugin)?;
    }
    let (coords, conn) = element.mesh(args.cells);
    let mut data = GlobalData::new(dim, dim, coords)?;
    data.add_block("beam", element.shape.num_nodes(), &conn, &kernels)?;
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(load.young());
    data.field_mut("poisson_ratio")?.fill(POISSON);
    if load == Load::Weight {
        data.field_mut("density")?.fill(DENSITY);
    }
    if dim == 2 {
        data.field_mut("thickness")?.fill(WIDTH);
    }
    if args.dynamics.is_some() {
        // before the GPU buffers are made
        Dynamics::register_fields(&mut data)?;
    }
    let mut bc = Vec::new();
    for n in 0..data.num_nodes() {
        if data.coords().get(n, 0) < 1e-9 {
            bc.extend((0..dim).map(|c| (data.dof(n, c), 0.0)));
        }
    }
    if let Some(file) = export {
        return export::write(&model(&args, &data)?, &file);
    }
    let folder = output::folder("cantilever")?;
    let names: Vec<_> = (data.fields.iter())
        .map(|(_, f)| format!("{}({:?}x{})", f.spec.name, f.spec.location, f.ncomp()))
        .collect();
    println!("plugins : {:?}", plugins.plugin_names());
    println!("fields  : {}", names.join(", "));

    // GPU setup
    let ctx = GpuContext::new()?;
    println!(
        "device  : {}  [{precision:?}, f64 supported: {}]",
        ctx.describe(),
        ctx.supports_f64()
    );
    host::print(8);
    let t = Instant::now();
    let asm = match args.matrix_free {
        true => GpuAssembler::matrix_free(&ctx, &data, &plugins, precision)?,
        false => GpuAssembler::with_precision(&ctx, &data, &plugins, precision)?,
    };
    println!(
        "mesh    : {kernel}, {} elems, {} dofs, {}, {} colors  (setup {:.0} ms)",
        data.num_elements(),
        data.num_dofs(),
        match args.matrix_free {
            true => "no K".to_string(),
            false => format!("nnz(K) = {}", asm.pattern().nnz()),
        },
        asm.colors_per_block[0],
        t.elapsed().as_secs_f64() * 1e3
    );
    println!("strain  : {}", strain.describe());
    println!(
        "material: {}, E = {:.1e} Pa, nu = {POISSON}",
        match strain.is_small() {
            true => "linear elastic",
            false => "compressible neo-Hookean",
        },
        load.young()
    );
    let beam = Beam {
        load,
        tip: end_face(&data, element, args.cells),
        bending: element.bending(load.young()),
        asm: &asm,
        bc,
    };
    let force = load.force(beam.bending);
    println!(
        "load    : {} of {force:.4e} N, P L^2 / (E I) = {:.3e}",
        match load {
            Load::Weight => "weight",
            Load::Tip => "dead load at the tip",
        },
        beam.full()
    );
    if !(args.dynamics).is_some_and(|d| d.method == DynamicsMethod::Explicit) {
        println!(
            "solver  : {}{}-PCG on the {}{}",
            match (
                strain.is_small() && args.dynamics.is_none(),
                args.line_search
            ) {
                (true, _) => "",
                (_, true) => "Newton, line search when needed, ",
                (_, false) => "Newton, line search off, ",
            },
            if args.jacobi { "Jacobi" } else { "SA-AMG" },
            match (args.gpu_solve, args.jacobi) {
                (true, false) => "GPU (AMG setup on the CPU)",
                (true, true) => "GPU",
                _ if args.dynamics.is_some() => "CPU",
                _ => "CPU, --gpu-solve for the GPU",
            },
            if args.matrix_free {
                ", matrix-free"
            } else {
                ""
            }
        );
    }
    asm.assemble();
    asm.sync()?;
    let t = Instant::now();
    const REPS: usize = 5;
    for _ in 0..REPS {
        asm.assemble();
    }
    asm.sync()?;
    println!(
        "assembly: {:.2} ms per {} assembly on GPU",
        t.elapsed().as_secs_f64() * 1e3 / REPS as f64,
        if args.matrix_free { "R" } else { "K+R" }
    );
    if args.matrix_free && precision == Precision::F32 {
        println!(
            "note    : without K there is no iterative refinement in f32; --f64 is more accurate"
        );
    }

    let device = args.gpu_solve.then_some((&ctx, precision));
    let mut solver = Solver::new(device, beam.bc.capacity());
    solver.jacobi = args.jacobi;
    solver.shared = Some(asm.stiffness_buffer());
    let mut free = match args.matrix_free {
        true => {
            let pre = solver.free_preconditioner();
            Some(GpuMatrixFree::new(&ctx, &asm, &data, &plugins, pre)?)
        }
        false => None,
    };
    let tol = match precision {
        Precision::F32 => 1e-4,
        Precision::F64 => 1e-8,
    };
    if let Some(stepping) = args.dynamics {
        let csv = folder.join("cantilever.csv");
        beam.solve_dynamics(&mut data, &plugins, element, strain, stepping, tol, &csv)?;
    } else if strain.is_small() {
        solver.rtol = 1e-10; // no Newton iteration corrects what is left
        beam.solve_linear(&mut data, &mut solver, free.as_mut())?;
    } else {
        let options = StaticsOptions {
            tol,
            max_iter: MAX_NEWTON,
            line_search: match args.line_search {
                true => LineSearch::WhenNeeded,
                false => LineSearch::Never,
            },
            ..Default::default()
        };
        beam.solve_nonlinear(
            &mut data,
            &plugins,
            &mut solver,
            free.as_mut(),
            &options,
            args.one_step,
        )?;
    }
    if args.dynamics.is_none() {
        solver.print_summary();
    }

    // equilibrium and stresses at the solution
    asm.upload_field(&data, names::DISPLACEMENT)?;
    asm.assemble();
    asm.run_stage(Stage::PostProcess);
    let r = asm.download_residual()?;
    asm.download_field(&mut data, "stress")?;
    let tip = beam.tip_of(&data).0;
    if args.dynamics.is_none() {
        let mut clamped = vec![false; r.len()];
        beam.bc.iter().for_each(|b| clamped[b.0] = true);
        let free = r.iter().zip(&clamped).filter(|r| !r.1);
        let free = free.fold(0.0, |m: f64, r| m.max(r.0.abs()));
        let reaction: f64 = (beam.bc.iter().filter(|b| b.0 % dim == up).map(|b| r[b.0])).sum();
        println!(
            "check   : max |R| at free dofs = {free:.2e} N, reaction Fz = {reaction:.4e} N (load {force:.4e} N)"
        );
        let compare = |name: &str, theory: f64| {
            let ratio = tip / theory;
            println!(
                "          {name:<15} {:.4e} m, ratio {ratio:.3}",
                theory * LEN
            );
        };
        println!("result  : tip deflection  {:.4e} m", tip * LEN);
        compare("Euler-Bernoulli", load.deflection() * beam.full());
        if !strain.is_small() {
            compare("elastica", elastica(load, beam.full()).0);
        }
    } else {
        println!("result  : tip deflection  {:.4e} m at the end", tip * LEN);
    }
    if von_mises {
        asm.download_field(&mut data, "von_mises")?;
        let vm = data.field("von_mises")?.data.iter().copied();
        let vm = vm.fold(0.0, f64::max);
        println!("          max von Mises (element average) {vm:.3e} Pa");
    }

    let file = folder.join("cantilever.vtk");
    io::write_vtk(&data, &file).map_err(|e| Error::Mesh(e.to_string()))?;
    println!(
        "wrote {} (undeformed mesh; warp by `displacement` to see the shape)",
        file.display()
    );
    if args.dynamics.is_none() {
        solver.print_memory(&data, Some(&asm));
    }
    Ok(())
}
