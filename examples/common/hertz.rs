//! Mesh and theory shared by the contact examples: a cylinder or a sphere on a block.

#![allow(dead_code)] // each example uses a part

#[path = "export.rs"]
pub mod export;

use crate::lagrangian::Strain;
use prisma::contact::{Contact, ContactStats, Iteration, SlaveNode};
use prisma::elements::SolidPlugin;
use prisma::elements::{Integration, Shape, Solid};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::model::ElementType;
use prisma::plugins::VonMisesPlugin;
use prisma::*;
use std::f64::consts::PI;

/// What `--shape` gives for both bodies, and `--shape-die` and `--shape-slab` for one. The
/// latter take precedence, in any order.
pub struct PerBody<T> {
    both: Option<T>,
    lower: Option<T>,
    upper: Option<T>,
}

impl<T: Copy> PerBody<T> {
    pub fn new() -> Self {
        Self {
            both: None,
            lower: None,
            upper: None,
        }
    }
    /// Whether `option` is one of these.
    pub fn has(option: &str) -> bool {
        option == "--shape" || Self::is_lower(option) || Self::is_upper(option)
    }
    fn is_lower(option: &str) -> bool {
        matches!(option, "--shape-slab" | "--shape-block")
    }
    fn is_upper(option: &str) -> bool {
        matches!(option, "--shape-die" | "--shape-round")
    }
    pub fn set(&mut self, option: &str, value: T) {
        let place = match option {
            _ if Self::is_lower(option) => &mut self.lower,
            _ if Self::is_upper(option) => &mut self.upper,
            _ => &mut self.both,
        };
        *place = Some(value);
    }
    /// For the lower and the upper body, `None` if not given.
    pub fn get(&self) -> [Option<T>; 2] {
        [self.lower.or(self.both), self.upper.or(self.both)]
    }
}

/// Element of a body: a shape, for the quadratic ones [modified](Solid::modified).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    Standard(Shape),
    Q4Incompatible,
}

impl Element {
    pub fn shape(self) -> Shape {
        match self {
            Self::Standard(shape) => shape,
            Self::Q4Incompatible => Shape::Q4,
        }
    }

    pub fn plane(value: &str) -> std::result::Result<Self, String> {
        match parse_shape("--shape", value) {
            Ok(element) if element.shape().dim() == 2 => Ok(element),
            _ => Err(format!("--shape {value}: expected q4i, q4, t3 or t6m")),
        }
    }

    pub fn name(self) -> String {
        if self == Self::Q4Incompatible {
            return "q4i".into();
        }
        let end = if self.shape().is_quadratic() { "m" } else { "" };
        format!("{}{end}", self.shape().name())
    }
    pub fn solid(self, strain: Strain) -> Result<Solid> {
        let solid = strain.elastic_element(self.shape())?;
        if self == Self::Q4Incompatible {
            solid.incompatible()
        } else if self.shape().is_quadratic() {
            solid.modified()
        } else {
            Ok(solid)
        }
    }
    pub fn element_type(self) -> ElementType {
        let integration = match self {
            Self::Q4Incompatible => Integration::Incompatible,
            _ if self.shape().is_quadratic() => Integration::Modified,
            _ => Integration::Full,
        };
        export::solid_type(self.shape(), integration)
    }
    /// Cells for as many nodes as `n` cells of a linear element have.
    fn cells(self, n: usize) -> usize {
        if self.shape().is_quadratic() {
            n.div_ceil(2)
        } else {
            n
        }
    }
}

/// The law of `elastic_element`, for an input file.
pub fn elastic(strain: Strain, [young, poisson]: [f64; 2]) -> prisma::model::Material {
    prisma::model::Material {
        law: Some(match strain.is_small() {
            true => prisma::model::Law::Elastic { young, poisson },
            false => prisma::model::Law::NeoHooke { young, poisson },
        }),
        ..Default::default()
    }
}

pub fn parse_shape(option: &str, name: &str) -> std::result::Result<Element, String> {
    let shape = match name.to_lowercase().as_str() {
        "t3" => Shape::T3,
        "t6m" => Shape::T6,
        "q4" => Shape::Q4,
        "q4i" => return Ok(Element::Q4Incompatible),
        "h8" => Shape::H8,
        "t4" => Shape::T4,
        "t10m" => Shape::T10,
        v => {
            return Err(format!(
                "{option} {v}: must be t3, t6m, q4, q4i, h8, t4 or t10m"
            ));
        }
    };
    Ok(Element::Standard(shape))
}

/// Shapes of the lower and the upper body. A body without one gets a quadrilateral or a
/// hexahedron. The dimension is `dim`, or that of the shapes, or 2.
pub fn choose_shapes(
    dim: Option<usize>,
    shapes: &PerBody<Element>,
) -> std::result::Result<[Element; 2], String> {
    let given = shapes.get();
    let first = given.iter().flatten().next();
    let dim = dim.or(first.map(|s| s.shape().dim())).unwrap_or(2);
    if let Some(s) = given.iter().flatten().find(|s| s.shape().dim() != dim) {
        return Err(format!(
            "{} is not a shape in {dim}-D; both bodies need the same dimension",
            s.name()
        ));
    }
    let default = if dim == 2 { Shape::Q4 } else { Shape::H8 };
    Ok(given.map(|s| s.unwrap_or(Element::Standard(default))))
}

/// Radius of the round body in mm.
pub const RADIUS: f64 = 50.0;
/// Height of each body, and its width on each side of the axis.
pub const SIZE: f64 = 20.0;

/// Contact of two half-spaces, one of them round, without friction (Hertz 1882).
pub struct Hertz {
    pub dim: usize,
    /// `1 / E*`
    pub compliance: f64,
}

impl Hertz {
    /// For `[E, nu]` of the two bodies.
    pub fn new(dim: usize, bodies: [[f64; 2]; 2]) -> Self {
        let part = |[young, poisson]: [f64; 2]| (1.0 - poisson * poisson) / young;
        Self {
            dim,
            compliance: part(bodies[0]) + part(bodies[1]),
        }
    }
    /// Force for the contact radius `a`.
    pub fn force(&self, a: f64) -> f64 {
        match self.dim {
            2 => PI * a * a / (4.0 * RADIUS * self.compliance),
            _ => 4.0 * a.powi(3) / (3.0 * RADIUS * self.compliance),
        }
    }
    /// Contact radius (half the width in 2-D) for a force on a sphere, or on 1 mm of a
    /// cylinder.
    pub fn radius(&self, force: f64) -> f64 {
        match self.dim {
            2 => (4.0 * force * RADIUS * self.compliance / PI).sqrt(),
            _ => (0.75 * force * RADIUS * self.compliance).cbrt(),
        }
    }
    /// Pressure at the distance `r` from the axis.
    pub fn pressure(&self, force: f64, r: f64) -> f64 {
        let a = self.radius(force);
        let largest = match self.dim {
            2 => 2.0 * force / (PI * a),
            _ => 1.5 * force / (PI * a * a),
        };
        largest * (1.0 - (r / a).powi(2)).max(0.0).sqrt()
    }
}

/// Position in the mesh for `v` from 0 to 1. The outermost cells are about 20 times as
/// large as those at the axis.
fn grade(v: f64) -> f64 {
    SIZE * (3.7 * v).sinh() / 3.7f64.sinh()
}

/// Height of the lower face of the round body.
pub fn face(x: &[f64]) -> f64 {
    RADIUS - (RADIUS * RADIUS - distance(x).powi(2)).sqrt()
}

/// Block or `round` body with small elements near the contact. `n` are the cells in each
/// direction, the height last, half as many for quadratic elements. The mesh begins at the planes `x_i = 0`, or with `both`
/// it extends to both sides of the axis in the direction x.
pub fn body(element: Element, n: [usize; 2], round: bool, both: bool) -> (Vec<f64>, Vec<u32>) {
    let (shape, n) = (element.shape(), n.map(|n| element.cells(n)));
    let d = shape.dim();
    let across = if both { 2 * n[0] } else { n[0] };
    let cells = match d {
        2 => [across, n[1], 0],
        _ => [across, n[0], n[1]],
    };
    let (mut coords, conn) = mesh_gen::box_mesh(shape, cells, [1.0; 3]);
    for p in coords.chunks_mut(d) {
        if both {
            p[0] = 2.0 * p[0] - 1.0;
        }
        (p[..d - 1].iter_mut()).for_each(|x| *x = grade(x.abs()).copysign(*x));
        let t = p[d - 1];
        p[d - 1] = match round {
            false => -grade(1.0 - t),
            true => {
                let face = face(p);
                face + (SIZE - face) * grade(t) / SIZE
            }
        };
    }
    (coords, conn)
}

/// Distance from the axis.
pub fn distance(x: &[f64]) -> f64 {
    x[..x.len() - 1].iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Lower the round body, whose nodes begin with `first`, until the first node of the slave
/// is in contact. The mean gap that the mortar method assigns to a node can be above zero
/// although the bodies touch, if their elements differ. Then nothing would hold the round
/// body at the start. Returns the distance, 0 if there was contact.
pub fn close_gap(data: &mut GlobalData, contact: &Contact, first: usize) -> Result<f64> {
    let (d, x) = (data.dim, data.coords());
    let gap = |s: &SlaveNode| -> f64 {
        let along = |n: u32| {
            (0..d)
                .map(|i| s.normal[i] * x.get(n as usize, i))
                .sum::<f64>()
        };
        let master: f64 = s.master.iter().map(|&(n, m)| m * along(n)).sum();
        master / s.area - along(s.node)
    };
    let least = (contact.nodes().iter())
        .map(gap)
        .fold(f64::INFINITY, f64::min);
    if least < 1e-12 * SIZE {
        return Ok(0.0);
    }
    let x = data.field_mut(names::COORDS)?;
    for n in first..x.len_entities() {
        let height = x.get(n, d - 1);
        x.set(n, d - 1, height - least);
    }
    Ok(least)
}

/// Position of a node in the deformed state.
pub fn deformed(data: &GlobalData, node: u32) -> Vec<f64> {
    let u = data.field(names::DISPLACEMENT).expect("always there");
    let x = data.coords().entity(node as usize);
    x.iter()
        .zip(u.entity(node as usize))
        .map(|(x, u)| x + u)
        .collect()
}

/// Slave nodes on the axis x, from left to right: `x` in the deformed state and the index
/// of the node.
pub fn line(data: &GlobalData, contact: &Contact) -> Vec<(f64, usize)> {
    let mut line: Vec<(f64, usize)> = (contact.nodes().iter().enumerate())
        .filter(|(_, s)| {
            let x = data.coords().entity(s.node as usize);
            x[1..x.len() - 1].iter().all(|y| y.abs() < 1e-9)
        })
        .map(|(a, s)| (deformed(data, s.node)[0], a))
        .collect();
    line.sort_by(|a, b| a.0.total_cmp(&b.0));
    line
}

/// What the line search did, over all increments.
#[derive(Default)]
pub struct Steps {
    taken: usize,
    shortened: usize,
}

impl Steps {
    pub fn add(&mut self, stats: &ContactStats) {
        self.taken += stats.steps.len();
        self.shortened += stats.steps.iter().filter(|s| **s < 1.0).count();
    }
    pub fn print(&self, on: bool) {
        println!(
            "            line search {}: {} of {} Newton steps taken in full",
            if on { "on" } else { "off" },
            self.taken - self.shortened,
            self.taken
        );
    }
}

/// Largest `--press` in mm. The strain is no longer small well before that.
pub const MAX_PRESS: f64 = 2.0;

/// Surfaces further apart than this, in mm, never touch when pressed by `press`.
pub fn reach(press: Option<f64>) -> f64 {
    1.0 + press.unwrap_or(0.0)
}

/// Hertz assumes a contact that is much smaller than the bodies.
pub fn warn_if_large(radius: f64) {
    if radius > 0.25 * SIZE {
        println!(
            "warning   : the contact radius {radius:.1} mm is not small compared to the \
             bodies ({SIZE} mm); the theory does not apply"
        );
    }
}

/// Print what the columns of [`print_newton`] mean.
pub fn explain_newton() {
    println!(
        "\nEach step lists its Newton iterations:\n  \
         step length  1 for a full step, less if the line search shortened it\n  \
         PCG          iterations of the linear solver\n  \
         |R|          forces out of balance, then relative to all forces\n  \
         overlap      how far the bodies still penetrate; has to vanish like |R|\n  \
         stick, slip  nodes in contact without and with sliding; without friction all slip"
    );
}

/// Print every iteration of Newton's method in an increment.
pub fn print_newton(title: &str, log: &[Iteration], result: &Result<ContactStats>) {
    println!("\n{title}");
    println!(
        "   iteration  step length    PCG       |R|   relative   overlap [mm]   contact  stick   slip"
    );
    for (i, it) in log.iter().enumerate() {
        let (name, step, pcg) = match i {
            0 => ("start".into(), String::new(), String::new()),
            _ => (
                i.to_string(),
                format!("{:.4}", it.step),
                it.linear_iterations.to_string(),
            ),
        };
        let search = match it.backtracks {
            0 => String::new(),
            n => format!("  line search: shortened {n}x"),
        };
        println!(
            "{name:>12}  {step:>11}  {pcg:>5}  {:8.1e}   {:8.1e}   {:12.1e}  {:8}  {:5}  {:5}{search}",
            it.force,
            it.residual,
            it.penetration,
            it.active,
            it.stick,
            it.active - it.stick
        );
    }
    match result {
        Ok(s) => match s.steps.iter().filter(|s| **s < 1.0).count() {
            0 => println!("   converged with full steps"),
            n => println!("   converged, {n} steps shortened by the line search"),
        },
        Err(e) => println!("   failed: {e}"),
    }
}

/// Register each distinct solid once. Von Mises output needs Cauchy stress.
pub fn add_bodies(
    data: &mut GlobalData,
    plugins: &mut PluginManager,
    [lower_shape, upper_shape]: [Element; 2],
    [lower, upper]: [&[u32]; 2],
    strain: Strain,
) -> Result<[std::ops::Range<usize>; 2]> {
    let mut add = |name: &str, element: Element, conn: &[u32]| {
        let solid = element.solid(strain)?;
        let mut kernels = vec![ElementKernel::name(&solid)];
        if strain != Strain::Total {
            kernels.push("von_mises");
        }
        data.add_block(name, element.shape().num_nodes(), conn, &kernels)
    };
    let block = add("block", lower_shape, lower)?;
    let punch = add("round", upper_shape, upper)?;
    plugins.add(SolidPlugin::from(lower_shape.solid(strain)?))?;
    if upper_shape != lower_shape {
        plugins.add(SolidPlugin::from(upper_shape.solid(strain)?))?;
    }
    if strain != Strain::Total {
        plugins.add(VonMisesPlugin)?;
    }
    Ok([block, punch])
}

/// The model of the block and the round body, whose elements begin with `first`, for an input
/// file.
pub fn two_bodies(
    data: &GlobalData,
    [lower, upper]: [Element; 2],
    first: usize,
    strain: Strain,
    [block, round]: [[f64; 2]; 2],
) -> Model {
    let body = |name, elems, element: Element, constants| export::Body {
        name,
        elems,
        element: element.element_type(),
        material: elastic(strain, constants),
    };
    let round = body("ROUND", first..data.num_elements(), upper, round);
    export::bodies(data, vec![body("BLOCK", 0..first, lower, block), round])
}

pub fn assembler<'a>(
    ctx: Option<&'a GpuContext>,
    data: &GlobalData,
    plugins: &PluginManager,
    precision: Precision,
    matrix_free: bool,
) -> Result<Option<GpuAssembler<'a>>> {
    let build = if matrix_free {
        GpuAssembler::matrix_free
    } else {
        GpuAssembler::with_precision
    };
    ctx.map(|ctx| build(ctx, data, plugins, precision))
        .transpose()
}

pub fn device(
    cpu: bool,
    gpu_solve: bool,
    default: crate::precision::Default,
) -> Result<(Option<GpuContext>, Precision)> {
    if !gpu_solve {
        return crate::precision::device(cpu, default);
    }
    if cpu {
        return Err(Error::Input("choose one of --cpu and --gpu-solve".into()));
    }
    let ctx = GpuContext::new()?;
    let precision = crate::precision::wanted()
        .map_err(Error::Input)?
        .unwrap_or_else(|| {
            if ctx.supports_f64() {
                Precision::F64
            } else {
                Precision::F32
            }
        });
    if precision == Precision::F64 && !ctx.supports_f64() {
        return Err(Error::Gpu(format!(
            "{} does not support --f64",
            ctx.describe()
        )));
    }
    Ok((Some(ctx), precision))
}

pub fn solver<'a>(
    contact: Contact<'a>,
    gpu: Option<(&'a GpuContext, &'a GpuAssembler<'a>)>,
    matrix_free: bool,
    gpu_solve: bool,
) -> (Contact<'a>, &'static str) {
    let contact = match gpu {
        Some((ctx, asm)) if gpu_solve => contact.gpu_solve(ctx, asm),
        Some(gpu) => contact.gpu(Some(gpu)),
        None if matrix_free => contact.matrix_free(),
        None => contact,
    };
    let name = match (matrix_free, gpu.is_some()) {
        (true, true) if gpu_solve => "matrix-free GPU PCG with Jacobi",
        (true, true) => "matrix-free CPU PCG with Jacobi and GPU element products",
        (true, false) => "matrix-free CPU PCG with Jacobi",
        (false, true) => "GPU PCG with SA-AMG",
        (false, false) => "CPU PCG with SA-AMG",
    };
    println!("solver    : {name}");
    (contact, name)
}
