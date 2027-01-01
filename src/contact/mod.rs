//! Contact of two bodies whose meshes do not match, with or without friction, by the
//! mortar method.
//!
//! ```no_run
//! # use prisma::{contact::*, *};
//! # fn f(data: &mut GlobalData, plugins: &PluginManager, bc: &[(usize, f64)],
//! #      lower: std::ops::Range<usize>, upper: std::ops::Range<usize>) -> Result<()> {
//! // `lower` and `upper` are the ranges of elements returned by `add_block`
//! let slave = Surface::boundary(data, lower, |x| x[1] == 0.0)?;
//! let master = Surface::boundary(data, upper, |x| x[1] < 0.5)?;
//! let mut contact = Contact::new(data, &slave, &master, bc, 0.5)?.friction(0.3);
//! // `external_force` holds the load, `displacement` the state to start from
//! let stats = contact.solve(data, plugins, bc, &ContactOptions::default())?;
//! println!("{} nodes in contact", stats.active);
//! # Ok(()) }
//! ```
//!
//! # Method
//!
//! The pressure `p` on the slave surface is a Lagrange multiplier. The gap may not
//! be negative on average, weighted with the shape function of each multiplier
//! ([`mortar`]), and the pressure acts only where it is zero:
//!
//! ```text
//! g_a = n_a . (sum_b M_ab x_b - D_a x_a) >= 0,   p_a >= 0,   p_a g_a = 0
//! ```
//!
//! * **Dual shape functions** (Wohlmuth 2000) make `D` diagonal. The normal
//!   displacement of a slave node in contact then follows from the master nodes alone,
//!   and is eliminated together with the pressure: `u = T v + c`. What is left,
//!   `T^T K T`, is as large as `K` and symmetric positive definite, so conjugate
//!   gradients and SA-AMG work as they do without contact.
//! * **Active set** (Hueeber and Wohlmuth 2005): a node in contact is released if
//!   its pressure is negative, and one with a negative gap comes into contact. This is
//!   a Newton method for the conditions above, and runs in one loop with that for
//!   the material.
//!
//! The meshes may be arbitrarily different. A uniform pressure is transferred exactly.
//!
//! # Sliding
//!
//! `D`, `M`, the normals and the gaps are those of the deformed bodies. They are
//! integrated again each time contact and friction have settled, until nothing changes, so
//! both act where the bodies touch now. The derivatives of `D`, `M` and the normals are
//! left out: the matrix stays symmetric and the solution is the same, but convergence is
//! linear, as with friction. The pressure is a force per deformed area.
//!
//! [`Contact::small_sliding`] keeps the integrals of the undeformed bodies. This takes
//! fewer iterations, and is consistent with the theory of small displacements, but only
//! right as long as the bodies slide much less than the length of an element.
//!
//! # Line search
//!
//! For a material that is not linear a full Newton step can go too far. The line search
//! compares the work of the internal forces along the step with the prediction `du . K du`
//! of the tangent: with the new contact forces, `du . (R(u + s du) - R(u)) - du . K du`
//! is zero at the best length `s`. The step is shortened while this is more than 0.8 of
//! the prediction. With a linear material it is zero for `s = 1`, so all steps are full,
//! whatever the contact does: the active set needs no shorter steps, and gets none.
//! With [smooth friction](Contact::creep) its work, for the present pressure, counts too.
//!
//! After a shortened step gaps are closed and displacements prescribed only in part.
//! The solution therefore always ends with a full step.
//!
//! # Friction
//!
//! [`Contact::friction`] adds Coulomb's law for the traction `t` along the surface and the
//! slip `w` of the slave relative to the master:
//!
//! ```text
//! |t| <= mu p,   w = 0 where |t| < mu p (stick),   t = mu p w / |w| elsewhere (slip)
//! ```
//!
//! * `t` is a multiplier like `p`. Where a node **sticks**, its whole displacement
//!   follows from the master nodes and is eliminated.
//! * Where it **slips**, `t` is a load. In 3-D its direction is found with the other
//!   unknowns, which adds a symmetric positive semidefinite matrix.
//! * The bound `mu p` is that of the last iteration. The exact derivative of `p` would
//!   make the matrix unsymmetric; without it conjugate gradients still work, at the
//!   price of linear instead of quadratic convergence. This is a fixed point iteration,
//!   which need not converge for large `mu`.
//! * **History:** `w` counts from the start of each load increment, so the result
//!   depends on the path, as friction does. Use small increments where the direction
//!   of the slip or the size of the contact changes.
//! * **Smooth friction:** a soft body, such as a thin beam, can overshoot when a node changes
//!   from stick to slip, which then changes back, for ever. [`Contact::creep`] replaces the two
//!   states by `t = mu p w / sqrt(w^2 + c^2)`. No node sticks completely: they creep under a small
//!   load, by up to about `c` in every increment. Nodes with a slip up to `c` count as sticking. Its derivative is
//!   symmetric and positive, so conjugate gradients still work.
//! * **Rotation:** `w` is the change of the way from a point of the master to the slave node
//!   in a frame that turns with the surface. Bodies that turn together do not slip. In 3-D
//!   this holds for a rotation of the normal, not for one about it.
//! * **Another start:** [`Contact::solve_from`] starts Newton's method from a guess, for
//!   increments with large motion. The slip still counts from `displacement`.
//!
//! # Limits
//!
//! * The bodies may slide any distance, but not turn over within one increment. Whether
//!   their strain may be large depends on their elements.
//! * One pair of surfaces. Both may belong to the same body if they share no nodes, see the
//!   examples `self_contact` and `overload_stop`. A surface is not searched for contact with itself.
//! * Elements with straight edges: `Q4` (plane strain or plane stress), `H8`, `T4`, and the
//!   modified `T6` and `T10` ([`Solid::modified`](crate::elements::Solid::modified)), which are linear
//!   between neighbouring nodes.
//!   With another `thickness` than 1 the pressure is multiplied by it.
//! * Axisymmetric elements need [`Contact::axisymmetric`]. The force along the radius that
//!   [`Contact::force`] then returns is a sum over the ring without direction.

mod matrix_free;
pub mod mortar;
pub mod shell;

pub use mortar::{SlaveNode, Surface};

use crate::amg::sparse::{CsrRef, SpMat, axpy, dot as dot_n};
use crate::amg::{Amg, AmgOptions, DofBlocks, NearNullspace};
use crate::cpu::CpuAssembler;
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::gpu::{GpuAssembler, GpuContext, GpuPcg, GpuPreconditioner, Precision};
use crate::memory::MemoryReport;
use crate::plugin::PluginManager;
use crate::solver::{apply_dirichlet, pcg_with};
use crate::sparsity::{CsrMatrix, CsrPattern};
use crate::statics::LineSearch;
use mortar::{V3, dot, position};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

/// Nodal field with the pressure at slave nodes, zero elsewhere.
pub const PRESSURE: &str = "contact_pressure";
/// Nodal field with the gap at slave nodes, a mean around the node. Zero elsewhere.
pub const GAP: &str = "contact_gap";
/// Nodal vector field with the friction per area by which the slave drags the master.
pub const FRICTION: &str = "contact_friction";
/// Nodal field with the [`Status`]: 0 open, 1 stick, 2 slip.
pub const STATUS: &str = "contact_status";

/// State of a slave node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Status {
    #[default]
    Open,
    /// In contact, without relative motion.
    Stick,
    /// In contact and free to slide, the only state in contact without friction.
    Slip,
}

impl Status {
    pub fn closed(self) -> bool {
        self != Status::Open
    }
}

/// Friction at a slipping node for the next linear solve: the traction
/// `bound * along + stiffness * w + ease * dw`, with the part of the slip `w` across `along`,
/// and the part of its change `dw` along it.
#[derive(Clone, Copy, Default)]
struct Slide {
    along: V3,
    bound: f64,
    stiffness: f64,
    /// Only with [`Contact::creep`].
    ease: f64,
}

/// Residual at which the surfaces are integrated again.
const SETTLED: f64 = 1e-2;

type M3 = [V3; 3];

fn times(m: &M3, v: V3) -> V3 {
    m.map(|r| dot(r, v))
}
fn length(v: V3) -> f64 {
    dot(v, v).sqrt()
}

fn norm(v: &[f64]) -> f64 {
    dot_n(v, v).sqrt()
}

#[derive(Clone, Copy, Debug)]
pub struct ContactOptions {
    /// Converged when the active set stays the same and the forces that are out of
    /// balance are at most this, relative to all forces, those of the supports and
    /// the contact included. Or, where round-off does not allow this, when the last
    /// correction is at most this relative to the displacement. The gaps of nodes in contact have to
    /// be closed to the same accuracy. About 1e-4 for assembly in f32.
    pub tol: f64,
    /// Linear solves without line search before giving up.
    pub max_iter: usize,
    /// The same with line search, which needs more in large increments.
    pub max_iter_line_search: usize,
    pub line_search: LineSearch,
    /// Tolerance of the linear solver.
    pub linear_tol: f64,
}

impl Default for ContactOptions {
    fn default() -> Self {
        Self {
            tol: 1e-8,
            max_iter: 40,
            max_iter_line_search: 80,
            line_search: LineSearch::WhenNeeded,
            linear_tol: 1e-10,
        }
    }
}

/// State after an iteration of Newton's method, see [`Contact::log`].
#[derive(Clone, Copy, Debug)]
pub struct Iteration {
    /// Length of the step that led here, 1 for a full one. 0 at the start.
    pub step: f64,
    /// How often the line search shortened it.
    pub backtracks: usize,
    /// Iterations of the linear solver.
    pub linear_iterations: usize,
    /// Norm of the forces that are out of balance.
    pub force: f64,
    /// The same relative to all forces, as in [`ContactStats::residual`].
    pub residual: f64,
    /// Largest overlap of the bodies, a mean around a slave node. The forces do not show
    /// it: they can be in balance while the bodies still overlap.
    pub penetration: f64,
    /// Nodes in contact, and those of them that stick.
    pub active: usize,
    pub stick: usize,
}

#[derive(Clone, Debug, Default)]
pub struct ContactStats {
    /// Whether the attempt that converged used the line search. The other values are
    /// those of this attempt.
    pub line_search: bool,
    /// Linear solves of an attempt without line search that failed before.
    pub discarded: usize,
    /// Length of each step, 1 for a full one.
    pub steps: Vec<f64>,
    /// How often a step was shortened.
    pub backtracks: usize,
    /// Linear solves.
    pub iterations: usize,
    /// Iterations of the linear solver, all solves together.
    pub linear_iterations: usize,
    /// Nodes in contact after each linear solve. The first entry is the start.
    pub history: Vec<usize>,
    /// Nodes in contact at the end.
    pub active: usize,
    /// Those of them that stick. Zero without friction.
    pub stick: usize,
    /// Largest slip of a node in contact in this increment. Zero without friction.
    pub slip: f64,
    /// Work of the friction in this increment, turned into heat.
    pub dissipated: f64,
    /// Forces out of balance at the end, relative to all forces. Without any force
    /// this is round-off divided by round-off.
    pub residual: f64,
    pub assembly_seconds: f64,
    /// Elimination of the contact constraints and setup of the AMG.
    pub setup_seconds: f64,
    /// Iterations of the linear solver.
    pub solve_seconds: f64,
}

/// Contact between a slave and a master surface. It keeps the set of nodes in contact
/// from one load increment to the next.
pub struct Contact<'a> {
    slave: Surface,
    master: Surface,
    reach: f64,
    /// Integrate over the undeformed bodies only.
    small_sliding: bool,
    /// x is the radius.
    axisymmetric: bool,
    /// Prescribed dofs given to `new`.
    fixed: Vec<bool>,
    /// Of the bodies as they were last integrated.
    nodes: Vec<SlaveNode>,
    status: Vec<Status>,
    pressure: Vec<f64>,
    /// Coefficient of friction.
    mu: f64,
    /// Slip over which the friction builds up, 0 for the law of Coulomb.
    creep: f64,
    /// Friction per area, of the slave on the master.
    friction: Vec<V3>,
    /// Work of the friction at each slave node in the last increment.
    heat: Vec<f64>,
    /// Part of the slip that does not depend on the displacement: see [`turning`](Self::turning).
    turned: Vec<V3>,
    /// Stiffness of each slave node, to compare slip with friction.
    stiffness: HashMap<u32, f64>,
    /// Gaps up to this count as closed at the start of an increment.
    touch: f64,
    gpu: Option<(&'a GpuContext, &'a GpuAssembler<'a>)>,
    cpu: Option<CpuAssembler>,
    free: Option<matrix_free::Operator<'a>>,
    log: Vec<Iteration>,
    /// Of the last linear solve.
    hierarchy: String,
    memory: Vec<MemoryReport>,
}

impl<'a> Contact<'a> {
    /// Integrate over the common part of the two surfaces and register the fields
    /// [`PRESSURE`], [`GAP`], [`FRICTION`] and [`STATUS`]; create a [`GpuAssembler`] after this.
    ///
    /// The slave should be the surface with the finer mesh or of the softer body.
    /// Parts further apart than `reach` never come into contact. `prescribed` has the
    /// dofs that will be prescribed: the normal of a slave node gets no component along
    /// them, which is what a symmetry plane needs.
    pub fn new(
        data: &mut GlobalData,
        slave: &Surface,
        master: &Surface,
        prescribed: &[(usize, f64)],
        reach: f64,
    ) -> Result<Self> {
        let contact = Self::new_apart(data, slave, master, prescribed, reach)?;
        if contact.nodes.is_empty() {
            return Err(Error::Mesh(format!(
                "the contact surfaces do not face each other within {reach}"
            )));
        }
        Ok(contact)
    }

    /// Like [`new`](Self::new), for surfaces that need not face each other within `reach`
    /// yet, such as the two sides of a strip that will be wound up. They must not come
    /// closer by more than `reach` within one increment, or they pass each other unseen.
    /// Not for [`small_sliding`](Self::small_sliding), which never looks again.
    pub fn new_apart(
        data: &mut GlobalData,
        slave: &Surface,
        master: &Surface,
        prescribed: &[(usize, f64)],
        reach: f64,
    ) -> Result<Self> {
        if data.ndof_per_node != data.dim || !(2..=3).contains(&data.dim) {
            return Err(Error::Mesh(
                "contact needs the displacements as only dofs, in 2-D or 3-D".into(),
            ));
        }
        let mut fixed = vec![false; data.num_dofs()];
        prescribed.iter().for_each(|&(d, _)| fixed[d] = true);
        let x = &data.coords().data;
        let nodes = mortar::interface(data.dim, x, slave, master, &fixed, reach, false)?;
        data.register_field(FieldSpec::node(PRESSURE, 1))?;
        data.register_field(FieldSpec::node(GAP, 1))?;
        data.register_field(FieldSpec::node(FRICTION, data.dim))?;
        data.register_field(FieldSpec::node(STATUS, 1))?;
        let size = (data.coords().data.iter()).fold(0.0f64, |m, x| m.max(x.abs()));
        Ok(Self {
            status: vec![Status::Open; nodes.len()],
            pressure: vec![0.0; nodes.len()],
            mu: 0.0,
            friction: vec![[0.0; 3]; nodes.len()],
            heat: vec![0.0; nodes.len()],
            turned: Vec::new(),
            creep: 0.0,
            stiffness: HashMap::new(),
            slave: slave.clone(),
            master: master.clone(),
            reach,
            small_sliding: false,
            axisymmetric: false,
            fixed,
            nodes,
            touch: 1e-10 * size,
            gpu: None,
            cpu: None,
            free: None,
            log: Vec::new(),
            hierarchy: String::new(),
            memory: Vec::new(),
        })
    }
    /// Use the GPU for assembly and the assembled solve. With
    /// [`GpuAssembler::matrix_free`], the GPU evaluates element products and
    /// the host applies the constraints and runs Jacobi PCG.
    pub fn gpu(mut self, gpu: Option<(&'a GpuContext, &'a GpuAssembler<'a>)>) -> Self {
        self.gpu = gpu;
        self.free = gpu
            .filter(|(_, asm)| asm.is_matrix_free())
            .map(|_| Default::default());
        self
    }

    /// Run PCG on the GPU for either assembler. With a matrix-free assembler,
    /// apply the mortar and friction maps on the device in every iteration.
    pub fn gpu_solve(self, ctx: &'a GpuContext, asm: &'a GpuAssembler<'a>) -> Self {
        let mut contact = self.gpu(Some((ctx, asm)));
        if let Some(op) = &mut contact.free {
            op.device_solve = true;
        }
        contact
    }

    /// Use element products and Jacobi PCG on the host without global stiffness
    /// storage. On the GPU, select this path with GpuAssembler::matrix_free.
    pub fn matrix_free(mut self) -> Self {
        self.gpu = None;
        self.free = Some(Default::default());
        self.cpu = None;
        self
    }

    /// Coefficient of Coulomb friction, 0 by default.
    pub fn friction(mut self, mu: f64) -> Self {
        assert!(mu >= 0.0 && mu.is_finite(), "coefficient of friction {mu}");
        self.mu = mu;
        self
    }

    /// Smooth friction: `t = mu p w / sqrt(w^2 + length^2)` instead of Coulomb's law, which it
    /// approaches for slips `w` in an increment that are large against `length`. 0, the default,
    /// is Coulomb's law. See the [module docs](self#friction).
    pub fn creep(mut self, length: f64) -> Self {
        assert!(
            length >= 0.0 && length.is_finite(),
            "length of creep {length}"
        );
        self.creep = length;
        self
    }

    /// For [axisymmetric elements](crate::elements::Solid::axisymmetric): areas and forces are
    /// those of the whole ring. Call it before the first [`solve`](Self::solve). Fails in 3-D.
    pub fn axisymmetric(mut self, data: &GlobalData) -> Result<Self> {
        if data.dim != 2 {
            return Err(Error::Mesh("axisymmetric contact needs a 2-D model".into()));
        }
        self.axisymmetric = true;
        let (x, slave, master) = (&data.coords().data, &self.slave, &self.master);
        self.nodes = mortar::interface(2, x, slave, master, &self.fixed, self.reach, true)?;
        let n = self.nodes.len();
        (self.status, self.pressure) = (vec![Status::Open; n], vec![0.0; n]);
        (self.friction, self.heat) = (vec![[0.0; 3]; n], vec![0.0; n]);
        Ok(self)
    }

    /// Keep the contact integrals of the undeformed bodies, see the
    /// [module docs](self#sliding).
    pub fn small_sliding(mut self) -> Self {
        self.small_sliding = true;
        self
    }

    /// Slave nodes that face the master surface, after [`solve`](Self::solve) those of
    /// the deformed bodies.
    pub fn nodes(&self) -> &[SlaveNode] {
        &self.nodes
    }
    /// State of each of [`nodes`](Self::nodes).
    pub fn status(&self) -> &[Status] {
        &self.status
    }
    /// Pressure at each of [`nodes`](Self::nodes).
    pub fn pressure(&self) -> &[f64] {
        &self.pressure
    }
    /// Friction per area at each of [`nodes`](Self::nodes), with which the slave drags
    /// the master.
    pub fn traction(&self) -> &[[f64; 3]] {
        &self.friction
    }
    /// Work of the friction at each of [`nodes`](Self::nodes) in the increment of the last
    /// [`solve`](Self::solve), turned into heat. Adds up to [`ContactStats::dissipated`].
    pub fn friction_heat(&self) -> &[f64] {
        &self.heat
    }
    /// Force of the slave on the master, pressure and friction.
    pub fn force(&self) -> [f64; 3] {
        let part = |i: usize| {
            (self.nodes.iter().zip(&self.pressure).zip(&self.friction))
                .map(|((s, p), t)| s.area * (p * s.normal[i] + t[i]))
                .sum()
        };
        [part(0), part(1), part(2)]
    }
    /// Every iteration of the last attempt of [`solve`](Self::solve), the start first,
    /// also if it failed.
    pub fn log(&self) -> &[Iteration] {
        &self.log
    }
    /// The AMG of the last linear solve.
    pub fn hierarchy(&self) -> &str {
        &self.hierarchy
    }
    /// Memory of the assembler on the host and of the last linear solve.
    pub fn memory_reports(&self) -> &[MemoryReport] {
        &self.memory
    }

    /// Integrate over the surfaces of the bodies displaced by `u`. The state of the nodes
    /// is kept. `false` if a node that was in contact does not face the master any more.
    fn integrate(&mut self, data: &GlobalData, u: &[f64], held: &[bool]) -> Result<bool> {
        let mut x = data.coords().data.clone();
        axpy(1.0, u, &mut x);
        let (slave, master) = (&self.slave, &self.master);
        let nodes = mortar::interface(
            data.dim,
            &x,
            slave,
            master,
            held,
            self.reach,
            self.axisymmetric,
        )?;
        let old: HashMap<u32, usize> = (self.nodes.iter().enumerate())
            .map(|(a, s)| (s.node, a))
            .collect();
        let from: Vec<Option<usize>> = nodes.iter().map(|s| old.get(&s.node).copied()).collect();
        let closed = |status: &[Status]| status.iter().filter(|s| s.closed()).count();
        let before = closed(&self.status);
        let status = |a: &Option<usize>| a.map_or(Status::Open, |a| self.status[a]);
        self.status = from.iter().map(status).collect();
        self.pressure = (from.iter())
            .map(|a| a.map_or(0.0, |a| self.pressure[a]))
            .collect();
        self.friction = (from.iter())
            .map(|a| a.map_or([0.0; 3], |a| self.friction[a]))
            .collect();
        self.nodes = nodes;
        Ok(closed(&self.status) == before)
    }

    /// Mean gap at each slave node.
    fn gaps(&self, data: &GlobalData, u: &[f64]) -> Vec<f64> {
        let dim = data.dim;
        // along `n`, relative to the slave node, so that no digits are lost
        let along = |s: &SlaveNode, node: u32| {
            let x = &data.coords().data;
            let (x, o) = (position(dim, x, node), position(dim, x, s.node));
            let u = |n: u32, c: usize| u[n as usize * dim + c];
            (0..dim)
                .map(|c| s.normal[c] * ((x[c] - o[c]) + (u(node, c) - u(s.node, c))))
                .sum::<f64>()
        };
        (self.nodes.iter())
            .map(|s| s.master.iter().map(|&(b, m)| m * along(s, b)).sum::<f64>() / s.area)
            .collect()
    }

    /// Projection onto the directions in which friction can act on a slave node: along
    /// the surface, without those that a support holds.
    fn tangent(s: &SlaveNode, dim: usize, held: &[bool]) -> M3 {
        let mut m = [[0.0; 3]; 3];
        for i in (0..dim).filter(|&i| !held[s.node as usize * dim + i]) {
            m[i][i] = 1.0;
            (0..dim).for_each(|j| m[i][j] -= s.normal[i] * s.normal[j]);
        }
        m
    }
    /// Projection onto the directions that are eliminated in the state `status`.
    fn eliminated(s: &SlaveNode, status: Status, tangent: &M3) -> M3 {
        let mut m = match status {
            Status::Open => return [[0.0; 3]; 3],
            Status::Stick => *tangent,
            Status::Slip => [[0.0; 3]; 3],
        };
        for i in 0..3 {
            (0..3).for_each(|j| m[i][j] += s.normal[i] * s.normal[j]);
        }
        m
    }
    /// What to add to the relative displacement since `start` to get the slip, for bodies
    /// that turn: with the way `d` from the master to the slave node at the start, and the
    /// rotation `Q` of the surface since then, the slip is the part of `d + du - Q d` along the
    /// surface. This is `d - Q d`. Without it, a gap that turns would count as slip.
    fn turning(&self, data: &GlobalData, start: &[f64], u: &[f64], tangents: &[M3]) -> Vec<V3> {
        let at = |u: &[f64]| {
            let mut x = data.coords().data.clone();
            axpy(1.0, u, &mut x);
            x
        };
        let (old, new) = (at(start), at(u));
        let [before, after] = [&old, &new].map(|x| mortar::normals(data.dim, x, &self.slave));
        (self.nodes.iter().zip(tangents))
            .map(|(s, tangent)| {
                let own = position(data.dim, &old, s.node);
                let mut d = [0.0; 3];
                for &(b, m) in &s.master {
                    let other = position(data.dim, &old, b);
                    (0..3).for_each(|i| d[i] += m / s.area * (own[i] - other[i]));
                }
                let q = mortar::turned(d, before[&s.node], after[&s.node]);
                times(tangent, [0, 1, 2].map(|i| d[i] - q[i]))
            })
            .collect()
    }
    /// Displacement of each slave node relative to the master, along the surface.
    fn relative(&self, dim: usize, tangents: &[M3], u: &[f64]) -> Vec<V3> {
        let at = |n: u32| {
            let u = &u[n as usize * dim..][..dim];
            [u[0], u[1], u.get(2).copied().unwrap_or(0.0)]
        };
        (self.nodes.iter().zip(tangents))
            .map(|(s, tangent)| {
                let own = at(s.node);
                let mut d = [0.0; 3];
                for &(b, m) in &s.master {
                    let other = at(b);
                    (0..3).for_each(|i| d[i] += m / s.area * (own[i] - other[i]));
                }
                times(tangent, d)
            })
            .collect()
    }
    /// Add the forces on both bodies, as part of `f_int`, that the traction `t` of the
    /// slave on the master causes.
    fn add_traction(s: &SlaveNode, dim: usize, t: V3, force: &mut [f64]) {
        for c in 0..dim {
            force[s.node as usize * dim + c] += s.area * t[c];
            for &(b, m) in &s.master {
                force[b as usize * dim + c] -= m * t[c];
            }
        }
    }
    /// Compare slip and friction with Coulomb's law at a node in contact. `applied` is the
    /// friction per area that it had as a slipping node in the last linear solve.
    fn coulomb(&self, a: usize, slip: V3, applied: V3, tolerance: f64) -> (Status, Slide) {
        let bound = self.mu * self.pressure[a].max(0.0);
        if self.mu > 0.0 && self.creep > 0.0 {
            let w = length(slip);
            let root = w.hypot(self.creep);
            let secant = bound / root;
            let slide = Slide {
                along: if w > 0.0 {
                    slip.map(|s| s / w)
                } else {
                    [0.0; 3]
                },
                bound: secant * w,
                stiffness: secant,
                // The derivative. Where the slip turned round it went too far, and the
                // larger secant keeps it from doing so again.
                ease: match dot(applied, slip) < 0.0 {
                    true => secant,
                    false => secant * (self.creep / root).powi(2),
                },
            };
            return (Status::Slip, slide);
        }
        let c = self.stiffness[&self.nodes[a].node] / self.nodes[a].area;
        let trial = [0, 1, 2].map(|i| self.friction[a][i] + c * slip[i]);
        let size = length(trial);
        // A node that slips against its friction has to stick first. If it turned round at
        // once, whole groups of nodes could go to and fro for ever.
        let turns = self.status[a] == Status::Slip && dot(applied, slip) < 0.0;
        if self.mu > 0.0 && (size <= bound + tolerance || turns) {
            return (Status::Stick, Slide::default());
        }
        if bound == 0.0 {
            return (Status::Slip, Slide::default());
        }
        let slide = Slide {
            along: trial.map(|v| v / size),
            bound,
            // `bound / |slip|` once it slips; the limit keeps `K` well conditioned
            stiffness: (bound * c / (size - bound)).min(1e3 * c),
            ease: 0.0,
        };
        (Status::Slip, slide)
    }

    fn assembled_stiffness(&self) -> Result<CsrMatrix> {
        match (self.gpu, &self.cpu) {
            (Some((_, asm)), _) => asm.download_stiffness(),
            (_, Some(cpu)) => Ok(cpu.stiffness()),
            _ => unreachable!("one of the assemblers exists"),
        }
    }

    /// Find the equilibrium, starting from `displacement`, with the dead loads in
    /// `external_force` and `(dof, displacement)` prescribed at the end of the
    /// increment. History is not committed.
    ///
    /// A body may be held by the contact alone if it touches the other one at the
    /// start, and along the surface by friction as long as some nodes stick. After an error
    /// `displacement` is the one before.
    pub fn solve(
        &mut self,
        data: &mut GlobalData,
        plugins: &PluginManager,
        prescribed: &[(usize, f64)],
        opts: &ContactOptions,
    ) -> Result<ContactStats> {
        let guess = data.field(names::DISPLACEMENT)?.data.clone();
        self.solve_from(&guess, data, plugins, prescribed, opts)
    }

    /// Like [`solve`](Self::solve), but Newton's method starts from the displacement `guess`
    /// instead of `displacement`, for instance one extrapolated from the last increments. The
    /// slip counts from `displacement` all the same, which must be the last solution.
    pub fn solve_from(
        &mut self,
        guess: &[f64],
        data: &mut GlobalData,
        plugins: &PluginManager,
        prescribed: &[(usize, f64)],
        opts: &ContactOptions,
    ) -> Result<ContactStats> {
        if guess.len() != data.num_dofs() {
            return Err(Error::Mesh(format!(
                "contact: the guess has {} values for {} dofs",
                guess.len(),
                data.num_dofs()
            )));
        }
        let dim = data.dim;
        let mut held = vec![false; data.num_dofs()];
        prescribed.iter().for_each(|&(d, _)| held[d] = true);
        // when the bodies are integrated again the normals follow `prescribed`
        for s in self.nodes.iter().filter(|_| self.small_sliding) {
            if (0..dim).any(|c| held[data.dof(s.node as usize, c)] && s.normal[c] != 0.0) {
                return Err(Error::Mesh(format!(
                    "contact: a dof of node {} is prescribed that was not in `Contact::new`",
                    s.node
                )));
            }
        }
        if let Some((ctx, asm)) = self.gpu {
            if let Some(op) = &mut self.free
                && op.gpu.is_none()
            {
                op.gpu = Some(crate::gpu::GpuMatrixFree::new(
                    ctx,
                    asm,
                    data,
                    plugins,
                    crate::gpu::FreePreconditioner::Jacobi,
                )?);
            }
            asm.upload_field(data, names::EXTERNAL_FORCE)?;
        } else if self.cpu.is_none() && self.free.is_none() {
            self.cpu = Some(CpuAssembler::new(data));
        }
        let start = data.field(names::DISPLACEMENT)?.data.clone();
        let before = (
            self.nodes.clone(),
            self.status.clone(),
            self.pressure.clone(),
            self.friction.clone(),
        );
        let attempts: &[bool] = match opts.line_search {
            LineSearch::Never => &[false],
            LineSearch::WhenNeeded => &[false, true],
            LineSearch::Always => &[true],
        };
        let mut stats = ContactStats::default();
        let mut result = Ok(());
        for &line_search in attempts {
            stats = ContactStats {
                line_search,
                discarded: stats.iterations,
                ..Default::default()
            };
            result = self.iterate(
                data,
                plugins,
                (&start, guess),
                prescribed,
                &held,
                opts,
                &mut stats,
            );
            if result.is_ok() {
                break;
            }
            (data.field_mut(names::DISPLACEMENT)?.data).copy_from_slice(&start);
            (self.nodes, self.status, self.pressure, self.friction) = before.clone();
        }
        result.map(|()| stats)
    }

    /// From the first iterate `guess`, in the increment that begins at `start`.
    #[allow(clippy::too_many_arguments)]
    fn iterate(
        &mut self,
        data: &mut GlobalData,
        plugins: &PluginManager,
        (start, guess): (&[f64], &[f64]),
        prescribed: &[(usize, f64)],
        held: &[bool],
        opts: &ContactOptions,
        stats: &mut ContactStats,
    ) -> Result<()> {
        let max_iter = match stats.line_search {
            true => opts.max_iter_line_search,
            false => opts.max_iter,
        };
        let mut u = guess.to_vec();
        let dim = data.dim;
        let mut released = HashSet::new();
        let mut applied: HashMap<u32, V3> = HashMap::new();
        let mut small = false; // the last correction
        // the same, against round-off in the precision of the assembly
        let mut tiny = false;
        let round_off = match self.gpu {
            Some((_, asm)) if asm.precision() == Precision::F32 => opts.tol,
            _ => opts.tol.min(1e-10),
        };
        let mut integrate = true;
        self.log.clear();
        let mut solved = (0, 0); // backtracks and linear iterations before the last step
        let not_finite = || Error::Solver("contact: R is not finite".into());
        let mut r = self.residual(data, plugins, &u, stats)?;
        if !norm(&r).is_finite() {
            return Err(not_finite());
        }
        loop {
            // a node in contact may have left the master surface
            let mut complete = true;
            let fresh = !self.small_sliding && integrate;
            if fresh {
                let clock = Instant::now();
                complete = self.integrate(data, &u, held)?;
                stats.setup_seconds += clock.elapsed().as_secs_f64();
            }
            let tangents: Vec<M3> = (self.nodes.iter())
                .map(|s| Self::tangent(s, dim, held))
                .collect();
            let gaps = self.gaps(data, &u);
            // `R = f_int - f_ext` of a slave node is the contact force on it
            for (a, s) in self.nodes.iter().enumerate() {
                let r = &r[s.node as usize * dim..][..dim];
                let r = [r[0], r[1], r.get(2).copied().unwrap_or(0.0)];
                let (p, t) = match self.status[a].closed() {
                    true => (-dot(s.normal, r) / s.area, times(&tangents[a], r)),
                    false => (0.0, [0.0; 3]),
                };
                self.pressure[a] = p;
                self.friction[a] = match self.mu > 0.0 {
                    true => t.map(|t| -t / s.area),
                    false => [0.0; 3],
                };
            }
            if self.stiffness.is_empty() {
                let diagonal = match &self.free {
                    Some(op) => op.diagonal(data)?,
                    None => CsrRef::from(&self.assembled_stiffness()?).diagonal(),
                };
                let mean = |n: u32| {
                    let dofs = (0..dim).map(|c| data.dof(n as usize, c));
                    dofs.map(|d| diagonal[d]).sum::<f64>() / dim as f64
                };
                self.stiffness = self.slave.facets.iter().map(|&n| (n, mean(n))).collect();
            }
            let mut moved = u.clone();
            axpy(-1.0, start, &mut moved);
            if fresh || self.turned.len() != self.nodes.len() {
                self.turned = match self.mu > 0.0 && !self.small_sliding {
                    true => self.turning(data, start, &u, &tangents),
                    false => vec![[0.0; 3]; self.nodes.len()],
                };
            }
            let slip: Vec<V3> = (self.relative(dim, &tangents, &moved).iter())
                .zip(&self.turned)
                .map(|(w, t)| [0, 1, 2].map(|i| w[i] + t[i]))
                .collect();
            let largest = self.pressure.iter().fold(0.0f64, |m, p| m.max(*p));
            let limit = match stats.iterations {
                0 => self.touch,
                _ => -self.touch,
            };
            // A node at the edge that opened before changes again only if gap or pressure are
            // wrong by more than the present error. Its own changes would keep up this
            // error otherwise. The tolerance vanishes as the forces come into balance.
            let error = 0.1 * stats.residual;
            let widest = u.iter().fold(0.0f64, |m, u| m.max(u.abs()));
            let tolerance = |a: usize| match released.contains(&self.nodes[a].node) {
                true => error,
                false => 0.0,
            };
            let next: Vec<(Status, Slide)> = (0..gaps.len())
                .map(|a| match self.status[a] {
                    Status::Open if gaps[a] > limit - tolerance(a) * widest => Default::default(),
                    // The friction is not known yet. To stick is the better guess, and
                    // can hold a free body, but a node that this pulls off again would
                    // open and close for ever.
                    Status::Open
                        if self.mu > 0.0
                            && self.creep == 0.0
                            && !released.contains(&self.nodes[a].node) =>
                    {
                        (Status::Stick, Slide::default())
                    }
                    Status::Open => (Status::Slip, Slide::default()),
                    _ if self.pressure[a] < -opts.tol.max(tolerance(a)) * largest => {
                        Default::default()
                    }
                    _ => {
                        let old = applied
                            .get(&self.nodes[a].node)
                            .copied()
                            .unwrap_or_default();
                        self.coulomb(a, slip[a], old, opts.tol * self.mu * largest)
                    }
                })
                .collect();
            for (a, n) in next.iter().enumerate() {
                if self.status[a].closed() && !n.0.closed() {
                    released.insert(self.nodes[a].node);
                }
            }
            // whether the constraints hold for the bodies where they are now
            let far = opts.tol * widest;
            let met = (0..next.len()).all(|a| {
                let stuck = next[a].0 != Status::Stick || length(slip[a]) <= far.max(self.touch);
                !next[a].0.closed() || (stuck && gaps[a].abs() <= far.max(self.touch))
            });
            // with smooth friction a matter of counting only
            let creeps =
                |a: usize| self.mu > 0.0 && self.creep > 0.0 && length(slip[a]) <= self.creep;
            let creeping: Vec<bool> = (0..next.len())
                .map(|a| next[a].0 == Status::Slip && creeps(a))
                .collect();
            let same = complete && met && next.iter().zip(&self.status).all(|(n, s)| n.0 == *s);
            self.status = next.iter().map(|n| n.0).collect();
            let slides: Vec<Slide> = next.iter().map(|n| n.1).collect();
            stats.active = self.status.iter().filter(|s| s.closed()).count();
            stats.stick = (self.status.iter().zip(&creeping))
                .filter(|(s, creeps)| **s == Status::Stick || **creeps)
                .count();
            stats.history.push(stats.active);

            let clock = Instant::now();
            let removed: Vec<M3> = (self.nodes.iter().zip(&self.status).zip(&tangents))
                .map(|((s, status), t)| Self::eliminated(s, *status, t))
                .collect();
            let (t, c) = self.elimination(data, &removed, &gaps, &slip);
            let transposed = t.view().transpose();
            let mut loaded = r.clone();
            for (s, slide) in self.nodes.iter().zip(&slides) {
                let t = slide.along.map(|e| slide.bound * e);
                Self::add_traction(s, dim, t, &mut loaded);
            }
            let mut free = vec![0.0; r.len()];
            transposed.view().spmv(&loaded, &mut free);
            (free.iter_mut().zip(held)).for_each(|(f, h)| *f *= f64::from(u8::from(!h)));
            stats.residual = norm(&free) / norm(&r).max(f64::MIN_POSITIVE);
            // A tiny correction ends the iteration only if the residual cannot get smaller:
            // where all forces are round-off, or, in f32, at the accuracy of the assembly.
            let stiffest = self.stiffness.values().fold(0.0f64, |m, k| m.max(*k));
            let unloaded = norm(&r) <= 0.01 * opts.tol * stiffest * norm(&u);
            let stagnates = (self.log.last()).is_some_and(|l| stats.residual > 0.5 * l.residual);
            let exhausted = (small && unloaded) || (tiny && stagnates);
            self.log.push(Iteration {
                step: stats.steps.last().copied().unwrap_or(0.0),
                backtracks: stats.backtracks - solved.0,
                linear_iterations: stats.linear_iterations - solved.1,
                force: norm(&free),
                residual: stats.residual,
                penetration: gaps.iter().fold(0.0, |m, g| m.max(-g)),
                active: stats.active,
                stick: stats.stick,
            });
            // Integrate again only when contact and friction have settled for the present
            // integrals. The bodies can be badly distorted before that.
            let settled = same && stats.steps.last().is_none_or(|s| *s == 1.0);
            integrate = !fresh
                && !self.small_sliding
                && settled
                && (exhausted || stats.residual <= opts.tol.max(SETTLED));
            if integrate {
                // the same iteration, seen with the new integrals
                stats.history.pop();
                self.log.pop();
                continue;
            }
            solved = (stats.backtracks, stats.linear_iterations);
            applied = (self.nodes.iter().zip(&slides))
                .map(|(s, slide)| (s.node, slide.along.map(|e| slide.bound * e)))
                .collect();
            let there = prescribed.iter().all(|&(d, v)| u[d] == v);
            // after a shortened step the constraints are met only in part
            let full = stats.steps.last().is_none_or(|s| *s == 1.0);
            if same && there && full && (exhausted || stats.residual <= opts.tol) {
                self.heat = (self.nodes.iter().zip(&self.friction).zip(&slip))
                    .map(|((s, t), w)| s.area * dot(*t, *w))
                    .collect();
                stats.dissipated = self.heat.iter().sum();
                if self.mu > 0.0 {
                    let closed = slip.iter().zip(&self.status).filter(|(_, s)| s.closed());
                    stats.slip = closed.fold(0.0, |m, (w, _)| length(*w).max(m));
                }
                for (status, _) in self.status.iter_mut().zip(creeping).filter(|(_, c)| *c) {
                    *status = Status::Stick;
                }
                break;
            }
            if stats.iterations == max_iter {
                return Err(Error::Solver(format!(
                    "contact did not converge in {} iterations, relative residual {:.1e}, \
                     nodes in contact {:?}",
                    max_iter, stats.residual, stats.history
                )));
            }

            let across = self.slides_across(u.len(), dim, &tangents, &slides);
            if let Some(g) = &across {
                // the friction that the present slip causes across its direction
                let mut w = vec![0.0; g.nrows];
                for (a, w) in w.chunks_mut(dim).enumerate() {
                    let scale = (slides[a].stiffness * self.nodes[a].area).sqrt();
                    let e = slides[a].along;
                    let part = dot(e, slip[a]);
                    (0..dim).for_each(|i| w[i] = scale * (slip[a][i] - part * e[i]));
                }
                g.view().transpose().view().spmv_add(&w, &mut loaded);
            }
            let system = (&t, &transposed, across.as_ref());
            let jump: Vec<_> = prescribed.iter().map(|&(d, v)| (d, v - u[d])).collect();
            let mut v = vec![0.0; u.len()];
            let assembled = if self.free.is_some() {
                self.solve_free(
                    data, system, &removed, &loaded, &c, &jump, &mut v, opts, clock, stats,
                )?;
                None
            } else {
                let k = self.assembled_stiffness()?;
                let (mut condensed, mut rhs) =
                    self.condense(data, &k, &loaded, system, &removed, &c);
                apply_dirichlet(&mut condensed, &mut rhs, &jump);
                self.linear_solve(data, &condensed, &rhs, &mut v, &removed, opts, clock, stats)?;
                Some(k)
            };
            stats.iterations += 1;
            let mut du = c;
            t.view().spmv_add(&v, &mut du);

            let mut end = u.clone();
            axpy(1.0, &du, &mut end);
            small = norm(&du) <= opts.tol * norm(&end);
            tiny = norm(&du) <= round_off * norm(&end);
            // exactly, not just to the tolerance of the linear solver
            prescribed.iter().for_each(|&(d, v)| end[d] = v);

            // the change of a correction this small may be round-off
            let search = stats.line_search && !small;
            let mut predicted = vec![0.0; u.len()];
            if search {
                if let Some(k) = &assembled {
                    CsrRef::from(k).spmv(&du, &mut predicted);
                } else {
                    predicted = self.free.as_ref().unwrap().product(&du)?;
                }
            }
            // Smooth friction: its work along the step, for a step length and as predicted
            let sliding = self.relative(dim, &tangents, &du);
            let creep = self.creep;
            let areas: Vec<f64> = self.nodes.iter().map(|s| s.area).collect();
            let rubbing = |step: f64| -> f64 {
                (slides.iter().enumerate())
                    .filter(|(_, slide)| slide.ease > 0.0)
                    .map(|(a, slide)| {
                        let (w, dw) = (slip[a], sliding[a]);
                        let there = [0, 1, 2].map(|i| w[i] + step * dw[i]);
                        let limit = slide.stiffness * length(w).hypot(creep);
                        let traction = limit / length(there).hypot(creep);
                        areas[a] * (traction * dot(there, dw) - slide.stiffness * dot(w, dw))
                    })
                    .sum()
            };
            let rubs = (self.nodes.iter().zip(&slides).zip(&sliding))
                .filter(|((_, slide), _)| slide.ease > 0.0)
                .map(|((s, slide), dw)| {
                    let along = dot(slide.along, *dw).powi(2);
                    let across = (dot(*dw, *dw) - along).max(0.0);
                    s.area * (slide.ease * along + slide.stiffness * across)
                })
                .sum::<f64>();
            let work = dot_n(&du, &predicted) + rubs;
            let noise = opts.tol * norm(&du) * (norm(&predicted) + norm(&r));
            let mut step = 1.0;
            loop {
                let mut trial = end.clone();
                if step < 1.0 {
                    trial.copy_from_slice(&u);
                    axpy(step, &du, &mut trial);
                }
                let new = self.residual(data, plugins, &trial, stats)?;
                let finite = norm(&new).is_finite();
                if !finite && !search {
                    return Err(not_finite());
                }
                let excess = dot_n(&du, &new) - dot_n(&du, &r) + rubbing(step) - work;
                if !search || (finite && excess <= 0.8 * work + noise) {
                    (u, r) = (trial, new);
                    break;
                }
                step *= match finite {
                    // zero of the line through `-work` at 0 and `excess` at `step`
                    true => (work / (work + excess)).clamp(0.1, 0.9),
                    false => 0.1,
                };
                stats.backtracks += 1;
                if step < 1e-4 {
                    return Err(Error::Solver(format!(
                        "contact: the line search found no step length, relative residual {:.1e}",
                        stats.residual
                    )));
                }
            }
            stats.steps.push(step);
        }
        let gaps = self.gaps(data, &u);
        for name in [PRESSURE, GAP, FRICTION, STATUS] {
            data.field_mut(name)?.fill(0.0); // nodes that do not face the master any more
        }
        for (name, values) in [(PRESSURE, &self.pressure), (GAP, &gaps)] {
            let field = data.field_mut(name)?;
            (self.nodes.iter().zip(values)).for_each(|(s, v)| field.set(s.node as usize, 0, *v));
        }
        for (a, s) in self.nodes.iter().enumerate() {
            let traction = &self.friction[a][..dim];
            data.field_mut(FRICTION)?
                .entity_mut(s.node as usize)
                .copy_from_slice(traction);
            let status = f64::from(self.status[a] as u8);
            data.field_mut(STATUS)?.set(s.node as usize, 0, status);
        }
        Ok(())
    }

    /// Assemble `R` and `K` at `u`, which becomes the `displacement`.
    fn residual(
        &mut self,
        data: &mut GlobalData,
        plugins: &PluginManager,
        u: &[f64],
        stats: &mut ContactStats,
    ) -> Result<Vec<f64>> {
        let clock = Instant::now();
        (data.field_mut(names::DISPLACEMENT)?.data).copy_from_slice(u);
        let r = match (self.gpu, &mut self.cpu) {
            (Some((_, asm)), _) => {
                asm.upload_field(data, names::DISPLACEMENT)?;
                asm.assemble();
                asm.download_residual()?
            }
            (None, _) if self.free.is_some() => {
                self.free.as_mut().unwrap().assemble(data, plugins)?
            }
            (_, Some(cpu)) => {
                cpu.assemble(data, plugins)?;
                cpu.residual()
            }
            _ => unreachable!("one of the assemblers exists"),
        };
        stats.assembly_seconds += clock.elapsed().as_secs_f64();
        Ok(r)
    }

    /// `T` and `c` of `du = T v + c`, which closes the gaps of the nodes in contact and
    /// takes back the slip of those that stick, for any `v`. `T` removes the components
    /// `removed` of `v`.
    fn elimination(
        &self,
        data: &GlobalData,
        removed: &[M3],
        gaps: &[f64],
        slip: &[V3],
    ) -> (SpMat, Vec<f64>) {
        let (n, dim) = (data.num_dofs(), data.dim);
        let mut in_contact = vec![usize::MAX; data.num_nodes()];
        for (a, s) in self.nodes.iter().enumerate() {
            if self.status[a].closed() {
                in_contact[s.node as usize] = a;
            }
        }
        let mut c = vec![0.0; n];
        let mut t = SpMat {
            nrows: n,
            ncols: n,
            ptr: vec![0],
            ..Default::default()
        };
        for (node, &a) in in_contact.iter().enumerate() {
            for i in 0..dim {
                let row = node * dim + i;
                if a == usize::MAX {
                    t.idx.push(row as u32);
                    t.val.push(1.0);
                } else {
                    let (s, q) = (&self.nodes[a], &removed[a][i]);
                    c[row] = s.normal[i] * gaps[a];
                    if self.status[a] == Status::Stick {
                        c[row] -= slip[a][i];
                    }
                    for j in 0..dim {
                        t.idx.push((node * dim + j) as u32);
                        t.val.push(f64::from(u8::from(i == j)) - q[j]);
                    }
                    for (b, m) in &s.master {
                        for j in (0..dim).filter(|&j| q[j] != 0.0) {
                            t.idx.push(*b * dim as u32 + j as u32);
                            t.val.push(m / s.area * q[j]);
                        }
                    }
                }
                t.ptr.push(t.idx.len() as u32);
            }
        }
        (t, c)
    }

    /// `G`, with `G^T G` the stiffness that friction adds across the direction of the
    /// slip, in rows of `dim` for each slave node. `None` in 2-D, where there is no such
    /// direction, and without slip.
    fn slides_across(
        &self,
        dofs: usize,
        dim: usize,
        tangents: &[M3],
        slides: &[Slide],
    ) -> Option<SpMat> {
        let acts = |s: &Slide| s.ease > 0.0 || (dim == 3 && s.stiffness > 0.0);
        if !slides.iter().any(acts) {
            return None;
        }
        let mut g = SpMat {
            nrows: self.nodes.len() * dim,
            ncols: dofs,
            ptr: vec![0],
            ..Default::default()
        };
        for ((s, tangent), slide) in self.nodes.iter().zip(tangents).zip(slides) {
            // the two parts act in directions perpendicular to each other, so that the square
            // of the sum of the roots has no mixed terms
            let [scale, ease] = [slide.stiffness, slide.ease].map(|k| (k * s.area).sqrt());
            for i in 0..dim {
                for j in (0..dim).filter(|_| scale > 0.0 || ease > 0.0) {
                    let along = slide.along[i] * slide.along[j];
                    let v = scale * (tangent[i][j] - along) + ease * along;
                    g.idx.push(s.node * dim as u32 + j as u32);
                    g.val.push(v);
                    for (b, m) in &s.master {
                        g.idx.push(*b * dim as u32 + j as u32);
                        g.val.push(-m / s.area * v);
                    }
                }
                g.ptr.push(g.idx.len() as u32);
            }
        }
        Some(g)
    }

    /// `T^T (K + G^T G) T` and `-T^T (R + K c)`; `G c` is zero. The components removed by
    /// `T` get the stiffness of their node, which keeps them zero and the matrix definite.
    fn condense(
        &self,
        data: &GlobalData,
        k: &CsrMatrix,
        r: &[f64],
        (t, transposed, across): (&SpMat, &SpMat, Option<&SpMat>),
        removed: &[M3],
        c: &[f64],
    ) -> (CsrMatrix, Vec<f64>) {
        let kr = CsrRef::from(k);
        let mut force = r.to_vec();
        kr.spmv_add(c, &mut force);
        let mut rhs = vec![0.0; r.len()];
        transposed.view().spmv(&force, &mut rhs);
        rhs.iter_mut().for_each(|r| *r = -*r);
        let mut m = transposed.view().matmul(kr.matmul(t.view()).view());
        if let Some(g) = across {
            let gt = g.view().matmul(t.view());
            let friction = gt.view().transpose().view().matmul(gt.view());
            m = m.view().add_scaled(1.0, friction.view(), 1.0, None);
        }
        let mut condensed = CsrMatrix {
            pattern: CsrPattern {
                nrows: m.nrows,
                row_ptr: m.ptr,
                col_idx: m.idx,
            },
            values: m.val,
        };
        for (a, s) in self.nodes.iter().enumerate() {
            if !self.status[a].closed() {
                continue;
            }
            let dofs = |i: usize| data.dof(s.node as usize, i);
            let scale = (0..data.dim).map(|i| k.get(dofs(i), dofs(i))).sum::<f64>();
            for i in 0..data.dim {
                for j in 0..data.dim {
                    let slot = (condensed.pattern.find(dofs(i), dofs(j)))
                        .expect("T has the whole block of a node in contact");
                    condensed.values[slot] += scale / data.dim as f64 * removed[a][i][j];
                }
            }
        }
        (condensed, rhs)
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_solve(
        &mut self,
        data: &GlobalData,
        k: &CsrMatrix,
        rhs: &[f64],
        v: &mut [f64],
        removed: &[M3],
        opts: &ContactOptions,
        clock: Instant,
        stats: &mut ContactStats,
    ) -> Result<()> {
        // rigid body modes of the unknowns `v`, without the removed components
        let dim = data.dim;
        let mut modes = NearNullspace::rigid_body_modes(&data.coords().data, dim);
        for (s, q) in self.nodes.iter().zip(removed) {
            let first = s.node as usize * dim;
            for m in 0..modes.k {
                let at = |i: usize| (first + i) * modes.k + m;
                let old: Vec<f64> = (0..dim).map(|i| modes.data[at(i)]).collect();
                for i in 0..dim {
                    modes.data[at(i)] -= (0..dim).map(|j| q[i][j] * old[j]).sum::<f64>();
                }
            }
        }
        let blocks = DofBlocks::uniform(rhs.len(), dim);
        let mut amg = Amg::new(k, &blocks, &modes, &AmgOptions::default())?;
        self.memory.clear();
        self.memory.push(k.memory_report("K with contact"));
        self.memory.push(amg.memory_report());
        self.hierarchy = amg.report();
        let max_iter = 2000;
        let Some((ctx, asm)) = self.gpu else {
            stats.setup_seconds += clock.elapsed().as_secs_f64();
            let clock = Instant::now();
            let cg = pcg_with(k, rhs, v, &mut amg, opts.linear_tol, max_iter)?;
            stats.solve_seconds += clock.elapsed().as_secs_f64();
            stats.linear_iterations += cg.iterations;
            return Ok(());
        };
        let pcg = GpuPcg::new(ctx, k, GpuPreconditioner::Amg(&amg), asm.precision())?;
        self.memory.push(pcg.memory_report());
        stats.setup_seconds += clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let cg = pcg.solve(k, rhs, v, opts.linear_tol, max_iter)?;
        stats.solve_seconds += clock.elapsed().as_secs_f64();
        // It also stops where round-off allows no better solution; the outer loop
        // corrects the rest.
        if !cg.converged && cg.rel_residual > 1e-6 {
            return Err(Error::Solver(format!(
                "contact: PCG on the GPU stopped at a residual of {:.1e}",
                cg.rel_residual
            )));
        }
        stats.linear_iterations += cg.iterations;
        Ok(())
    }
}
