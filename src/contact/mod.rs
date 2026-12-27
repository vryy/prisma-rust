//! Frictionless contact of two bodies whose meshes do not match, with the mortar
//! method.
//!
//! ```no_run
//! # use prisma::{contact::*, *};
//! # fn f(data: &mut GlobalData, plugins: &PluginManager, bc: &[(usize, f64)],
//! #      lower: std::ops::Range<usize>, upper: std::ops::Range<usize>) -> Result<()> {
//! // `lower` and `upper` are the ranges of elements returned by `add_block`
//! let slave = Surface::boundary(data, lower, |x| x[1] == 0.0)?;
//! let master = Surface::boundary(data, upper, |x| x[1] < 0.5)?;
//! let mut contact = Contact::new(data, &slave, &master, bc, 0.5)?;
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
//! # Limits
//!
//! * **Small displacements.** `D`, `M` and the normals are those of the undeformed
//!   bodies, so sliding must be small compared to the elements. The gap itself
//!   follows the displacement.
//! * No friction, and one pair of surfaces.
//! * Elements with straight edges: `Q4` (plane strain or plane stress), `H8`, `T4`.
//!   With another `thickness` than 1 the pressure is multiplied by it. Axisymmetric
//!   elements do not work, as the integrals lack the radius.

pub mod mortar;

pub use mortar::{SlaveNode, Surface};

use crate::amg::sparse::{CsrRef, SpMat, axpy, dot as dot_n};
use crate::amg::{Amg, AmgOptions, DofBlocks, NearNullspace};
use crate::cpu::CpuAssembler;
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::gpu::{GpuAssembler, GpuContext, GpuPcg, GpuPreconditioner};
use crate::memory::MemoryReport;
use crate::plugin::PluginManager;
use crate::solver::{apply_dirichlet, pcg_with};
use crate::sparsity::{CsrMatrix, CsrPattern};
use mortar::position;
use std::time::Instant;

/// Nodal field with the pressure at slave nodes, zero elsewhere.
pub const PRESSURE: &str = "contact_pressure";
/// Nodal field with the gap at slave nodes, a mean around the node. Zero elsewhere.
pub const GAP: &str = "contact_gap";

fn norm(v: &[f64]) -> f64 {
    dot_n(v, v).sqrt()
}

#[derive(Clone, Copy, Debug)]
pub struct ContactOptions {
    /// Converged when the active set stays the same and the forces that are out of
    /// balance are at most this, relative to all forces, those of the supports and
    /// the contact included. Or, for bodies without forces, when the last correction
    /// is at most this relative to the displacement. About 1e-4 for assembly in f32.
    pub tol: f64,
    /// Linear solves before giving up.
    pub max_iter: usize,
    /// Tolerance of the linear solver.
    pub linear_tol: f64,
}

impl Default for ContactOptions {
    fn default() -> Self {
        Self {
            tol: 1e-8,
            max_iter: 40,
            linear_tol: 1e-10,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ContactStats {
    /// Linear solves.
    pub iterations: usize,
    /// Iterations of the linear solver, all solves together.
    pub linear_iterations: usize,
    /// Nodes in contact after each linear solve. The first entry is the start.
    pub history: Vec<usize>,
    /// Nodes in contact at the end.
    pub active: usize,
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
    nodes: Vec<SlaveNode>,
    active: Vec<bool>,
    pressure: Vec<f64>,
    /// Gaps up to this count as closed at the start of an increment.
    touch: f64,
    gpu: Option<(&'a GpuContext, &'a GpuAssembler<'a>)>,
    cpu: Option<CpuAssembler>,
    /// Of the last linear solve.
    hierarchy: String,
    memory: Vec<MemoryReport>,
}

impl<'a> Contact<'a> {
    /// Integrate over the common part of the two surfaces and register the fields
    /// [`PRESSURE`] and [`GAP`]; create a [`GpuAssembler`] after this.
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
        if data.ndof_per_node != data.dim || !(2..=3).contains(&data.dim) {
            return Err(Error::Mesh(
                "contact needs the displacements as only dofs, in 2-D or 3-D".into(),
            ));
        }
        let mut fixed = vec![false; data.num_dofs()];
        prescribed.iter().for_each(|&(d, _)| fixed[d] = true);
        let nodes = mortar::interface(data, slave, master, &fixed, reach)?;
        if nodes.is_empty() {
            return Err(Error::Mesh(format!(
                "the contact surfaces do not face each other within {reach}"
            )));
        }
        data.register_field(FieldSpec::node(PRESSURE, 1))?;
        data.register_field(FieldSpec::node(GAP, 1))?;
        let size = (data.coords().data.iter()).fold(0.0f64, |m, x| m.max(x.abs()));
        Ok(Self {
            active: vec![false; nodes.len()],
            pressure: vec![0.0; nodes.len()],
            nodes,
            touch: 1e-10 * size,
            gpu: None,
            cpu: None,
            hierarchy: String::new(),
            memory: Vec::new(),
        })
    }
    /// Assemble and run the linear solver on the GPU, in the precision of `asm`. The
    /// constraints are eliminated on the CPU, where the AMG is set up, too.
    pub fn gpu(mut self, gpu: Option<(&'a GpuContext, &'a GpuAssembler<'a>)>) -> Self {
        self.gpu = gpu;
        self
    }

    /// Slave nodes that can come into contact.
    pub fn nodes(&self) -> &[SlaveNode] {
        &self.nodes
    }
    /// Whether each of [`nodes`](Self::nodes) is in contact.
    pub fn active(&self) -> &[bool] {
        &self.active
    }
    /// Pressure at each of [`nodes`](Self::nodes).
    pub fn pressure(&self) -> &[f64] {
        &self.pressure
    }
    /// Force of the slave on the master.
    pub fn force(&self) -> [f64; 3] {
        let part = |i: usize| {
            (self.nodes.iter().zip(&self.pressure))
                .map(|(s, p)| p * s.area * s.normal[i])
                .sum()
        };
        [part(0), part(1), part(2)]
    }
    /// The AMG of the last linear solve.
    pub fn hierarchy(&self) -> &str {
        &self.hierarchy
    }
    /// Memory of the assembler on the host and of the last linear solve.
    pub fn memory_reports(&self) -> &[MemoryReport] {
        &self.memory
    }

    /// Mean gap at each slave node.
    fn gaps(&self, data: &GlobalData, u: &[f64]) -> Vec<f64> {
        let dim = data.dim;
        // along `n`, relative to the slave node, so that no digits are lost
        let along = |s: &SlaveNode, node: u32| {
            let (x, o) = (position(data, node), position(data, s.node));
            let u = |n: u32, c: usize| u[n as usize * dim + c];
            (0..dim)
                .map(|c| s.normal[c] * ((x[c] - o[c]) + (u(node, c) - u(s.node, c))))
                .sum::<f64>()
        };
        (self.nodes.iter())
            .map(|s| s.master.iter().map(|&(b, m)| m * along(s, b)).sum::<f64>() / s.area)
            .collect()
    }

    /// Find the equilibrium, starting from `displacement`, with the dead loads in
    /// `external_force` and `(dof, displacement)` prescribed at the end of the
    /// increment. History is not committed.
    ///
    /// A body may be held by the contact alone if it touches the other one at the
    /// start. After an error `displacement` is the one before.
    pub fn solve(
        &mut self,
        data: &mut GlobalData,
        plugins: &PluginManager,
        prescribed: &[(usize, f64)],
        opts: &ContactOptions,
    ) -> Result<ContactStats> {
        let dim = data.dim;
        let mut held = vec![false; data.num_dofs()];
        prescribed.iter().for_each(|&(d, _)| held[d] = true);
        for s in &self.nodes {
            if (0..dim).any(|c| held[data.dof(s.node as usize, c)] && s.normal[c] != 0.0) {
                return Err(Error::Mesh(format!(
                    "contact: a dof of node {} is prescribed that was not in `Contact::new`",
                    s.node
                )));
            }
        }
        if let Some((_, asm)) = self.gpu {
            asm.upload_field(data, names::EXTERNAL_FORCE)?;
        } else if self.cpu.is_none() {
            self.cpu = Some(CpuAssembler::new(data));
        }
        let start = data.field(names::DISPLACEMENT)?.data.clone();
        let before = (self.active.clone(), self.pressure.clone());
        let result = self.iterate(data, plugins, prescribed, &held, opts);
        if result.is_err() {
            data.field_mut(names::DISPLACEMENT)?.data = start;
            (self.active, self.pressure) = before;
        }
        result
    }

    fn iterate(
        &mut self,
        data: &mut GlobalData,
        plugins: &PluginManager,
        prescribed: &[(usize, f64)],
        held: &[bool],
        opts: &ContactOptions,
    ) -> Result<ContactStats> {
        let mut stats = ContactStats::default();
        let mut u = data.field(names::DISPLACEMENT)?.data.clone();
        let mut small = false; // the last correction
        loop {
            let clock = Instant::now();
            let r = self.residual(data, plugins)?;
            stats.assembly_seconds += clock.elapsed().as_secs_f64();
            if r.iter().any(|r| !r.is_finite()) {
                return Err(Error::Solver("contact: R is not finite".into()));
            }

            let gaps = self.gaps(data, &u);
            // `R = f_int - f_ext` of a slave node is the contact force on it
            for (s, (p, on)) in self
                .nodes
                .iter()
                .zip(self.pressure.iter_mut().zip(&self.active))
            {
                let first = s.node as usize * data.dim;
                let force: f64 = (0..data.dim).map(|c| s.normal[c] * r[first + c]).sum();
                *p = if *on { -force / s.area } else { 0.0 };
            }
            let largest = self.pressure.iter().fold(0.0f64, |m, p| m.max(*p));
            let limit = match stats.iterations {
                0 => self.touch,
                _ => -self.touch,
            };
            let next: Vec<bool> = (0..gaps.len())
                .map(|a| match self.active[a] {
                    true => self.pressure[a] >= -opts.tol * largest,
                    false => gaps[a] <= limit,
                })
                .collect();
            let same = next == self.active;
            self.active = next;
            stats.active = self.active.iter().filter(|a| **a).count();
            stats.history.push(stats.active);

            let clock = Instant::now();
            let (t, c) = self.elimination(data, &gaps);
            let transposed = t.view().transpose();
            let mut free = vec![0.0; r.len()];
            transposed.view().spmv(&r, &mut free);
            (free.iter_mut().zip(held)).for_each(|(f, h)| *f *= f64::from(u8::from(!h)));
            stats.residual = norm(&free) / norm(&r).max(f64::MIN_POSITIVE);
            let there = prescribed.iter().all(|&(d, v)| u[d] == v);
            if same && there && (small || stats.residual <= opts.tol) {
                break;
            }
            if stats.iterations == opts.max_iter {
                return Err(Error::Solver(format!(
                    "contact did not converge in {} iterations, relative residual {:.1e}, \
                     nodes in contact {:?}",
                    opts.max_iter, stats.residual, stats.history
                )));
            }

            let k = match (self.gpu, &self.cpu) {
                (Some((_, asm)), _) => asm.download_stiffness()?,
                (_, Some(cpu)) => cpu.stiffness(),
                _ => unreachable!("one of the assemblers exists"),
            };
            let (mut k, mut rhs) = self.condense(data, &k, &r, &t, &transposed, &c);
            let jump: Vec<_> = prescribed.iter().map(|&(d, v)| (d, v - u[d])).collect();
            apply_dirichlet(&mut k, &mut rhs, &jump);
            let mut v = vec![0.0; u.len()];
            self.linear_solve(data, &k, &rhs, &mut v, opts, clock, &mut stats)?;
            stats.iterations += 1;
            let mut du = c;
            t.view().spmv_add(&v, &mut du);
            axpy(1.0, &du, &mut u);
            small = norm(&du) <= opts.tol * norm(&u);
            // exactly, not just to the tolerance of the linear solver
            prescribed.iter().for_each(|&(d, v)| u[d] = v);
            data.field_mut(names::DISPLACEMENT)?
                .data
                .copy_from_slice(&u);
        }
        let gaps = self.gaps(data, &u);
        for (name, values) in [(PRESSURE, &self.pressure), (GAP, &gaps)] {
            let field = data.field_mut(name)?;
            (self.nodes.iter().zip(values)).for_each(|(s, v)| field.set(s.node as usize, 0, *v));
        }
        Ok(stats)
    }

    fn residual(&mut self, data: &mut GlobalData, plugins: &PluginManager) -> Result<Vec<f64>> {
        match (self.gpu, &mut self.cpu) {
            (Some((_, asm)), _) => {
                asm.upload_field(data, names::DISPLACEMENT)?;
                asm.assemble();
                asm.download_residual()
            }
            (_, Some(cpu)) => {
                cpu.assemble(data, plugins)?;
                Ok(cpu.residual())
            }
            _ => unreachable!("one of the assemblers exists"),
        }
    }

    /// `T` and `c` of `du = T v + c`, which closes the gaps of the nodes in contact
    /// for any `v`. For those nodes `T` removes the normal component of `v`.
    fn elimination(&self, data: &GlobalData, gaps: &[f64]) -> (SpMat, Vec<f64>) {
        let (n, dim) = (data.num_dofs(), data.dim);
        let mut in_contact = vec![usize::MAX; data.num_nodes()];
        for (a, s) in self
            .nodes
            .iter()
            .enumerate()
            .filter(|(a, _)| self.active[*a])
        {
            in_contact[s.node as usize] = a;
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
                    let s = &self.nodes[a];
                    let ni = s.normal[i];
                    c[row] = ni * gaps[a];
                    for j in 0..dim {
                        t.idx.push((node * dim + j) as u32);
                        t.val.push(f64::from(u8::from(i == j)) - ni * s.normal[j]);
                    }
                    for (b, m) in s.master.iter().filter(|_| ni != 0.0) {
                        for j in (0..dim).filter(|&j| s.normal[j] != 0.0) {
                            t.idx.push(*b * dim as u32 + j as u32);
                            t.val.push(ni * m / s.area * s.normal[j]);
                        }
                    }
                }
                t.ptr.push(t.idx.len() as u32);
            }
        }
        (t, c)
    }

    /// `T^T K T` and `-T^T (R + K c)`. The normal components removed by `T` get the
    /// stiffness of their node, which keeps them zero and the matrix definite.
    fn condense(
        &self,
        data: &GlobalData,
        k: &CsrMatrix,
        r: &[f64],
        t: &SpMat,
        transposed: &SpMat,
        c: &[f64],
    ) -> (CsrMatrix, Vec<f64>) {
        let kr = CsrRef::from(k);
        let mut force = r.to_vec();
        kr.spmv_add(c, &mut force);
        let mut rhs = vec![0.0; r.len()];
        transposed.view().spmv(&force, &mut rhs);
        rhs.iter_mut().for_each(|r| *r = -*r);
        let m = transposed.view().matmul(kr.matmul(t.view()).view());
        let mut condensed = CsrMatrix {
            pattern: CsrPattern {
                nrows: m.nrows,
                row_ptr: m.ptr,
                col_idx: m.idx,
            },
            values: m.val,
        };
        for (s, _) in self.nodes.iter().zip(&self.active).filter(|(_, on)| **on) {
            let dofs = |i: usize| data.dof(s.node as usize, i);
            let scale = (0..data.dim).map(|i| k.get(dofs(i), dofs(i))).sum::<f64>();
            for i in 0..data.dim {
                for j in 0..data.dim {
                    let slot = (condensed.pattern.find(dofs(i), dofs(j)))
                        .expect("T has the whole block of a node in contact");
                    condensed.values[slot] += scale / data.dim as f64 * s.normal[i] * s.normal[j];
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
        opts: &ContactOptions,
        clock: Instant,
        stats: &mut ContactStats,
    ) -> Result<()> {
        // rigid body modes of the unknowns `v`, which have no normal component
        let dim = data.dim;
        let mut modes = NearNullspace::rigid_body_modes(&data.coords().data, dim);
        for (s, _) in self.nodes.iter().zip(&self.active).filter(|(_, on)| **on) {
            let first = s.node as usize * dim;
            for m in 0..modes.k {
                let at = |i: usize| (first + i) * modes.k + m;
                let along: f64 = (0..dim).map(|i| s.normal[i] * modes.data[at(i)]).sum();
                (0..dim).for_each(|i| modes.data[at(i)] -= along * s.normal[i]);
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
