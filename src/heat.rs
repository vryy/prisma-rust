//! Heat in solids: conduction, heating by plastic flow and by friction, and heat that passes
//! from one body to another through their contact.
//!
//! ```no_run
//! # use prisma::{contact::*, heat::*, *};
//! # fn f(data: &mut GlobalData, plugins: &PluginManager, contact: &mut Contact, bc: &[(usize, f64)],
//! #      strip: std::ops::Range<usize>, roll: std::ops::Range<usize>, steps: usize, dt: f64) -> Result<()> {
//! let mut heat = Heat::new(data)?; // before the `GpuAssembler`, as it adds fields
//! heat.set_temperature(data, strip, 900.0)?;
//! heat.set_temperature(data, roll, 60.0)?;
//! for _ in 0..steps {
//!     contact.solve(data, plugins, bc, &ContactOptions::default())?;
//!     cpu::run_stage(data, plugins, COMMIT_STATE)?;
//!     heat.step(data, dt, Some((&*contact, 20.0)))?;
//! }
//! # Ok(()) }
//! ```
//!
//! # Method
//!
//! ```text
//! rho c dT/dt = div(k grad T) + beta dW_p/dt,    q = h (T_slave - T_master) + friction
//! ```
//!
//! * **Staggered:** the displacement is found at a fixed temperature, then the temperature at
//!   a fixed displacement. The error is of first order in the increment, as that of backward
//!   Euler in time. Mechanical matrix and heat matrix are each symmetric positive definite.
//! * **Conduction** acts in the deformed body. The mass, and with it the heat capacity, is that
//!   of the undeformed one. The capacity is lumped to the nodes, which avoids most
//!   oscillations next to a sudden change of the temperature.
//! * **Plastic work:** `W_p` is the element field `plastic_work` of
//!   [`ThermalPlasticity`](crate::materials::ThermalPlasticity). The part `beta`, the field
//!   `inelastic_heat_fraction`, turns into heat.
//! * **Contact:** slave nodes in contact exchange heat with the master in proportion to the
//!   difference of the temperatures, integrated with the matrices `D` and `M` of the
//!   mortar method. Half of the work of the friction goes to each side; where it ends up
//!   depends on the conductance and the two bodies.
//! * **Other surfaces** are insulated.
//!
//! The heat stored is equal to that produced, up to the tolerance of the linear solver, for any
//! mesh and time step.
//!
//! # Fields
//!
//! | | | |
//! |---|---|---|
//! | `nodal_temperature` | node | the solution |
//! | `temperature` | element | its mean over the nodes of the element, which materials read |
//! | `density`, `specific_heat`, `conductivity`, `inelastic_heat_fraction` | element | set them before the first step |
//!
//! # Limits
//!
//! 2-D plane strain with unit thickness, bodies of revolution with [`Heat::axisymmetric`], and
//! 3-D. Constant heat capacity and conductivity,
//! no phase change. Assembly and solver run on the CPU.

use crate::contact::Contact;
use crate::data::{GlobalData, names};
use crate::elements::Shape;
use crate::elements::shape::gradients;
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::solver::pcg;
use crate::sparsity::{CsrMatrix, CsrPattern};
use rayon::prelude::*;
use std::f64::consts::TAU;
use std::ops::Range;

/// Nodal field with the temperature.
pub const NODAL_TEMPERATURE: &str = "nodal_temperature";
/// Element field with the temperature that materials read.
pub const TEMPERATURE: &str = "temperature";
const PLASTIC_WORK: &str = "plastic_work";

/// Tolerance of the linear solver.
const TOLERANCE: f64 = 1e-12;

/// Heat in one step, energies.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeatStats {
    /// From plastic work, the part `beta` of it.
    pub plastic: f64,
    /// From friction.
    pub friction: f64,
    /// Change of the heat stored in all bodies.
    pub stored: f64,
    /// From the slave to the master through the contact, without the heat of the friction.
    pub to_master: f64,
    /// Iterations of the linear solver.
    pub iterations: usize,
}

/// Temperature of all bodies of a model; see the [module docs](self).
pub struct Heat {
    /// x is the radius, and all heat is that of the whole ring.
    axisymmetric: bool,
    /// Of each element, found at the first step.
    shapes: Vec<Shape>,
    /// Heat capacity of each node.
    capacity: Vec<f64>,
    /// Plastic work of each element that has been turned into heat.
    spent: Vec<f64>,
}

fn shape_of(dim: usize, nodes: usize) -> Result<Shape> {
    use Shape::*;
    [T3, T6, Q4, Q8, Q9, T4, T10, H8, H20, H27]
        .into_iter()
        .find(|s| s.dim() == dim && s.num_nodes() == nodes)
        .ok_or_else(|| Error::Mesh(format!("heat: no {dim}-D element with {nodes} nodes")))
}

/// Positions of the nodes of an element, displaced by `u` if given.
fn nodes_at(data: &GlobalData, e: usize, u: Option<&[f64]>) -> Vec<[f64; 3]> {
    let dim = data.dim;
    (data.element_nodes(e).iter())
        .map(|&n| {
            let n = n as usize;
            let mut x = [0.0; 3];
            for c in 0..dim {
                x[c] = data.coords().get(n, c) + u.map_or(0.0, |u| u[n * dim + c]);
            }
            x
        })
        .collect()
}

impl Heat {
    /// Registers the fields, all temperatures zero. Create a
    /// [`GpuAssembler`](crate::gpu::GpuAssembler) after this.
    pub fn new(data: &mut GlobalData) -> Result<Self> {
        if data.ndof_per_node != data.dim || !(2..=3).contains(&data.dim) {
            return Err(Error::Mesh(
                "heat needs solids in 2-D or 3-D, with the displacements as only dofs".into(),
            ));
        }
        data.register_field(FieldSpec::node(NODAL_TEMPERATURE, 1))?;
        for name in [
            TEMPERATURE,
            "density",
            "specific_heat",
            "conductivity",
            "inelastic_heat_fraction",
        ] {
            data.register_field(FieldSpec::element(name, 1))?;
        }
        Ok(Self {
            axisymmetric: false,
            shapes: Vec::new(),
            capacity: Vec::new(),
            spent: Vec::new(),
        })
    }

    /// For [axisymmetric elements](crate::elements::Solid::axisymmetric), as with
    /// [`Contact::axisymmetric`]. Panics if the model is 3-D.
    pub fn axisymmetric(mut self, data: &GlobalData) -> Self {
        assert_eq!(data.dim, 2, "axisymmetric heat needs a 2-D model");
        self.axisymmetric = true;
        self
    }

    /// Set the temperature of the nodes of `elems`, and of the elements.
    pub fn set_temperature(
        &self,
        data: &mut GlobalData,
        elems: Range<usize>,
        temperature: f64,
    ) -> Result<()> {
        if !temperature.is_finite() {
            return Err(Error::Mesh(format!("heat: temperature {temperature}")));
        }
        for e in elems {
            for n in data.element_nodes(e).to_vec() {
                data.field_mut(NODAL_TEMPERATURE)?
                    .set(n as usize, 0, temperature);
            }
        }
        Self::average(data)
    }

    /// `temperature` from `nodal_temperature`.
    fn average(data: &mut GlobalData) -> Result<()> {
        let nodal = &data.field(NODAL_TEMPERATURE)?.data;
        let mean = |e: usize| {
            let nodes = data.element_nodes(e);
            nodes.iter().map(|&n| nodal[n as usize]).sum::<f64>() / nodes.len() as f64
        };
        let means = (0..data.num_elements()).map(mean).collect();
        data.field_mut(TEMPERATURE)?.data = means;
        Ok(())
    }

    /// Shapes and heat capacities, from the undeformed mesh.
    fn prepare(&mut self, data: &GlobalData) -> Result<()> {
        let ne = data.num_elements();
        let shapes: Vec<Shape> = (0..ne)
            .map(|e| shape_of(data.dim, data.element_nodes(e).len()))
            .collect::<Result<_>>()?;
        let mut capacity = vec![0.0; data.num_nodes()];
        let (rho, c) = (data.field("density")?, data.field("specific_heat")?);
        let k = data.field("conductivity")?;
        for e in 0..ne {
            let (rho_c, k) = (rho.get(e, 0) * c.get(e, 0), k.get(e, 0));
            if !(rho_c > 0.0 && rho_c.is_finite() && k >= 0.0 && k.is_finite()) {
                return Err(Error::Mesh(format!(
                    "heat: element {e} needs a positive density and specific_heat, and a \
                     conductivity that is not negative"
                )));
            }
            let w = self.weights(data, shapes[e], e)?;
            for (&n, w) in data.element_nodes(e).iter().zip(w) {
                capacity[n as usize] += rho_c * w;
            }
        }
        (self.shapes, self.capacity, self.spent) = (shapes, capacity, vec![0.0; ne]);
        Ok(())
    }

    /// Share of each node in the undeformed volume of an element.
    fn weights(&self, data: &GlobalData, shape: Shape, e: usize) -> Result<Vec<f64>> {
        (shape.lumped_mass_weights(&nodes_at(data, e, None), self.axisymmetric))
            .ok_or_else(|| Error::Mesh(format!("heat: element {e} is inverted")))
    }

    /// Matrix of the conduction in an element of the deformed body.
    fn conduction(&self, data: &GlobalData, e: usize, u: &[f64], k: f64) -> Result<Vec<f64>> {
        let (shape, x) = (self.shapes[e], nodes_at(data, e, Some(u)));
        let n = x.len();
        let mut m = vec![0.0; n * n];
        for (xi, w) in shape.quadrature() {
            let (n_a, dn) = shape.eval(xi);
            let mut g = vec![[0.0; 3]; n];
            let det = gradients(shape.dim(), &x, &dn, &mut g);
            if det.is_nan() || det <= 0.0 {
                return Err(Error::Mesh(format!(
                    "heat: element {e} is inverted in the deformed body"
                )));
            }
            let ring = match self.axisymmetric {
                true => TAU * n_a.iter().zip(&x).map(|(n, x)| n * x[0]).sum::<f64>(),
                false => 1.0,
            };
            for a in 0..n {
                for b in 0..n {
                    let dot: f64 = (0..shape.dim()).map(|c| g[a][c] * g[b][c]).sum();
                    m[a * n + b] += k * w * det * ring * dot;
                }
            }
        }
        Ok(m)
    }

    /// Advance the temperature by the time `dt`, over the increment that `displacement`,
    /// `plastic_work` and the contact have just been solved for. `contact` comes with the
    /// conductance `h`, heat per area, time and difference of the temperatures.
    /// On the GPU download `plastic_work` before this, and upload `temperature` after it.
    pub fn step(
        &mut self,
        data: &mut GlobalData,
        dt: f64,
        contact: Option<(&Contact, f64)>,
    ) -> Result<HeatStats> {
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(Error::Solver(format!("heat: time step {dt}")));
        }
        if self.shapes.len() != data.num_elements() {
            self.prepare(data)?;
        }
        let mut stats = HeatStats::default();
        let ne = data.num_elements();
        let old = data.field(NODAL_TEMPERATURE)?.data.clone();
        let mut entries: Vec<(u32, u32, f64)> = Vec::new();
        // rate of the heat that enters each node
        let mut source = vec![0.0; old.len()];

        let u = &data.field(names::DISPLACEMENT)?.data;
        let k = data.field("conductivity")?;
        let blocks: Vec<Vec<f64>> = (0..ne)
            .into_par_iter()
            .map(|e| self.conduction(data, e, u, k.get(e, 0)))
            .collect::<Result<_>>()?;
        for (e, m) in blocks.iter().enumerate() {
            let nodes = data.element_nodes(e);
            for (i, &a) in nodes.iter().enumerate() {
                for (j, &b) in nodes.iter().enumerate() {
                    entries.push((a, b, m[i * nodes.len() + j]));
                }
            }
        }
        if let Ok(work) = data.field(PLASTIC_WORK) {
            let beta = data.field("inelastic_heat_fraction")?;
            for e in 0..ne {
                let new = work.get(e, 0);
                let rate = beta.get(e, 0) * (new - self.spent[e]) / dt;
                self.spent[e] = new;
                if rate != 0.0 {
                    for (&n, w) in
                        data.element_nodes(e)
                            .iter()
                            .zip(self.weights(data, self.shapes[e], e)?)
                    {
                        source[n as usize] += rate * w;
                        stats.plastic += rate * w * dt;
                    }
                }
            }
        }
        if let Some((contact, h)) = contact {
            if !(h >= 0.0 && h.is_finite()) {
                return Err(Error::Solver(format!("heat: conductance {h}")));
            }
            let states = contact.status().iter().zip(contact.friction_heat());
            for (s, (status, work)) in contact.nodes().iter().zip(states) {
                if !status.closed() {
                    continue;
                }
                source[s.node as usize] += 0.5 * work / dt;
                for &(b, m) in &s.master {
                    source[b as usize] += 0.5 * work / dt * m / s.area;
                }
                stats.friction += work;
                // h area (T_slave - mean of T_master)^2 / 2, derived twice
                let mut row = vec![(s.node, 1.0)];
                row.extend(s.master.iter().map(|&(b, m)| (b, -m / s.area)));
                for &(a, x) in &row {
                    entries.extend(row.iter().map(|&(b, y)| (a, b, h * s.area * x * y)));
                }
            }
        }

        let mut rhs = source;
        for (n, &c) in self.capacity.iter().enumerate() {
            // a node without elements keeps its temperature
            let c = if c > 0.0 { c / dt } else { 1.0 };
            entries.push((n as u32, n as u32, c));
        }
        let matrix = assemble(old.len(), entries);
        // for the change of the temperature, which keeps more digits
        let mut flow = vec![0.0; old.len()];
        matrix.spmv(&old, &mut flow);
        for (n, &c) in self.capacity.iter().enumerate() {
            let c = if c > 0.0 { c / dt } else { 1.0 };
            rhs[n] += c * old[n] - flow[n];
        }
        let mut change = vec![0.0; old.len()];
        if rhs.iter().any(|r| *r != 0.0) {
            let cg = pcg(&matrix, &rhs, &mut change, TOLERANCE, 10_000)?;
            stats.iterations = cg.iterations;
        }
        stats.stored = (self.capacity.iter().zip(&change))
            .map(|(c, d)| c * d)
            .sum();
        let new: Vec<f64> = old.iter().zip(&change).map(|(o, d)| o + d).collect();
        if let Some((contact, h)) = contact {
            for (s, status) in contact.nodes().iter().zip(contact.status()) {
                if status.closed() {
                    let master: f64 = s.master.iter().map(|&(b, m)| m * new[b as usize]).sum();
                    stats.to_master += dt * h * (s.area * new[s.node as usize] - master);
                }
            }
        }
        data.field_mut(NODAL_TEMPERATURE)?.data = new;
        Self::average(data)?;
        Ok(stats)
    }

    /// Mean temperature of `elems`, weighted with the heat capacity. Zero before the first step.
    pub fn mean_temperature(&self, data: &GlobalData, elems: Range<usize>) -> Result<f64> {
        let mut nodes: Vec<u32> = elems.flat_map(|e| data.element_nodes(e).to_vec()).collect();
        nodes.sort_unstable();
        nodes.dedup();
        let t = data.field(NODAL_TEMPERATURE)?;
        let (mut heat, mut capacity) = (0.0, 0.0);
        for n in nodes.iter().map(|&n| n as usize) {
            let c = self.capacity.get(n).copied().unwrap_or(0.0);
            heat += c * t.get(n, 0);
            capacity += c;
        }
        Ok(if capacity > 0.0 { heat / capacity } else { 0.0 })
    }
}

/// Sum of the entries `(row, column, value)`.
fn assemble(n: usize, mut entries: Vec<(u32, u32, f64)>) -> CsrMatrix {
    entries.par_sort_by_key(|e| (e.0, e.1));
    let mut pattern = CsrPattern {
        nrows: n,
        row_ptr: vec![0; n + 1],
        col_idx: Vec::new(),
    };
    let mut values: Vec<f64> = Vec::new();
    let mut last = None;
    for (i, j, v) in entries {
        if last == Some((i, j)) {
            *values.last_mut().expect("not the first") += v;
        } else {
            pattern.col_idx.push(j);
            values.push(v);
            pattern.row_ptr[i as usize + 1] += 1;
            last = Some((i, j));
        }
    }
    (0..n).for_each(|i| pattern.row_ptr[i + 1] += pattern.row_ptr[i]);
    CsrMatrix { pattern, values }
}
