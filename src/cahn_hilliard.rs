//! Time integration of the Cahn-Hilliard equation; see
//! [`elements::cahn_hilliard`](crate::elements::cahn_hilliard) for the equation
//! and its discretisation.
//!
//! [`CahnHilliard::step`] does one step of backward Euler. The nonlinear system
//! is solved by [Newton's method with line search](crate::newton), and its linear
//! systems, which are symmetric but indefinite, by
//! [GMRES](crate::solver::gmres_with) with a block preconditioner made of AMG
//! V-cycles for two positive definite matrices of the size of one unknown.
//!
//! ```no_run
//! use prisma::{cahn_hilliard::CahnHilliard, elements::{CahnHilliardPlugin, Shape}, *};
//! let (coords, conn) = mesh_gen::box_mesh(Shape::Q4, [64, 64, 0], [1.0; 3]);
//! let mut data = GlobalData::new(2, 2, coords)?;   // two dofs per node: c, mu
//! data.add_block("alloy", 4, &conn, &["q4_cahn_hilliard"])?;
//! let mut plugins = PluginManager::new();
//! plugins.add(CahnHilliardPlugin::new(Shape::Q4)?)?;
//! plugins.setup(&mut data)?;
//! data.field_mut("gradient_energy")?.fill(4e-4);
//!
//! let mut ch = CahnHilliard::new(data, plugins, None)?;   // or Some((&ctx, precision))
//! ch.set_concentration(|x| 0.1 * (6.0 * x[0]).cos())?;
//! let stats = ch.step(1e-3)?;
//! println!("{} Newton iterations, energy {}", stats.newton.iterations, ch.free_energy());
//! # Ok::<(), prisma::Error>(())
//! ```

use crate::amg::aggregate::DofBlocks;
use crate::amg::nullspace::NearNullspace;
use crate::amg::sparse::{SpMat, dot};
use crate::amg::{Amg, AmgOptions};
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::gpu::{GpuAssembler, GpuContext, Precision};
use crate::memory::MemoryReport;
use crate::newton::{self, NewtonOptions, NewtonStats, NonlinearProblem};
use crate::plugin::PluginManager;
use crate::solver::{Preconditioner, gmres_with};
use crate::sparsity::CsrMatrix;
use crate::{cpu, io};

/// Relative tolerance of the linear solves; looser when Newton is about to
/// converge anyway.
const LINEAR_RTOL: f64 = 1e-4;
const MAX_LINEAR_ITER: usize = 200;

/// Entries `(row, col)` of the 2x2 block of every pair of nodes, times `scale`.
fn node_block(k: &CsrMatrix, row: usize, col: usize, scale: f64) -> SpMat {
    let p = &k.pattern;
    let n = p.nrows / 2;
    let mut m = SpMat {
        nrows: n,
        ncols: n,
        ptr: vec![0],
        ..Default::default()
    };
    for i in 0..n {
        let range = p.row_ptr[2 * i + row] as usize..p.row_ptr[2 * i + row + 1] as usize;
        for s in range.skip(col).step_by(2) {
            m.idx.push(p.col_idx[s] / 2);
            m.val.push(scale * k.values[s]);
        }
        m.ptr.push(m.idx.len() as u32);
    }
    m
}

/// The matrices of [`BlockPreconditioner`].
struct Factors {
    /// `M + a D` and `M + b D`.
    matrices: [SpMat; 2],
    g: f64,
    beta: f64,
}

impl Factors {
    /// For the time step `dt`, the mean mobility, `kappa` and `f''`, and
    /// `diffusion = mobility L`.
    fn new(mass: &SpMat, diffusion: &SpMat, dt: f64, mobility: f64, kappa: f64, beta: f64) -> Self {
        let tau = dt * mobility;
        let beta = beta.max(0.0);
        // a b = tau kappa, and a + b = tau beta where that has real solutions
        let half = (0.5 * tau * beta).max((tau * kappa).sqrt());
        let b = half + (half * half - tau * kappa).max(0.0).sqrt();
        let a = tau * kappa / b;
        let matrices = [a, b].map(|v| SpMat {
            val: (mass.val.iter().zip(&diffusion.val))
                .map(|(m, d)| m + v / mobility * d)
                .collect(),
            ..mass.clone()
        });
        let g = tau / b;
        Self { matrices, g, beta }
    }
}

/// Preconditioner for the tangent
///
/// ```text
/// [ f'' M + kappa L     -M    ]
/// [      -M           -tau L  ]      M: mass, L: Laplace, tau = dt mobility
/// ```
///
/// With a constant `beta` instead of `f''`, eliminating `c` leaves the Schur
/// complement
///
/// ```text
/// M + tau beta L + tau kappa L M^-1 L = (M + a L) M^-1 (M + b L),
/// a b = tau kappa,  a + b = tau beta,
/// ```
///
/// so two solves with positive definite matrices suffice, and one AMG V-cycle
/// stands in for each. If `a` and `b` are not real, `a = b = sqrt(tau kappa)`; for
/// `beta = 0` the eigenvalues of the preconditioned matrix are then between 1/2
/// and 1. Both hold for any mesh and time step. `beta` is the mean of `f''`,
/// which is negative only in the interfaces once the phases have separated.
struct BlockPreconditioner<'a> {
    mass: &'a SpMat,
    amg: [Amg<'a>; 2],
    g: f64,
    beta: f64,
    y: Vec<f64>,
    mu: Vec<f64>,
    rhs: Vec<f64>,
}

impl<'a> BlockPreconditioner<'a> {
    fn new(mass: &'a SpMat, factors: &'a Factors) -> Result<Self> {
        let n = mass.nrows;
        let (blocks, ns) = (DofBlocks::uniform(n, 1), NearNullspace::constant(n, 1));
        let amg = |m: &'a SpMat| Amg::new(m, &blocks, &ns, &AmgOptions::default());
        Ok(Self {
            mass,
            amg: [amg(&factors.matrices[0])?, amg(&factors.matrices[1])?],
            g: factors.g,
            beta: factors.beta,
            y: vec![0.0; n],
            mu: vec![0.0; n],
            rhs: vec![0.0; n],
        })
    }
}

impl Preconditioner for BlockPreconditioner<'_> {
    fn apply(&mut self, r: &[f64], z: &mut [f64]) {
        // with c = y + g mu:
        // (M + a L) y = g r_c - (1 - g beta) r_mu,  g (M + b L) mu = -r_mu - M y
        let (g, w) = (self.g, 1.0 - self.g * self.beta);
        for (rhs, r) in self.rhs.iter_mut().zip(r.chunks_exact(2)) {
            *rhs = g * r[0] - w * r[1];
        }
        self.amg[0].vcycle(&self.rhs, &mut self.y);
        self.mass.view().spmv(&self.y, &mut self.rhs);
        for (rhs, r) in self.rhs.iter_mut().zip(r.chunks_exact(2)) {
            *rhs = -(r[1] + *rhs) / g;
        }
        self.amg[1].vcycle(&self.rhs, &mut self.mu);
        for (z, (y, mu)) in z.chunks_exact_mut(2).zip(self.y.iter().zip(&self.mu)) {
            z[0] = y + g * mu;
            z[1] = *mu;
        }
    }
}

impl BlockPreconditioner<'_> {
    /// Returns the AMG report strings for the two operators. Empty string if no AMG was built.
    pub(crate) fn amg_reports(&self) -> [Option<String>; 2] {
        self.amg
            .iter()
            .map(|a| Some(a.report()))
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    }
}

#[derive(Clone, Debug)]
pub struct StepStats {
    pub newton: NewtonStats,
    /// Largest change of `c` at a node.
    pub max_change: f64,
    /// Setup time of the last AMG (in seconds), if any.
    pub amg_setup: [f64; 2],
}

/// A Cahn-Hilliard model and its state.
pub struct CahnHilliard<'c> {
    data: GlobalData,
    plugins: PluginManager,
    gpu: Option<GpuAssembler<'c>>,
    mass: SpMat,
    /// `mobility * L`
    diffusion: SpMat,
    /// Mean mobility, well height and gradient energy.
    mean: [f64; 3],
    /// Tolerance and limits for Newton's method. `tol` is relative: 1 is the
    /// residual of an error of 1 in `c` everywhere.
    pub newton: NewtonOptions,
    last_newton: NewtonStats,
    /// Last two AMG hierarchy reports, from the most recent step.
    last_amg_report: [Option<String>; 2],
}

/// The nonlinear system of one time step.
struct Step<'s, 'c, 'a> {
    data: &'s mut GlobalData,
    plugins: &'s PluginManager,
    gpu: Option<&'s GpuAssembler<'c>>,
    /// Tangent of the last residual; on the GPU it is downloaded when needed.
    k: Option<CsrMatrix>,
    preconditioner: BlockPreconditioner<'a>,
    /// Weights of the two equations in the norm.
    weight: [f64; 2],
    /// Of Newton's method.
    tol: f64,
}

impl NonlinearProblem for Step<'_, '_, '_> {
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> Result<()> {
        (self.data.field_mut(names::DISPLACEMENT)?.data).copy_from_slice(x);
        match self.gpu {
            Some(asm) => {
                asm.upload_field(self.data, names::DISPLACEMENT)?;
                asm.assemble();
                r.copy_from_slice(&asm.download_residual()?);
            }
            None => {
                let (k, res) = cpu::assemble(self.data, self.plugins)?;
                self.k = Some(k);
                r.copy_from_slice(&res);
            }
        }
        Ok(())
    }
    fn solve_linear(&mut self, rhs: &[f64], dx: &mut [f64]) -> Result<usize> {
        let k = match (self.k.take(), self.gpu) {
            (Some(k), _) => k,
            (None, Some(asm)) => asm.download_stiffness()?,
            (None, None) => unreachable!("residual() stores the tangent"),
        };
        let rtol = (0.1 * self.tol / self.norm(rhs)).clamp(LINEAR_RTOL, 1e-2);
        let m = &mut self.preconditioner;
        Ok(gmres_with(&k, rhs, dx, m, rtol, MAX_LINEAR_ITER)?.iterations)
    }
    fn norm(&self, r: &[f64]) -> f64 {
        let scaled: Vec<f64> = (r.chunks_exact(2))
            .flat_map(|r| [r[0] * self.weight[0], r[1] * self.weight[1]])
            .collect();
        dot(&scaled, &scaled).sqrt()
    }
}

impl<'c> CahnHilliard<'c> {
    /// `data` must have been [set up](PluginManager::setup) with
    /// `*_cahn_hilliard` kernels and hold the material parameters, which may
    /// differ between elements but are fixed from here on. Assembles on the
    /// given GPU, or on the CPU.
    pub fn new(
        mut data: GlobalData,
        plugins: PluginManager,
        gpu: Option<(&'c GpuContext, Precision)>,
    ) -> Result<Self> {
        let mut mean = [0.0; 3];
        for (m, name) in (mean.iter_mut()).zip(["mobility", "well_height", "gradient_energy"]) {
            let v = &data.field(name)?.data;
            if v.is_empty() || !v.iter().all(|v| v.is_finite() && *v > 0.0) {
                return Err(Error::Mesh(format!("{name} must be positive")));
            }
            *m = v.iter().sum::<f64>() / v.len() as f64;
        }
        // for dt = 1 the blocks of the tangent are -M and -mobility L
        data.field_mut("time_step")?.fill(1.0);
        let k = cpu::assemble(&mut data, &plugins)?.0;
        let gpu = match gpu {
            Some((ctx, p)) => Some(GpuAssembler::with_precision(ctx, &data, &plugins, p)?),
            None => None,
        };
        let tol = match gpu.as_ref().map(|asm| asm.precision()) {
            Some(Precision::F32) => 1e-5,
            _ => 1e-9,
        };
        Ok(Self {
            mass: node_block(&k, 0, 1, -1.0),
            diffusion: node_block(&k, 1, 1, -1.0),
            data,
            plugins,
            gpu,
            mean,
            newton: NewtonOptions {
                tol,
                ..Default::default()
            },
            last_newton: NewtonStats::default(),
            last_amg_report: [None, None],
        })
    }

    /// Set the initial concentration from a function of the position. The
    /// chemical potential follows from it in the first step.
    pub fn set_concentration(&mut self, f: impl Fn(&[f64]) -> f64) -> Result<()> {
        let c: Vec<f64> = (self.data.coords().data.chunks(self.data.dim))
            .map(f)
            .collect();
        let u = &mut self.data.field_mut(names::DISPLACEMENT)?.data;
        for (u, c) in u.chunks_exact_mut(2).zip(&c) {
            u.copy_from_slice(&[*c, 0.0]);
        }
        // the energy; a residual is not needed
        cpu::assemble(&mut self.data, &self.plugins).map(|_| ())
    }

    /// Advance by `dt`. After an error the state is the one before the step, so
    /// it can be repeated with a smaller `dt`.
    pub fn step(&mut self, dt: f64) -> Result<StepStats> {
        self.last_newton = NewtonStats::default();
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(Error::Solver(format!("invalid time step {dt}")));
        }
        let start = self.data.field(names::DISPLACEMENT)?.data.clone();
        let outputs = ["free_energy", "concentration_integral"];
        let before = outputs.map(|name| self.data.field(name).map(|f| f.data.clone()));
        let result = self.try_step(dt, &start);
        if result.is_err() {
            self.data.field_mut(names::DISPLACEMENT)?.data = start;
            for (name, values) in outputs.iter().zip(before) {
                self.data.field_mut(name)?.data = values?;
            }
        }
        result
    }

    fn try_step(&mut self, dt: f64, start: &[f64]) -> Result<StepStats> {
        self.data.field_mut("time_step")?.fill(dt);
        self.data.field_mut("concentration_old")?.data = start.iter().copied().step_by(2).collect();
        if let Some(asm) = &self.gpu {
            for name in ["time_step", "concentration_old", names::EXTERNAL_FORCE] {
                asm.upload_field(&self.data, name)?;
            }
        }
        let [mobility, well, kappa] = self.mean;
        let mass = &self.mass;
        let mut volume = vec![0.0; mass.nrows]; // of the nodes
        mass.view().spmv(&vec![1.0; mass.nrows], &mut volume);
        let curvature = (volume.iter().zip(start.iter().step_by(2)))
            .map(|(v, c)| v * well * (3.0 * c * c - 1.0))
            .sum::<f64>();
        let beta = curvature / volume.iter().sum::<f64>();
        let factors = Factors::new(mass, &self.diffusion, dt, mobility, kappa, beta);
        let unit = dot(&volume, &volume).sqrt();

        let mut x = start.to_vec();

        // Time AMG setup for both operators together (they are built in one call).
        let setup_start = std::time::Instant::now();
        let preconditioner = BlockPreconditioner::new(mass, &factors)?;
        let amg_setup = setup_start.elapsed().as_secs_f64();

        let mut problem = Step {
            data: &mut self.data,
            plugins: &self.plugins,
            gpu: self.gpu.as_ref(),
            k: None,
            preconditioner,
            weight: [1.0 / (unit * well), 1.0 / unit],
            tol: self.newton.tol,
        };

        newton::solve(&mut problem, &mut x, &self.newton, &mut self.last_newton)?;

        let amg_reports = {
            // Capture reports before `problem` is dropped.
            [
                problem.preconditioner.amg_reports()[0].clone(),
                problem.preconditioner.amg_reports()[1].clone(),
            ]
        };

        if let Some(asm) = &self.gpu {
            asm.download_field(&mut self.data, "free_energy")?;
            asm.download_field(&mut self.data, "concentration_integral")?;
        }
        let max_change = (x.iter().zip(start).step_by(2))
            .fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
        self.last_amg_report = amg_reports;
        Ok(StepStats {
            newton: self.last_newton.clone(),
            max_change,
            amg_setup: [amg_setup / 2.0, amg_setup / 2.0],
        })
    }

    /// What Newton's method did in the last [`step`](Self::step), also if that
    /// failed.
    pub fn last_newton(&self) -> &NewtonStats {
        &self.last_newton
    }

    /// AMG hierarchy report for the last two operators from the most recent step,
    /// or `None` if no AMG was built (e.g. CPU with few degrees of freedom).
    pub fn amg_report(&self) -> &[Option<String>; 2] {
        &self.last_amg_report
    }

    /// Largest `dt` for which a step is known to have only one solution, and to
    /// lower the free energy: `4 kappa / (M W^2)`, with the mean parameters.
    /// Larger steps are possible once the phases have separated.
    pub fn unique_time_step(&self) -> f64 {
        let [mobility, well, kappa] = self.mean;
        4.0 * kappa / (mobility * well * well)
    }
    /// `integral W/4 (c^2 - 1)^2 + kappa/2 |grad c|^2`
    pub fn free_energy(&self) -> f64 {
        self.sum("free_energy")
    }
    /// `integral c`, which the equation conserves.
    pub fn concentration_integral(&self) -> f64 {
        self.sum("concentration_integral")
    }
    fn sum(&self, name: &str) -> f64 {
        let f = self.data.field(name).expect("registered by the kernel");
        f.data.iter().sum()
    }
    /// Component of the state at every node.
    fn component(&self, c: usize) -> Vec<f64> {
        let u = self.data.field(names::DISPLACEMENT);
        let u = &u.expect("always registered").data;
        u.iter().copied().skip(c).step_by(2).collect()
    }
    /// `c` at every node.
    pub fn concentration(&self) -> Vec<f64> {
        self.component(0)
    }
    /// `mu` at every node; zero before the first step.
    pub fn chemical_potential(&self) -> Vec<f64> {
        self.component(1)
    }
    pub fn data(&self) -> &GlobalData {
        &self.data
    }
    /// Memory of the GPU assembler, if one is used. Returns an empty report for CPU runs.
    pub fn gpu_memory_report(&self) -> MemoryReport {
        self.gpu.as_ref().map_or_else(
            || MemoryReport::new("GPU memory (none; running on CPU)"),
            |a| a.memory_report(),
        )
    }
    /// To change `external_force`, or the state as a whole.
    pub fn data_mut(&mut self) -> &mut GlobalData {
        &mut self.data
    }

    /// [`io::write_vtk`] with the additional nodal fields `concentration` and
    /// `chemical_potential`.
    pub fn write_vtk(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let path = path.as_ref();
        let mut data = self.data.clone();
        for (c, name) in ["concentration", "chemical_potential"].iter().enumerate() {
            data.register_field(crate::FieldSpec::node(*name, 1))?;
            data.field_mut(name)?.data = self.component(c);
        }
        io::write_vtk(&data, path)
            .map_err(|e| Error::Input(format!("cannot write {}: {e}", path.display())))
    }
}
