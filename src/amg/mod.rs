//! Smoothed-aggregation algebraic multigrid (SA-AMG) preconditioner.
//!
//! Pure Rust; the kernels are parallelised with rayon. The method follows
//! Vaněk, Mandel & Brezina, *Computing* 56 (1996):
//!
//! 1. strength graph on mesh nodes (all dofs of a node coarsen together),
//! 2. three-phase standard aggregation,
//! 3. tentative prolongator from a local QR of the near-nullspace — rigid
//!    body modes for elasticity, constants for scalar problems,
//! 4. prolongator smoothing `P = (I − ω D⁻¹A) P_tent`, `ω = 4/(3 λ_max(D⁻¹A))`,
//! 5. Galerkin coarse operators `A_c = Pᵀ A P`, recursively,
//! 6. symmetric V-cycle (Chebyshev, Jacobi or symmetric Gauss–Seidel) with a
//!    dense LDLᵀ solve on the coarsest level.
//!
//! The V-cycle is symmetric positive definite, so [`Amg`] is a
//! [`Preconditioner`] for
//! [`pcg_with`](crate::solver::pcg_with). The fine matrix is borrowed, not copied.
//!
//! To save memory, the prolongators and the coarse operators are kept in `f32` with one
//! list of columns per node, see [`CompactMat`], and the setup forms `A P` in portions.
//! Vectors, coarse operators during the setup and the coarsest factor are in `f64`.
//!
//! ```no_run
//! # use prisma::*;
//! # fn f(k: &CsrMatrix, data: &GlobalData, rhs: &[f64], du: &mut [f64]) -> Result<()> {
//! use prisma::amg::{Amg, AmgOptions};
//! let mut amg = Amg::for_model(k, data, &AmgOptions::default())?;
//! println!("{}", amg.report());
//! let stats = solver::pcg_with(k, rhs, du, &mut amg, 1e-10, 500)?;
//! # Ok(()) }
//! ```

pub mod aggregate;
pub mod compact;
pub mod dense;
pub mod matrix_free;
pub mod nullspace;
pub mod schwarz;
pub mod smoother;
pub mod sparse;

pub use aggregate::DofBlocks;
pub use compact::CompactMat;
pub use nullspace::NearNullspace;
pub use smoother::Smoother;
pub use sparse::{CsrRef, Rows, SpMat};

use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::memory::{MemSpace, MemoryReport};
use crate::solver::Preconditioner;
use crate::sparsity::CsrMatrix;
use dense::DenseLdl;
use rayon::prelude::*;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct AmgOptions {
    /// Strength threshold θ. 0 = every nonzero block is strong (standard for
    /// elasticity); 0.02–0.1 helps with strong anisotropy or stretched elements.
    pub strength_threshold: f64,
    /// Stop coarsening when a level has at most this many dofs.
    pub max_coarse: usize,
    pub max_levels: usize,
    pub smoother: Smoother,
    pub pre_sweeps: usize,
    pub post_sweeps: usize,
    /// ω·λ_max of the prolongator smoother (4/3 is the classical choice).
    pub prolongator_damping: f64,
    /// `false` = plain (unsmoothed) aggregation: cheaper setup, more iterations.
    pub smooth_prolongator: bool,
    /// A coarsest level larger than this is relaxed with Chebyshev instead of
    /// factorised densely (guards against stalled coarsening).
    pub max_direct: usize,
    /// Lanczos steps for estimating λ_max(D⁻¹A).
    pub eig_steps: usize,
    /// For a symmetric matrix with a few negative eigenvalues: solve the coarsest level
    /// with `L |D| Lᵀ`, so that the preconditioner stays positive definite, as
    /// [`minres_with`](crate::solver::minres_with) needs it. No effect on a positive
    /// definite matrix.
    pub indefinite: bool,
}

impl Default for AmgOptions {
    fn default() -> Self {
        AmgOptions {
            strength_threshold: 0.0,
            max_coarse: 500,
            max_levels: 15,
            smoother: Smoother::default(),
            pre_sweeps: 1,
            post_sweeps: 1,
            prolongator_damping: 4.0 / 3.0,
            smooth_prolongator: true,
            max_direct: 6000,
            eig_steps: 12,
            indefinite: false,
        }
    }
}

/// Matrix of a level: the finest borrows the caller's matrix, the others own theirs.
pub enum LevelMat<'a> {
    Fine(CsrRef<'a>),
    Coarse(CompactMat),
}

impl LevelMat<'_> {
    pub fn nrows(&self) -> usize {
        match self {
            LevelMat::Fine(a) => a.nrows,
            LevelMat::Coarse(a) => a.nrows(),
        }
    }

    /// `D⁻¹` and an estimate of λ_max(D⁻¹A) from `steps` Lanczos steps.
    pub fn relaxation(&self, steps: usize) -> (Vec<f64>, f64) {
        match self {
            LevelMat::Fine(a) => relaxation(*a, steps),
            LevelMat::Coarse(a) => relaxation(a, steps),
        }
    }

    fn residual(&self, b: &[f64], x: &[f64], r: &mut [f64]) {
        match self {
            LevelMat::Fine(a) => a.residual(b, x, r),
            LevelMat::Coarse(a) => a.residual(b, x, r),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn smooth(
        &self,
        (kind, sweeps): (Smoother, usize),
        dinv: &[f64],
        lmax: f64,
        b: &[f64],
        x: &mut [f64],
        r: &mut [f64],
        d: &mut [f64],
        x_is_zero: bool,
    ) {
        match self {
            LevelMat::Fine(a) => {
                smoother::smooth(kind, sweeps, *a, dinv, lmax, b, x, r, d, x_is_zero)
            }
            LevelMat::Coarse(a) => {
                smoother::smooth(kind, sweeps, a, dinv, lmax, b, x, r, d, x_is_zero)
            }
        }
    }
}

struct Level<'a> {
    a: LevelMat<'a>,
    p: CompactMat,
    r: CompactMat, // Pᵀ
    dinv: Vec<f64>,
    lmax: f64,
}

/// Setup times by step.
struct Laps {
    times: Vec<(&'static str, f64)>,
    last: Instant,
}

impl Laps {
    fn lap(&mut self, name: &'static str) {
        let e = self.last.elapsed().as_secs_f64();
        self.last = Instant::now();
        match self.times.iter_mut().find(|x| x.0 == name) {
            Some(x) => x.1 += e,
            None => self.times.push((name, e)),
        }
    }
}

fn relaxation(a: impl Rows, steps: usize) -> (Vec<f64>, f64) {
    let invert = |d: f64| if d > 0.0 { 1.0 / d } else { 0.0 };
    let dinv: Vec<f64> = a.diagonal().into_iter().map(invert).collect();
    let lmax = smoother::lambda_max_dinv_a(a, &dinv, steps);
    (dinv, lmax)
}

/// Dof blocks and near-nullspace of a level, `k` values per dof.
struct Modes {
    blocks: DofBlocks,
    b: Vec<f64>,
    k: usize,
}

/// What [`coarsen`] adds to the hierarchy.
struct Coarsened {
    p: CompactMat,
    r: CompactMat,
    dinv: Vec<f64>,
    lmax: f64,
    coarse: CompactMat<f64>,
    modes: Modes,
}

/// Prolongator and next coarser matrix. `None` if `a` is the coarsest level. Whatever only
/// the setup needs is freed as early as possible.
fn coarsen(
    a: impl Rows,
    modes: &Modes,
    opts: &AmgOptions,
    info: &mut Vec<LevelInfo>,
    laps: &mut Laps,
) -> Option<Coarsened> {
    let blocks = &modes.blocks;
    info.push(LevelInfo {
        rows: a.nrows(),
        nnz: a.nnz(),
        nodes: blocks.nnodes(),
    });
    if a.nrows() <= opts.max_coarse || info.len() >= opts.max_levels {
        return None;
    }
    let (aggregates, count) = {
        let (ptr, idx, w) = aggregate::strength_graph(a, blocks, opts.strength_threshold);
        laps.lap("strength graph");
        aggregate::standard_aggregation(&ptr, &idx, &w)
    };
    laps.lap("aggregation");
    let (tentative, b, coarse_blocks) =
        aggregate::tentative_prolongator(blocks, &aggregates, count, &modes.b, modes.k);
    drop(aggregates);
    if tentative.ncols == 0 || tentative.ncols as f64 > 0.85 * a.nrows() as f64 {
        return None; // coarsening stalled
    }
    let p = CompactMat::from_rows(tentative.view(), blocks);
    drop(tentative);
    laps.lap("tentative prolongator");
    let (dinv, lmax) = relaxation(a, opts.eig_steps);
    laps.lap("diagonal + λmax");
    let p = if opts.smooth_prolongator {
        let omega = opts.prolongator_damping / lmax;
        compact::smoothed_prolongator(a, &p, omega, &dinv, blocks)
    } else {
        p
    };
    laps.lap("prolongator smoothing");
    let r = compact::transpose(&p, blocks, &coarse_blocks);
    laps.lap("Pᵀ");
    let coarse = compact::galerkin(a, &p, &r, blocks, &coarse_blocks, &mut |name| {
        laps.lap(name)
    });
    Some(Coarsened {
        p,
        r,
        dinv,
        lmax,
        coarse,
        modes: Modes {
            blocks: coarse_blocks,
            b,
            k: modes.k,
        },
    })
}

enum Coarse {
    Direct(DenseLdl),
    Relax { dinv: Vec<f64>, lmax: f64 },
}

/// Settings of the relaxation used when the coarsest level is too large to factorise.
pub const COARSE_RELAX: (Smoother, usize) = (
    Smoother::Chebyshev {
        degree: 8,
        ratio: 100.0,
    },
    4,
);

/// One level of a built hierarchy, as seen by [`Amg::hierarchy`].
pub struct HierarchyLevel<'s> {
    pub a: &'s LevelMat<'s>,
    pub p: &'s CompactMat,
    /// `Pᵀ`
    pub r: &'s CompactMat,
    pub dinv: &'s [f64],
    /// Estimate of λ_max(D⁻¹A)
    pub lmax: f64,
}

/// Coarsest-level solver of a built hierarchy.
pub enum CoarseSolve<'s> {
    /// Dense pseudo-inverse (row-major `n × n`), applied as a matrix–vector product.
    Inverse(Vec<f64>),
    /// [`COARSE_RELAX`] sweeps on the coarsest matrix.
    Relax { dinv: &'s [f64], lmax: f64 },
}

/// Read-only view of a built hierarchy, e.g. for uploading it to a GPU.
pub struct Hierarchy<'s> {
    pub levels: Vec<HierarchyLevel<'s>>,
    pub coarse: &'s LevelMat<'s>,
    pub options: &'s AmgOptions,
}

/// Size of one level of the hierarchy.
#[derive(Clone, Debug)]
pub struct LevelInfo {
    pub rows: usize,
    pub nnz: usize,
    pub nodes: usize,
}

pub struct Amg<'a> {
    levels: Vec<Level<'a>>,
    coarse_a: LevelMat<'a>,
    coarse: Coarse,
    opts: AmgOptions,
    info: Vec<LevelInfo>,
    timings: Vec<(&'static str, f64)>,
    setup_seconds: f64,
    // work vectors per level (index L = coarsest)
    x: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
    r: Vec<Vec<f64>>,
    d: Vec<Vec<f64>>,
}

impl<'a> Amg<'a> {
    /// Hierarchy for the stiffness of `data`'s model, with the near-nullspace
    /// chosen from the problem: rigid body modes when `ndof_per_node == dim`
    /// (2-D/3-D elasticity) and with six dofs per node in 3-D (shells), otherwise one constant per dof component.
    ///
    /// Works on the full dof numbering as produced by
    /// [`apply_dirichlet`](crate::solver::apply_dirichlet): constrained rows,
    /// which only have their unit diagonal left, are detected and kept out of
    /// coarsening.
    pub fn for_model(k: &'a CsrMatrix, data: &GlobalData, opts: &AmgOptions) -> Result<Self> {
        let ns = Self::near_nullspace(data);
        let blocks = DofBlocks::uniform(data.num_dofs(), data.ndof_per_node);
        Self::new(k, &blocks, &ns, opts)
    }

    /// The near-nullspace that [`for_model`](Self::for_model) chooses.
    pub fn near_nullspace(data: &GlobalData) -> NearNullspace {
        let ndof = data.ndof_per_node;
        if ndof == data.dim && (ndof == 2 || ndof == 3) {
            NearNullspace::rigid_body_modes(&data.coords().data, data.dim)
        } else if ndof == 6 && data.dim == 3 {
            NearNullspace::shell_rigid_body_modes(&data.coords().data)
        } else {
            NearNullspace::constant(data.num_dofs(), ndof)
        }
    }

    /// Hierarchy for the SPD matrix `a`. `blocks` groups dofs into mesh nodes;
    /// `ns` is the near-nullspace on the same dofs.
    pub fn new(
        a: impl Into<CsrRef<'a>>,
        blocks: &DofBlocks,
        ns: &NearNullspace,
        opts: &AmgOptions,
    ) -> Result<Self> {
        let a: CsrRef<'a> = a.into();
        let t0 = Instant::now();
        let n = a.nrows;
        let err = |m: String| Err(Error::Solver(format!("AMG: {m}")));
        if a.ncols != n {
            return err(format!("matrix is {}×{}, must be square", a.nrows, a.ncols));
        }
        if blocks.ndofs() != n {
            return err(format!(
                "dof blocks cover {} dofs, matrix has {n}",
                blocks.ndofs()
            ));
        }
        if ns.ndofs() != n {
            return err(format!(
                "near-nullspace has {} rows, matrix has {n}",
                ns.ndofs()
            ));
        }

        // Zero the near-nullspace on decoupled rows (only a diagonal entry left).
        let k = ns.k;
        let mut bns = ns.data.clone();
        let decoupled: Vec<bool> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (c, v) = a.row(i);
                c.iter().zip(v).all(|(&j, &x)| j as usize == i || x == 0.0)
            })
            .collect();
        for i in (0..n).filter(|&i| decoupled[i]) {
            bns[i * k..(i + 1) * k].fill(0.0);
        }

        let diagonal = a.diagonal();
        let bad = |d: &f64| d.is_nan() || *d <= 0.0;
        if let Some(row) = diagonal.iter().position(bad) {
            let d = diagonal[row];
            return err(format!("matrix is not SPD: diagonal[{row}] = {d:e}"));
        }
        drop((diagonal, decoupled));

        let mut laps = Laps {
            times: Vec::new(),
            last: Instant::now(),
        };
        let mut levels: Vec<Level<'a>> = Vec::new();
        let mut info = Vec::new();
        let mut modes = Modes {
            blocks: blocks.clone(),
            b: bns,
            k,
        };
        // the coarsest matrix so far, in f64 until the next one is there
        let mut last: Option<CompactMat<f64>> = None;
        loop {
            let next = match &last {
                None => coarsen(a, &modes, opts, &mut info, &mut laps),
                Some(a) => coarsen(a, &modes, opts, &mut info, &mut laps),
            };
            let Some(next) = next else { break };
            let a = match last.replace(next.coarse) {
                None => LevelMat::Fine(a),
                Some(a) => LevelMat::Coarse(a.rounded()),
            };
            levels.push(Level {
                a,
                p: next.p,
                r: next.r,
                dinv: next.dinv,
                lmax: next.lmax,
            });
            modes = next.modes;
        }

        // Coarsest level, factorised from the values in f64.
        let nc = info[levels.len()].rows;
        let factor = (nc <= opts.max_direct).then(|| {
            let dense = (last.as_ref()).map_or_else(|| a.to_dense(), |a| a.to_dense());
            let mut f = DenseLdl::new(dense, nc);
            if opts.indefinite {
                f.make_definite();
            }
            f
        });
        let coarse_a = last.map_or(LevelMat::Fine(a), |a| LevelMat::Coarse(a.rounded()));
        let coarse = match factor {
            Some(f) => Coarse::Direct(f),
            None => {
                let (dinv, lmax) = coarse_a.relaxation(opts.eig_steps);
                Coarse::Relax { dinv, lmax }
            }
        };
        laps.lap("coarse solver");

        let mk = || info.iter().map(|l| vec![0.0; l.rows]).collect::<Vec<_>>();
        Ok(Amg {
            levels,
            coarse_a,
            coarse,
            opts: opts.clone(),
            timings: laps.times,
            setup_seconds: t0.elapsed().as_secs_f64(),
            x: mk(),
            b: mk(),
            r: mk(),
            d: mk(),
            info,
        })
    }

    /// Read-only view of the levels, for uploading the hierarchy to a device.
    pub fn hierarchy(&self) -> Hierarchy<'_> {
        Hierarchy {
            levels: self
                .levels
                .iter()
                .map(|l| HierarchyLevel {
                    a: &l.a,
                    p: &l.p,
                    r: &l.r,
                    dinv: &l.dinv,
                    lmax: l.lmax,
                })
                .collect(),
            coarse: &self.coarse_a,
            options: &self.opts,
        }
    }

    /// The coarsest-level solver: a dense pseudo-inverse (computed here, so
    /// call it once) or relaxation settings.
    pub fn coarse_solve(&self) -> CoarseSolve<'_> {
        match &self.coarse {
            Coarse::Direct(f) => CoarseSolve::Inverse(f.inverse()),
            Coarse::Relax { dinv, lmax } => CoarseSolve::Relax { dinv, lmax: *lmax },
        }
    }

    pub fn num_levels(&self) -> usize {
        self.info.len()
    }
    pub fn levels(&self) -> &[LevelInfo] {
        &self.info
    }
    pub fn setup_seconds(&self) -> f64 {
        self.setup_seconds
    }
    /// Σ nnz(A_l) / nnz(A_0)
    pub fn operator_complexity(&self) -> f64 {
        self.info.iter().map(|l| l.nnz).sum::<usize>() as f64 / self.info[0].nnz.max(1) as f64
    }
    /// Σ rows(A_l) / rows(A_0)
    pub fn grid_complexity(&self) -> f64 {
        self.info.iter().map(|l| l.rows).sum::<usize>() as f64 / self.info[0].rows.max(1) as f64
    }

    /// Host memory of the hierarchy, one line per level. The borrowed fine
    /// matrix is not included.
    pub fn memory_report(&self) -> MemoryReport {
        let mut rep = MemoryReport::new("SA-AMG hierarchy");
        for (l, lev) in self.levels.iter().enumerate() {
            let p = &lev.p;
            if let LevelMat::Coarse(a) = &lev.a {
                rep.add(
                    format!("A{l}"),
                    MemSpace::Host,
                    a.memory_bytes(),
                    format!("{}×{}, nnz {}, f32", a.nrows(), a.ncols(), a.nnz()),
                );
            }
            rep.add(
                format!("P{l}, R{l} = P{l}ᵀ"),
                MemSpace::Host,
                lev.p.memory_bytes() + lev.r.memory_bytes(),
                format!("{}×{}, nnz {} (×2), f32", p.nrows(), p.ncols(), p.nnz()),
            );
            rep.add(
                format!("D{l}⁻¹"),
                MemSpace::Host,
                lev.dinv.capacity() * 8,
                format!("f64 × {}", lev.dinv.len()),
            );
        }
        let lc = self.levels.len();
        if let LevelMat::Coarse(a) = &self.coarse_a {
            rep.add(
                format!("A{lc}"),
                MemSpace::Host,
                a.memory_bytes(),
                format!("{}×{}, nnz {}, f32", a.nrows(), a.ncols(), a.nnz()),
            );
        }
        match &self.coarse {
            Coarse::Direct(f) => {
                let n = self.info[lc].rows;
                rep.add(
                    format!("A{lc} LDLᵀ"),
                    MemSpace::Host,
                    f.memory_bytes(),
                    format!("dense {n}×{n}"),
                )
            }
            Coarse::Relax { dinv, .. } => rep.add(
                format!("D{lc}⁻¹"),
                MemSpace::Host,
                dinv.capacity() * 8,
                format!("f64 × {}", dinv.len()),
            ),
        }
        let work: usize = [&self.x, &self.b, &self.r, &self.d]
            .iter()
            .map(|v| v.iter().map(|x| x.capacity() * 8).sum::<usize>())
            .sum();
        rep.add(
            "V-cycle work vectors",
            MemSpace::Host,
            work,
            "f64: x, b, r, d per level",
        );
        rep
    }

    pub fn memory_bytes(&self) -> usize {
        self.memory_report().total(MemSpace::Host)
    }

    /// One symmetric V-cycle with zero initial guess: `z = M⁻¹ rhs`.
    pub fn vcycle(&mut self, rhs: &[f64], z: &mut [f64]) {
        let nl = self.levels.len();
        let o = &self.opts;
        self.b[0].copy_from_slice(rhs);
        for l in 0..nl {
            let lev = &self.levels[l];
            lev.a.smooth(
                (o.smoother, o.pre_sweeps),
                &lev.dinv,
                lev.lmax,
                &self.b[l],
                &mut self.x[l],
                &mut self.r[l],
                &mut self.d[l],
                true,
            );
            lev.a.residual(&self.b[l], &self.x[l], &mut self.r[l]);
            let (_, bn) = self.b.split_at_mut(l + 1);
            (&lev.r).spmv(&self.r[l], &mut bn[0]);
        }
        match &self.coarse {
            Coarse::Direct(f) => f.solve(&self.b[nl], &mut self.x[nl]),
            Coarse::Relax { dinv, lmax } => self.coarse_a.smooth(
                COARSE_RELAX,
                dinv,
                *lmax,
                &self.b[nl],
                &mut self.x[nl],
                &mut self.r[nl],
                &mut self.d[nl],
                true,
            ),
        }
        for l in (0..nl).rev() {
            let lev = &self.levels[l];
            let (xl, xn) = self.x.split_at_mut(l + 1);
            (&lev.p).spmv_add(&xn[0], &mut xl[l]);
            lev.a.smooth(
                (o.smoother, o.post_sweeps),
                &lev.dinv,
                lev.lmax,
                &self.b[l],
                &mut xl[l],
                &mut self.r[l],
                &mut self.d[l],
                false,
            );
        }
        z.copy_from_slice(&self.x[0]);
    }

    /// Level table, complexities and setup-time breakdown.
    pub fn report(&self) -> String {
        let mut s = format!(
            "SA-AMG: {} levels, operator complexity {:.3}, grid complexity {:.3}, setup {:.3} s, {:.1} MiB\n",
            self.num_levels(),
            self.operator_complexity(),
            self.grid_complexity(),
            self.setup_seconds,
            self.memory_bytes() as f64 / (1 << 20) as f64
        );
        s += "  level       rows      nodes          nnz   nnz/row\n";
        for (i, l) in self.info.iter().enumerate() {
            s += &format!(
                "  {:>5} {:>10} {:>10} {:>12} {:>9.1}\n",
                i,
                l.rows,
                l.nodes,
                l.nnz,
                l.nnz as f64 / l.rows.max(1) as f64
            );
        }
        s += "  setup:";
        for (n, t) in &self.timings {
            s += &format!(" {n} {t:.3} s;");
        }
        let coarse = match &self.coarse {
            Coarse::Direct(f) if f.dropped > 0 => {
                format!("dense LDLᵀ ({} singular pivots dropped)", f.dropped)
            }
            Coarse::Direct(_) if self.opts.indefinite => "dense L|D|Lᵀ".into(),
            Coarse::Direct(_) => "dense LDLᵀ".into(),
            Coarse::Relax { .. } => "Chebyshev relaxation (coarsest level above max_direct)".into(),
        };
        s += &format!(
            "\n  smoother {:?}, coarse solve: {coarse}\n",
            self.opts.smoother
        );
        s
    }
}

impl Preconditioner for Amg<'_> {
    fn apply(&mut self, r: &[f64], z: &mut [f64]) {
        self.vcycle(r, z);
    }
}
