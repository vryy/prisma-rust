//! Host-side boundary conditions and preconditioned CG (f64): point Jacobi
//! or smoothed-aggregation AMG ([`crate::amg`]).

use crate::amg::sparse::{axpy, dot};
use crate::amg::{Amg, AmgOptions, CsrRef};
use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::sparsity::CsrMatrix;
use rayon::prelude::*;

/// Symmetric elimination of prescribed values: modifies `k` and `rhs` so the
/// solution of `k x = rhs` satisfies `x[d] = v` for each `(d, v)`, keeping `k`
/// symmetric positive definite.
pub fn apply_dirichlet(k: &mut CsrMatrix, rhs: &mut [f64], prescribed: &[(usize, f64)]) {
    let n = k.nrows();
    let mut fixed = vec![None; n];
    for &(d, v) in prescribed {
        fixed[d] = Some(v);
    }
    let p = &k.pattern;
    for i in 0..n {
        for s in p.row_ptr[i] as usize..p.row_ptr[i + 1] as usize {
            let j = p.col_idx[s] as usize;
            match (fixed[i], fixed[j]) {
                (None, Some(vj)) => {
                    rhs[i] -= k.values[s] * vj;
                    k.values[s] = 0.0;
                }
                (Some(_), _) => k.values[s] = if i == j { 1.0 } else { 0.0 },
                (None, None) => {}
            }
        }
    }
    for (i, f) in fixed.iter().enumerate() {
        if let Some(v) = f {
            rhs[i] = *v;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CgStats {
    pub iterations: usize,
    pub rel_residual: f64,
}

/// `z ≈ A⁻¹ r`. Must be symmetric positive definite for CG.
pub trait Preconditioner {
    fn apply(&mut self, r: &[f64], z: &mut [f64]);
}

/// Point Jacobi, `z = D⁻¹ r` (zero diagonals are treated as 1).
pub struct Jacobi {
    dinv: Vec<f64>,
}

impl Jacobi {
    pub fn new<'a>(a: impl Into<CsrRef<'a>>) -> Self {
        let dinv = a
            .into()
            .diagonal()
            .iter()
            .map(|&d| if d != 0.0 { 1.0 / d } else { 1.0 })
            .collect();
        Jacobi { dinv }
    }
}

impl Preconditioner for Jacobi {
    fn apply(&mut self, r: &[f64], z: &mut [f64]) {
        z.par_iter_mut()
            .zip(r)
            .zip(&self.dinv)
            .for_each(|((z, r), d)| *z = r * d);
    }
}

/// Solve `a x = b` (SPD) with Jacobi-preconditioned conjugate gradients.
pub fn pcg(a: &CsrMatrix, b: &[f64], x: &mut [f64], rtol: f64, max_iter: usize) -> Result<CgStats> {
    pcg_with(a, b, x, &mut Jacobi::new(a), rtol, max_iter)
}

/// Solve `a x = b` (SPD) with SA-AMG-preconditioned conjugate gradients,
/// using [`Amg::for_model`] with default options. To reuse the hierarchy over
/// several right-hand sides, build the [`Amg`] once and call [`pcg_with`].
pub fn amg_pcg(
    a: &CsrMatrix,
    data: &GlobalData,
    b: &[f64],
    x: &mut [f64],
    rtol: f64,
    max_iter: usize,
) -> Result<CgStats> {
    let mut m = Amg::for_model(a, data, &AmgOptions::default())?;
    pcg_with(a, b, x, &mut m, rtol, max_iter)
}

/// Preconditioned conjugate gradients from the initial guess in `x`; stops when
/// `‖b − A x‖ ≤ rtol·‖b‖`. Kernels run in parallel; the result is
/// bit-identical for any number of threads.
pub fn pcg_with<'a>(
    a: impl Into<CsrRef<'a>>,
    b: &[f64],
    x: &mut [f64],
    m: &mut dyn Preconditioner,
    rtol: f64,
    max_iter: usize,
) -> Result<CgStats> {
    let a: CsrRef<'a> = a.into();
    let n = a.nrows;
    let mut r = vec![0.0; n];
    a.residual(b, x, &mut r);
    let bnorm = dot(b, b).sqrt().max(f64::MIN_POSITIVE);
    let mut z = vec![0.0; n];
    m.apply(&r, &mut z);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut ap = vec![0.0; n];
    for it in 0..max_iter {
        let rn = dot(&r, &r).sqrt() / bnorm;
        if rn <= rtol {
            return Ok(CgStats {
                iterations: it,
                rel_residual: rn,
            });
        }
        a.spmv(&p, &mut ap);
        let pap = dot(&p, &ap);
        if pap.is_nan() || pap <= 0.0 {
            return Err(Error::Solver(format!(
                "PCG breakdown at iteration {it}: pᵀAp = {pap:e} (matrix or preconditioner not SPD)"
            )));
        }
        let alpha = rz / pap;
        axpy(alpha, &p, x);
        axpy(-alpha, &ap, &mut r);
        m.apply(&r, &mut z);
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;
        rz = rz_new;
        p.par_iter_mut()
            .zip(&z)
            .for_each(|(p, z)| *p = z + beta * *p);
    }
    Err(Error::Solver(format!(
        "PCG did not converge in {max_iter} iterations"
    )))
}
