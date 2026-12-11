//! Host-side boundary conditions and a Jacobi-preconditioned CG solver (f64).

use crate::error::{Error, Result};
use crate::sparsity::CsrMatrix;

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

pub struct CgStats {
    pub iterations: usize,
    pub rel_residual: f64,
}

/// Solve `a x = b` (SPD) with Jacobi-preconditioned conjugate gradients.
pub fn pcg(a: &CsrMatrix, b: &[f64], x: &mut [f64], rtol: f64, max_iter: usize) -> Result<CgStats> {
    let n = a.nrows();
    let dinv: Vec<f64> = a
        .diagonal()
        .iter()
        .map(|&d| if d != 0.0 { 1.0 / d } else { 1.0 })
        .collect();
    let mut r = vec![0.0; n];
    a.spmv(x, &mut r);
    r.iter_mut().zip(b).for_each(|(ri, bi)| *ri = bi - *ri);
    let bnorm = b
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt()
        .max(f64::MIN_POSITIVE);
    let mut z: Vec<f64> = r.iter().zip(&dinv).map(|(r, d)| r * d).collect();
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    let mut ap = vec![0.0; n];
    for it in 0..max_iter {
        let rn = r.iter().map(|v| v * v).sum::<f64>().sqrt() / bnorm;
        if rn <= rtol {
            return Ok(CgStats {
                iterations: it,
                rel_residual: rn,
            });
        }
        a.spmv(&p, &mut ap);
        let alpha = rz / p.iter().zip(&ap).map(|(a, b)| a * b).sum::<f64>();
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            z[i] = r[i] * dinv[i];
        }
        let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let beta = rz_new / rz;
        rz = rz_new;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }
    Err(Error::Solver(format!(
        "PCG did not converge in {max_iter} iterations"
    )))
}
