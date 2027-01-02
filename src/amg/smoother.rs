//! Smoothers. All are symmetric, so the V-cycle is a valid PCG preconditioner.

use super::sparse::{Rows, dot};
use crate::error::Result;
use rayon::prelude::*;

/// Relaxation used on every level except the coarsest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Smoother {
    /// Damped Jacobi, ω = 4/(3 λ_max(D⁻¹A)). Fully parallel.
    Jacobi,
    /// Chebyshev polynomial in D⁻¹A on [λ_max/ratio, 1.1·λ_max]. Fully parallel,
    /// GPU-friendly, usually the best choice for elasticity. `degree` SpMVs per sweep.
    Chebyshev { degree: usize, ratio: f64 },
    /// Symmetric Gauss–Seidel (forward + backward sweep). Sequential.
    SymGaussSeidel,
}

impl Default for Smoother {
    fn default() -> Self {
        Smoother::Chebyshev {
            degree: 2,
            ratio: 30.0,
        }
    }
}

/// Apply `sweeps` sweeps of the smoother to A x = b. `r` and `d` are scratch.
/// If `x_is_zero`, the first residual evaluation is skipped.
#[allow(clippy::too_many_arguments)]
pub fn smooth(
    kind: Smoother,
    sweeps: usize,
    a: impl Rows,
    dinv: &[f64],
    lmax: f64,
    b: &[f64],
    x: &mut [f64],
    r: &mut [f64],
    d: &mut [f64],
    mut x_is_zero: bool,
) {
    for _ in 0..sweeps {
        match kind {
            Smoother::Jacobi => {
                let w = 4.0 / (3.0 * lmax);
                if x_is_zero {
                    x.par_iter_mut()
                        .zip(b)
                        .zip(dinv)
                        .for_each(|((x, b), di)| *x = w * di * b);
                } else {
                    a.residual(b, x, r);
                    x.par_iter_mut()
                        .zip(&*r)
                        .zip(dinv)
                        .for_each(|((x, r), di)| *x += w * di * r);
                }
            }
            Smoother::Chebyshev { degree, ratio } => {
                chebyshev(a, dinv, lmax, ratio, degree, b, x, r, d, x_is_zero)
            }
            Smoother::SymGaussSeidel => {
                if x_is_zero {
                    x.iter_mut().for_each(|v| *v = 0.0);
                }
                gs_sweep(a, dinv, b, x, 0..a.nrows());
                gs_sweep(a, dinv, b, x, (0..a.nrows()).rev());
            }
        }
        x_is_zero = false;
    }
}

fn gs_sweep(
    a: impl Rows,
    dinv: &[f64],
    b: &[f64],
    x: &mut [f64],
    order: impl Iterator<Item = usize>,
) {
    for i in order {
        let (c, v) = a.row(i);
        let mut s = b[i];
        for k in 0..c.len() {
            s -= v[k].into() * x[c[k] as usize];
        }
        x[i] += s * dinv[i];
    }
}

/// Jacobi-preconditioned Chebyshev iteration (as in Ifpack2 / hypre).
#[allow(clippy::too_many_arguments)]
fn chebyshev(
    a: impl Rows,
    dinv: &[f64],
    lmax_est: f64,
    ratio: f64,
    degree: usize,
    b: &[f64],
    x: &mut [f64],
    r: &mut [f64],
    d: &mut [f64],
    x_is_zero: bool,
) {
    let (inv_theta, steps) = chebyshev_coefficients(lmax_est, ratio, degree);
    if x_is_zero {
        r.copy_from_slice(b);
    } else {
        a.residual(b, x, r);
    }
    d.par_iter_mut()
        .zip(&*r)
        .zip(dinv)
        .for_each(|((d, r), di)| *d = di * r * inv_theta);
    x.par_iter_mut()
        .zip(&*d)
        .for_each(|(x, d)| *x = if x_is_zero { *d } else { *x + d });
    for &(c1, c2) in &steps {
        a.residual(b, x, r);
        d.par_iter_mut()
            .zip(x.par_iter_mut())
            .zip(&*r)
            .zip(dinv)
            .for_each(|(((d, x), r), di)| {
                *d = c1 * *d + c2 * di * r;
                *x += *d;
            });
    }
}

/// Coefficients of the Jacobi-Chebyshev smoother on `[λ/ratio, 1.1·λ]`:
/// the first step is `d = D⁻¹r / θ` (returned as `1/θ`), then for each further
/// step `d = c1·d + c2·D⁻¹r` with the returned `(c1, c2)` pairs. Shared by the
/// host and GPU V-cycles.
pub fn chebyshev_coefficients(lmax_est: f64, ratio: f64, degree: usize) -> (f64, Vec<(f64, f64)>) {
    let lmax = 1.1 * lmax_est;
    let lmin = lmax_est / ratio;
    let theta = 0.5 * (lmax + lmin);
    let delta = 0.5 * (lmax - lmin);
    let sigma = theta / delta;
    let mut rho = 1.0 / sigma;
    let mut steps = Vec::new();
    for _ in 1..degree.max(1) {
        let rho_new = 1.0 / (2.0 * sigma - rho);
        steps.push((rho_new * rho, 2.0 * rho_new / delta));
        rho = rho_new;
    }
    (1.0 / theta, steps)
}

/// Largest eigenvalue of D⁻¹A (A SPD), by Lanczos on D^{-1/2} A D^{-1/2}.
/// `steps` Lanczos steps; the Ritz value is a lower bound, callers add a margin.
pub fn lambda_max_dinv_a(a: impl Rows, dinv: &[f64], steps: usize) -> f64 {
    let product = |x: &[f64], y: &mut [f64]| {
        a.spmv(x, y);
        Ok(())
    };
    lambda_max_of(product, dinv, steps).expect("the product cannot fail")
}

/// As [`lambda_max_dinv_a`], with `product(x, y)` for `y = A x`.
pub fn lambda_max_of(
    mut product: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
    dinv: &[f64],
    steps: usize,
) -> Result<f64> {
    let n = dinv.len();
    if n == 0 {
        return Ok(1.0);
    }
    let s: Vec<f64> = dinv.iter().map(|d| d.abs().sqrt()).collect();
    // Deterministic pseudo-random start vector.
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut q: Vec<f64> = (0..n)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect();
    let nq = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    q.iter_mut().for_each(|x| *x /= nq);
    let mut q_prev = vec![0.0; n];
    let mut t = vec![0.0; n];
    let mut w = vec![0.0; n];
    let (mut alpha, mut beta) = (Vec::new(), Vec::new());
    let mut b_prev = 0.0;
    for _ in 0..steps.min(n) {
        t.par_iter_mut()
            .zip(&q)
            .zip(&s)
            .for_each(|((t, q), s)| *t = q * s);
        product(&t, &mut w)?;
        w.par_iter_mut().zip(&s).for_each(|(w, s)| *w *= s);
        let al = dot(&w, &q);
        w.par_iter_mut()
            .zip(&q)
            .zip(&q_prev)
            .for_each(|((w, q), qp)| *w -= al * q + b_prev * qp);
        let be = dot(&w, &w).sqrt();
        alpha.push(al);
        if be < 1e-14 * al.abs() {
            break;
        }
        beta.push(be);
        std::mem::swap(&mut q_prev, &mut q);
        q.par_iter_mut().zip(&w).for_each(|(q, w)| *q = w / be);
        b_prev = be;
    }
    Ok(tridiag_max_eig(&alpha, &beta[..alpha.len() - 1]))
}

/// Largest eigenvalue of a symmetric tridiagonal matrix by bisection (Sturm count).
fn tridiag_max_eig(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let mut hi = f64::MIN;
    let mut lo = f64::MAX;
    for i in 0..n {
        let r = if i > 0 { b[i - 1].abs() } else { 0.0 } + if i + 1 < n { b[i].abs() } else { 0.0 };
        hi = hi.max(a[i] + r);
        lo = lo.min(a[i] - r);
    }
    let count_ge = |x: f64| {
        // number of eigenvalues < x
        let mut c = 0;
        let mut q = 1.0;
        for i in 0..n {
            let bb = if i > 0 { b[i - 1] * b[i - 1] } else { 0.0 };
            q = a[i]
                - x
                - if i > 0 {
                    bb / if q == 0.0 { 1e-300 } else { q }
                } else {
                    0.0
                };
            if q < 0.0 {
                c += 1;
            }
        }
        c
    };
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if count_ge(mid) < n {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-12 * hi.abs() {
            break;
        }
    }
    hi
}
