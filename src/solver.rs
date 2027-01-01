//! Host-side boundary conditions and preconditioned CG (f64): point Jacobi
//! or smoothed-aggregation AMG ([`crate::amg`]). GMRES for systems that are not
//! symmetric positive definite.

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

/// Symmetric scaling `D K D` that makes the largest entry of every row about 1 (Ruiz), for
/// systems whose equations have different units, such as forces and volumes of water. Without it
/// a tolerance relative to the whole residual says nothing about the equations with the small
/// numbers.
pub struct Equilibration(Vec<f64>);

impl Equilibration {
    /// Scales `k` in place.
    pub fn new(k: &mut CsrMatrix) -> Self {
        const SWEEPS: usize = 8;
        let n = k.nrows();
        let mut d = vec![1.0; n];
        let p = &k.pattern;
        let row = |i: usize| p.row_ptr[i] as usize..p.row_ptr[i + 1] as usize;
        for _ in 0..SWEEPS {
            let s: Vec<f64> = (0..n)
                .map(|i| {
                    let largest = k.values[row(i)]
                        .iter()
                        .fold(0.0, |m: f64, v| m.max(v.abs()));
                    match largest > 0.0 && largest.is_finite() {
                        true => 1.0 / largest.sqrt(),
                        false => 1.0,
                    }
                })
                .collect();
            for i in 0..n {
                for e in row(i) {
                    k.values[e] *= s[i] * s[p.col_idx[e] as usize];
                }
                d[i] *= s[i];
            }
        }
        Self(d)
    }
    /// Right-hand side of the scaled system, or the solution of the original from that of the
    /// scaled one.
    pub fn apply(&self, x: &mut [f64]) {
        x.iter_mut().zip(&self.0).for_each(|(x, d)| *x *= d);
    }
}

/// Make dof `slave` equal to dof `master` for each `(slave, master)`: adds the
/// equations and columns of the slave to those of the master, which keeps `k`
/// symmetric positive definite. The slave's own row becomes `x = 0`; call
/// [`copy_tied`] after the solution. A master can be tied to another dof.
///
/// Call it before [`apply_dirichlet`]. If either dof is prescribed, both must be, to
/// the same value.
///
/// Fails if `k` has no entry where the sum belongs. That does not happen if every
/// element at the slave is also at the master, as for the rows of control points next
/// to the edge of a [`NurbsMesh`](crate::nurbs::NurbsMesh), tied inwards.
pub fn tie_dofs(k: &mut CsrMatrix, rhs: &mut [f64], ties: &[(usize, usize)]) -> Result<()> {
    let n = k.nrows();
    let masters = resolve_ties(n, ties)?;
    let p = k.pattern.clone();
    for i in 0..n {
        for s in p.row_ptr[i] as usize..p.row_ptr[i + 1] as usize {
            let j = p.col_idx[s] as usize;
            if masters[i] == i && masters[j] == j {
                continue;
            }
            let v = std::mem::take(&mut k.values[s]);
            if v != 0.0 {
                let slot = p.find(masters[i], masters[j]).ok_or_else(|| {
                    Error::Solver(format!(
                        "cannot tie dofs {i} and {j} to {} and {}: not coupled in K",
                        masters[i], masters[j]
                    ))
                })?;
                k.values[slot] += v;
            }
        }
    }
    for i in (0..n).filter(|&i| masters[i] != i) {
        rhs[masters[i]] += std::mem::take(&mut rhs[i]);
        if let Some(s) = p.find(i, i) {
            k.values[s] = 1.0;
        }
    }
    Ok(())
}

/// Set every slave of [`tie_dofs`] to the value of its master.
pub fn copy_tied(x: &mut [f64], ties: &[(usize, usize)]) -> Result<()> {
    let masters = resolve_ties(x.len(), ties)?;
    for i in 0..x.len() {
        x[i] = x[masters[i]];
    }
    Ok(())
}

/// The dof that decides over each dof, itself if it is not tied.
pub(crate) fn resolve_ties(n: usize, ties: &[(usize, usize)]) -> Result<Vec<usize>> {
    let mut masters: Vec<usize> = (0..n).collect();
    for &(slave, master) in ties {
        if masters[slave] != slave && masters[slave] != master {
            return Err(Error::Solver(format!("dof {slave} is tied twice")));
        }
        masters[slave] = master;
    }
    for i in 0..n {
        // follow chains of ties; those in a circle end at one of its dofs
        while masters[masters[i]] != masters[i] {
            masters[i] = masters[masters[i]];
        }
    }
    Ok(masters)
}

#[derive(Clone, Copy, Debug)]
pub struct CgStats {
    pub iterations: usize,
    pub rel_residual: f64,
}

/// `z ≈ A⁻¹ r`. Must be symmetric positive definite for CG, not for GMRES.
pub trait Preconditioner {
    fn apply(&mut self, r: &[f64], z: &mut [f64]);
}

/// Point Jacobi, `z = D⁻¹ r` (zero diagonals are treated as 1).
pub struct Jacobi {
    dinv: Vec<f64>,
}

impl Jacobi {
    pub fn new<'a>(a: impl Into<CsrRef<'a>>) -> Self {
        Self::from_diagonal(&a.into().diagonal())
    }

    pub(crate) fn from_diagonal(diagonal: &[f64]) -> Self {
        let dinv = diagonal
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
    pcg_operator(b, x, r, m, rtol, max_iter, |p, ap| {
        a.spmv(p, ap);
        Ok(())
    })
}

/// PCG with a supplied initial residual and a fallible operator product.
pub(crate) fn pcg_operator(
    b: &[f64],
    x: &mut [f64],
    mut r: Vec<f64>,
    m: &mut dyn Preconditioner,
    rtol: f64,
    max_iter: usize,
    mut product: impl FnMut(&[f64], &mut [f64]) -> Result<()>,
) -> Result<CgStats> {
    let n = b.len();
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
        product(&p, &mut ap)?;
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

/// Preconditioned MINRES from the initial guess in `x`, for symmetric matrices with
/// eigenvalues of both signs, on which conjugate gradients break down. `m` must be
/// symmetric positive definite, such as [`Amg`] with [`AmgOptions::indefinite`]. Stops
/// when `‖b − A x‖ ≤ rtol·‖b‖`, or when round-off does not let it fall any more, so
/// check `rel_residual`. That happens for an almost singular matrix, where `x` is large.
/// Like [`pcg_with`], bit-identical for any number of threads. Needs eight vectors.
pub fn minres_with<'a>(
    a: impl Into<CsrRef<'a>>,
    b: &[f64],
    x: &mut [f64],
    m: &mut dyn Preconditioner,
    rtol: f64,
    max_iter: usize,
) -> Result<CgStats> {
    let a: CsrRef<'a> = a.into();
    let n = a.nrows;
    let target = rtol * dot(b, b).sqrt().max(f64::MIN_POSITIVE);
    let mut iterations = 0;
    let fail = |why: String| Err(Error::Solver(format!("MINRES {why}")));
    let mut last = f64::INFINITY;
    // The recurrence minimises the residual in the norm of `m`. The true one decides;
    // if it is still too large, start again with a smaller tolerance.
    loop {
        let mut v = vec![0.0; n];
        a.residual(b, x, &mut v);
        let true_norm = dot(&v, &v).sqrt();
        if true_norm <= target || true_norm > 0.5 * last {
            return Ok(CgStats {
                iterations,
                rel_residual: rtol * true_norm / target,
            });
        }
        if !true_norm.is_finite() {
            return fail("diverged".into());
        }
        if iterations >= max_iter {
            return fail(format!("did not converge in {max_iter} iterations"));
        }
        last = true_norm;
        let mut z = vec![0.0; n];
        m.apply(&v, &mut z);
        let mut gamma = dot(&z, &v).sqrt();
        if gamma.is_nan() || gamma == 0.0 {
            return fail("breakdown: the preconditioner is not positive definite".into());
        }
        let enough = 0.3 * gamma * target / true_norm;
        let mut v_old = vec![0.0; n];
        let (mut w, mut w_old) = (vec![0.0; n], vec![0.0; n]);
        let mut av = vec![0.0; n];
        let (mut eta, mut gamma_old) = (gamma, 1.0);
        let (mut s, mut s_old, mut c, mut c_old) = (0.0, 0.0, 1.0, 1.0);
        while eta.abs() > enough && iterations < max_iter {
            z.par_iter_mut().for_each(|z| *z /= gamma);
            a.spmv(&z, &mut av);
            iterations += 1;
            let delta = dot(&av, &z);
            // Lanczos: the next v is A z - delta / gamma v - gamma / gamma_old v_old
            let (p, q) = (delta / gamma, gamma / gamma_old);
            (v_old.par_iter_mut().zip(&v).zip(&av))
                .for_each(|((o, v), av)| *o = av - p * v - q * *o);
            std::mem::swap(&mut v, &mut v_old);
            let mut z_new = vec![0.0; n];
            m.apply(&v, &mut z_new);
            let gamma_new = dot(&z_new, &v).max(0.0).sqrt();
            // Givens rotations
            let a0 = c * delta - c_old * s * gamma;
            let a1 = a0.hypot(gamma_new);
            let a2 = s * delta + c_old * c * gamma;
            let a3 = s_old * gamma;
            if a1.is_nan() || a1 == 0.0 {
                return fail("breakdown: the matrix is singular or not finite".into());
            }
            (c_old, c) = (c, a0 / a1);
            (s_old, s) = (s, gamma_new / a1);
            (w_old.par_iter_mut().zip(&w).zip(&z))
                .for_each(|((o, w), z)| *o = (z - a3 * *o - a2 * w) / a1);
            std::mem::swap(&mut w, &mut w_old);
            axpy(c * eta, &w, x);
            eta *= -s;
            z = z_new;
            (gamma_old, gamma) = (gamma, gamma_new);
            if gamma == 0.0 {
                break; // the solution is in the space
            }
        }
    }
}

/// Basis vectors [`gmres_with`] keeps before it restarts.
pub const GMRES_RESTART: usize = 50;

/// Classical Gram-Schmidt: subtracts from `w` its projection on the orthonormal
/// `basis` and returns the coefficients. All vectors are processed together in
/// blocks of fixed size, for speed and to be independent of the threads.
fn orthogonalize(basis: &[Vec<f64>], w: &mut [f64]) -> Vec<f64> {
    const BLOCK: usize = 2048;
    let parts: Vec<Vec<f64>> = (w.par_chunks(BLOCK).enumerate())
        .map(|(i, w)| {
            let dot = |v: &Vec<f64>| v[i * BLOCK..].iter().zip(w).map(|(v, w)| v * w).sum();
            basis.iter().map(dot).collect()
        })
        .collect();
    let mut h = vec![0.0; basis.len()];
    for part in &parts {
        h.iter_mut().zip(part).for_each(|(h, p)| *h += p);
    }
    w.par_chunks_mut(BLOCK).enumerate().for_each(|(i, w)| {
        for (v, h) in basis.iter().zip(&h) {
            let v = &v[i * BLOCK..];
            w.iter_mut().zip(v).for_each(|(w, v)| *w -= h * v);
        }
    });
    h
}

/// Restarted GMRES with right preconditioning from the initial guess in `x`;
/// stops when `‖b − A x‖ ≤ rtol·‖b‖`. Neither `a` nor `m` has to be symmetric or
/// definite, but `m` must be linear. Needs up to [`GMRES_RESTART`]` + 1` vectors.
/// Like [`pcg_with`], bit-identical for any number of threads.
pub fn gmres_with<'a>(
    a: impl Into<CsrRef<'a>>,
    b: &[f64],
    x: &mut [f64],
    m: &mut dyn Preconditioner,
    rtol: f64,
    max_iter: usize,
) -> Result<CgStats> {
    let a: CsrRef<'a> = a.into();
    let n = a.nrows;
    let bnorm = dot(b, b).sqrt().max(f64::MIN_POSITIVE);
    let mut r = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut iterations = 0;
    loop {
        // the true residual decides, not its estimate
        a.residual(b, x, &mut r);
        let beta = dot(&r, &r).sqrt();
        if beta <= rtol * bnorm {
            return Ok(CgStats {
                iterations,
                rel_residual: beta / bnorm,
            });
        }
        if !beta.is_finite() {
            return Err(Error::Solver("GMRES: the residual is not finite".into()));
        }
        if iterations >= max_iter {
            return Err(Error::Solver(format!(
                "GMRES did not converge in {max_iter} iterations"
            )));
        }
        let mut basis = vec![r.iter().map(|r| r / beta).collect::<Vec<f64>>()];
        let mut h: Vec<Vec<f64>> = Vec::new(); // columns of the triangular factor
        let mut rotations: Vec<(f64, f64)> = Vec::new();
        let mut g = vec![beta];
        while h.len() < GMRES_RESTART && iterations < max_iter {
            let k = h.len();
            m.apply(&basis[k], &mut z);
            let mut w = vec![0.0; n];
            a.spmv(&z, &mut w);
            iterations += 1;
            let before = dot(&w, &w).sqrt();
            // twice, against loss of orthogonality
            let mut col = orthogonalize(&basis, &mut w);
            let again = orthogonalize(&basis, &mut w);
            col.iter_mut().zip(&again).for_each(|(c, d)| *c += d);
            let next = dot(&w, &w).sqrt();
            for (i, &(c, s)) in rotations.iter().enumerate() {
                (col[i], col[i + 1]) = (c * col[i] + s * col[i + 1], c * col[i + 1] - s * col[i]);
            }
            let d = col[k].hypot(next);
            if d.is_nan() || d <= f64::EPSILON * before {
                return Err(Error::Solver(format!(
                    "GMRES breakdown at iteration {iterations} (singular matrix or preconditioner)"
                )));
            }
            let (c, s) = (col[k] / d, next / d);
            col[k] = d;
            h.push(col);
            rotations.push((c, s));
            g.push(-s * g[k]);
            g[k] *= c;
            // a zero `next` means that the solution is in the basis
            if g[k + 1].abs() <= rtol * bnorm || next <= f64::EPSILON * before {
                break;
            }
            w.par_iter_mut().for_each(|w| *w /= next);
            basis.push(w);
        }
        let k = h.len();
        let mut y = g[..k].to_vec();
        for i in (0..k).rev() {
            y[i] /= h[i][i];
            for j in 0..i {
                y[j] -= h[i][j] * y[i];
            }
        }
        r.fill(0.0);
        for (y, v) in y.iter().zip(&basis) {
            axpy(*y, v, &mut r);
        }
        m.apply(&r, &mut z);
        axpy(1.0, &z, x);
    }
}
