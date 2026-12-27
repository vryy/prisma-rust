//! Sparse direct solver `K = L D Lᵀ` for symmetric matrices, definite or not.
//!
//! Conjugate gradients stop where a structure gets unstable, because `K` is not
//! positive definite there. This factorisation does not mind, and the signs of `D`
//! tell how many negative eigenvalues `K` has ([`SparseLdl::negative`]).
//!
//! The matrix is stored by its envelope in reverse Cuthill-McKee order: `n b` numbers
//! and about `n b²` operations, where `b` is the mean width of the envelope. That is
//! small for slender bodies and thin panels, and too much for large compact ones.
//!
//! There is no pivoting. It is needed only if a leading part of the reordered matrix
//! is almost singular, so check the residual of a solution, as
//! [`SparseLdl::solve_refined`] does.

use crate::amg::sparse::{axpy, dot};
use crate::error::{Error, Result};
use crate::ilu::reverse_cuthill_mckee;
use crate::memory::vec_bytes;
use crate::sparsity::CsrMatrix;
use rayon::prelude::*;

/// Rows factorised together. Those before them are used in parallel.
const PANEL: usize = 48;
/// Smallest pivot, relative to the diagonal of `K`.
const TINY: f64 = 1e-14;

/// The factors; see the [module docs](self).
pub struct SparseLdl {
    /// Row of `K` at each position of the elimination order.
    order: Vec<u32>,
    /// First column in the envelope of each row. Row `i` of `L` without the diagonal
    /// is `l[ptr[i]..ptr[i + 1]]`, up to column `i - 1`.
    first: Vec<usize>,
    ptr: Vec<usize>,
    l: Vec<f64>,
    d: Vec<f64>,
}

/// `a·b` in the order of the elements, eight at a time. Sequential.
fn inner(a: &[f64], b: &[f64]) -> f64 {
    let (x, y) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest = x.remainder().iter().zip(y.remainder());
    let rest: f64 = rest.map(|(a, b)| a * b).sum();
    let mut sum = [0.0; 8];
    for (x, y) in x.zip(y) {
        for i in 0..8 {
            sum[i] += x[i] * y[i];
        }
    }
    sum.iter().sum::<f64>() + rest
}

impl SparseLdl {
    /// Factorise `k`, of which only one triangle is used. `block` dofs in a row belong
    /// to one node and stay together; 1 is always possible.
    pub fn new(k: &CsrMatrix, block: usize) -> Result<Self> {
        let (n, p) = (k.nrows(), &k.pattern);
        assert_eq!(n % block, 0, "rows are not a multiple of the block size");
        if !k.values.iter().all(|v| v.is_finite()) {
            return Err(Error::Solver("LDL: K is not finite".into()));
        }
        // Entries that are zero, as left by `apply_dirichlet`, are not in the envelope.
        let row = |i: usize| {
            (p.row_ptr[i] as usize..p.row_ptr[i + 1] as usize)
                .filter(|&s| k.values[s] != 0.0)
                .map(|s| (p.col_idx[s] as usize, k.values[s]))
        };
        let neighbours = |i: usize| -> Vec<u32> {
            let mut nodes: Vec<u32> = (i * block..(i + 1) * block)
                .flat_map(|r| row(r).map(|(c, _)| (c / block) as u32))
                .collect();
            nodes.sort_unstable();
            nodes.dedup();
            nodes
        };
        let nodes = reverse_cuthill_mckee(n / block, &neighbours);
        let order: Vec<u32> = (nodes.iter())
            .flat_map(|&i| (0..block as u32).map(move |c| i * block as u32 + c))
            .collect();
        let mut position = vec![0; n];
        for (i, &r) in order.iter().enumerate() {
            position[r as usize] = i;
        }
        let first: Vec<usize> = (0..n)
            .map(|i| {
                let columns = row(order[i] as usize).map(|(c, _)| position[c]);
                columns.min().unwrap_or(i).min(i)
            })
            .collect();
        let mut ptr = vec![0; n + 1];
        for i in 0..n {
            ptr[i + 1] = ptr[i] + i - first[i];
        }
        let mut l: Vec<f64> = Vec::new();
        l.try_reserve_exact(ptr[n]).map_err(|_| {
            let gib = ptr[n] as f64 * 8.0 / f64::from(1 << 30);
            Error::Solver(format!("LDL: no memory for the factors, {gib:.1} GiB"))
        })?;
        l.resize(ptr[n], 0.0);
        let mut d = vec![0.0; n];
        for i in 0..n {
            for (c, v) in row(order[i] as usize) {
                let j = position[c];
                if j < i {
                    l[ptr[i] + j - first[i]] = v;
                } else if j == i {
                    d[i] = v;
                }
            }
        }
        let mut s = Self {
            order,
            first,
            ptr,
            l,
            d,
        };
        s.factorise()?;
        Ok(s)
    }

    fn factorise(&mut self) -> Result<()> {
        let n = self.d.len();
        let (first, ptr) = (&self.first, &self.ptr);
        let largest = self.d.iter().fold(0.0, |m: f64, d| m.max(d.abs()));
        // Entries `from..to` of row i of `L D`, given those before. `done` are the
        // finished rows, of `L`.
        let eliminate = |i: usize, row: &mut [f64], done: &[f64], from: usize, to: usize| {
            for j in from.max(first[i])..to {
                let start = first[i].max(first[j]);
                if start < j {
                    let a = &row[start - first[i]..j - first[i]];
                    let b = &done[ptr[j] + start - first[j]..ptr[j + 1]];
                    let sum = inner(a, b);
                    row[j - first[i]] -= sum;
                }
            }
        };
        for start in (0..n).step_by(PANEL) {
            let end = (start + PANEL).min(n);
            let (done, rest) = self.l.split_at_mut(ptr[start]);
            let mut rest = &mut rest[..ptr[end] - ptr[start]];
            let mut rows = Vec::with_capacity(end - start);
            for i in start..end {
                let (row, tail) = rest.split_at_mut(ptr[i + 1] - ptr[i]);
                rows.push((i, row));
                rest = tail;
            }
            let done = &*done;
            (rows.into_par_iter()).for_each(|(i, row)| eliminate(i, row, done, 0, start));
            for i in start..end {
                let (done, rest) = self.l.split_at_mut(ptr[i]);
                let row = &mut rest[..ptr[i + 1] - ptr[i]];
                eliminate(i, row, done, start, i);
                let mut d = self.d[i];
                let smallest = TINY * if d != 0.0 { d.abs() } else { largest };
                for (l, dj) in row.iter_mut().zip(&self.d[first[i]..i]) {
                    let ld = *l;
                    *l /= dj;
                    d -= ld * *l;
                }
                if !d.is_finite() {
                    return Err(Error::Solver("LDL: overflow, K needs pivoting".into()));
                }
                // K is singular to round-off. The solution then is a large multiple of
                // the vector that K maps to zero, which is what a limit point needs.
                if d.abs() < smallest {
                    d = smallest;
                }
                self.d[i] = d;
            }
        }
        Ok(())
    }

    /// Number of negative eigenvalues of `K`. For a structure under dead loads, the
    /// independent ways in which it can lose energy: 0 if it is stable.
    pub fn negative(&self) -> usize {
        self.d.iter().filter(|&&d| d < 0.0).count()
    }
    /// Host memory of the factors and the elimination order, in bytes.
    pub fn memory_bytes(&self) -> usize {
        let order = vec_bytes(&self.order) + vec_bytes(&self.first) + vec_bytes(&self.ptr);
        vec_bytes(&self.l) + vec_bytes(&self.d) + order
    }
    /// Numbers stored in the factors.
    pub fn nnz(&self) -> usize {
        self.l.len() + self.d.len()
    }

    /// `x = K⁻¹ b`
    pub fn solve(&self, b: &[f64], x: &mut [f64]) {
        let mut y: Vec<f64> = self.order.iter().map(|&i| b[i as usize]).collect();
        let row = |i: usize| &self.l[self.ptr[i]..self.ptr[i + 1]];
        for i in 0..y.len() {
            y[i] -= inner(row(i), &y[self.first[i]..i]);
        }
        y.iter_mut().zip(&self.d).for_each(|(y, d)| *y /= d);
        for i in (0..y.len()).rev() {
            let yi = y[i];
            let above = &mut y[self.first[i]..i];
            above.iter_mut().zip(row(i)).for_each(|(y, l)| *y -= yi * l);
        }
        for (&i, y) in self.order.iter().zip(&y) {
            x[i as usize] = *y;
        }
    }

    /// The same with iterative refinement. `k` is the matrix that was factorised.
    /// Fails if the solution is wrong, because `k` is not symmetric or needs pivoting.
    pub fn solve_refined(&self, k: &CsrMatrix, b: &[f64], x: &mut [f64]) -> Result<()> {
        const MAX_STEPS: usize = 10;
        let norm = |v: &[f64]| dot(v, v).sqrt();
        let largest = k.values.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        let (mut r, mut dx) = (b.to_vec(), vec![0.0; b.len()]);
        let mut last = f64::INFINITY;
        x.fill(0.0);
        for step in 0..=MAX_STEPS {
            self.solve(&r, &mut dx);
            axpy(1.0, &dx, x);
            k.spmv(x, &mut r);
            r.iter_mut().zip(b).for_each(|(r, b)| *r = b - *r);
            let error = norm(&r);
            // at least one step; then until round-off stops it
            if step > 0 && (error <= 1e-12 * norm(b) || error > 0.5 * last) {
                last = error.min(last);
                break;
            }
            last = error;
        }
        // near a limit point x is large, and so is the round-off in K x
        let error = last / (norm(b) + largest * norm(x));
        if error <= 1e-10 {
            Ok(())
        } else {
            Err(Error::Solver(format!(
                "LDL: relative residual {error:.1e}, K is not symmetric or needs pivoting"
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::GlobalData;
    use crate::elements::Shape;
    use crate::sparsity::CsrPattern;

    /// Vector Laplacian on a grid, minus `shift` on the diagonal.
    fn matrix(n: [usize; 3], shift: f64) -> CsrMatrix {
        let (coords, conn) = crate::mesh_gen::box_mesh(Shape::H8, n, [1.0; 3]);
        let mut data = GlobalData::new(3, 2, coords).unwrap();
        data.add_block("mesh", 8, &conn, &[]).unwrap();
        let mut k = CsrMatrix::zeros(CsrPattern::from_mesh(&data));
        for i in 0..k.nrows() {
            let row = k.pattern.row_ptr[i] as usize..k.pattern.row_ptr[i + 1] as usize;
            let same = |s: &usize| k.pattern.col_idx[*s] as usize % 2 == i % 2;
            let neighbours = row.clone().filter(same).count() - 1;
            for s in row {
                let j = k.pattern.col_idx[s] as usize;
                k.values[s] = match (i == j, i % 2 == j % 2) {
                    (true, _) => neighbours as f64 + 0.01 * (1 + i % 2) as f64 - shift,
                    (_, true) => -1.0,
                    _ => 0.0,
                };
            }
        }
        k
    }

    #[test]
    fn solves_definite_and_indefinite_systems() {
        for shift in [0.0, 1.0, 5.0] {
            let k = matrix([9, 4, 3], shift);
            let f = SparseLdl::new(&k, 2).unwrap();
            let exact: Vec<f64> = (0..k.nrows()).map(|i| (i as f64).sin()).collect();
            let mut b = vec![0.0; exact.len()];
            k.spmv(&exact, &mut b);
            let mut x = vec![0.0; b.len()];
            f.solve_refined(&k, &b, &mut x).unwrap();
            let e = (x.iter().zip(&exact)).fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
            assert!(e < 1e-10, "{shift}: {e:e}");
            assert_eq!(f.negative() > 0, shift > 0.0);
        }
    }

    /// Constant vectors have the smallest eigenvalues, 0.01 and 0.02.
    #[test]
    fn counts_negative_eigenvalues() {
        for (shift, count) in [(0.0, 0), (0.015, 1), (0.025, 2)] {
            for block in [1, 2] {
                let f = SparseLdl::new(&matrix([4, 3, 2], shift), block).unwrap();
                assert_eq!(f.negative(), count, "{shift}");
            }
        }
    }

    #[test]
    fn same_bits_for_any_number_of_threads() {
        let k = matrix([12, 6, 5], 1.0);
        let run = |threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
            let f = pool.build().unwrap().install(|| SparseLdl::new(&k, 2));
            f.unwrap().l
        };
        assert!(run(1) == run(3));
    }

    #[test]
    fn rejects_unsymmetric_and_invalid_matrices() {
        let mut k = matrix([3, 3, 3], 0.0);
        let s = k.pattern.find(0, 2).unwrap();
        k.values[s] = 3.0;
        let b = vec![1.0; k.nrows()];
        let mut x = b.clone();
        let f = SparseLdl::new(&k, 2).unwrap();
        assert!(f.solve_refined(&k, &b, &mut x).is_err());
        assert!(k.symmetrize() > 0.01);
        let f = SparseLdl::new(&k, 2).unwrap();
        f.solve_refined(&k, &b, &mut x).unwrap();
        k.values[s] = f64::NAN;
        assert!(SparseLdl::new(&k, 2).is_err());
    }
}
