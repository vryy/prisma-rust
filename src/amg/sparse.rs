//! CSR kernels for the AMG hierarchy and the Krylov solver.
//!
//! [`CsrRef`] is a borrowed view with the same layout as [`CsrMatrix`]
//! (`u32` row pointers and column indices, `f64` values), so the global
//! stiffness is used in place, never copied. [`SpMat`] owns its arrays. The
//! hierarchy itself is in [`CompactMat`](super::compact::CompactMat). SpMV, SpGEMM and the vector kernels are parallelised with rayon.

use crate::sparsity::CsrMatrix;
use rayon::prelude::*;

/// Rows per rayon task for row-wise kernels that need an O(ncols) scratch
/// array: about 8 tasks per thread, so scratch set-up stays O(threads · ncols).
pub(crate) fn row_chunk(nrows: usize) -> usize {
    (nrows / (8 * rayon::current_num_threads()).max(1)).max(256)
}

/// Borrowed CSR matrix.
#[derive(Clone, Copy, Debug)]
pub struct CsrRef<'a> {
    pub nrows: usize,
    pub ncols: usize,
    pub ptr: &'a [u32],
    pub idx: &'a [u32],
    pub val: &'a [f64],
}

impl<'a> From<&'a CsrMatrix> for CsrRef<'a> {
    fn from(k: &'a CsrMatrix) -> Self {
        CsrRef {
            nrows: k.pattern.nrows,
            ncols: k.pattern.nrows,
            ptr: &k.pattern.row_ptr,
            idx: &k.pattern.col_idx,
            val: &k.values,
        }
    }
}

impl<'a> From<&'a SpMat> for CsrRef<'a> {
    fn from(m: &'a SpMat) -> Self {
        m.view()
    }
}

/// A sparse matrix by rows: [`CsrRef`] or a reference to a
/// [`CompactMat`](super::compact::CompactMat).
pub trait Rows: Copy + Sync {
    type V: Copy + Into<f64> + Sync;
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    /// First value of each row, and the number of all values
    fn ptr(&self) -> &[u32];
    /// Column indices and values of a row
    fn row(&self, i: usize) -> (&[u32], &[Self::V]);

    fn nnz(&self) -> usize {
        self.ptr()[self.nrows()] as usize
    }

    /// Diagonal (zero where not stored).
    fn diagonal(&self) -> Vec<f64> {
        (0..self.nrows())
            .into_par_iter()
            .map(|i| {
                let (c, v) = self.row(i);
                c.iter()
                    .zip(v)
                    .find(|(j, _)| **j as usize == i)
                    .map_or(0.0, |(_, &v)| v.into())
            })
            .collect()
    }

    #[inline]
    fn row_dot(&self, i: usize, x: &[f64]) -> f64 {
        let (c, v) = self.row(i);
        let mut s = 0.0;
        for k in 0..c.len() {
            s += v[k].into() * x[c[k] as usize];
        }
        s
    }

    /// `y = A x`
    fn spmv(&self, x: &[f64], y: &mut [f64]) {
        debug_assert_eq!(x.len(), self.ncols());
        y.par_iter_mut()
            .with_min_len(256)
            .enumerate()
            .for_each(|(i, yi)| *yi = self.row_dot(i, x));
    }

    /// `y += A x`
    fn spmv_add(&self, x: &[f64], y: &mut [f64]) {
        y.par_iter_mut()
            .with_min_len(256)
            .enumerate()
            .for_each(|(i, yi)| *yi += self.row_dot(i, x));
    }

    /// `r = b − A x`
    fn residual(&self, b: &[f64], x: &[f64], r: &mut [f64]) {
        r.par_iter_mut()
            .with_min_len(256)
            .enumerate()
            .for_each(|(i, ri)| *ri = b[i] - self.row_dot(i, x));
    }
}

impl Rows for CsrRef<'_> {
    type V = f64;
    fn nrows(&self) -> usize {
        self.nrows
    }
    fn ncols(&self) -> usize {
        self.ncols
    }
    fn ptr(&self) -> &[u32] {
        self.ptr
    }
    #[inline]
    fn row(&self, i: usize) -> (&[u32], &[f64]) {
        CsrRef::row(self, i)
    }
}

/// Owned CSR matrix.
#[derive(Clone, Debug, Default)]
pub struct SpMat {
    pub nrows: usize,
    pub ncols: usize,
    pub ptr: Vec<u32>,
    pub idx: Vec<u32>,
    pub val: Vec<f64>,
}

impl SpMat {
    pub fn view(&self) -> CsrRef<'_> {
        CsrRef {
            nrows: self.nrows,
            ncols: self.ncols,
            ptr: &self.ptr,
            idx: &self.idx,
            val: &self.val,
        }
    }
    pub fn nnz(&self) -> usize {
        self.idx.len()
    }
    pub fn memory_bytes(&self) -> usize {
        self.ptr.capacity() * 4 + self.idx.capacity() * 4 + self.val.capacity() * 8
    }
}

impl<'a> CsrRef<'a> {
    #[inline]
    pub fn nnz(&self) -> usize {
        self.idx.len()
    }

    #[inline]
    pub fn row(&self, i: usize) -> (&'a [u32], &'a [f64]) {
        let (a, b) = (self.ptr[i] as usize, self.ptr[i + 1] as usize);
        (&self.idx[a..b], &self.val[a..b])
    }

    /// Diagonal (zero where not stored).
    pub fn diagonal(&self) -> Vec<f64> {
        Rows::diagonal(self)
    }

    /// `y = A x`
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) {
        Rows::spmv(self, x, y)
    }

    /// `y += A x`
    pub fn spmv_add(&self, x: &[f64], y: &mut [f64]) {
        Rows::spmv_add(self, x, y)
    }

    /// `r = b − A x`
    pub fn residual(&self, b: &[f64], x: &[f64], r: &mut [f64]) {
        Rows::residual(self, b, x, r)
    }

    /// `Aᵀ` (counting sort; rows of the result have sorted column indices).
    pub fn transpose(&self) -> SpMat {
        let mut cnt = vec![0u32; self.ncols + 1];
        for &j in self.idx {
            cnt[j as usize + 1] += 1;
        }
        for j in 0..self.ncols {
            cnt[j + 1] += cnt[j];
        }
        let ptr = cnt.clone();
        let mut next = cnt;
        let mut idx = vec![0u32; self.nnz()];
        let mut val = vec![0.0; self.nnz()];
        for i in 0..self.nrows {
            let (c, v) = self.row(i);
            for k in 0..c.len() {
                let j = c[k] as usize;
                let p = next[j] as usize;
                idx[p] = i as u32;
                val[p] = v[k];
                next[j] += 1;
            }
        }
        SpMat {
            nrows: self.ncols,
            ncols: self.nrows,
            ptr,
            idx,
            val,
        }
    }

    /// `C = A · B` (row-wise Gustavson, parallel over row chunks; sorted rows).
    pub fn matmul(&self, b: CsrRef<'_>) -> SpMat {
        assert_eq!(self.ncols, b.nrows, "matmul shape");
        self.rowwise(b.ncols, |i, acc| {
            let (ac, av) = self.row(i);
            for ka in 0..ac.len() {
                let (bc, bv) = b.row(ac[ka] as usize);
                for kb in 0..bc.len() {
                    acc.add(bc[kb], av[ka] * bv[kb]);
                }
            }
        })
    }

    /// `C = α·A + β·diag(s)·B` (`s` = optional row scaling of B).
    pub fn add_scaled(&self, alpha: f64, b: CsrRef<'_>, beta: f64, s: Option<&[f64]>) -> SpMat {
        assert_eq!((self.nrows, self.ncols), (b.nrows, b.ncols), "add shape");
        self.rowwise(self.ncols, |i, acc| {
            let si = s.map_or(1.0, |s| s[i]);
            for (m, f) in [(*self, alpha), (b, beta * si)] {
                let (c, v) = m.row(i);
                for k in 0..c.len() {
                    acc.add(c[k], f * v[k]);
                }
            }
        })
    }

    /// Builds a `nrows × ncols` matrix row by row: `fill(i, acc)` calls
    /// `acc.add(col, value)` for every contribution to row `i`; duplicates are summed.
    fn rowwise<F>(&self, ncols: usize, fill: F) -> SpMat
    where
        F: Fn(usize, &mut RowAcc<'_>) + Sync,
    {
        let ch = row_chunk(self.nrows);
        let chunks: Vec<(Vec<u32>, Vec<u32>, Vec<f64>)> = (0..self.nrows)
            .into_par_iter()
            .step_by(ch)
            .map(|r0| {
                let r1 = (r0 + ch).min(self.nrows);
                let mut sum = vec![0.0f64; ncols];
                let mut mark = vec![u32::MAX; ncols];
                let mut cols: Vec<u32> = Vec::new();
                let (mut lens, mut idx, mut val) =
                    (Vec::with_capacity(r1 - r0), Vec::new(), Vec::new());
                for i in r0..r1 {
                    cols.clear();
                    fill(
                        i,
                        &mut RowAcc {
                            sum: &mut sum,
                            mark: &mut mark,
                            cols: &mut cols,
                            row: i as u32,
                        },
                    );
                    cols.sort_unstable();
                    for &j in &cols {
                        idx.push(j);
                        val.push(sum[j as usize]);
                    }
                    lens.push(cols.len() as u32);
                }
                (lens, idx, val)
            })
            .collect();
        let nnz: usize = chunks.iter().map(|c| c.1.len()).sum();
        assert!(
            nnz <= u32::MAX as usize,
            "sparse product exceeds u32 index range"
        );
        let mut ptr = Vec::with_capacity(self.nrows + 1);
        let mut idx = Vec::with_capacity(nnz);
        let mut val = Vec::with_capacity(nnz);
        ptr.push(0u32);
        for (lens, ci, cv) in chunks {
            for l in lens {
                ptr.push(ptr.last().unwrap() + l);
            }
            idx.extend_from_slice(&ci);
            val.extend_from_slice(&cv);
        }
        SpMat {
            nrows: self.nrows,
            ncols,
            ptr,
            idx,
            val,
        }
    }

    /// Dense row-major copy (coarsest level, tests).
    pub fn to_dense(&self) -> Vec<f64> {
        let mut d = vec![0.0; self.nrows * self.ncols];
        for i in 0..self.nrows {
            let (c, v) = self.row(i);
            for k in 0..c.len() {
                d[i * self.ncols + c[k] as usize] += v[k];
            }
        }
        d
    }
}

/// Sparse accumulator for one output row (Gustavson).
pub(crate) struct RowAcc<'s> {
    sum: &'s mut [f64],
    mark: &'s mut [u32],
    cols: &'s mut Vec<u32>,
    row: u32,
}

impl RowAcc<'_> {
    #[inline(always)]
    fn add(&mut self, j: u32, v: f64) {
        let ju = j as usize;
        if self.mark[ju] != self.row {
            self.mark[ju] = self.row;
            self.sum[ju] = 0.0;
            self.cols.push(j);
        }
        self.sum[ju] += v;
    }
}

/// Dot product, reduced over fixed 4096-entry chunks so the result is
/// bit-identical for any number of threads.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    const C: usize = 4096;
    let partial: Vec<f64> = a
        .par_chunks(C)
        .zip(b.par_chunks(C))
        .map(|(x, y)| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>())
        .collect();
    partial.iter().sum()
}

#[inline]
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    y.par_iter_mut()
        .with_min_len(4096)
        .zip(x)
        .for_each(|(y, x)| *y += alpha * x);
}
