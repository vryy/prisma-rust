//! Matrices of the hierarchy in less memory, and the products that build them.
//!
//! All dofs of a mesh node or an aggregate couple with the same columns, so the rows of a
//! block share one list of column indices, and the values are in `f32`. Products with
//! vectors still sum in `f64`. The products of matrices count the entries before they
//! compute them, so nothing is stored twice, and `Pᵀ A P` needs `A P` only in portions.

use super::aggregate::DofBlocks;
use super::sparse::{Rows, row_chunk};
use rayon::prelude::*;

/// Type of the stored values.
pub trait Value: Copy + Default + Send + Sync + Into<f64> {
    fn round(v: f64) -> Self;
}

impl Value for f32 {
    fn round(v: f64) -> Self {
        v as f32
    }
}

impl Value for f64 {
    fn round(v: f64) -> Self {
        v
    }
}

/// Sparse matrix in which the rows of a block share their column indices.
#[derive(Clone, Debug)]
pub struct CompactMat<V = f32> {
    ncols: usize,
    /// First value of each row, as in CSR
    ptr: Vec<u32>,
    /// First column index of each row; the same for the rows of a block
    first: Vec<u32>,
    idx: Vec<u32>,
    val: Vec<V>,
}

impl<V: Value> Rows for &CompactMat<V> {
    type V = V;
    fn nrows(&self) -> usize {
        self.first.len()
    }
    fn ncols(&self) -> usize {
        self.ncols
    }
    fn ptr(&self) -> &[u32] {
        &self.ptr
    }
    #[inline]
    fn row(&self, i: usize) -> (&[u32], &[V]) {
        let (a, b) = (self.ptr[i] as usize, self.ptr[i + 1] as usize);
        let first = self.first[i] as usize;
        (&self.idx[first..first + b - a], &self.val[a..b])
    }
}

/// Distinct columns of a block.
pub(super) struct Columns {
    block: u32,
    mark: Vec<u32>,
    list: Vec<u32>,
    /// Scratch for the caller: blocks coupled with this one
    near: Vec<u32>,
}

impl Columns {
    pub(super) fn add(&mut self, columns: &[u32]) {
        for &j in columns {
            if self.mark[j as usize] != self.block {
                self.mark[j as usize] = self.block;
                self.list.push(j);
            }
        }
    }
}

impl<V: Value> CompactMat<V> {
    /// The rows `ptr[g]..ptr[g + 1]` are block `g`. `columns(g, c)` adds the columns of the
    /// block to `c`, repeated ones too; `fill(g, i, sum)` adds the values of row `i` to
    /// `sum`, which has one entry per column and is zero in the columns of the block.
    pub(super) fn build(
        ptr: &[usize],
        ncols: usize,
        columns: impl Fn(usize, &mut Columns) + Sync,
        fill: impl Fn(usize, usize, &mut [f64]) + Sync,
    ) -> Self {
        let (nblocks, nrows) = (ptr.len() - 1, ptr[ptr.len() - 1]);
        let chunk = row_chunk(nblocks);
        let scratch = || Columns {
            block: u32::MAX,
            mark: vec![u32::MAX; ncols],
            list: Vec::new(),
            near: Vec::new(),
        };
        let collect = |g: usize, c: &mut Columns| {
            c.block = g as u32;
            c.list.clear();
            columns(g, c);
        };
        let widths: Vec<u32> = (0..nblocks)
            .into_par_iter()
            .step_by(chunk)
            .flat_map_iter(|from| {
                let mut c = scratch();
                let count = |g| {
                    collect(g, &mut c);
                    c.list.len() as u32
                };
                (from..(from + chunk).min(nblocks))
                    .map(count)
                    .collect::<Vec<_>>()
            })
            .collect();

        let mut row_ptr = Vec::with_capacity(nrows + 1);
        let mut first = Vec::with_capacity(nrows);
        let (mut nidx, mut nnz) = (0usize, 0usize);
        row_ptr.push(0);
        for (g, &w) in widths.iter().enumerate() {
            for _ in ptr[g]..ptr[g + 1] {
                first.push(nidx as u32);
                nnz += w as usize;
                assert!(
                    nnz <= u32::MAX as usize,
                    "sparse product exceeds u32 index range"
                );
                row_ptr.push(nnz as u32);
            }
            nidx += w as usize;
        }
        let mut idx = vec![0u32; nidx];
        let mut val = vec![V::default(); nnz];

        // the part of each task
        let mut tasks = Vec::new();
        let (mut idx_left, mut val_left) = (&mut idx[..], &mut val[..]);
        for from in (0..nblocks).step_by(chunk) {
            let to = (from + chunk).min(nblocks);
            let size = widths[from..to].iter().map(|&w| w as usize).sum();
            let values = (row_ptr[ptr[to]] - row_ptr[ptr[from]]) as usize;
            let (i, rest) = idx_left.split_at_mut(size);
            idx_left = rest;
            let (v, rest) = val_left.split_at_mut(values);
            val_left = rest;
            tasks.push((from..to, i, v));
        }
        tasks
            .into_par_iter()
            .for_each(|(blocks, mut idx, mut val)| {
                let mut c = scratch();
                let mut sum = vec![0.0; ncols];
                for g in blocks {
                    collect(g, &mut c);
                    c.list.sort_unstable();
                    let (to, rest) = idx.split_at_mut(c.list.len());
                    to.copy_from_slice(&c.list);
                    idx = rest;
                    for i in ptr[g]..ptr[g + 1] {
                        c.list.iter().for_each(|&j| sum[j as usize] = 0.0);
                        fill(g, i, &mut sum);
                        let (to, rest) = val.split_at_mut(c.list.len());
                        for (v, &j) in to.iter_mut().zip(&c.list) {
                            *v = V::round(sum[j as usize]);
                        }
                        val = rest;
                    }
                }
            });
        CompactMat {
            ncols,
            ptr: row_ptr,
            first,
            idx,
            val,
        }
    }

    /// A copy of `a`. Entries that only some rows of a block have are zero in the others.
    pub fn from_rows(a: impl Rows, blocks: &DofBlocks) -> Self {
        Self::build(
            &blocks.ptr,
            a.ncols(),
            |g, c| (blocks.ptr[g]..blocks.ptr[g + 1]).for_each(|i| c.add(a.row(i).0)),
            |_, i, sum| add_row(a, i, 1.0, sum),
        )
    }

    /// Values of row `i`
    pub(super) fn row_mut(&mut self, i: usize) -> &mut [V] {
        &mut self.val[self.ptr[i] as usize..self.ptr[i + 1] as usize]
    }

    pub fn memory_bytes(&self) -> usize {
        (self.ptr.capacity() + self.first.capacity() + self.idx.capacity()) * 4
            + self.val.capacity() * std::mem::size_of::<V>()
    }

    /// Dense, row-major
    pub fn to_dense(&self) -> Vec<f64> {
        let mut d = vec![0.0; self.first.len() * self.ncols];
        for (i, out) in d.chunks_mut(self.ncols.max(1)).enumerate() {
            add_row(self, i, 1.0, out);
        }
        d
    }

    /// With the values in `f32`
    pub fn rounded(self) -> CompactMat {
        CompactMat {
            ncols: self.ncols,
            ptr: self.ptr,
            first: self.first,
            idx: self.idx,
            val: self.val.par_iter().map(|&v| v.into() as f32).collect(),
        }
    }
}

/// `sum += f · row i of a`
#[inline]
fn add_row(a: impl Rows, i: usize, f: f64, sum: &mut [f64]) {
    let (c, v) = a.row(i);
    for (&j, &v) in c.iter().zip(v) {
        sum[j as usize] += f * v.into();
    }
}

/// `sum += row i of A · B`
#[inline]
fn add_product(a: impl Rows, b: impl Rows, i: usize, f: f64, sum: &mut [f64]) {
    let (c, v) = a.row(i);
    for (&j, &v) in c.iter().zip(v) {
        add_row(b, j as usize, f * v.into(), sum);
    }
}

/// The columns of block `g` of `A · B`, where `block_of` gives the block of a column of `A`,
/// and the rows of a block of `B` share their columns.
fn add_product_columns(
    a: impl Rows,
    b: impl Rows,
    (blocks, block_of): (&DofBlocks, &[u32]),
    g: usize,
    c: &mut Columns,
) {
    let mut near = std::mem::take(&mut c.near);
    near.clear();
    let rows = blocks.ptr[g]..blocks.ptr[g + 1];
    for i in rows.clone() {
        let (columns, _) = a.row(i);
        if i > rows.start && columns == a.row(i - 1).0 {
            continue;
        }
        for &j in columns {
            let n = block_of[j as usize];
            if near.last() != Some(&n) {
                near.push(n);
            }
        }
    }
    near.sort_unstable();
    near.dedup();
    for &n in &near {
        c.add(b.row(blocks.ptr[n as usize]).0);
    }
    c.near = near;
}

/// `P = P_t − ω D⁻¹ A P_t`
pub fn smoothed_prolongator(
    a: impl Rows,
    tentative: &CompactMat,
    omega: f64,
    dinv: &[f64],
    blocks: &DofBlocks,
) -> CompactMat {
    let block_of = blocks.dof_to_node();
    CompactMat::build(
        &blocks.ptr,
        tentative.ncols,
        |g, c| {
            c.add(tentative.row(blocks.ptr[g]).0);
            add_product_columns(a, tentative, (blocks, &block_of), g, c);
        },
        |_, i, sum| {
            add_row(tentative, i, 1.0, sum);
            add_product(a, tentative, i, -omega * dinv[i], sum);
        },
    )
}

/// `Pᵀ`, whose rows and columns are in `coarse` and `blocks`. A block of rows of `P` has
/// all columns of a coarse block or none.
pub fn transpose(p: &CompactMat, blocks: &DofBlocks, coarse: &DofBlocks) -> CompactMat {
    let coarse_of = coarse.dof_to_node();
    // for each coarse block: blocks of P that have its columns, and where these begin
    let each = |f: &mut dyn FnMut(usize, u32, u32)| {
        for g in 0..blocks.nnodes() {
            let (columns, _) = p.row(blocks.ptr[g]);
            let mut at = 0;
            while at < columns.len() {
                let c = coarse_of[columns[at] as usize] as usize;
                f(c, g as u32, at as u32);
                at += coarse.ptr[c + 1] - coarse.ptr[c];
            }
        }
    };
    let mut ptr = vec![0usize; coarse.nnodes() + 1];
    each(&mut |c, _, _| ptr[c + 1] += 1);
    (0..coarse.nnodes()).for_each(|c| ptr[c + 1] += ptr[c]);
    let mut next = ptr.clone();
    let mut parts = vec![(0u32, 0u32); ptr[coarse.nnodes()]];
    each(&mut |c, g, at| {
        parts[next[c]] = (g, at);
        next[c] += 1;
    });
    drop(next);
    let parts = |c: usize| &parts[ptr[c]..ptr[c + 1]];
    let rows = |g: u32| blocks.ptr[g as usize]..blocks.ptr[g as usize + 1];
    CompactMat::build(
        &coarse.ptr,
        blocks.ndofs(),
        |c, columns| {
            for &(g, _) in parts(c) {
                for i in rows(g) {
                    columns.add(&[i as u32]);
                }
            }
        },
        |c, j, sum| {
            for &(g, at) in parts(c) {
                for i in rows(g) {
                    sum[i] = p.row(i).1[at as usize + j - coarse.ptr[c]].into();
                }
            }
        },
    )
}

/// Portions of the coarse blocks for which [`galerkin`] forms `A P`. More portions need
/// less memory and more time, because neighbouring portions need some rows of `A P` twice.
/// The result does not depend on it.
const PORTIONS: usize = 8;

/// `Pᵀ A P`, with `r = Pᵀ`. Calls `lap` after each product with its name.
pub fn galerkin(
    a: impl Rows,
    p: &CompactMat,
    r: &CompactMat,
    blocks: &DofBlocks,
    coarse: &DofBlocks,
    lap: &mut dyn FnMut(&'static str),
) -> CompactMat<f64> {
    let block_of = blocks.dof_to_node();
    let n = coarse.nnodes();
    let mut out = CompactMat {
        ncols: p.ncols,
        ptr: vec![0],
        first: Vec::with_capacity(p.ncols),
        idx: Vec::new(),
        val: Vec::new(),
    };
    // first row of a block in the portion of A P
    let mut place = vec![u32::MAX; blocks.nnodes()];
    for from in (0..n).step_by(n.div_ceil(PORTIONS).max(1)) {
        let to = (from + n.div_ceil(PORTIONS)).min(n);
        let mut needed: Vec<u32> = Vec::new();
        let mut rows = vec![0usize];
        for c in from..to {
            for &i in r.row(coarse.ptr[c]).0 {
                let g = block_of[i as usize] as usize;
                if place[g] == u32::MAX {
                    place[g] = rows[needed.len()] as u32;
                    rows.push(rows[needed.len()] + blocks.ptr[g + 1] - blocks.ptr[g]);
                    needed.push(g as u32);
                }
            }
        }
        let ap = CompactMat::<f64>::build(
            &rows,
            p.ncols,
            |k, c| add_product_columns(a, p, (blocks, &block_of), needed[k] as usize, c),
            |k, i, sum| {
                let row = blocks.ptr[needed[k] as usize] + i - rows[k];
                add_product(a, p, row, 1.0, sum);
            },
        );
        lap("A·P");
        let start = coarse.ptr[from];
        let rows: Vec<usize> = (coarse.ptr[from..=to].iter().map(|d| d - start)).collect();
        let part = CompactMat::<f64>::build(
            &rows,
            p.ncols,
            |c, columns| {
                let mut last = u32::MAX;
                for &i in r.row(start + rows[c]).0 {
                    let g = block_of[i as usize];
                    if g != last {
                        last = g;
                        columns.add((&ap).row(place[g as usize] as usize).0);
                    }
                }
            },
            |_, i, sum| {
                let (columns, values) = r.row(start + i);
                for (&i, &v) in columns.iter().zip(values) {
                    let g = block_of[i as usize] as usize;
                    let row = place[g] as usize + i as usize - blocks.ptr[g];
                    add_row(&ap, row, v.into(), sum);
                }
            },
        );
        drop(ap);
        let (nidx, nnz) = (out.idx.len() as u32, out.val.len());
        assert!(
            nnz + part.val.len() <= u32::MAX as usize,
            "sparse product exceeds u32 index range"
        );
        out.first.extend(part.first.iter().map(|f| f + nidx));
        (out.ptr).extend(part.ptr[1..].iter().map(|p| p + nnz as u32));
        out.idx.extend_from_slice(&part.idx);
        out.val.extend_from_slice(&part.val);
        needed.iter().for_each(|&g| place[g as usize] = u32::MAX);
        lap("Pᵀ·(AP)");
    }
    out.idx.shrink_to_fit();
    out.val.shrink_to_fit();
    out
}
