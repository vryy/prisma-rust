//! Incomplete LU factorisation with dense node blocks, a preconditioner for
//! systems that are neither symmetric nor definite, such as those of [`crate::flow`].
//!
//! All dofs of a node are eliminated together, which handles the coupling of
//! pressure, velocity and temperature at a node exactly. `fill` is the usual level
//! of fill: 0 keeps the pattern of the matrix, higher values cost more memory and
//! need fewer iterations. The factorisation is sequential.
//!
//! Nodes are eliminated in reverse Cuthill-McKee order, so the result does not
//! depend much on how the mesh is numbered. In a long and narrow domain this order
//! runs across the narrow side, which is what the fill needs.

use crate::error::{Error, Result};
use crate::memory::vec_bytes;
use crate::solver::Preconditioner;
use crate::sparsity::{CsrMatrix, CsrPattern};

/// Pattern of the factors; can be reused while that of the matrix stays the same.
#[derive(Clone, Debug)]
pub struct IluPattern {
    block: usize,
    /// Node at each position of the elimination order, and the inverse.
    order: Vec<u32>,
    position: Vec<u32>,
    row_ptr: Vec<usize>,
    /// Sorted in each row.
    col_idx: Vec<u32>,
    diagonal: Vec<usize>,
}

impl IluPattern {
    /// Host memory of the pattern, and of the [`BlockIlu`] made with it.
    pub fn memory_bytes(&self) -> (usize, usize) {
        let pattern = vec_bytes(&self.order)
            + vec_bytes(&self.position)
            + vec_bytes(&self.row_ptr)
            + vec_bytes(&self.col_idx)
            + vec_bytes(&self.diagonal);
        let values = self.col_idx.len() * self.block * self.block + self.order.len() * self.block;
        (pattern, values * std::mem::size_of::<f64>())
    }
}

/// Reverse Cuthill-McKee order: breadth first from a node at the end of the graph.
pub(crate) fn reverse_cuthill_mckee(n: usize, neighbours: &dyn Fn(usize) -> Vec<u32>) -> Vec<u32> {
    let degree: Vec<usize> = (0..n).map(|i| neighbours(i).len()).collect();
    let mut seen = vec![usize::MAX; n];
    // nodes in the order they are reached, and where the last level starts
    let mut search = |start: usize, mark: usize| {
        let mut order = vec![start as u32];
        seen[start] = mark;
        let (mut level, mut next, mut depth) = (0, 1, 0);
        while next > level {
            for k in level..next {
                let mut found: Vec<u32> = (neighbours(order[k] as usize).into_iter())
                    .filter(|&j| seen[j as usize] != mark)
                    .collect();
                found.sort_by_key(|&j| degree[j as usize]);
                found.iter().for_each(|&j| seen[j as usize] = mark);
                order.extend(found);
            }
            if order.len() == next {
                break;
            }
            (level, next, depth) = (next, order.len(), depth + 1);
        }
        (order, level, depth)
    };
    let mut result = Vec::with_capacity(n);
    let mut done = vec![false; n];
    let mut mark = 0;
    for i in 0..n {
        if done[i] {
            continue;
        }
        // move to the far end until the graph does not get longer
        let mut best = search(i, mark);
        loop {
            mark += 1;
            let last = best.0[best.1..].iter().min_by_key(|&&j| degree[j as usize]);
            let trial = search(*last.expect("level is not empty") as usize, mark);
            let longer = trial.2 > best.2;
            best = trial;
            if !longer {
                break;
            }
        }
        mark += 1;
        best.0.iter().for_each(|&j| done[j as usize] = true);
        result.extend(best.0);
    }
    result.reverse();
    result
}

impl IluPattern {
    /// `pattern` must consist of dense blocks of `block` rows and columns, like
    /// that of [`CsrPattern::from_mesh`] with as many dofs per node.
    pub fn new(pattern: &CsrPattern, block: usize, fill: usize) -> Self {
        const NONE: u32 = u32::MAX;
        let n = pattern.nrows / block;
        let neighbours = |i: usize| -> Vec<u32> {
            let (a, b) = (pattern.row_ptr[i * block], pattern.row_ptr[i * block + 1]);
            let row = pattern.col_idx[a as usize..b as usize].iter();
            row.step_by(block).map(|c| c / block as u32).collect()
        };
        let order = reverse_cuthill_mckee(n, &neighbours);
        let mut position = vec![0; n];
        for (k, &i) in order.iter().enumerate() {
            position[i as usize] = k as u32;
        }
        let mut s = Self {
            block,
            order,
            position,
            row_ptr: vec![0],
            col_idx: Vec::new(),
            diagonal: Vec::with_capacity(n),
        };
        let mut levels: Vec<u32> = Vec::new();
        // level of every column in the current row
        let mut level = vec![NONE; n];
        for i in 0..n {
            let mut lower = std::collections::BTreeSet::new();
            let mut row: Vec<u32> = Vec::new();
            for c in neighbours(s.order[i] as usize) {
                let j = s.position[c as usize] as usize;
                level[j] = 0;
                row.push(j as u32);
                if j < i {
                    lower.insert(j);
                }
            }
            while let Some(k) = lower.pop_first() {
                for s_k in s.diagonal[k] + 1..s.row_ptr[k + 1] {
                    let j = s.col_idx[s_k] as usize;
                    let l = level[k] + levels[s_k] + 1;
                    if l as usize > fill {
                        continue;
                    }
                    if level[j] == NONE {
                        row.push(j as u32);
                        if j < i {
                            lower.insert(j);
                        }
                    }
                    level[j] = level[j].min(l);
                }
            }
            row.sort_unstable();
            let position = row.binary_search(&(i as u32));
            (s.diagonal).push(s.col_idx.len() + position.expect("node coupled to itself"));
            levels.extend(row.iter().map(|&j| level[j as usize]));
            row.iter().for_each(|&j| level[j as usize] = NONE);
            s.col_idx.extend(row);
            s.row_ptr.push(s.col_idx.len());
        }
        s
    }
    /// Entries of the factors.
    pub fn nnz(&self) -> usize {
        self.col_idx.len() * self.block * self.block
    }
}

/// The factorisation; see the [module docs](self).
pub struct BlockIlu<'a> {
    pattern: &'a IluPattern,
    /// Row-major blocks. Those on the diagonal are inverted.
    values: Vec<f64>,
    /// Work array in elimination order.
    work: Vec<f64>,
}

/// `a -= b c`. The usual sizes are unrolled, which is several times faster.
fn sub_mul(n: usize, a: &mut [f64], b: &[f64], c: &[f64]) {
    match n {
        2 => return sub_mul_fixed::<2>(a, b, c),
        3 => return sub_mul_fixed::<3>(a, b, c),
        4 => return sub_mul_fixed::<4>(a, b, c),
        _ => (),
    }
    for (a, b) in a.chunks_exact_mut(n).zip(b.chunks_exact(n)) {
        for (b, c) in b.iter().zip(c.chunks_exact(n)) {
            a.iter_mut().zip(c).for_each(|(a, c)| *a -= b * c);
        }
    }
}

/// The same with the same round-off.
#[inline(always)]
fn sub_mul_fixed<const N: usize>(a: &mut [f64], b: &[f64], c: &[f64]) {
    let (a, b, c) = (&mut a[..N * N], &b[..N * N], &c[..N * N]);
    for i in 0..N {
        for k in 0..N {
            for j in 0..N {
                a[N * i + j] -= b[N * i + k] * c[N * k + j];
            }
        }
    }
}

/// `y -= a x`
fn sub_mul_vec(y: &mut [f64], a: &[f64], x: &[f64]) {
    for (y, a) in y.iter_mut().zip(a.chunks_exact(x.len())) {
        *y -= a.iter().zip(x).map(|(a, x)| a * x).sum::<f64>();
    }
}

/// Gauss-Jordan with row pivoting. False if `a` is singular.
pub(crate) fn invert(n: usize, a: &mut [f64]) -> bool {
    let mut inv = vec![0.0; n * n];
    (0..n).for_each(|i| inv[i * n + i] = 1.0);
    for c in 0..n {
        let size = |r: &usize| a[r * n + c].abs();
        let p = (c..n)
            .max_by(|r, s| size(r).total_cmp(&size(s)))
            .unwrap_or(c);
        let d = a[p * n + c];
        if d == 0.0 || !d.is_finite() {
            return false;
        }
        for k in 0..n {
            a.swap(c * n + k, p * n + k);
            inv.swap(c * n + k, p * n + k);
        }
        for k in 0..n {
            a[c * n + k] /= d;
            inv[c * n + k] /= d;
        }
        for r in (0..n).filter(|r| *r != c) {
            let f = a[r * n + c];
            for k in 0..n {
                a[r * n + k] -= f * a[c * n + k];
                inv[r * n + k] -= f * inv[c * n + k];
            }
        }
    }
    a.copy_from_slice(&inv);
    true
}

impl<'a> BlockIlu<'a> {
    /// `a` must have the pattern that `pattern` was made from.
    pub fn new(pattern: &'a IluPattern, a: &CsrMatrix) -> Result<Self> {
        let b = pattern.block;
        let bb = b * b;
        let n = pattern.diagonal.len();
        assert_eq!(a.nrows(), n * b, "matrix does not match the pattern");
        let mut values = vec![0.0; pattern.col_idx.len() * bb];
        let mut slot = vec![usize::MAX; n]; // of every column in the current row
        for i in 0..n {
            let range = pattern.row_ptr[i]..pattern.row_ptr[i + 1];
            for s in range.clone() {
                slot[pattern.col_idx[s] as usize] = s;
            }
            for r in 0..b {
                let p = &a.pattern;
                let row = pattern.order[i] as usize * b + r;
                for s in p.row_ptr[row] as usize..p.row_ptr[row + 1] as usize {
                    let c = p.col_idx[s] as usize;
                    let column = pattern.position[c / b] as usize;
                    values[slot[column] * bb + r * b + c % b] = a.values[s];
                }
            }
            let mut l = vec![0.0; bb];
            for s in range.start..pattern.diagonal[i] {
                let k = pattern.col_idx[s] as usize;
                // finished rows | this row
                let (done, row) = values.split_at_mut(range.start * bb);
                let block = |s: usize| s * bb..(s + 1) * bb;
                let here = |s: usize| (s - range.start) * bb..(s - range.start + 1) * bb;
                l.fill(0.0);
                sub_mul(b, &mut l, &row[here(s)], &done[block(pattern.diagonal[k])]);
                l.iter_mut().for_each(|l| *l = -*l);
                row[here(s)].copy_from_slice(&l);
                for t in pattern.diagonal[k] + 1..pattern.row_ptr[k + 1] {
                    let target = slot[pattern.col_idx[t] as usize];
                    if target != usize::MAX {
                        sub_mul(b, &mut row[here(target)], &l, &done[block(t)]);
                    }
                }
            }
            let d = pattern.diagonal[i];
            if !invert(b, &mut values[d * bb..(d + 1) * bb]) {
                return Err(Error::Solver(format!(
                    "ILU: singular block at node {}",
                    pattern.order[i]
                )));
            }
            for s in range {
                slot[pattern.col_idx[s] as usize] = usize::MAX;
            }
        }
        Ok(Self {
            pattern,
            values,
            work: vec![0.0; n * b],
        })
    }
}

impl Preconditioner for BlockIlu<'_> {
    fn apply(&mut self, r: &[f64], z: &mut [f64]) {
        let p = self.pattern;
        let (b, bb) = (p.block, p.block * p.block);
        let n = p.diagonal.len();
        let block = |s: usize| &self.values[s * bb..(s + 1) * bb];
        let (out, z) = (z, &mut self.work);
        for (z, &i) in z.chunks_exact_mut(b).zip(&p.order) {
            z.copy_from_slice(&r[i as usize * b..(i as usize + 1) * b]);
        }
        for i in 0..n {
            let (done, rest) = z.split_at_mut(i * b);
            for s in p.row_ptr[i]..p.diagonal[i] {
                let j = p.col_idx[s] as usize * b;
                sub_mul_vec(&mut rest[..b], block(s), &done[j..j + b]);
            }
        }
        let mut y = vec![0.0; b];
        for i in (0..n).rev() {
            let (rest, done) = z.split_at_mut((i + 1) * b);
            let zi = &mut rest[i * b..];
            for s in p.diagonal[i] + 1..p.row_ptr[i + 1] {
                let j = (p.col_idx[s] as usize - i - 1) * b;
                sub_mul_vec(zi, block(s), &done[j..j + b]);
            }
            y.fill(0.0);
            sub_mul_vec(&mut y, block(p.diagonal[i]), zi);
            zi.iter_mut().zip(&y).for_each(|(z, y)| *z = -y);
        }
        for (z, &i) in z.chunks_exact(b).zip(&p.order) {
            out[i as usize * b..(i as usize + 1) * b].copy_from_slice(z);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::GlobalData;

    /// With enough fill the factorisation is exact, for any unsymmetric matrix.
    #[test]
    fn full_fill_solves_exactly_and_more_fill_is_better() {
        let (coords, conn) =
            crate::mesh_gen::box_mesh(crate::elements::Shape::Q4, [7, 5, 0], [1.; 3]);
        let mut data = GlobalData::new(2, 3, coords).unwrap();
        data.add_block("mesh", 4, &conn, &[]).unwrap();
        let mut k = CsrMatrix::zeros(CsrPattern::from_mesh(&data));
        for i in 0..k.nrows() {
            for s in k.pattern.row_ptr[i] as usize..k.pattern.row_ptr[i + 1] as usize {
                let j = k.pattern.col_idx[s] as usize;
                k.values[s] = ((i * 7 + j * 13) as f64).sin() + if i == j { 25.0 } else { 0.0 };
            }
        }
        let exact: Vec<f64> = (0..k.nrows()).map(|i| (i as f64).cos()).collect();
        let mut b = vec![0.0; exact.len()];
        k.spmv(&exact, &mut b);
        let error = [0, 1, 100].map(|fill| {
            let pattern = IluPattern::new(&k.pattern, 3, fill);
            assert!(pattern.nnz() >= k.pattern.nnz());
            let mut x = vec![0.0; b.len()];
            BlockIlu::new(&pattern, &k).unwrap().apply(&b, &mut x);
            (x.iter().zip(&exact)).fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()))
        });
        assert!(error[0] > error[1] && error[1] > error[2], "{error:?}");
        assert!(error[2] < 1e-12, "{error:?}");
    }

    /// The order runs along the short side of a strip, however it is numbered, and
    /// covers separate parts.
    #[test]
    fn order_has_a_small_bandwidth() {
        let (coords, conn) =
            crate::mesh_gen::box_mesh(crate::elements::Shape::Q4, [40, 3, 0], [1.; 3]);
        let n = coords.len() / 2;
        // two copies of the strip
        let mut data = GlobalData::new(2, 1, [coords.clone(), coords].concat()).unwrap();
        let both: Vec<u32> = conn
            .iter()
            .copied()
            .chain(conn.iter().map(|c| c + n as u32))
            .collect();
        data.add_block("mesh", 4, &both, &[]).unwrap();
        let k = CsrPattern::from_mesh(&data);
        let p = IluPattern::new(&k, 1, 0);
        let mut sorted = p.order.clone();
        sorted.sort_unstable();
        assert!(sorted.iter().enumerate().all(|(i, &j)| i == j as usize));
        let width = (0..p.order.len())
            .flat_map(|i| {
                p.col_idx[p.row_ptr[i]..p.row_ptr[i + 1]]
                    .iter()
                    .map(move |&j| i.abs_diff(j as usize))
            })
            .max();
        assert!(width.unwrap() <= 12, "{width:?}");
    }

    #[test]
    fn pivots_within_a_block() {
        let mut a = vec![0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 4.0];
        assert!(invert(3, &mut a));
        assert_eq!(a, [0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.25]);
        assert!(!invert(2, &mut [1.0, 1.0, 1.0, 1.0]));
    }
}
