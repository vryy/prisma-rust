//! Strength of connection, aggregation and the tentative prolongator.

use super::sparse::{Rows, SpMat};
use rayon::prelude::*;

const UNAGG: u32 = u32::MAX;

/// Groups consecutive dofs into "nodes" (blocks). Aggregation works on nodes so
/// all dofs of a mesh node always land in the same aggregate.
/// `ptr[i]..ptr[i+1]` are the dofs of node `i`; blocks may differ in size
/// (e.g. after Dirichlet dofs were eliminated from the system).
#[derive(Clone, Debug)]
pub struct DofBlocks {
    pub ptr: Vec<usize>,
}

impl DofBlocks {
    /// `n` dofs, `bs` dofs per node, node-major (`node * bs + comp`).
    pub fn uniform(n: usize, bs: usize) -> Self {
        assert!(
            bs > 0 && n.is_multiple_of(bs),
            "n must be a multiple of the block size"
        );
        DofBlocks {
            ptr: (0..=n / bs).map(|i| i * bs).collect(),
        }
    }

    /// From the node id of every dof. Dofs of one node must be consecutive,
    /// which holds for a reduced system whose free dofs keep their original order.
    pub fn from_dof_nodes(dof_node: &[usize]) -> Self {
        let mut ptr = vec![0];
        for i in 1..dof_node.len() {
            if dof_node[i] != dof_node[i - 1] {
                ptr.push(i);
            }
        }
        if !dof_node.is_empty() {
            ptr.push(dof_node.len());
        }
        DofBlocks { ptr }
    }

    #[inline]
    pub fn nnodes(&self) -> usize {
        self.ptr.len() - 1
    }
    #[inline]
    pub fn ndofs(&self) -> usize {
        *self.ptr.last().unwrap()
    }
    pub fn dof_to_node(&self) -> Vec<u32> {
        let mut m = vec![0u32; self.ndofs()];
        for n in 0..self.nnodes() {
            for d in self.ptr[n]..self.ptr[n + 1] {
                m[d] = n as u32;
            }
        }
        m
    }
}

/// Symmetric strength graph on nodes: J is a strong neighbour of I when
/// ‖A_IJ‖_F ≥ θ·sqrt(‖A_II‖_F ‖A_JJ‖_F) and ‖A_IJ‖_F > 0.
/// Returns CSR adjacency (self excluded) and the edge weights ‖A_IJ‖²/(‖A_II‖‖A_JJ‖).
pub fn strength_graph(
    a: impl Rows,
    blocks: &DofBlocks,
    theta: f64,
) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    let nn = blocks.nnodes();
    let d2n = blocks.dof_to_node();
    // Squared Frobenius norms of node blocks, row by row (parallel over nodes).
    let ch = super::sparse::row_chunk(nn);
    let rows: Vec<Vec<(u32, f64)>> = (0..nn)
        .into_par_iter()
        .step_by(ch)
        .flat_map_iter(|n0| {
            let n1 = (n0 + ch).min(nn);
            let mut mark = vec![u32::MAX; nn];
            let mut acc = vec![0.0f64; nn];
            let mut out = Vec::with_capacity(n1 - n0);
            for ni in n0..n1 {
                let mut cols = Vec::new();
                for d in blocks.ptr[ni]..blocks.ptr[ni + 1] {
                    let (c, v) = a.row(d);
                    for k in 0..c.len() {
                        let nj = d2n[c[k] as usize] as usize;
                        if mark[nj] != ni as u32 {
                            mark[nj] = ni as u32;
                            acc[nj] = 0.0;
                            cols.push(nj as u32);
                        }
                        let v: f64 = v[k].into();
                        acc[nj] += v * v;
                    }
                }
                cols.sort_unstable();
                out.push(
                    cols.iter()
                        .map(|&j| (j, acc[j as usize]))
                        .collect::<Vec<_>>(),
                );
            }
            out
        })
        .collect();
    let diag: Vec<f64> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| {
            r.iter()
                .find(|(j, _)| *j as usize == i)
                .map_or(0.0, |x| x.1.sqrt())
        })
        .collect();
    let th2 = theta * theta;
    let mut ptr = Vec::with_capacity(nn + 1);
    let mut idx = Vec::new();
    let mut w = Vec::new();
    ptr.push(0);
    for (i, r) in rows.iter().enumerate() {
        for &(j, n2) in r {
            let j = j as usize;
            if j == i || n2 <= 0.0 {
                continue;
            }
            let dd = diag[i] * diag[j];
            if dd > 0.0 && n2 >= th2 * dd {
                idx.push(j as u32);
                w.push(n2 / dd);
            }
        }
        ptr.push(idx.len());
    }
    // A is symmetric, so the graph is symmetric up to round-off in the norms.
    (ptr, idx, w)
}

/// Standard three-phase aggregation (Vaněk, Mandel & Brezina 1996).
/// Returns node→aggregate (UNAGG for isolated nodes) and the number of aggregates.
pub fn standard_aggregation(ptr: &[usize], idx: &[u32], w: &[f64]) -> (Vec<u32>, usize) {
    aggregation(ptr, idx, |_, k| w[k])
}

/// As [`standard_aggregation`], where `w(i, k)` is the weight of edge `k` from node `i`.
pub(super) fn aggregation(
    ptr: &[usize],
    idx: &[u32],
    w: impl Fn(usize, usize) -> f64,
) -> (Vec<u32>, usize) {
    let n = ptr.len() - 1;
    let mut agg = vec![UNAGG; n];
    let mut nagg = 0u32;
    // Phase 1: roots whose whole strong neighbourhood is still free.
    for i in 0..n {
        let nb = &idx[ptr[i]..ptr[i + 1]];
        if agg[i] != UNAGG || nb.is_empty() {
            continue;
        }
        if nb.iter().all(|&j| agg[j as usize] == UNAGG) {
            agg[i] = nagg;
            for &j in nb {
                agg[j as usize] = nagg;
            }
            nagg += 1;
        }
    }
    // Phase 2: attach leftovers to the most strongly connected phase-1 aggregate.
    let phase1 = agg.clone();
    for i in 0..n {
        if agg[i] != UNAGG {
            continue;
        }
        let mut best = (UNAGG, -1.0);
        for k in ptr[i]..ptr[i + 1] {
            let a = phase1[idx[k] as usize];
            if a != UNAGG && w(i, k) > best.1 {
                best = (a, w(i, k));
            }
        }
        agg[i] = best.0;
    }
    // Phase 3: remaining connected nodes form new aggregates with free neighbours.
    for i in 0..n {
        let nb = &idx[ptr[i]..ptr[i + 1]];
        if agg[i] != UNAGG || nb.is_empty() {
            continue;
        }
        agg[i] = nagg;
        for &j in nb {
            if agg[j as usize] == UNAGG {
                agg[j as usize] = nagg;
            }
        }
        nagg += 1;
    }
    (agg, nagg as usize)
}

/// Tentative prolongator by a local QR of the near-nullspace on every aggregate.
///
/// `b` is the near-nullspace, `n × k` row-major. Columns that are (numerically)
/// linearly dependent on an aggregate are dropped, so small aggregates get fewer
/// coarse dofs instead of a singular coarse matrix.
/// Returns (P_tent, coarse near-nullspace `nc × k`, coarse blocks).
pub fn tentative_prolongator(
    blocks: &DofBlocks,
    agg: &[u32],
    nagg: usize,
    b: &[f64],
    k: usize,
) -> (SpMat, Vec<f64>, DofBlocks) {
    let n = blocks.ndofs();
    // Dofs of each aggregate, in increasing order.
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); nagg];
    for node in 0..blocks.nnodes() {
        let a = agg[node];
        if a != UNAGG {
            members[a as usize].extend(blocks.ptr[node]..blocks.ptr[node + 1]);
        }
    }
    // Local QR per aggregate (independent → parallel).
    struct Local {
        q: Vec<f64>, // m × kk, row-major
        r: Vec<f64>, // kk × k, row-major
        kk: usize,
    }
    let locals: Vec<Local> = members
        .par_iter()
        .map(|dofs| {
            let m = dofs.len();
            let mut q: Vec<Vec<f64>> = Vec::with_capacity(k);
            let mut r = vec![0.0; k * k]; // row = kept column index
            for c in 0..k {
                let mut v: Vec<f64> = dofs.iter().map(|&d| b[d * k + c]).collect();
                let n0 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                // Two passes of modified Gram–Schmidt for stability.
                for _ in 0..2 {
                    for (qi, qv) in q.iter().enumerate() {
                        let p: f64 = qv.iter().zip(&v).map(|(a, b)| a * b).sum();
                        r[qi * k + c] += p;
                        for t in 0..m {
                            v[t] -= p * qv[t];
                        }
                    }
                }
                let nv = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                if n0 > 0.0 && nv > 1e-10 * n0 && q.len() < m {
                    let kk = q.len();
                    r[kk * k + c] = nv;
                    v.iter_mut().for_each(|x| *x /= nv);
                    q.push(v);
                }
            }
            let kk = q.len();
            let mut qm = vec![0.0; m * kk];
            for (j, qv) in q.iter().enumerate() {
                for t in 0..m {
                    qm[t * kk + j] = qv[t];
                }
            }
            r.truncate(kk * k);
            Local { q: qm, r, kk }
        })
        .collect();

    // Coarse numbering: aggregates with ≥1 kept column, kk coarse dofs each.
    let mut cptr = vec![0usize];
    let mut coff = vec![usize::MAX; nagg];
    for (a, l) in locals.iter().enumerate() {
        if l.kk > 0 {
            coff[a] = *cptr.last().unwrap();
            cptr.push(coff[a] + l.kk);
        }
    }
    let nc = *cptr.last().unwrap();
    let mut bc = vec![0.0; nc * k];
    for (a, l) in locals.iter().enumerate() {
        if l.kk > 0 {
            bc[coff[a] * k..(coff[a] + l.kk) * k].copy_from_slice(&l.r);
        }
    }
    // Assemble P_tent row by row.
    let mut row_of = vec![(usize::MAX, 0usize); n]; // dof → (aggregate, local row)
    for (a, dofs) in members.iter().enumerate() {
        for (t, &d) in dofs.iter().enumerate() {
            row_of[d] = (a, t);
        }
    }
    let mut ptr: Vec<u32> = Vec::with_capacity(n + 1);
    let mut idx = Vec::new();
    let mut val = Vec::new();
    ptr.push(0);
    for &(a, t) in &row_of {
        if a != usize::MAX && locals[a].kk > 0 {
            let l = &locals[a];
            for j in 0..l.kk {
                idx.push((coff[a] + j) as u32);
                val.push(l.q[t * l.kk + j]);
            }
        }
        ptr.push(idx.len() as u32);
    }
    (
        SpMat {
            nrows: n,
            ncols: nc,
            ptr,
            idx,
            val,
        },
        bc,
        DofBlocks { ptr: cptr },
    )
}
