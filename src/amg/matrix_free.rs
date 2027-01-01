//! Smoothed aggregation without the matrix of the finest level.
//!
//! [`FinestLevel::new`] builds what a V-cycle needs of the finest level from the element
//! matrices, which it gets in batches and forgets again: the diagonal, the tentative
//! prolongator `P_t` and the matrix `A1 = Pᵀ A P` of the next level, from which
//! [`Amg::new`](super::Amg::new) sets up the levels below. The smoothed prolongator
//! `P = (I − ω D⁻¹A) P_t` exists only during the setup; the V-cycle applies it as an
//! operator, with one product with `A` for `P` and one for `Pᵀ`. The method is otherwise that
//! of [`Amg`](super::Amg).

use super::aggregate::{DofBlocks, standard_aggregation, tentative_prolongator};
use super::nullspace::NearNullspace;
use super::sparse::SpMat;
use super::{Amg, AmgOptions, smoother};
use crate::data::GlobalData;
use crate::error::{Error, Result};
use rayon::prelude::*;
use std::ops::Range;
use std::time::Instant;

/// Matrices of consecutive elements with the same number of nodes, `nd × nd` and row-major,
/// one after the other.
pub struct Batch<'b> {
    pub elems: Range<usize>,
    pub matrices: &'b [f64],
}

/// The finest level of a hierarchy, without its matrix.
pub struct FinestLevel {
    /// `P_t` and its transpose
    pub tentative: SpMat,
    pub restriction: SpMat,
    /// `1` at fixed dofs, whose rows are those of the unit matrix
    pub dinv: Vec<f64>,
    /// Estimate of `λ_max(D⁻¹A)`
    pub lmax: f64,
    /// Damping of the prolongator smoother; zero for plain aggregation
    pub omega: f64,
    /// `Pᵀ A P`, with the dof blocks and near-nullspace for [`Amg::new`]
    pub coarse: SpMat,
    pub coarse_blocks: DofBlocks,
    pub coarse_nullspace: NearNullspace,
    /// Largest memory of the setup that is not kept, on the host
    pub transient_bytes: usize,
    pub setup_seconds: f64,
}

/// The sum of the diagonals of the element matrices, with `1` at fixed dofs, inverted.
pub fn inverse_diagonal(diagonal: &[f64], fixed: &[bool]) -> Result<Vec<f64>> {
    let entries = diagonal.par_iter().zip(fixed).enumerate();
    entries
        .map(|(i, (&d, &fixed))| match d > 0.0 {
            _ if fixed => Ok(1.0),
            true => Ok(1.0 / d),
            false => Err(Error::Solver(format!(
                "AMG: matrix is not SPD: diagonal[{i}] = {d:e}"
            ))),
        })
        .collect()
}

/// Add the diagonals of the element matrices of a batch.
pub fn add_diagonal(data: &GlobalData, batch: &Batch, diagonal: &mut [f64]) {
    let ndof = data.ndof_per_node;
    let size = batch.matrices.len() / batch.elems.len().max(1);
    for (e, ke) in batch.elems.clone().zip(batch.matrices.chunks(size.max(1))) {
        let nodes = data.element_nodes(e);
        let nd = nodes.len() * ndof;
        for (i, row) in ke.chunks(nd).enumerate() {
            diagonal[nodes[i / ndof] as usize * ndof + i % ndof] += row[i];
        }
    }
}

/// Elements whose contributions are computed in parallel, before they are added.
const CHUNK: usize = 64;

/// Coarse dofs of a block, `first..first + size`.
type Block = (u32, u32);

impl FinestLevel {
    /// `elements(f)` calls `f` with the matrices of all elements, in batches, and is used
    /// three times; `product(x, y)` computes `y = A x` with `A` that has the rows and columns
    /// of the unit matrix at `fixed` dofs.
    pub fn new(
        data: &GlobalData,
        fixed: &[bool],
        opts: &AmgOptions,
        elements: &mut dyn FnMut(&mut dyn FnMut(Batch)) -> Result<()>,
        product: &mut dyn FnMut(&[f64], &mut [f64]) -> Result<()>,
    ) -> Result<Self> {
        let clock = Instant::now();
        let (n, nn, ndof) = (data.num_dofs(), data.num_nodes(), data.ndof_per_node);
        let free_node = |i: usize| !fixed[i * ndof..(i + 1) * ndof].iter().all(|&f| f);

        // ---- first pass: diagonal and strength of connection ----
        let graph = Graph::new(data, &free_node);
        let mut weights = vec![0.0f32; graph.idx.len()];
        let mut own = vec![0.0f64; nn];
        let mut diagonal = vec![0.0; n];
        elements(&mut |batch: Batch| {
            add_diagonal(data, &batch, &mut diagonal);
            let nd = data.element_nodes(batch.elems.start).len() * ndof;
            for (e, ke) in batch.elems.clone().zip(batch.matrices.chunks(nd * nd)) {
                let nodes = data.element_nodes(e);
                for (a, &na) in nodes
                    .iter()
                    .enumerate()
                    .filter(|a| free_node(*a.1 as usize))
                {
                    for (b, &nb) in nodes.iter().enumerate() {
                        let mut norm = 0.0;
                        for i in (0..ndof).filter(|i| !fixed[na as usize * ndof + i]) {
                            for j in (0..ndof).filter(|j| !fixed[nb as usize * ndof + j]) {
                                norm += ke[(a * ndof + i) * nd + b * ndof + j].powi(2);
                            }
                        }
                        if a == b {
                            own[na as usize] += norm.sqrt();
                        } else if let Some(s) = graph.find(na, nb) {
                            weights[s] += norm.sqrt() as f32;
                        }
                    }
                }
            }
        })?;
        let dinv = inverse_diagonal(&diagonal, fixed)?;
        drop(diagonal);
        // as in `strength_graph`, but with the sum of the norms instead of the norm of the sum
        let strength: Vec<f64> = (0..nn)
            .into_par_iter()
            .flat_map_iter(|i| {
                let row = graph.ptr[i]..graph.ptr[i + 1];
                let (graph, weights, own) = (&graph, &weights, &own);
                row.map(move |s| {
                    let scale = own[i] * own[graph.idx[s] as usize];
                    f64::from(weights[s]).powi(2) / scale.max(f64::MIN_POSITIVE)
                })
            })
            .collect();
        drop((weights, own));
        let theta2 = opts.strength_threshold.powi(2);
        let (aggregates, count) = match theta2 > 0.0 {
            false => standard_aggregation(&graph.ptr, &graph.idx, &strength),
            true => {
                let (mut ptr, mut idx, mut w) = (vec![0], Vec::new(), Vec::new());
                for i in 0..nn {
                    for s in (graph.ptr[i]..graph.ptr[i + 1]).filter(|&s| strength[s] >= theta2) {
                        idx.push(graph.idx[s]);
                        w.push(strength[s]);
                    }
                    ptr.push(idx.len());
                }
                standard_aggregation(&ptr, &idx, &w)
            }
        };
        drop(strength);

        // ---- tentative prolongator ----
        let mut ns = Amg::near_nullspace(data);
        for i in (0..n).filter(|&i| fixed[i]) {
            ns.data[i * ns.k..(i + 1) * ns.k].fill(0.0);
        }
        let k = ns.k;
        let nodes = DofBlocks::uniform(n, ndof);
        let (tentative, coarse_ns, coarse_blocks) =
            tentative_prolongator(&nodes, &aggregates, count, &ns.data, k);
        drop((ns, aggregates));
        let lmax = smoother::lambda_max_of(&mut *product, &dinv, opts.eig_steps)?;
        let omega = match opts.smooth_prolongator {
            true => opts.prolongator_damping / lmax,
            false => 0.0,
        };

        // ---- second pass: P = P_t - ω D⁻¹ A P_t ----
        // all dofs of a node have the coarse dofs of the same aggregates
        let block_of: Vec<Block> = (0..nn)
            .map(|i| {
                let (c, _) = tentative.view().row(i * ndof);
                (c.first().copied().unwrap_or(0), c.len() as u32)
            })
            .collect();
        let columns: Vec<Vec<Block>> = (0..nn)
            .into_par_iter()
            .map(|i| {
                let mut blocks = vec![block_of[i]];
                if omega != 0.0 {
                    let near = &graph.idx[graph.ptr[i]..graph.ptr[i + 1]];
                    blocks.extend(near.iter().map(|&j| block_of[j as usize]));
                }
                blocks.retain(|b| b.1 > 0);
                blocks.sort_unstable();
                blocks.dedup();
                blocks
            })
            .collect();
        let graph_bytes = graph.idx.len() * (4 + 8 + 4) + nn * 16;
        drop(graph);
        let width = |i: usize| columns[i].iter().map(|b| b.1 as usize).sum::<usize>();
        // first value of each node; its dofs follow each other
        let mut start = vec![0usize; nn + 1];
        for i in 0..nn {
            start[i + 1] = start[i] + ndof * width(i);
        }
        let mut p = vec![0.0f64; start[nn]];
        let position = |i: usize, block: Block| -> usize {
            let before = columns[i].iter().take_while(|b| **b != block);
            before.map(|b| b.1 as usize).sum()
        };
        let pt = tentative.view();
        if omega != 0.0 {
            elements(&mut |batch: Batch| {
                let nd = data.element_nodes(batch.elems.start).len() * ndof;
                let size = CHUNK * nd * nd;
                let first = batch.elems.start;
                // for each pair of nodes, the block of the product
                let parts: Vec<Vec<f64>> = (batch.matrices.par_chunks(size).enumerate())
                    .map(|(c, matrices)| {
                        let mut out = Vec::new();
                        for (e, ke) in (first + c * CHUNK..).zip(matrices.chunks(nd * nd)) {
                            let nodes = data.element_nodes(e);
                            for (a, &na) in nodes.iter().enumerate() {
                                for (b, &nb) in nodes.iter().enumerate() {
                                    let size = block_of[nb as usize].1 as usize;
                                    for i in 0..ndof {
                                        let from = out.len();
                                        out.resize(from + size, 0.0);
                                        if fixed[na as usize * ndof + i] {
                                            continue;
                                        }
                                        let row = &ke[(a * ndof + i) * nd + b * ndof..][..ndof];
                                        for (j, &k) in row.iter().enumerate() {
                                            let (_, v) = pt.row(nb as usize * ndof + j);
                                            let out = &mut out[from..];
                                            out.iter_mut().zip(v).for_each(|(o, v)| *o += k * v);
                                        }
                                    }
                                }
                            }
                        }
                        out
                    })
                    .collect();
                let mut e = first;
                for part in parts {
                    let mut values = &part[..];
                    while !values.is_empty() {
                        let nodes = data.element_nodes(e);
                        for &na in nodes {
                            let na = na as usize;
                            let w = width(na);
                            for &nb in nodes {
                                let block = block_of[nb as usize];
                                let at = position(na, block);
                                for i in 0..ndof {
                                    let (v, rest) = values.split_at(block.1 as usize);
                                    let to = &mut p[start[na] + i * w + at..];
                                    to.iter_mut().zip(v).for_each(|(p, v)| *p += v);
                                    values = rest;
                                }
                            }
                        }
                        e += 1;
                    }
                }
            })?;
        }
        for i in 0..nn {
            let (w, at) = (width(i), position(i, block_of[i]));
            for d in 0..ndof {
                let dof = i * ndof + d;
                let row = &mut p[start[i] + d * w..start[i] + (d + 1) * w];
                row.iter_mut().for_each(|p| *p *= -omega * dinv[dof]);
                if block_of[i].1 > 0 {
                    let (_, v) = pt.row(dof);
                    row[at..].iter_mut().zip(v).for_each(|(p, v)| *p += v);
                }
            }
        }

        // ---- third pass: Pᵀ A P ----
        let block_index = coarse_blocks.dof_to_node();
        // the coarse blocks that an element couples
        let coupled = |e: usize| {
            let nodes = data.element_nodes(e).iter();
            let mut blocks: Vec<Block> =
                nodes.flat_map(|&i| &columns[i as usize]).copied().collect();
            blocks.sort_unstable();
            blocks.dedup();
            blocks
        };
        let mut rows: Vec<Vec<Block>> = vec![Vec::new(); coarse_blocks.nnodes()];
        for e in 0..data.num_elements() {
            let blocks = coupled(e);
            for b in &blocks {
                let row = &mut rows[block_index[b.0 as usize] as usize];
                for c in &blocks {
                    if let Err(at) = row.binary_search(c) {
                        row.insert(at, *c);
                    }
                }
            }
        }
        let mut coarse = SpMat {
            nrows: tentative.ncols,
            ncols: tentative.ncols,
            ptr: vec![0],
            idx: Vec::new(),
            val: Vec::new(),
        };
        for (r, blocks) in rows.iter().enumerate() {
            for _ in coarse_blocks.ptr[r]..coarse_blocks.ptr[r + 1] {
                (coarse.idx).extend(blocks.iter().flat_map(|b| b.0..b.0 + b.1));
                coarse.ptr.push(coarse.idx.len() as u32);
            }
        }
        coarse.val = vec![0.0; coarse.idx.len()];
        elements(&mut |batch: Batch| {
            let nd = data.element_nodes(batch.elems.start).len() * ndof;
            let first = batch.elems.start;
            let parts: Vec<Vec<(Vec<Block>, Vec<f64>)>> = (batch.matrices)
                .par_chunks(CHUNK * nd * nd)
                .enumerate()
                .map(|(c, matrices)| {
                    let elems = (first + c * CHUNK..).zip(matrices.chunks(nd * nd));
                    elems
                        .map(|(e, ke)| {
                            let blocks = coupled(e);
                            let m = blocks.iter().map(|b| b.1 as usize).sum::<usize>();
                            // P of the element, dense
                            let mut pe = vec![0.0; nd * m];
                            for (a, &na) in data.element_nodes(e).iter().enumerate() {
                                let na = na as usize;
                                let (w, mut from) = (width(na), start[na]);
                                for b in &columns[na] {
                                    let before = blocks.iter().take_while(|c| *c != b);
                                    let at = before.map(|b| b.1 as usize).sum::<usize>();
                                    let size = b.1 as usize;
                                    for i in 0..ndof {
                                        let to = (a * ndof + i) * m + at;
                                        let v = &p[from + i * w..][..size];
                                        pe[to..to + size].copy_from_slice(v);
                                    }
                                    from += size;
                                }
                            }
                            (blocks, triple_product(ke, &pe, nd, m))
                        })
                        .collect()
                })
                .collect();
            for (blocks, ae) in parts.iter().flatten() {
                let m = blocks.iter().map(|b| b.1 as usize).sum::<usize>();
                let mut i = 0;
                for r in blocks {
                    let row = &rows[block_index[r.0 as usize] as usize];
                    for d in r.0..r.0 + r.1 {
                        let begin = coarse.ptr[d as usize] as usize;
                        let mut values = &ae[i * m..(i + 1) * m];
                        let (mut at, mut slot) = (0, begin);
                        for c in blocks {
                            while row[at] != *c {
                                slot += row[at].1 as usize;
                                at += 1;
                            }
                            let (v, rest) = values.split_at(c.1 as usize);
                            let to = &mut coarse.val[slot..slot + v.len()];
                            to.iter_mut().zip(v).for_each(|(a, v)| *a += v);
                            values = rest;
                        }
                        i += 1;
                    }
                }
            }
        })?;
        let restriction = tentative.view().transpose();
        let transient_bytes = (p.capacity() * 8)
            .max(graph_bytes)
            .saturating_add(columns.iter().map(|c| c.capacity() * 8 + 24).sum());
        Ok(Self {
            tentative,
            restriction,
            dinv,
            lmax,
            omega,
            coarse,
            coarse_blocks,
            coarse_nullspace: NearNullspace { k, data: coarse_ns },
            transient_bytes,
            setup_seconds: clock.elapsed().as_secs_f64(),
        })
    }
}

impl FinestLevel {
    /// Of what is kept, on the host.
    pub fn memory_bytes(&self) -> usize {
        self.tentative.memory_bytes()
            + self.restriction.memory_bytes()
            + self.coarse.memory_bytes()
            + self.dinv.capacity() * 8
    }
}

/// `Pᵀ K P` for dense `K`, `nd × nd`, and `P`, `nd × m`, all row-major.
fn triple_product(k: &[f64], p: &[f64], nd: usize, m: usize) -> Vec<f64> {
    let mut kp = vec![0.0; m];
    let mut a = vec![0.0; m * m];
    for (k, pi) in k.chunks(nd).zip(p.chunks(m)) {
        if pi.iter().all(|&v| v == 0.0) {
            continue; // a fixed dof
        }
        kp.fill(0.0);
        for (&k, pj) in k.iter().zip(p.chunks(m)) {
            kp.iter_mut().zip(pj).for_each(|(s, p)| *s += k * p);
        }
        for (&p, row) in pi.iter().zip(a.chunks_mut(m)).filter(|x| *x.0 != 0.0) {
            row.iter_mut().zip(&kp).for_each(|(a, v)| *a += p * v);
        }
    }
    a
}

/// Nodes that share an element, without those that are fixed and the node itself.
struct Graph {
    ptr: Vec<usize>,
    idx: Vec<u32>,
}

impl Graph {
    fn new(data: &GlobalData, free: &(impl Fn(usize) -> bool + Sync)) -> Self {
        let nn = data.num_nodes();
        let mut ptr = vec![0usize; nn + 1];
        data.connectivity
            .iter()
            .for_each(|&n| ptr[n as usize + 1] += 1);
        (0..nn).for_each(|i| ptr[i + 1] += ptr[i]);
        let mut fill = ptr.clone();
        let mut elems = vec![0u32; data.connectivity.len()];
        for e in 0..data.num_elements() {
            for &n in data.element_nodes(e) {
                elems[fill[n as usize]] = e as u32;
                fill[n as usize] += 1;
            }
        }
        let rows: Vec<Vec<u32>> = (0..nn)
            .into_par_iter()
            .map(|i| {
                if !free(i) {
                    return Vec::new();
                }
                let near = elems[ptr[i]..ptr[i + 1]].iter();
                let near = near.flat_map(|&e| data.element_nodes(e as usize)).copied();
                let mut row: Vec<u32> = near
                    .filter(|&j| j as usize != i && free(j as usize))
                    .collect();
                row.sort_unstable();
                row.dedup();
                row.shrink_to_fit();
                row
            })
            .collect();
        let mut ptr = vec![0usize; nn + 1];
        (0..nn).for_each(|i| ptr[i + 1] = ptr[i] + rows[i].len());
        Graph {
            ptr,
            idx: rows.concat(),
        }
    }
    fn find(&self, i: u32, j: u32) -> Option<usize> {
        let first = self.ptr[i as usize];
        let row = &self.idx[first..self.ptr[i as usize + 1]];
        row.binary_search(&j).ok().map(|s| first + s)
    }
}
