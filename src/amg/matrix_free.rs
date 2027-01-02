//! Smoothed aggregation without the matrix of the finest level.
//!
//! [`FinestLevel::new`] builds what a V-cycle needs of the finest level from the element
//! matrices, which it gets in batches and forgets again: the diagonal, the tentative
//! prolongator `P_t` and the matrix `A1 = Pᵀ A P` of the next level, from which
//! [`Amg::new`](super::Amg::new) sets up the levels below. The smoothed prolongator
//! `P = (I − ω D⁻¹A) P_t` exists only during the setup; the V-cycle applies it as an
//! operator, with one product with `A` for `P` and one for `Pᵀ`. The method is otherwise that
//! of [`Amg`](super::Amg), and the storage that of [`CompactMat`].

use super::aggregate::{DofBlocks, aggregation, tentative_prolongator};
use super::compact::{CompactMat, transpose};
use super::nullspace::NearNullspace;
use super::sparse::Rows;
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
    pub tentative: CompactMat,
    pub restriction: CompactMat,
    /// `1` at fixed dofs, whose rows are those of the unit matrix
    pub dinv: Vec<f64>,
    /// Estimate of `λ_max(D⁻¹A)`
    pub lmax: f64,
    /// Damping of the prolongator smoother; zero for plain aggregation
    pub omega: f64,
    /// Largest memory of the setup on the host, with what is kept
    pub setup_bytes: usize,
    pub setup_seconds: f64,
}

/// `Pᵀ A P`, with the dof blocks and near-nullspace for [`Amg::owning`].
pub struct NextLevel {
    pub matrix: CompactMat<f64>,
    pub blocks: DofBlocks,
    pub nullspace: NearNullspace,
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

/// Elements of a task.
const CHUNK: usize = 16;

/// Call `compute` for each element in parallel, and `add` with the results one after the
/// other, in the order of the elements. Only a few results per thread exist at a time.
/// Returns the largest memory of the results, by `size`.
fn for_elements<T: Send>(
    batch: &Batch,
    nd: usize,
    compute: impl Fn(usize, &[f64]) -> T + Sync,
    size: impl Fn(&T) -> usize,
    mut add: impl FnMut(usize, T),
) -> usize {
    let at_once = 4 * CHUNK * rayon::current_num_threads();
    let (mut first, mut largest) = (batch.elems.start, 0);
    for matrices in batch.matrices.chunks(at_once * nd * nd) {
        let results: Vec<T> = matrices
            .par_chunks(nd * nd)
            .with_min_len(CHUNK)
            .enumerate()
            .map(|(e, ke)| compute(first + e, ke))
            .collect();
        largest = largest.max(results.iter().map(&size).sum());
        let count = results.len();
        for (e, result) in (first..).zip(results) {
            add(e, result);
        }
        first += count;
    }
    largest
}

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
    ) -> Result<(Self, NextLevel)> {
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
        let strength = |i: usize, s: usize| {
            let scale = own[i] * own[graph.idx[s] as usize];
            f64::from(weights[s]).powi(2) / scale.max(f64::MIN_POSITIVE)
        };
        let theta2 = opts.strength_threshold.powi(2);
        let (aggregates, count) = match theta2 > 0.0 {
            false => aggregation(&graph.ptr, &graph.idx, strength),
            true => {
                let (mut ptr, mut idx, mut w) = (vec![0], Vec::new(), Vec::new());
                for i in 0..nn {
                    for s in graph.ptr[i]..graph.ptr[i + 1] {
                        let strength = strength(i, s);
                        if strength >= theta2 {
                            idx.push(graph.idx[s]);
                            w.push(strength as f32);
                        }
                    }
                    ptr.push(idx.len());
                }
                aggregation(&ptr, &idx, |_, k| f64::from(w[k]))
            }
        };
        // the graph while it is built, or with the weights
        let graph_bytes = graph.idx.len() * 4 + graph.ptr.len() * 8;
        let mut setup_bytes = graph_bytes + graph.idx.len() * 4 + (2 * n + nn) * 8;
        drop((weights, own));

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
        let tentative = {
            let compact = CompactMat::from_rows(tentative.view(), &nodes);
            let bytes = tentative.memory_bytes() + compact.memory_bytes() + n * 8;
            setup_bytes = setup_bytes.max(graph_bytes + bytes);
            drop(tentative);
            compact
        };
        let lmax = smoother::lambda_max_of(&mut *product, &dinv, opts.eig_steps)?;
        let omega = match opts.smooth_prolongator {
            true => opts.prolongator_damping / lmax,
            false => 0.0,
        };

        // ---- second pass: P = P_t - ω D⁻¹ A P_t ----
        // all dofs of a node have the coarse dofs of the same coarse blocks
        let (pt, nc) = (&tentative, coarse_blocks.ndofs());
        let columns_of = |i: usize| pt.row(i * ndof).0;
        let mut p = CompactMat::<f32>::build(
            &nodes.ptr,
            nc,
            |i, c| {
                c.add(columns_of(i));
                if omega != 0.0 {
                    let near = &graph.idx[graph.ptr[i]..graph.ptr[i + 1]];
                    near.iter().for_each(|&j| c.add(columns_of(j as usize)));
                }
            },
            |_, _, _| {},
        );
        setup_bytes = setup_bytes.max(graph_bytes + p.memory_bytes() + pt.memory_bytes() + n * 8);
        drop(graph);

        // Blocks of coarse dofs, and the coarse blocks with a column in one of the lists
        let block_of = coarse_blocks.dof_to_node();
        let range = |b: u32| coarse_blocks.ptr[b as usize]..coarse_blocks.ptr[b as usize + 1];
        let add_blocks = |columns: &[u32], blocks: &mut Vec<u32>| {
            let mut at = 0;
            while at < columns.len() {
                let b = block_of[columns[at] as usize];
                blocks.push(b);
                at += range(b).len();
            }
        };
        let distinct = |mut blocks: Vec<u32>| {
            blocks.sort_unstable();
            blocks.dedup();
            blocks
        };
        // the rows of an element of a matrix, dense, in the columns of `blocks`
        let dense = |a: &CompactMat, e: usize, blocks: &[u32]| {
            let nodes = data.element_nodes(e);
            let m: usize = blocks.iter().map(|&b| range(b).len()).sum();
            let mut out = vec![0.0; nodes.len() * ndof * m];
            for (r, out) in out.chunks_mut(m.max(1)).enumerate() {
                let (columns, values) = a.row(nodes[r / ndof] as usize * ndof + r % ndof);
                let (mut from, mut to) = (0, 0);
                for &b in blocks {
                    let (first, size) = (range(b).start, range(b).len());
                    if from < columns.len() && columns[from] as usize == first {
                        let values = &values[from..from + size];
                        let out = &mut out[to..to + size];
                        out.iter_mut().zip(values).for_each(|(o, &v)| *o = v.into());
                        from += size;
                    }
                    to += size;
                }
            }
            (out, m)
        };
        let find = |columns: &[u32], b: u32| {
            let first = range(b).start as u32;
            columns.binary_search(&first).expect("coupled blocks")
        };

        let mut largest = 0;
        if omega != 0.0 {
            elements(&mut |batch: Batch| {
                let nd = data.element_nodes(batch.elems.start).len() * ndof;
                let compute = |e: usize, ke: &[f64]| {
                    let mut blocks = Vec::new();
                    for &i in data.element_nodes(e) {
                        add_blocks(columns_of(i as usize), &mut blocks);
                    }
                    let blocks = distinct(blocks);
                    let (pe, m) = dense(pt, e, &blocks);
                    (blocks, product_of(ke, &pe, nd, m))
                };
                let bytes = for_elements(
                    &batch,
                    nd,
                    compute,
                    |(_, v)| v.len() * 8,
                    |e, (blocks, values)| {
                        let m = values.len() / nd;
                        for (a, &i) in data.element_nodes(e).iter().enumerate() {
                            let i = i as usize;
                            if !free_node(i) {
                                continue;
                            }
                            let mut from = 0;
                            for &b in &blocks {
                                let (at, size) = (find((&p).row(i * ndof).0, b), range(b).len());
                                for d in (0..ndof).filter(|d| !fixed[i * ndof + d]) {
                                    let v = &values[(a * ndof + d) * m + from..][..size];
                                    let to = &mut p.row_mut(i * ndof + d)[at..at + size];
                                    for (p, v) in to.iter_mut().zip(v) {
                                        *p = (f64::from(*p) + v) as f32;
                                    }
                                }
                                from += size;
                            }
                        }
                    },
                );
                largest = largest.max(bytes + batch.matrices.len() * 8);
            })?;
        }
        for i in 0..n {
            let (columns, values) = pt.row(i);
            let scale = -omega * dinv[i];
            (p.row_mut(i).iter_mut()).for_each(|p| *p = (f64::from(*p) * scale) as f32);
            if let Some(first) = columns.first() {
                let at = (&p).row(i).0.binary_search(first).expect("own columns");
                let to = &mut p.row_mut(i)[at..at + columns.len()];
                to.iter_mut().zip(values).for_each(|(p, v)| *p += v);
            }
        }
        setup_bytes = setup_bytes.max(p.memory_bytes() + pt.memory_bytes() + n * 8 + largest);

        // ---- third pass: Pᵀ A P ----
        // the coarse blocks that an element couples
        let coupled = |e: usize| {
            let mut blocks = Vec::new();
            for &i in data.element_nodes(e) {
                add_blocks((&p).row(i as usize * ndof).0, &mut blocks);
            }
            distinct(blocks)
        };
        let mut rows: Vec<Vec<u32>> = vec![Vec::new(); coarse_blocks.nnodes()];
        for e in 0..data.num_elements() {
            let blocks = coupled(e);
            for &b in &blocks {
                let row = &mut rows[b as usize];
                for c in &blocks {
                    if let Err(at) = row.binary_search(c) {
                        row.insert(at, *c);
                    }
                }
            }
        }
        let mut coarse = CompactMat::<f64>::build(
            &coarse_blocks.ptr,
            nc,
            |g, c| {
                for &b in &rows[g] {
                    range(b).for_each(|j| c.add(&[j as u32]));
                }
            },
            |_, _, _| {},
        );
        drop(rows);
        let mut largest = 0;
        elements(&mut |batch: Batch| {
            let nd = data.element_nodes(batch.elems.start).len() * ndof;
            let compute = |e: usize, ke: &[f64]| {
                let blocks = coupled(e);
                let (pe, m) = dense(&p, e, &blocks);
                (blocks, triple_product(ke, &pe, nd, m))
            };
            let bytes = for_elements(
                &batch,
                nd,
                compute,
                |(_, v)| v.len() * 8,
                |_, (blocks, values)| {
                    let m: usize = blocks.iter().map(|&b| range(b).len()).sum();
                    let rows = blocks.iter().flat_map(|&b| range(b));
                    for (i, row) in rows.zip(values.chunks(m.max(1))) {
                        let mut from = 0;
                        for &b in &blocks {
                            let (at, size) = (find((&coarse).row(i).0, b), range(b).len());
                            let to = &mut coarse.row_mut(i)[at..at + size];
                            let v = &row[from..from + size];
                            to.iter_mut().zip(v).for_each(|(a, v)| *a += v);
                            from += size;
                        }
                    }
                },
            );
            largest = largest.max(bytes + batch.matrices.len() * 8);
        })?;
        let kept = pt.memory_bytes() + coarse.memory_bytes() + n * 8;
        setup_bytes = setup_bytes.max(p.memory_bytes() + kept + largest);
        drop(p);
        let restriction = transpose(&tentative, &nodes, &coarse_blocks);
        let level = Self {
            tentative,
            restriction,
            dinv,
            lmax,
            omega,
            setup_bytes,
            setup_seconds: clock.elapsed().as_secs_f64(),
        };
        let next = NextLevel {
            matrix: coarse,
            blocks: coarse_blocks,
            nullspace: NearNullspace { k, data: coarse_ns },
        };
        Ok((level, next))
    }

    /// Of what is kept, on the host.
    pub fn memory_bytes(&self) -> usize {
        self.tentative.memory_bytes() + self.restriction.memory_bytes() + self.dinv.capacity() * 8
    }
}

/// `K P` for dense `K`, `nd × nd`, and `P`, `nd × m`, all row-major.
fn product_of(k: &[f64], p: &[f64], nd: usize, m: usize) -> Vec<f64> {
    let mut kp = vec![0.0; nd * m];
    if m > 0 {
        for (k, out) in k.chunks(nd).zip(kp.chunks_mut(m)) {
            for (&k, pj) in k.iter().zip(p.chunks(m)) {
                out.iter_mut().zip(pj).for_each(|(s, p)| *s += k * p);
            }
        }
    }
    kp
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
