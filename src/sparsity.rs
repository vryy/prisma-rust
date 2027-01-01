//! Sparse matrix pattern of the global stiffness, and the element → CSR
//! scatter map that lets each GPU thread add its element matrix directly into
//! the global CSR value array without any searching on the device.

use crate::data::GlobalData;
use crate::memory::{MemSpace, MemoryReport, vec_bytes};
use rayon::prelude::*;

/// Compressed-sparse-row pattern (structure only).
#[derive(Clone, Debug, Default)]
pub struct CsrPattern {
    pub nrows: usize,
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u32>,
}

impl CsrPattern {
    /// Dof-level pattern from the element connectivity: dofs `i` and `j` are
    /// coupled if their nodes share an element.
    pub fn from_mesh(data: &GlobalData) -> Self {
        let nn = data.num_nodes();
        let ndpn = data.ndof_per_node;

        // node -> neighbouring nodes (including itself)
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nn];
        for e in 0..data.num_elements() {
            let nodes = data.element_nodes(e);
            for &a in nodes {
                adj[a as usize].extend_from_slice(nodes);
            }
        }
        for row in adj.iter_mut() {
            row.sort_unstable();
            row.dedup();
        }

        let nrows = nn * ndpn;
        let mut row_ptr = Vec::with_capacity(nrows + 1);
        row_ptr.push(0u32);
        let nnz: usize = adj.iter().map(|r| r.len()).sum::<usize>() * ndpn * ndpn;
        let mut col_idx = Vec::with_capacity(nnz);
        for row_nodes in &adj {
            for _ci in 0..ndpn {
                for &m in row_nodes {
                    for cj in 0..ndpn {
                        col_idx.push(m * ndpn as u32 + cj as u32);
                    }
                }
                row_ptr.push(col_idx.len() as u32);
            }
        }
        Self {
            nrows,
            row_ptr,
            col_idx,
        }
    }

    pub fn nnz(&self) -> usize {
        self.col_idx.len()
    }

    /// Position of `(row, col)` in the value array.
    pub fn find(&self, row: usize, col: usize) -> Option<usize> {
        let (s, e) = (self.row_ptr[row] as usize, self.row_ptr[row + 1] as usize);
        self.col_idx[s..e]
            .binary_search(&(col as u32))
            .ok()
            .map(|k| s + k)
    }

    /// Where element matrices go in the value array, with one entry per pair of
    /// nodes instead of one per pair of dofs.
    ///
    /// The dofs of a node have the same columns, and the columns of a node follow
    /// each other, so the block of the nodes `a` and `b` of an element is given by
    /// the position of its first entry and the length of the rows of `a`:
    /// entry `(ci, cj)` is at `slot(a, b) + ci * len(a) + cj`.
    ///
    /// Returns `(map_ptr, map)`; element `e` with `nen` nodes owns
    /// `map[map_ptr[e]..map_ptr[e + 1]]`: first `len(a)` for each node, then
    /// `slot(a, b)`, row by row.
    pub fn scatter_map(&self, data: &GlobalData) -> (Vec<u32>, Vec<u32>) {
        self.scatter_map_of(&data.elem_ptr, &data.connectivity, data.ndof_per_node)
    }

    pub(crate) fn scatter_map_of(
        &self,
        elem_ptr: &[u32],
        connectivity: &[u32],
        ndpn: usize,
    ) -> (Vec<u32>, Vec<u32>) {
        let ne = elem_ptr.len() - 1;
        let nodes = |e: usize| &connectivity[elem_ptr[e] as usize..elem_ptr[e + 1] as usize];
        let size = |e| nodes(e).len() * (nodes(e).len() + 1);
        let mut map_ptr = Vec::with_capacity(ne + 1);
        map_ptr.push(0u32);
        let mut map = Vec::with_capacity((0..ne).map(size).sum());
        for e in 0..ne {
            let nodes = nodes(e);
            for &a in nodes {
                let row = a as usize * ndpn;
                map.push(self.row_ptr[row + 1] - self.row_ptr[row]);
            }
            for &a in nodes {
                for &b in nodes {
                    let slot = self.find(a as usize * ndpn, b as usize * ndpn);
                    map.push(slot.expect("pattern built from same mesh") as u32);
                }
            }
            map_ptr.push(map.len() as u32);
        }
        (map_ptr, map)
    }
}

/// CSR matrix with `f64` values (host side).
#[derive(Clone, Debug)]
pub struct CsrMatrix {
    pub pattern: CsrPattern,
    pub values: Vec<f64>,
}

impl CsrMatrix {
    pub fn zeros(pattern: CsrPattern) -> Self {
        let nnz = pattern.nnz();
        Self {
            pattern,
            values: vec![0.0; nnz],
        }
    }
    pub fn nrows(&self) -> usize {
        self.pattern.nrows
    }
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.pattern.find(i, j).map_or(0.0, |k| self.values[k])
    }
    /// `y = A x`
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) {
        let p = &self.pattern;
        for (i, yi) in y.iter_mut().enumerate().take(p.nrows) {
            let (s, e) = (p.row_ptr[i] as usize, p.row_ptr[i + 1] as usize);
            *yi = (s..e)
                .map(|k| self.values[k] * x[p.col_idx[k] as usize])
                .sum();
        }
    }
    /// Undo the main effect of f32 round-off on the stiffness of a solid: reset
    /// the diagonal block of every node to minus the sum of the other blocks in
    /// its row, so that a rigid translation causes no force.
    ///
    /// Rounding breaks this balance, which acts like weak springs to the ground,
    /// positive or negative. On fine meshes of slender bodies they are not weak
    /// compared to the bending stiffness.
    ///
    /// Call it before [`apply_dirichlet`](crate::solver::apply_dirichlet), and
    /// only if translations are free of force: every dof is a displacement in a
    /// Cartesian direction, and no kernel adds springs or mass terms. It would
    /// remove those, and it is wrong for axisymmetric elements.
    pub fn restore_translations(&mut self, ndof_per_node: usize) {
        let (nd, p, values) = (ndof_per_node, &self.pattern, &self.values);
        // position and new value of each entry of the diagonal blocks
        let fixed: Vec<(usize, f64)> = (0..p.nrows)
            .into_par_iter()
            .flat_map_iter(|i| {
                let row = p.row_ptr[i] as usize..p.row_ptr[i + 1] as usize;
                (0..nd).filter_map(move |c| {
                    let (mut sum, mut slot) = (0.0, None);
                    for s in row.clone() {
                        let j = p.col_idx[s] as usize;
                        if j == i / nd * nd + c {
                            slot = Some(s);
                        } else if j % nd == c {
                            sum += values[s];
                        }
                    }
                    slot.map(|s| (s, -sum))
                })
            })
            .collect();
        for (s, v) in fixed {
            self.values[s] = v;
        }
    }

    /// Replace the matrix by its symmetric part. Returns the largest change relative to
    /// the largest entry: round-off if the matrix was meant to be symmetric.
    pub fn symmetrize(&mut self) -> f64 {
        let p = &self.pattern;
        let old = &self.values;
        let values: Vec<f64> = (0..p.nrows)
            .into_par_iter()
            .flat_map_iter(|i| {
                (p.row_ptr[i] as usize..p.row_ptr[i + 1] as usize).map(move |s| {
                    let j = p.col_idx[s] as usize;
                    0.5 * (old[s] + p.find(j, i).map_or(0.0, |t| old[t]))
                })
            })
            .collect();
        let largest = old.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        let change = (old.iter().zip(&values)).fold(0.0, |m: f64, (a, b)| m.max((a - b).abs()));
        self.values = values;
        change / largest.max(f64::MIN_POSITIVE)
    }

    /// Host bytes held by this matrix (pattern + values).
    pub fn memory_bytes(&self) -> usize {
        vec_bytes(&self.pattern.row_ptr)
            + vec_bytes(&self.pattern.col_idx)
            + vec_bytes(&self.values)
    }

    pub fn memory_report(&self, name: &str) -> MemoryReport {
        let mut m = MemoryReport::new(format!("{name} (host CSR)"));
        let p = &self.pattern;
        m.add(
            "row_ptr",
            MemSpace::Host,
            vec_bytes(&p.row_ptr),
            format!("u32: {} rows + 1", p.nrows),
        );
        m.add(
            "col_idx",
            MemSpace::Host,
            vec_bytes(&p.col_idx),
            format!("u32: nnz = {}", p.nnz()),
        );
        m.add("values", MemSpace::Host, vec_bytes(&self.values), "f64");
        m
    }

    /// Add `(row, column, value)`, also where the pattern has no entry yet.
    pub fn add_entries(&mut self, entries: &[(u32, u32, f64)]) {
        let mut missing: Vec<Vec<u32>> = vec![Vec::new(); self.nrows()];
        for &(i, j, _) in entries {
            if self.pattern.find(i as usize, j as usize).is_none() {
                missing[i as usize].push(j);
            }
        }
        if missing.iter().any(|m| !m.is_empty()) {
            let p = &self.pattern;
            let (mut row_ptr, mut col_idx, mut values) = (vec![0u32], Vec::new(), Vec::new());
            for (i, new) in missing.iter_mut().enumerate() {
                new.sort_unstable();
                new.dedup();
                let row = p.row_ptr[i] as usize..p.row_ptr[i + 1] as usize;
                let mut all: Vec<(u32, f64)> =
                    row.map(|s| (p.col_idx[s], self.values[s])).collect();
                all.extend(new.iter().map(|&j| (j, 0.0)));
                all.sort_unstable_by_key(|e| e.0);
                col_idx.extend(all.iter().map(|e| e.0));
                values.extend(all.iter().map(|e| e.1));
                row_ptr.push(col_idx.len() as u32);
            }
            self.pattern.row_ptr = row_ptr;
            self.pattern.col_idx = col_idx;
            self.values = values;
        }
        for &(i, j, v) in entries {
            let s = self.pattern.find(i as usize, j as usize);
            self.values[s.expect("added above")] += v;
        }
    }

    pub fn diagonal(&self) -> Vec<f64> {
        (0..self.nrows()).map(|i| self.get(i, i)).collect()
    }
}
