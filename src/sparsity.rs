//! Sparse matrix pattern of the global stiffness, and the element → CSR
//! scatter map that lets each GPU thread add its element matrix directly into
//! the global CSR value array without any searching on the device.

use crate::data::GlobalData;
use crate::memory::{MemSpace, MemoryReport, vec_bytes};

/// Compressed-sparse-row pattern (structure only).
#[derive(Clone, Debug)]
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

    /// For every element, the CSR value index of each entry of its dense
    /// `nd x nd` element matrix (row-major, `nd = nen * ndof_per_node`, local dof
    /// numbering `a * ndof_per_node + c`).
    ///
    /// Returns `(map_ptr, map)`; element `e` owns `map[map_ptr[e]..map_ptr[e+1]]`.
    pub fn scatter_map(&self, data: &GlobalData) -> (Vec<u32>, Vec<u32>) {
        let ndpn = data.ndof_per_node;
        let ne = data.num_elements();
        let mut map_ptr = Vec::with_capacity(ne + 1);
        map_ptr.push(0u32);
        let mut map = Vec::new();
        let mut dofs = Vec::new();
        for e in 0..ne {
            dofs.clear();
            for &n in data.element_nodes(e) {
                for c in 0..ndpn {
                    dofs.push(n as usize * ndpn + c);
                }
            }
            for &i in &dofs {
                for &j in &dofs {
                    map.push(self.find(i, j).expect("pattern built from same mesh") as u32);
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

    pub fn diagonal(&self) -> Vec<f64> {
        (0..self.nrows()).map(|i| self.get(i, i)).collect()
    }
}
