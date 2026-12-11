//! Element graph coloring for race-free GPU assembly.
//!
//! Two elements get different colors if they share a node. All elements of one
//! color can therefore add into the global residual and stiffness concurrently
//! with plain (non-atomic) read-modify-write, which works on every GPU API
//! (WGSL has no portable floating-point atomics) and gives bit-reproducible
//! results run to run.

use crate::data::GlobalData;
use std::ops::Range;

/// Elements reordered by (block, color).
#[derive(Clone, Debug)]
pub struct ColorPlan {
    /// Element ids, grouped: block 0 color 0, block 0 color 1, ..., block 1 color 0, ...
    pub elems: Vec<u32>,
    /// `per_block[b][c]` is the range of `elems` holding color `c` of block `b`.
    pub per_block: Vec<Vec<Range<usize>>>,
}

impl ColorPlan {
    /// Greedy first-fit coloring on the element–node–element graph, done per block.
    pub fn build(data: &GlobalData) -> Self {
        let nn = data.num_nodes();
        // node -> elements
        let mut node_ptr = vec![0usize; nn + 1];
        for &n in &data.connectivity {
            node_ptr[n as usize + 1] += 1;
        }
        for i in 0..nn {
            node_ptr[i + 1] += node_ptr[i];
        }
        let mut fill = node_ptr.clone();
        let mut node_elems = vec![0u32; data.connectivity.len()];
        for e in 0..data.num_elements() {
            for &n in data.element_nodes(e) {
                node_elems[fill[n as usize]] = e as u32;
                fill[n as usize] += 1;
            }
        }

        let mut color = vec![u32::MAX; data.num_elements()];
        let mut elems = Vec::with_capacity(data.num_elements());
        let mut per_block = Vec::with_capacity(data.blocks.len());
        let mut forbidden: Vec<usize> = Vec::new(); // forbidden[c] == e  => color c taken for e

        for block in &data.blocks {
            let mut ncolors = 0usize;
            for e in block.elems.clone() {
                for &n in data.element_nodes(e) {
                    let n = n as usize;
                    for &nb in &node_elems[node_ptr[n]..node_ptr[n + 1]] {
                        let c = color[nb as usize];
                        if c != u32::MAX && block.elems.contains(&(nb as usize)) {
                            forbidden[c as usize] = e;
                        }
                    }
                }
                let c = (0..)
                    .find(|&c| c >= forbidden.len() || forbidden[c] != e)
                    .unwrap();
                if c >= forbidden.len() {
                    forbidden.push(usize::MAX);
                }
                color[e] = c as u32;
                ncolors = ncolors.max(c + 1);
            }
            let mut ranges = Vec::with_capacity(ncolors);
            for c in 0..ncolors as u32 {
                let s = elems.len();
                elems.extend(
                    block
                        .elems
                        .clone()
                        .filter(|&e| color[e] == c)
                        .map(|e| e as u32),
                );
                ranges.push(s..elems.len());
            }
            per_block.push(ranges);
            forbidden.iter_mut().for_each(|f| *f = usize::MAX);
        }
        Self { elems, per_block }
    }

    pub fn num_colors(&self, block: usize) -> usize {
        self.per_block[block].len()
    }
}
