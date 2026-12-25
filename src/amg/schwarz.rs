//! Plan of an algebraic multigrid method for systems whose unknowns at a node are
//! strongly coupled and whose matrix is neither symmetric nor definite, such as the
//! Navier-Stokes equations. [`GpuGmres`](crate::gpu::GpuGmres) carries it out.
//!
//! [`Amg`](super::Amg) does not apply to these: its interpolation and its smoothers
//! rely on a symmetric positive definite matrix. Here
//!
//! * all unknowns of a node stay together, and interpolation is constant on each
//!   **aggregate** of nodes. The coarse matrix is then a sum of blocks of the fine
//!   one, which a GPU computes without any search or conflict;
//! * the smoother is a damped restricted additive **Schwarz** method: the nodes are
//!   divided into patches of [`OWNED`] nodes, and the equations of each patch and of
//!   its neighbours are solved exactly. That captures the coupling of pressure and
//!   velocity, for which pointwise smoothers fail, and patches do not depend on each
//!   other;
//! * constant interpolation is cheap but weak, so the cycle is a **W-cycle**.
//!
//! The plan has only indices. It depends on the matrix through the strength of the
//! couplings, but it need not be rebuilt when that changes a little.

use super::sparse::CsrRef;
use crate::memory::vec_bytes;

/// Nodes that a patch updates; it also contains their neighbours.
pub const OWNED: usize = 4;
/// Factor of the correction by the patches, less than 1 because they overlap.
pub const DAMPING: f64 = 0.7;
/// Couplings of at least this part of the strongest one of the node are strong.
const STRONG: f64 = 0.25;
/// The same for the neighbours in a patch, where nodes have many of them (3-D and
/// quadratic elements).
const PATCH_STRONG: f64 = 0.6;
const MANY: usize = 12;
/// A level with at most this many nodes is solved exactly.
const COARSEST: usize = 48;
/// Limit of the unknowns of a patch plus those that it updates.
pub const MAX_PATCH: usize = 512;
const MAX_LEVELS: usize = 12;

/// Lists of different lengths, one after the other.
#[derive(Clone, Debug, Default)]
pub struct Lists {
    pub ptr: Vec<u32>,
    pub idx: Vec<u32>,
}

impl Lists {
    fn from<'a>(lists: impl Iterator<Item = &'a [u32]>) -> Self {
        let mut s = Self {
            ptr: vec![0],
            idx: Vec::new(),
        };
        for l in lists {
            s.idx.extend_from_slice(l);
            s.ptr.push(s.idx.len() as u32);
        }
        s
    }
    pub fn len(&self) -> usize {
        self.ptr.len() - 1
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Host memory.
    pub fn memory_bytes(&self) -> usize {
        vec_bytes(&self.ptr) + vec_bytes(&self.idx)
    }
    pub fn get(&self, i: usize) -> &[u32] {
        &self.idx[self.ptr[i] as usize..self.ptr[i + 1] as usize]
    }
}

/// Transition to the next coarser level.
#[derive(Clone, Debug)]
pub struct Coarsening {
    /// Aggregate of each node.
    pub aggregate: Vec<u32>,
    /// Nodes of each aggregate.
    pub members: Lists,
    /// For each block of the coarse matrix, pairs of a fine block and its row.
    pub blocks: Lists,
}

#[derive(Clone, Debug)]
pub struct PlanLevel {
    /// Node pattern of the matrix.
    pub pattern: Lists,
    /// Nodes of each patch, first those that it updates.
    pub patches: Lists,
    /// How many those are.
    pub owned: Vec<u32>,
    /// `None` on the coarsest level, which has a single patch.
    pub coarser: Option<Coarsening>,
}

impl PlanLevel {
    pub fn nodes(&self) -> usize {
        self.pattern.len()
    }
}

/// See the [module docs](self).
#[derive(Clone, Debug)]
pub struct SchwarzPlan {
    /// Unknowns per node.
    pub block: usize,
    /// From the finest to the coarsest.
    pub levels: Vec<PlanLevel>,
}

/// Matrix with dense blocks.
struct Blocks {
    size: usize,
    pattern: Lists,
    /// Row-major in each block.
    values: Vec<f64>,
}

impl Blocks {
    fn block(&self, s: usize) -> &[f64] {
        let n = self.size * self.size;
        &self.values[s * n..(s + 1) * n]
    }

    fn row(&self, i: usize) -> std::ops::Range<usize> {
        self.pattern.ptr[i] as usize..self.pattern.ptr[i + 1] as usize
    }

    /// Strength of every coupling: the size of the diagonal of `D_i^-1 A_ij`, which
    /// does not depend on the units of the unknowns or on the scaling of equations.
    fn strength(&self) -> Vec<f64> {
        let m = self.size;
        let mut w = vec![0.0; self.pattern.idx.len()];
        for i in 0..self.pattern.len() {
            let Some(d) = self.row(i).find(|&s| self.pattern.idx[s] as usize == i) else {
                continue;
            };
            let mut inverse = self.block(d).to_vec();
            if !crate::ilu::invert(m, &mut inverse) {
                continue;
            }
            for s in self.row(i).filter(|s| *s != d) {
                let a = self.block(s);
                let sum: f64 = (0..m)
                    .map(|r| (0..m).map(|q| inverse[r * m + q] * a[q * m + r]).sum())
                    .map(|v: f64| v * v)
                    .sum();
                w[s] = if sum.is_finite() { sum.sqrt() } else { 0.0 };
            }
        }
        w
    }

    /// Rows and columns without coupling, as Dirichlet conditions leave them, do not
    /// take part in coarser levels.
    fn coupled(&self) -> Vec<bool> {
        let m = self.size;
        let mut coupled = vec![false; self.pattern.len() * m];
        for i in 0..self.pattern.len() {
            for s in self.row(i) {
                let own = self.pattern.idx[s] as usize == i;
                for (k, v) in self.block(s).iter().enumerate() {
                    coupled[i * m + k / m] |= *v != 0.0 && !(own && k / m == k % m);
                }
            }
        }
        coupled
    }
}

/// Neighbours of each node with the strength, for the couplings of at least `part`
/// of the strongest of either node.
fn strong_neighbours(a: &Blocks, strength: &[f64], part: f64) -> Vec<Vec<(u32, f64)>> {
    let n = a.pattern.len();
    let mut lists = vec![Vec::new(); n];
    for i in 0..n {
        let most = a.row(i).fold(0.0, |m: f64, s| m.max(strength[s]));
        for s in a.row(i) {
            let (j, w) = (a.pattern.idx[s], strength[s]);
            if w > 0.0 && w >= part * most {
                lists[i].push((j, w));
                lists[j as usize].push((i as u32, w));
            }
        }
    }
    for l in &mut lists {
        l.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1)));
        l.dedup_by_key(|e| e.0);
    }
    lists
}

/// Grow patches along the strongest couplings.
fn patches(a: &Blocks, strength: &[f64], part: f64) -> (Lists, Vec<u32>) {
    let n = a.pattern.len();
    let m = a.size;
    let mut taken = vec![false; n];
    let mut lists: Vec<Vec<u32>> = Vec::new();
    let mut owned = Vec::new();
    for i in 0..n {
        if taken[i] {
            continue;
        }
        taken[i] = true;
        let mut patch = vec![i as u32];
        // neighbours of the patch with the sum of their couplings
        let mut near: Vec<(u32, f64)> = Vec::new();
        while patch.len() < OWNED {
            let last = patch[patch.len() - 1] as usize;
            for s in a.row(last) {
                let j = a.pattern.idx[s];
                match near.iter_mut().find(|e| e.0 == j) {
                    Some(e) => e.1 += strength[s],
                    None => near.push((j, strength[s])),
                }
            }
            let free = near.iter().filter(|e| !taken[e.0 as usize]);
            let best = free.max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
            let Some(&(j, _)) = best else { break };
            taken[j as usize] = true;
            patch.push(j);
        }
        let own = patch.len();
        let mut around: Vec<(u32, f64)> = Vec::new();
        for &o in &patch {
            let row = a.row(o as usize);
            let part = if row.len() > MANY { part } else { 0.0 };
            let most = row.clone().fold(0.0, |m: f64, s| m.max(strength[s]));
            for s in row {
                let j = a.pattern.idx[s];
                if strength[s] < part * most || patch.contains(&j) {
                    continue;
                }
                let relative = strength[s] / most.max(f64::MIN_POSITIVE);
                match around.iter_mut().find(|e| e.0 == j) {
                    Some(e) => e.1 = e.1.max(relative),
                    None => around.push((j, relative)),
                }
            }
        }
        around.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        around.truncate(MAX_PATCH / m - 2 * own);
        patch.extend(around.iter().map(|e| e.0));
        owned.push(own as u32);
        lists.push(patch);
    }
    (Lists::from(lists.iter().map(|l| &l[..])), owned)
}

impl SchwarzPlan {
    /// Host memory.
    pub fn memory_bytes(&self) -> usize {
        let level = |l: &PlanLevel| {
            let coarser = l.coarser.as_ref().map_or(0, |c| {
                vec_bytes(&c.aggregate) + c.members.memory_bytes() + c.blocks.memory_bytes()
            });
            l.pattern.memory_bytes() + l.patches.memory_bytes() + vec_bytes(&l.owned) + coarser
        };
        self.levels.iter().map(level).sum()
    }

    /// The levels as a table, like that of [`Amg::report`](super::Amg::report).
    pub fn report(&self) -> String {
        let m = self.block;
        let nnz = |l: &PlanLevel| l.pattern.idx.len() * m * m;
        let fine = &self.levels[0];
        let part = |f: &dyn Fn(&PlanLevel) -> usize| {
            self.levels.iter().map(f).sum::<usize>() as f64 / f(fine).max(1) as f64
        };
        let mut s = format!(
            "Schwarz AMG: {} levels, operator complexity {:.3}, grid complexity {:.3}\n",
            self.levels.len(),
            part(&nnz),
            part(&PlanLevel::nodes)
        );
        s += "  level       rows      nodes          nnz   nnz/row    patches  nodes/patch\n";
        for (i, l) in self.levels.iter().enumerate() {
            s += &format!(
                "  {i:>5} {:>10} {:>10} {:>12} {:>9.1} {:>10} {:>12.1}\n",
                l.nodes() * m,
                l.nodes(),
                nnz(l),
                nnz(l) as f64 / (l.nodes() * m).max(1) as f64,
                l.patches.len(),
                l.patches.idx.len() as f64 / l.patches.len().max(1) as f64
            );
        }
        let last = self.levels.last().expect("there is at least one level");
        let coarse = match last.patches.len() {
            1 => "exact",
            _ => "smoother only, as it does not get coarser",
        };
        s += &format!(
            "  smoother: overlapping patches with {OWNED} own nodes, damping {DAMPING}; \
             W-cycle; coarse solve: {coarse}\n"
        );
        s
    }

    /// `a` must consist of dense blocks of `block` rows and columns, like a matrix
    /// from [`CsrPattern::from_mesh`](crate::CsrPattern::from_mesh), with the
    /// Dirichlet conditions applied.
    pub fn new<'a>(a: impl Into<CsrRef<'a>>, block: usize) -> Self {
        Self::with_part(a, block, PATCH_STRONG)
    }

    /// With all neighbours in the patches, also those with a weak coupling. The setup
    /// takes several times as long and needs more memory, but H20 elements require it.
    pub fn wide<'a>(a: impl Into<CsrRef<'a>>, block: usize) -> Self {
        Self::with_part(a, block, 0.0)
    }

    fn with_part<'a>(a: impl Into<CsrRef<'a>>, block: usize, part: f64) -> Self {
        let a: CsrRef<'a> = a.into();
        let m = block;
        let n = a.nrows / m;
        let mut pattern = Lists {
            ptr: vec![0],
            idx: Vec::new(),
        };
        let mut values = Vec::with_capacity(a.val.len());
        for i in 0..n {
            let len = (a.ptr[i * m + 1] - a.ptr[i * m]) as usize / m;
            for k in 0..len {
                pattern
                    .idx
                    .push(a.idx[a.ptr[i * m] as usize + k * m] / m as u32);
                for r in 0..m {
                    let s = a.ptr[i * m + r] as usize + k * m;
                    values.extend_from_slice(&a.val[s..s + m]);
                }
            }
            pattern.ptr.push(pattern.idx.len() as u32);
        }
        let mut a = Blocks {
            size: m,
            pattern,
            values,
        };
        let mut levels = Vec::new();
        loop {
            let n = a.pattern.len();
            let strength = a.strength();
            // a direct solution is a patch that contains everything
            let whole: Vec<u32> = (0..n as u32).collect();
            let mut coarsest = PlanLevel {
                pattern: a.pattern.clone(),
                patches: Lists::from(std::iter::once(&whole[..])),
                owned: vec![n as u32],
                coarser: None,
            };
            if n <= COARSEST.min(MAX_PATCH / (2 * m)) {
                levels.push(coarsest);
                break;
            }
            let near = strong_neighbours(&a, &strength, STRONG);
            let ptr: Vec<usize> = std::iter::once(0)
                .chain(near.iter().scan(0, |sum, l| {
                    *sum += l.len();
                    Some(*sum)
                }))
                .collect();
            let idx: Vec<u32> = near.iter().flatten().map(|e| e.0).collect();
            let w: Vec<f64> = near.iter().flatten().map(|e| e.1).collect();
            let (mut aggregate, mut count) = super::aggregate::standard_aggregation(&ptr, &idx, &w);
            for g in aggregate.iter_mut().filter(|g| **g == u32::MAX) {
                *g = count as u32; // a node without neighbours
                count += 1;
            }
            (coarsest.patches, coarsest.owned) = patches(&a, &strength, part);
            if count as f64 > 0.7 * n as f64 || levels.len() + 1 >= MAX_LEVELS {
                // does not get smaller; smooth only
                levels.push(coarsest);
                break;
            }
            let (coarsening, coarse) = coarsen(&a, aggregate, count);
            coarsest.coarser = Some(coarsening);
            levels.push(coarsest);
            a = coarse;
        }
        Self { block, levels }
    }
}

fn coarsen(a: &Blocks, aggregate: Vec<u32>, count: usize) -> (Coarsening, Blocks) {
    let m = a.size;
    let mut members = vec![Vec::new(); count];
    for (i, &g) in aggregate.iter().enumerate() {
        members[g as usize].push(i as u32);
    }
    let coupled = a.coupled();
    let mut pattern = Lists {
        ptr: vec![0],
        idx: Vec::new(),
    };
    let mut sources: Vec<Vec<u32>> = Vec::new();
    let mut values = Vec::new();
    // position of each column in the present row
    let mut slot = vec![usize::MAX; count];
    for (g, nodes) in members.iter().enumerate() {
        let first = pattern.idx.len();
        slot[g] = first; // there is always a diagonal
        pattern.idx.push(g as u32);
        sources.push(Vec::new());
        values.resize((first + 1) * m * m, 0.0);
        for &i in nodes {
            for s in a.row(i as usize) {
                let c = aggregate[a.pattern.idx[s] as usize];
                if slot[c as usize] == usize::MAX {
                    slot[c as usize] = pattern.idx.len();
                    pattern.idx.push(c);
                    sources.push(Vec::new());
                    values.resize(values.len() + m * m, 0.0);
                }
                let t = slot[c as usize];
                sources[t].extend([s as u32, i]);
                for (k, v) in a.block(s).iter().enumerate() {
                    if coupled[i as usize * m + k / m] {
                        values[t * m * m + k] += v;
                    }
                }
            }
        }
        for r in 0..m {
            // an unknown that is prescribed in the whole aggregate
            let row =
                (first..pattern.idx.len()).flat_map(|t| t * m * m + r * m..t * m * m + (r + 1) * m);
            if row.clone().all(|k| values[k] == 0.0) {
                values[first * m * m + r * m + r] = 1.0;
            }
        }
        (pattern.idx[first..].iter()).for_each(|&c| slot[c as usize] = usize::MAX);
        pattern.ptr.push(pattern.idx.len() as u32);
    }
    let coarsening = Coarsening {
        aggregate,
        members: Lists::from(members.iter().map(|l| &l[..])),
        blocks: Lists::from(sources.iter().map(|l| &l[..])),
    };
    let coarse = Blocks {
        size: m,
        pattern,
        values,
    };
    (coarsening, coarse)
}
