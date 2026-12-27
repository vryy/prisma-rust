//! Dense LDLᵀ factorisation for the coarsest level.
//!
//! Pivots below `1e-12 · max|diag|` are treated as zero (their component of the
//! solution is set to 0), which makes the coarse solve a pseudo-inverse for
//! singular coarse matrices (pure Neumann problems, floating parts).

pub struct DenseLdl {
    n: usize,
    l: Vec<f64>,    // unit lower triangle, row-major
    dinv: Vec<f64>, // 1/d_i, or 0 for dropped pivots
    pub dropped: usize,
}

impl DenseLdl {
    pub fn new(mut a: Vec<f64>, n: usize) -> Self {
        assert_eq!(a.len(), n * n);
        let amax = (0..n).map(|i| a[i * n + i].abs()).fold(0.0, f64::max);
        let tol = 1e-12 * amax.max(f64::MIN_POSITIVE);
        let mut d = vec![0.0; n];
        let mut dinv = vec![0.0; n];
        let mut dropped = 0;
        for j in 0..n {
            let mut djj = a[j * n + j];
            for k in 0..j {
                djj -= a[j * n + k] * a[j * n + k] * d[k];
            }
            d[j] = djj;
            if djj.abs() <= tol {
                dinv[j] = 0.0;
                d[j] = 0.0;
                dropped += 1;
            } else {
                dinv[j] = 1.0 / djj;
            }
            for i in j + 1..n {
                let mut s = a[i * n + j];
                for k in 0..j {
                    s -= a[i * n + k] * a[j * n + k] * d[k];
                }
                a[i * n + j] = s * dinv[j];
            }
        }
        DenseLdl {
            n,
            l: a,
            dinv,
            dropped,
        }
    }

    /// Solve with `L |D| Lᵀ` instead, which is positive definite.
    pub fn make_definite(&mut self) {
        self.dinv.iter_mut().for_each(|d| *d = d.abs());
    }

    pub fn solve(&self, b: &[f64], x: &mut [f64]) {
        let n = self.n;
        x.copy_from_slice(b);
        for i in 0..n {
            let mut s = x[i];
            for k in 0..i {
                s -= self.l[i * n + k] * x[k];
            }
            x[i] = s;
        }
        for i in 0..n {
            x[i] *= self.dinv[i];
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            for k in i + 1..n {
                s -= self.l[k * n + i] * x[k];
            }
            x[i] = s;
        }
    }

    /// Dense (pseudo-)inverse, row-major `n × n`, one solve per column (parallel).
    pub fn inverse(&self) -> Vec<f64> {
        use rayon::prelude::*;
        let n = self.n;
        let cols: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|j| {
                let mut e = vec![0.0; n];
                e[j] = 1.0;
                let mut x = vec![0.0; n];
                self.solve(&e, &mut x);
                x
            })
            .collect();
        let mut inv = vec![0.0; n * n];
        for (j, c) in cols.iter().enumerate() {
            for i in 0..n {
                inv[i * n + j] = c[i];
            }
        }
        inv
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn memory_bytes(&self) -> usize {
        (self.l.capacity() + self.dinv.capacity()) * 8
    }
}
