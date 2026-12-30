//! NURBS surfaces as meshes for shells.
//!
//! A [`Patch`] is a rational Bézier surface, the exact geometry. [`Patch::refine`]
//! turns it into a [`NurbsMesh`] of `n[0] x n[1]` elements without changing the
//! surface. Its shape functions of degree `p` have `p - 1` continuous derivatives
//! across the elements, which finite elements with nodes on their edges do not have.
//!
//! The nodes of the mesh are the control points. Only those at the four corners lie
//! on the surface, so a displacement anywhere else is a sum over an element, see
//! [`NurbsMesh::eval`]. On each element, Bézier extraction writes the shape functions
//! as sums of Bernstein polynomials:
//!
//! ```text
//! N_a(r) = sum_m C_am B_m(r)      0 <= r <= 1
//! ```

use crate::error::{Error, Result};

/// Bernstein polynomials of degree `p` at `r`, with first and second derivatives.
pub fn bernstein(p: usize, r: f64) -> Vec<[f64; 3]> {
    // values for all degrees up to p; polynomials outside 0..=q are zero
    let mut b = vec![vec![0.0; p + 1]; p + 1];
    b[0][0] = 1.0;
    for q in 1..=p {
        for m in 0..=q {
            let left = if m > 0 { b[q - 1][m - 1] } else { 0.0 };
            b[q][m] = r * left + (1.0 - r) * b[q - 1][m];
        }
    }
    let at = |q: usize, m: usize, lower: usize| if m >= lower { b[q][m - lower] } else { 0.0 };
    (0..=p)
        .map(|m| {
            let d = |f: f64| f * p as f64;
            let first = if p > 0 {
                d(at(p - 1, m, 1) - at(p - 1, m, 0))
            } else {
                0.0
            };
            let second = if p > 1 {
                let sum = at(p - 2, m, 2) - 2.0 * at(p - 2, m, 1) + at(p - 2, m, 0);
                d((p - 1) as f64 * sum)
            } else {
                0.0
            };
            [b[p][m], first, second]
        })
        .collect()
}

/// Knots of `n` equal elements of degree `p` on 0 to 1.
fn knots(p: usize, n: usize) -> Vec<f64> {
    (0..n + 2 * p + 1)
        .map(|i| i.saturating_sub(p).min(n) as f64 / n as f64)
        .collect()
}

/// Polar form of a spline on the element between knots `k` and `k + 1`: de Boor's
/// algorithm with another parameter in each step. `c` are the `p + 1` control values
/// of that element, `args` has `p` parameters.
fn blossom<const N: usize>(knots: &[f64], k: usize, c: &[[f64; N]], args: &[f64]) -> [f64; N] {
    let p = args.len();
    let mut d = c.to_vec();
    for r in 1..=p {
        for j in (r..=p).rev() {
            let (a, b) = (knots[j + k - p], knots[j + 1 + k - r]);
            let f = (args[r - 1] - a) / (b - a);
            d[j] = std::array::from_fn(|i| (1.0 - f) * d[j - 1][i] + f * d[j][i]);
        }
    }
    d[p]
}

/// Homogeneous control points `(w x, w y, w)` of the arc of the unit circle from the
/// x axis to `angle`, below 180 degrees. Degree 2.
pub fn arc(angle: f64) -> [[f64; 3]; 3] {
    let (s, c) = (0.5 * angle).sin_cos();
    let (sin, cos) = angle.sin_cos();
    [[1.0, 0.0, 1.0], [c, s, c], [cos, sin, 1.0]]
}

/// Rational Bézier surface; see the [module docs](self).
#[derive(Clone, Debug)]
pub struct Patch {
    degree: [usize; 2],
    /// `(w x, w y, w z, w)`, first direction fastest.
    points: Vec<[f64; 4]>,
}

impl Patch {
    /// `points(i, j)` are the homogeneous control points `(w x, w y, w z, w)`.
    pub fn new(degree: [usize; 2], points: impl Fn(usize, usize) -> [f64; 4]) -> Self {
        let points = (0..=degree[1])
            .flat_map(|j| (0..=degree[0]).map(move |i| (i, j)))
            .map(|(i, j)| points(i, j))
            .collect();
        Self { degree, points }
    }

    /// Replace every row of control points along direction `dir`.
    fn map_rows(&mut self, dir: usize, f: impl Fn(&[[f64; 4]]) -> Vec<[f64; 4]>) {
        let n = [self.degree[0] + 1, self.points.len() / (self.degree[0] + 1)];
        let row = |k: usize| -> Vec<[f64; 4]> {
            (0..n[dir])
                .map(|i| self.points[if dir == 0 { i + k * n[0] } else { k + i * n[0] }])
                .collect()
        };
        let rows: Vec<_> = (0..n[1 - dir]).map(|k| f(&row(k))).collect();
        let m = rows[0].len();
        self.points = match dir {
            0 => rows.concat(),
            _ => (0..m)
                .flat_map(|i| rows.iter().map(move |r| r[i]))
                .collect(),
        };
    }

    /// Mesh of `n[0] x n[1]` elements with shape functions of degree `p` in both
    /// directions, at least that of the patch.
    pub fn refine(&self, p: usize, n: [usize; 2]) -> Result<NurbsMesh> {
        if n.contains(&0) || self.degree.iter().any(|&d| d > p) {
            return Err(Error::Mesh(format!(
                "a surface of degrees {:?} cannot have {n:?} elements of degree {p}",
                self.degree
            )));
        }
        let mut s = self.clone();
        // raise the degree
        for dir in [0, 1] {
            for q in s.degree[dir]..p {
                let elevate = |c: &[[f64; 4]]| -> Vec<[f64; 4]> {
                    (0..=q + 1)
                        .map(|i| {
                            let f = i as f64 / (q + 1) as f64;
                            let (a, b) = (c[i.saturating_sub(1)], c[i.min(q)]);
                            std::array::from_fn(|k| f * a[k] + (1.0 - f) * b[k])
                        })
                        .collect()
                };
                s.map_rows(dir, elevate);
                s.degree[dir] = q + 1;
            }
        }
        // insert knots. The rows get longer, so the second direction goes first.
        let bezier = knots(p, 1);
        for dir in [1, 0] {
            let fine = knots(p, n[dir]);
            s.map_rows(dir, |c| {
                (0..n[dir] + p)
                    .map(|i| blossom(&bezier, p, c, &fine[i + 1..=i + p]))
                    .collect()
            });
        }
        let weights: Vec<f64> = s.points.iter().map(|p| p[3]).collect();
        let coords = (s.points.iter())
            .flat_map(|p| [p[0] / p[3], p[1] / p[3], p[2] / p[3]])
            .collect();
        NurbsMesh::new(p, n.map(|n| n + p), coords, weights)
    }
}

impl NurbsMesh {
    /// Mesh of degree `degree` with `size[0] x size[1]` control points and equal elements in
    /// the parameters of the surface: the knots are uniform, with `degree + 1` equal ones at
    /// both ends. `coords` and `weights` are those of the control points, first direction
    /// fastest.
    pub fn new(
        degree: usize,
        size: [usize; 2],
        coords: Vec<f64>,
        weights: Vec<f64>,
    ) -> Result<Self> {
        let p = degree;
        let count = size[0] * size[1];
        if p == 0 || size.iter().any(|&s| s <= p) {
            return Err(Error::Mesh(format!(
                "a NURBS surface of degree {p} cannot have {} x {} control points",
                size[0], size[1]
            )));
        }
        if coords.len() != 3 * count || weights.len() != count {
            return Err(Error::Mesh(format!(
                "a NURBS surface with {count} control points has {} coordinates and {} weights",
                coords.len(),
                weights.len()
            )));
        }
        if weights.iter().any(|w| w.is_nan() || *w <= 0.0) {
            return Err(Error::Mesh("the weights of NURBS must be positive".into()));
        }
        let n = size.map(|s| s - p);
        let row = n[0] + p;
        let mut conn = Vec::with_capacity(n[0] * n[1] * (p + 1) * (p + 1));
        for (ej, ei) in (0..n[1]).flat_map(|j| (0..n[0]).map(move |i| (j, i))) {
            for j in ej..=ej + p {
                conn.extend((ei..=ei + p).map(|i| (i + j * row) as u32));
            }
        }
        let extraction = n.map(|n| {
            let t = knots(p, n);
            (0..n).map(|e| extraction(&t, p, p + e)).collect()
        });
        Ok(NurbsMesh {
            degree: p,
            n,
            coords,
            weights,
            conn,
            extraction,
        })
    }
}

/// `C[a (p + 1) + m]` of the element between knots `k` and `k + 1`.
fn extraction(knots: &[f64], p: usize, k: usize) -> Vec<f64> {
    let (a, b) = (knots[k], knots[k + 1]);
    let mut c = Vec::with_capacity((p + 1) * (p + 1));
    for i in 0..=p {
        let unit: Vec<[f64; 1]> = (0..=p).map(|j| [(i == j) as u8 as f64]).collect();
        for m in 0..=p {
            let args: Vec<f64> = (0..p).map(|r| if r < m { b } else { a }).collect();
            c.push(blossom(knots, k, &unit, &args)[0]);
        }
    }
    c
}

/// Mesh of a NURBS surface; see the [module docs](self).
#[derive(Clone, Debug)]
pub struct NurbsMesh {
    pub degree: usize,
    /// Elements in both directions.
    pub n: [usize; 2],
    /// Control points, `(n[0] + degree) x (n[1] + degree)`, first direction fastest.
    pub coords: Vec<f64>,
    pub weights: Vec<f64>,
    /// `(degree + 1)^2` control points for each element, first direction fastest.
    pub conn: Vec<u32>,
    /// `C[a (degree + 1) + m]` in each direction, for each column or row of elements.
    pub extraction: [Vec<Vec<f64>>; 2],
}

impl NurbsMesh {
    pub fn nodes_per_element(&self) -> usize {
        (self.degree + 1) * (self.degree + 1)
    }
    pub fn num_elements(&self) -> usize {
        self.n[0] * self.n[1]
    }
    /// Control point `(i, j)`.
    pub fn node(&self, i: usize, j: usize) -> usize {
        i + j * (self.n[0] + self.degree)
    }
    /// Control points in both directions.
    pub fn size(&self) -> [usize; 2] {
        self.n.map(|n| n + self.degree)
    }

    /// A nodal field with `N` components, such as `coords` or the displacement, on
    /// the surface at parameters `u` and `v` from 0 to 1.
    pub fn eval<const N: usize>(&self, values: &[f64], u: f64, v: f64) -> [f64; N] {
        let p = self.degree;
        let along = |dir: usize, t: f64| {
            let n = self.n[dir];
            let e = ((t * n as f64) as usize).min(n - 1);
            let b = bernstein(p, t * n as f64 - e as f64);
            let c = &self.extraction[dir][e];
            let f = (0..=p).map(|a| (0..=p).map(|m| c[a * (p + 1) + m] * b[m][0]).sum());
            (e, f.collect::<Vec<f64>>())
        };
        let ((ei, fi), (ej, fj)) = (along(0, u), along(1, v));
        let (mut sum, mut weight) = ([0.0; N], 0.0);
        for (j, fj) in fj.iter().enumerate() {
            for (i, fi) in fi.iter().enumerate() {
                let a = self.node(ei + i, ej + j);
                let f = fi * fj * self.weights[a];
                weight += f;
                for c in 0..N {
                    sum[c] += f * values[a * N + c];
                }
            }
        }
        sum.map(|s| s / weight)
    }
}

/// Shape functions of a [`NurbsMesh`] at a point.
#[derive(Clone, Debug)]
pub struct ShapeAt {
    pub element: usize,
    /// Control points of the element.
    pub nodes: Vec<usize>,
    /// For each of them the value and the derivatives by the parameters: `u`, `v`, `uu`, `uv`, `vv`.
    pub values: Vec<[f64; 6]>,
}

impl ShapeAt {
    /// Value (0) or derivative (1 to 5) of a field with three components for each control point.
    pub fn sum(&self, field: &[f64], derivative: usize) -> [f64; 3] {
        let mut sum = [0.0; 3];
        for (&a, n) in self.nodes.iter().zip(&self.values) {
            (0..3).for_each(|c| sum[c] += n[derivative] * field[3 * a + c]);
        }
        sum
    }
}

impl NurbsMesh {
    /// Shape functions and their first and second derivatives at the parameters `at`, from 0 to
    /// 1.
    pub fn shape_at(&self, at: [f64; 2]) -> ShapeAt {
        let p = self.degree;
        let along = |dir: usize| {
            let n = self.n[dir];
            let e = ((at[dir] * n as f64) as usize).min(n - 1);
            let b = bernstein(p, at[dir] * n as f64 - e as f64);
            let c = &self.extraction[dir][e];
            let f: Vec<[f64; 3]> = (0..=p)
                .map(|a| {
                    std::array::from_fn(|d| {
                        let sum: f64 = (0..=p).map(|m| c[a * (p + 1) + m] * b[m][d]).sum();
                        sum * (n as f64).powi(d as i32)
                    })
                })
                .collect();
            (e, f)
        };
        let ((ei, fi), (ej, fj)) = (along(0), along(1));
        let element = ei + ej * self.n[0];
        let nn = self.nodes_per_element();
        let nodes: Vec<usize> = (self.conn[element * nn..(element + 1) * nn].iter())
            .map(|&a| a as usize)
            .collect();
        let mut values: Vec<[f64; 6]> = Vec::with_capacity(nn);
        let mut w = [0.0; 6];
        for (k, &a) in nodes.iter().enumerate() {
            let (f, g) = (fi[k % (p + 1)], fj[k / (p + 1)]);
            let all = [
                f[0] * g[0],
                f[1] * g[0],
                f[0] * g[1],
                f[2] * g[0],
                f[1] * g[1],
                f[0] * g[2],
            ];
            let all = all.map(|n| n * self.weights[a]);
            (0..6).for_each(|d| w[d] += all[d]);
            values.push(all);
        }
        // quotient rule
        for n in &mut values {
            let v = n[0] / w[0];
            let u1 = (n[1] - v * w[1]) / w[0];
            let v1 = (n[2] - v * w[2]) / w[0];
            *n = [
                v,
                u1,
                v1,
                (n[3] - 2.0 * u1 * w[1] - v * w[3]) / w[0],
                (n[4] - u1 * w[2] - v1 * w[1] - v * w[4]) / w[0],
                (n[5] - 2.0 * v1 * w[2] - v * w[5]) / w[0],
            ];
        }
        ShapeAt {
            element,
            nodes,
            values,
        }
    }
}

/// A NURBS surface within a model with other elements.
#[derive(Clone, Debug)]
pub struct NurbsPart {
    pub mesh: NurbsMesh,
    /// Node of the model for each control point.
    pub nodes: Vec<u32>,
    /// Element of the model for each element of the mesh.
    pub elements: Vec<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bernstein_derivatives() {
        for p in 1..5 {
            let h = 1e-5;
            let [l, m, r] = [0.3 - h, 0.3, 0.3 + h].map(|r| bernstein(p, r));
            assert!((m.iter().map(|b| b[0]).sum::<f64>() - 1.0).abs() < 1e-14);
            for i in 0..=p {
                assert!(((r[i][0] - l[i][0]) / (2.0 * h) - m[i][1]).abs() < 1e-8);
                assert!(((r[i][1] - l[i][1]) / (2.0 * h) - m[i][2]).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn refinement_keeps_a_sphere() {
        let (az, lat) = (arc(1.5), arc(1.2));
        let sphere = Patch::new([2, 2], |i, j| {
            let (a, b) = (az[i], lat[j]);
            [a[0] * b[0], a[1] * b[0], a[2] * b[1], a[2] * b[2]]
        });
        let coarse = sphere.refine(2, [1, 1]).unwrap();
        for p in 2..5 {
            let mesh = sphere.refine(p, [5, 3]).unwrap();
            assert_eq!(mesh.size(), [5 + p, 3 + p]);
            assert_eq!(mesh.conn.len(), 15 * mesh.nodes_per_element());
            for (u, v) in [
                (0.0, 0.0),
                (0.13, 0.9),
                (0.4, 1.0 / 3.0),
                (0.77, 0.5),
                (1.0, 1.0),
            ] {
                let x: [f64; 3] = mesh.eval(&mesh.coords, u, v);
                let y: [f64; 3] = coarse.eval(&coarse.coords, u, v);
                let r = x.iter().map(|x| x * x).sum::<f64>().sqrt();
                assert!((r - 1.0).abs() < 1e-14);
                assert!(x.iter().zip(y).all(|(x, y)| (x - y).abs() < 1e-14));
            }
        }
        assert!(sphere.refine(1, [2, 2]).is_err());
    }
}
