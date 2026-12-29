//! Finite rotations given by a rotation vector `theta`: axis times angle.
//!
//! ```text
//! R(theta) v = cos(phi) v + a theta x v + b (theta . v) theta        phi = |theta|
//! a = sin(phi) / phi,   b = (1 - cos(phi)) / phi^2
//! ```
//!
//! `R` is a smooth function of `theta`, so forces and stiffness that follow from an
//! energy are plain derivatives by `theta`, and `K` is symmetric. The price is that the
//! derivative of `R` is singular at a full turn, `phi = 2 pi`.

use crate::elements::common::{cross, dot};
use crate::tensor::{Mat3, mat3};

/// WGSL version of [`Rotation`]. There are no trigonometric functions in f64.
pub(super) const WGSL: &str = r#"
struct Rotation { v: vec3<real>, a: vec3<real>, b: vec3<real> };   // theta; a, b and derivatives

fn rotation(theta: vec3<real>) -> Rotation {
    let x = dot(theta, theta);
    var o: Rotation;
    o.v = theta;
    if (x < 1.0) {
        for (var i = 10u; i > 0u; i--) {
            let k = real(i - 1u);
            let ca = -1.0 / ((2.0 * k + 2.0) * (2.0 * k + 3.0));
            let cb = -1.0 / ((2.0 * k + 3.0) * (2.0 * k + 4.0));
            // value, and the first two derivatives by x, of 1 + c x p(x)
            o.a = vec3<real>(1.0 + ca * x * o.a.x, ca * (o.a.x + x * o.a.y), ca * (2.0 * o.a.y + x * o.a.z));
            o.b = vec3<real>(1.0 + cb * x * o.b.x, cb * (o.b.x + x * o.b.y), cb * (2.0 * o.b.y + x * o.b.z));
        }
        o.a *= vec3<real>(1.0, 2.0, 4.0);
        o.b *= vec3<real>(0.5, 1.0, 2.0);
        return o;
    }
    let phi = sqrt(x);
    // series at an eighth of the angle, then doubled three times
    let y = x / 64.0;
    var s = real(1.0);
    var m = real(1.0);   // 1 - cos, over the first term of its series
    for (var i = 12u; i > 0u; i--) {
        let k = real(i - 1u);
        s = 1.0 - y * s / ((2.0 * k + 2.0) * (2.0 * k + 3.0));
        m = 1.0 - y * m / ((2.0 * k + 3.0) * (2.0 * k + 4.0));
    }
    s *= 0.125 * phi;
    m *= 0.5 * y;
    for (var i = 0u; i < 3u; i++) {
        let t = s;
        s = 2.0 * t * (1.0 - m);
        m = 2.0 * t * t;
    }
    o.a.x = s / phi;
    o.b.x = m / x;
    o.a.y = (1.0 - m - o.a.x) / x;
    o.b.y = (o.a.x - 2.0 * o.b.x) / x;
    o.a.z = -(o.a.x + 3.0 * o.a.y) / x;
    o.b.z = (o.a.y - 4.0 * o.b.y) / x;
    return o;
}
// R w - w
fn rotation_change(r: Rotation, w: vec3<real>) -> vec3<real> {
    let t = cross(r.v, w);
    return r.a.x * t + r.b.x * cross(r.v, t);
}
// derivative of R w by component k of theta
fn rotation_derivative(r: Rotation, k: u32, w: vec3<real>) -> vec3<real> {
    var e = vec3<real>(0.0);
    e[k] = 1.0;
    let along = dot(r.v, w);
    return r.v[k] * (r.a.y * cross(r.v, w) + (r.b.y * along) * r.v - r.a.x * w)
        + r.a.x * cross(e, w) + r.b.x * (along * e + w[k] * r.v);
}
// row k of the second derivatives of sum_ij p_ij R_ij by theta; p[i] is a row
fn rotation_hessian(r: Rotation, p: ptr<function, array<vec3<real>, 3>>, k: u32) -> vec3<real> {
    let trace = (*p)[0].x + (*p)[1].y + (*p)[2].z;
    let c = vec3<real>((*p)[2].y - (*p)[1].z, (*p)[0].z - (*p)[2].x, (*p)[1].x - (*p)[0].y);
    let left = r.v.x * (*p)[0] + r.v.y * (*p)[1] + r.v.z * (*p)[2];
    let m = 0.5 * (left + vec3<real>(dot((*p)[0], r.v), dot((*p)[1], r.v), dot((*p)[2], r.v)));
    let tc = dot(r.v, c);
    let tm = dot(r.v, m);
    let row = (*p)[k];
    let column = vec3<real>((*p)[0][k], (*p)[1][k], (*p)[2][k]);
    var h = r.b.x * (row + column)
        + (r.a.z * tc + r.b.z * tm - r.a.y * trace) * r.v[k] * r.v
        + r.v[k] * (r.a.y * c + 2.0 * r.b.y * m) + (r.a.y * c[k] + 2.0 * r.b.y * m[k]) * r.v;
    h[k] += r.a.y * tc + r.b.y * tm - r.a.x * trace;
    return h;
}
"#;

/// A rotation vector with the functions of its length that `R` and its derivatives need.
pub(super) struct Rotation {
    v: [f64; 3],
    /// `a`, `a' / phi` and `(a' / phi)' / phi`, with derivatives by `phi`; likewise `b`.
    a: [f64; 3],
    b: [f64; 3],
}

impl Rotation {
    pub fn new(theta: [f64; 3]) -> Self {
        let x = dot(theta, theta);
        if x < 1.0 {
            // the closed forms cancel for small angles; sum_k (-x)^k / (2 k + n)!
            let series = |n: f64| {
                (0..10).rev().fold([0.0; 3], |p, k| {
                    let c = -1.0 / ((2.0 * k as f64 + n + 1.0) * (2.0 * k as f64 + n + 2.0));
                    [
                        1.0 + c * x * p[0],
                        c * (p[0] + x * p[1]),
                        c * (2.0 * p[1] + x * p[2]),
                    ]
                })
            };
            let (a, b) = (series(1.0), series(2.0));
            return Self {
                v: theta,
                a: [a[0], 2.0 * a[1], 4.0 * a[2]],
                b: [0.5 * b[0], b[1], 2.0 * b[2]],
            };
        }
        let phi = x.sqrt();
        let (a, b) = (phi.sin() / phi, 2.0 * (0.5 * phi).sin().powi(2) / x);
        let (a1, b1) = ((phi.cos() - a) / x, (a - 2.0 * b) / x);
        Self {
            v: theta,
            a: [a, a1, -(a + 3.0 * a1) / x],
            b: [b, b1, (a1 - 4.0 * b1) / x],
        }
    }

    /// `R w - w`, without cancellation for small angles.
    pub fn change(&self, w: [f64; 3]) -> [f64; 3] {
        let t = cross(self.v, w);
        let tt = cross(self.v, t);
        [0, 1, 2].map(|i| self.a[0] * t[i] + self.b[0] * tt[i])
    }

    /// Derivatives of `R w` by the three components of `theta`.
    pub fn derivatives(&self, w: [f64; 3]) -> [[f64; 3]; 3] {
        let (v, a, b) = (self.v, self.a, self.b);
        let (t, along) = (cross(v, w), dot(v, w));
        [0, 1, 2].map(|k| {
            let mut e = [0.0; 3];
            e[k] = 1.0;
            let te = cross(e, w);
            [0, 1, 2].map(|i| {
                v[k] * (a[1] * t[i] + b[1] * along * v[i] - a[0] * w[i])
                    + a[0] * te[i]
                    + b[0] * (along * e[i] + w[k] * v[i])
            })
        })
    }

    /// Second derivatives of `sum_ij p_ij R_ij` by `theta`.
    pub fn hessian(&self, p: &Mat3) -> Mat3 {
        let (v, a, b) = (self.v, self.a, self.b);
        let trace = p[0][0] + p[1][1] + p[2][2];
        let c = [p[2][1] - p[1][2], p[0][2] - p[2][0], p[1][0] - p[0][1]];
        let m = [0, 1, 2].map(|i| {
            (0..3)
                .map(|j| 0.5 * (p[i][j] + p[j][i]) * v[j])
                .sum::<f64>()
        });
        let (tc, tm) = (dot(v, c), dot(v, m));
        mat3(|i, j| {
            let diagonal = if i == j {
                a[1] * tc + b[1] * tm - a[0] * trace
            } else {
                0.0
            };
            diagonal
                + b[0] * (p[i][j] + p[j][i])
                + (a[2] * tc + b[2] * tm - a[1] * trace) * v[i] * v[j]
                + a[1] * (c[i] * v[j] + v[i] * c[j])
                + 2.0 * b[1] * (m[i] * v[j] + v[i] * m[j])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: [f64; 3] = [0.3, -0.8, 0.5];
    const P: Mat3 = [[0.4, -1.1, 0.7], [0.2, 0.9, -0.3], [1.3, 0.1, -0.6]];

    fn rotated(theta: [f64; 3], w: [f64; 3]) -> [f64; 3] {
        let d = Rotation::new(theta).change(w);
        [0, 1, 2].map(|i| w[i] + d[i])
    }

    /// Around the change of formulas at an angle of 1, and up to most of a full turn.
    #[test]
    fn derivatives_match_finite_differences() {
        for angle in [0.0, 1e-3, 0.5, 0.999, 1.001, 2.0, 3.2, 6.0] {
            let axis = [2.0 / 7.0, -3.0 / 7.0, 6.0 / 7.0];
            let theta = axis.map(|x| angle * x);
            let r = Rotation::new(theta);
            let length = rotated(theta, W);
            assert!((dot(length, length) - dot(W, W)).abs() < 1e-14);
            assert!((rotated(theta, axis)[0] - axis[0]).abs() < 1e-14);
            // gradient of p : R from the rows of p
            let gradient = |theta: [f64; 3]| {
                let r = Rotation::new(theta);
                let mut g = [0.0; 3];
                for j in 0..3 {
                    let mut e = [0.0; 3];
                    e[j] = 1.0;
                    let d = r.derivatives(e);
                    (0..3).for_each(|k| g[k] += (0..3).map(|i| P[i][j] * d[k][i]).sum::<f64>());
                }
                g
            };
            let (d, h) = (r.derivatives(W), r.hessian(&P));
            for k in 0..3 {
                let at = |s: f64| {
                    let mut t = theta;
                    t[k] += s;
                    t
                };
                let step = 1e-5;
                let (p, m) = (rotated(at(step), W), rotated(at(-step), W));
                let (gp, gm) = (gradient(at(step)), gradient(at(-step)));
                for i in 0..3 {
                    let fd = (p[i] - m[i]) / (2.0 * step);
                    assert!((d[k][i] - fd).abs() < 1e-9, "{angle}: {} {fd}", d[k][i]);
                    let fd = (gp[i] - gm[i]) / (2.0 * step);
                    assert!((h[k][i] - fd).abs() < 1e-9, "{angle}: {} {fd}", h[k][i]);
                }
            }
        }
    }
}
