//! Triangle with an embedded cohesive crack, plane stress, small strain.
//!
//! The formulation is SKON, the statically and kinematically optimal
//! nonsymmetric one (Jirasek 2000): the crack opening `w` is an extra unknown of
//! each cracked element, eliminated within the element.
//!
//! ```text
//! kinematics    eps = B (d - H w) = B d - sym(grad phi x w)
//! equilibrium   n . sigma = t(w)       sigma = D eps
//! residual      R = A h B^T sigma
//! ```
//!
//! `phi` is the sum of the shape functions of the nodes on the positive side of
//! the crack, where `H = 1`. The kinematics lets the two parts of the element move
//! apart as rigid bodies, without stress in either. The equilibrium is that of the
//! crack with the material next to it. The two use different vectors, `grad phi`
//! and the normal `n`, so the tangent
//!
//! ```text
//! K = A h B^T (D B - D G (Q + dt/dw)^-1 P^T D B)     Q = P^T D G
//! P^T sigma = n . sigma      G w = sym(grad phi x w)
//! ```
//!
//! is not symmetric. The symmetric formulations replace `G` by `P` or `P` by `G`.
//! The first locks when the crack opens wide, the second has a traction that does
//! not balance the stress.
//!
//! The cohesive law is isotropic damage of the crack with exponential softening,
//!
//! ```text
//! k = max over time of sqrt(<w_n>^2 + b^2 w_s^2)       b = shear_ratio
//! t = f(k) / k (w_n, b^2 w_s)      f(k) = f_t exp(-f_t k / G_f)
//! ```
//!
//! rigid until `sqrt(<t_n>^2 + t_s^2 / b^2)` reaches the strength. It unloads to the
//! origin. A crack under compression is closed, `w_n = 0`, and can only slide.
//!
//! The element does not decide where a crack appears. A field tells it, and an
//! element whose `crack_normal` is zero is linear elastic.
//!
//! | field | | |
//! |---|---|---|
//! | `youngs_modulus`, `poisson_ratio`, `thickness` | element | |
//! | `tensile_strength`, `fracture_energy`, `shear_ratio` | element | `f_t`, `G_f` and `b` |
//! | `crack_normal` | element, 2 | unit normal, towards the positive side; 0 if there is no crack |
//! | `crack_side` | element, 3 | `H` at the nodes, 0 or 1 |
//! | `crack_history` | element | `k` at the last converged state, see [`commit`] |
//! | `crack_opening` | element, 2 | output: `w_n` and `w_s` |
//! | `crack_traction` | element, 2 | output: `t_n` and `t_s` |
//! | `crack_max_opening` | element | output: `k` |
//! | `stress` | element, 6 | output: the stress next to the crack |

use crate::data::{GlobalData, names};
use crate::error::Result;
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput};
use crate::plugin::Plugin;
use std::sync::Arc;

/// Halvings of the interval that contains `k`.
const BISECTIONS: usize = 100;

/// The exponential function of the cohesive laws.
pub(super) const EXP_WGSL: &str = r#"
// WGSL has no exp for f64
fn crack_exp(x: real) -> real {
    if (x < -80.0) { return real(0.0); }
    let n = round(f32(x * 1.4426950408889634));
    let r = x - real(n) * 0.6931471805599453;
    var s = real(1.0);
    for (var i = 14u; i > 0u; i--) { s = 1.0 + s * r / real(i); }
    var scale = real(1.0);
    let factor = select(real(0.5), real(2.0), n > 0.0);
    for (var i = 0u; i < u32(abs(n)); i++) { scale *= factor; }
    return s * scale;
}
"#;

const WGSL: &str = r#"
struct Opening { w: vec2<real>, k: real, s: real };

// Opening for the secant stiffness s of the crack.
fn crack_open(q: mat2x2<real>, t: vec2<real>, s: real, b2: real, closed: bool) -> vec2<real> {
    let a = q[0][0] + s;
    let d = q[1][1] + b2 * s;
    if (closed) { return vec2<real>(real(0.0), t.y / d); }
    let det = a * d - q[1][0] * q[0][1];
    return vec2<real>(d * t.x - q[1][0] * t.y, a * t.y - q[0][1] * t.x) / det;
}
fn crack_norm(w: vec2<real>, b2: real) -> real {
    let n = max(w.x, real(0.0));
    return sqrt(n * n + b2 * w.y * w.y);
}
fn crack_solve(q: mat2x2<real>, t: vec2<real>, ft: real, gf: real, b2: real, old: real,
               closed: bool) -> Opening {
    if (old > 0.0) {
        let s = ft * crack_exp(-ft * old / gf) / old;
        let w = crack_open(q, t, s, b2, closed);
        if (crack_norm(w, b2) <= old) { return Opening(w, old, s); }
    }
    var lo = old;
    var hi = max(crack_norm(crack_open(q, t, real(0.0), b2, closed), b2), 2.0 * old);
    for (var i = 0u; i < BISECTIONS; i++) {
        let k = 0.5 * (lo + hi);
        if (k <= lo || k >= hi) { break; }
        let w = crack_open(q, t, ft * crack_exp(-ft * k / gf) / k, b2, closed);
        if (crack_norm(w, b2) > k) { lo = k; } else { hi = k; }
    }
    let s = ft * crack_exp(-ft * hi / gf) / hi;
    return Opening(crack_open(q, t, s, b2, closed), hi, s);
}

fn element_kernel(e: u32) {
    var x: array<vec2<real>, 3>;
    var d: array<vec2<real>, 3>;
    for (var a = 0u; a < 3u; a++) {
        let node = node_of(e, a);
        x[a] = vec2<real>(coords_get(node, 0u), coords_get(node, 1u));
        d[a] = vec2<real>(displacement_get(node, 0u), displacement_get(node, 1u));
    }
    let u = x[1] - x[0];
    let v = x[2] - x[0];
    let det = u.x * v.y - u.y * v.x;
    var g: array<vec2<real>, 3>;
    for (var a = 0u; a < 3u; a++) {
        let edge = x[(a + 2u) % 3u] - x[(a + 1u) % 3u];
        g[a] = vec2<real>(-edge.y, edge.x) / det;
    }
    let vol = 0.5 * det * thickness_get(e, 0u);
    let young = youngs_modulus_get(e, 0u);
    let nu = poisson_ratio_get(e, 0u);
    let c = young / (1.0 - nu * nu);
    let mu = 0.5 * young / (1.0 + nu);
    // columns are the strains xx, yy, xy
    let dm = mat3x3<real>(vec3<real>(c, nu * c, real(0.0)), vec3<real>(nu * c, c, real(0.0)),
                          vec3<real>(real(0.0), real(0.0), mu));

    var db: array<vec3<real>, 6>;       // D B
    var stress = vec3<real>(0.0);
    var phi = vec2<real>(0.0);
    for (var a = 0u; a < 3u; a++) {
        db[2u * a] = dm * vec3<real>(g[a].x, real(0.0), g[a].y);
        db[2u * a + 1u] = dm * vec3<real>(real(0.0), g[a].y, g[a].x);
        stress += db[2u * a] * d[a].x + db[2u * a + 1u] * d[a].y;
        phi += crack_side_get(e, a) * g[a];
    }

    let n = vec2<real>(crack_normal_get(e, 0u), crack_normal_get(e, 1u));
    let old = crack_history_get(e, 0u);
    var w = vec2<real>(0.0);
    var traction = vec2<real>(0.0);
    var k = old;
    // stress due to a unit opening, and d w / d (n . D B d)
    var dg: mat2x3<real>;
    var dw = mat2x2<real>();
    let pn = vec3<real>(n.x * n.x, n.y * n.y, 2.0 * n.x * n.y);
    let ps = vec3<real>(-n.x * n.y, n.x * n.y, n.x * n.x - n.y * n.y);
    if (dot(n, n) > 0.0) {
        let ft = tensile_strength_get(e, 0u);
        let gf = fracture_energy_get(e, 0u);
        let b2 = shear_ratio_get(e, 0u) * shear_ratio_get(e, 0u);
        let m = vec2<real>(-n.y, n.x);
        dg = mat2x3<real>(dm * vec3<real>(phi.x * n.x, phi.y * n.y, phi.x * n.y + phi.y * n.x),
                          dm * vec3<real>(phi.x * m.x, phi.y * m.y, phi.x * m.y + phi.y * m.x));
        let t = vec2<real>(dot(pn, stress), dot(ps, stress));
        traction = t;
        let tn = max(t.x, real(0.0));
        if (old > 0.0 || tn * tn + t.y * t.y / b2 > ft * ft) {
            let q = mat2x2<real>(vec2<real>(dot(pn, dg[0]), dot(ps, dg[0])),
                                 vec2<real>(dot(pn, dg[1]), dot(ps, dg[1])));
            var o = crack_solve(q, t, ft, gf, b2, old, false);
            let closed = o.w.x < 0.0;
            if (closed) { o = crack_solve(q, t, ft, gf, b2, old, true); }
            w = o.w;
            k = o.k;
            traction = vec2<real>(select(o.s * w.x, t.x - q[1][0] * w.y, closed), b2 * o.s * w.y);
            var h = mat2x2<real>(vec2<real>(o.s, real(0.0)), vec2<real>(real(0.0), b2 * o.s));
            if (k > old) {
                let r = vec2<real>(w.x, b2 * w.y) / k; // scaled, as 1 / k^3 overflows in f32
                let slope = -o.s * (ft * k / gf + 1.0);
                h += mat2x2<real>(slope * r.x * r, slope * r.y * r);
            }
            h += q;
            dw = mat2x2<real>(vec2<real>(h[1][1], -h[0][1]), vec2<real>(-h[1][0], h[0][0]))
                * (1.0 / (h[0][0] * h[1][1] - h[1][0] * h[0][1]));
            if (closed) {
                dw = mat2x2<real>(vec2<real>(0.0), vec2<real>(real(0.0), 1.0 / h[1][1]));
            }
            stress -= dg * w;
        }
    }

    for (var j = 0u; j < 6u; j++) {
        // d stress / d d_j
        let ds = db[j] - dg * (dw * vec2<real>(dot(pn, db[j]), dot(ps, db[j])));
        for (var a = 0u; a < 3u; a++) {
            add_k(e, 2u * a, j, vol * (g[a].x * ds.x + g[a].y * ds.z));
            add_k(e, 2u * a + 1u, j, vol * (g[a].y * ds.y + g[a].x * ds.z));
        }
    }
    for (var a = 0u; a < 3u; a++) {
        add_r(e, 2u * a, vol * (g[a].x * stress.x + g[a].y * stress.z));
        add_r(e, 2u * a + 1u, vol * (g[a].y * stress.y + g[a].x * stress.z));
    }
    for (var i = 0u; i < 6u; i++) { stress_set(e, i, real(0.0)); }
    stress_set(e, 0u, stress.x);
    stress_set(e, 1u, stress.y);
    stress_set(e, 3u, stress.z);
    for (var i = 0u; i < 2u; i++) {
        crack_opening_set(e, i, w[i]);
        crack_traction_set(e, i, traction[i]);
    }
    crack_max_opening_set(e, 0u, k);
}
"#;

type V2 = [f64; 2];
type V3 = [f64; 3];
/// Rows of a 2x2 matrix.
type M2 = [[f64; 2]; 2];

fn dot3(a: &V3, b: &V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The cohesive law together with the element around it: `t = Q w + t(w)`.
struct Crack {
    q: M2,
    /// Traction for zero opening.
    t: V2,
    strength: f64,
    energy: f64,
    /// Square of `shear_ratio`.
    b2: f64,
    /// Under compression: no normal opening.
    closed: bool,
}

impl Crack {
    /// `f(k) / k`
    fn secant(&self, k: f64) -> f64 {
        self.strength * (-self.strength * k / self.energy).exp() / k
    }
    /// Opening for the secant stiffness `s`.
    fn open(&self, s: f64) -> V2 {
        let (q, t) = (&self.q, &self.t);
        let a = q[0][0] + s;
        let d = q[1][1] + self.b2 * s;
        if self.closed {
            return [0.0, t[1] / d];
        }
        let det = a * d - q[0][1] * q[1][0];
        [
            (d * t[0] - q[0][1] * t[1]) / det,
            (a * t[1] - q[1][0] * t[0]) / det,
        ]
    }
    fn norm(&self, w: V2) -> f64 {
        (w[0].max(0.0).powi(2) + self.b2 * w[1] * w[1]).sqrt()
    }
    /// Opening and `k`. For a given `k` the opening is linear in `t`, which
    /// leaves one equation, `norm(w(k)) = k`. Unlike Newton's method for `w`,
    /// bisection works from a crack that is still closed, where the secant
    /// stiffness is infinite.
    fn solve(&self, old: f64) -> (V2, f64) {
        if old > 0.0 {
            let w = self.open(self.secant(old));
            if self.norm(w) <= old {
                return (w, old);
            }
        }
        let (mut lo, mut hi) = (old, self.norm(self.open(0.0)).max(2.0 * old));
        for _ in 0..BISECTIONS {
            let k = 0.5 * (lo + hi);
            if k <= lo || k >= hi {
                break;
            }
            if self.norm(self.open(self.secant(k))) > k {
                lo = k;
            } else {
                hi = k;
            }
        }
        (self.open(self.secant(hi)), hi)
    }
}

/// Triangle with an embedded crack, `t3_embedded_crack`; see the
/// [module docs](self).
pub struct EmbeddedCrack;

impl ElementKernel for EmbeddedCrack {
    fn name(&self) -> &str {
        "t3_embedded_crack"
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some(3)
    }
    fn dim(&self) -> Option<usize> {
        Some(2)
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            FieldSpec::node(names::DISPLACEMENT, 2),
            FieldSpec::element("youngs_modulus", 1).with_default(1.0),
            FieldSpec::element("poisson_ratio", 1).with_default(0.3),
            FieldSpec::element("thickness", 1).with_default(1.0),
            FieldSpec::element("tensile_strength", 1).with_default(1.0),
            FieldSpec::element("fracture_energy", 1).with_default(1.0),
            FieldSpec::element("shear_ratio", 1).with_default(1.0),
            FieldSpec::element("crack_normal", 2),
            FieldSpec::element("crack_side", 3),
            FieldSpec::element("crack_history", 1),
            FieldSpec::element("crack_opening", 2),
            FieldSpec::element("crack_traction", 2),
            FieldSpec::element("crack_max_opening", 1),
            FieldSpec::element("stress", 6),
        ]
    }
    fn wgsl(&self) -> String {
        format!("const BISECTIONS: u32 = {BISECTIONS}u;\n{EXP_WGSL}{WGSL}")
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        Some(self)
    }
}

impl CpuElementKernel for EmbeddedCrack {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let value = |name: &str| data.field(name).unwrap().get(e, 0);
        let u = data.field(names::DISPLACEMENT).unwrap();
        let nodes = data.element_nodes(e);
        let x = [0, 1, 2].map(|a| data.coords().entity(nodes[a] as usize));
        let (det, g) = gradients(x);
        let vol = 0.5 * det * value("thickness");
        let (young, nu) = (value("youngs_modulus"), value("poisson_ratio"));
        let c = young / (1.0 - nu * nu);
        let mu = 0.5 * young / (1.0 + nu);
        let elastic = |e: V3| -> V3 { [c * (e[0] + nu * e[1]), c * (nu * e[0] + e[1]), mu * e[2]] };
        // stress for the displacement gradient g x w
        let gradient =
            |g: V2, w: V2| elastic([g[0] * w[0], g[1] * w[1], g[0] * w[1] + g[1] * w[0]]);

        let db: [V3; 6] = std::array::from_fn(|j| {
            let mut unit = [0.0; 2];
            unit[j % 2] = 1.0;
            gradient(g[j / 2], unit)
        });
        let mut stress = [0.0; 3];
        for (j, db) in db.iter().enumerate() {
            let d = u.get(nodes[j / 2] as usize, j % 2);
            (0..3).for_each(|i| stress[i] += db[i] * d);
        }

        let normal = data.field("crack_normal").unwrap().entity(e);
        let old = value("crack_history");
        let (mut w, mut traction, mut k) = ([0.0; 2], [0.0; 2], old);
        // d stress / d d
        let mut ds = db;
        if normal != [0.0; 2] {
            let n = [normal[0], normal[1]];
            let m = [-n[1], n[0]];
            let project = |s: &V3| {
                [
                    dot3(&[n[0] * n[0], n[1] * n[1], 2.0 * n[0] * n[1]], s),
                    dot3(&[-n[0] * n[1], n[0] * n[1], n[0] * n[0] - n[1] * n[1]], s),
                ]
            };
            let side = data.field("crack_side").unwrap().entity(e);
            let phi = [0, 1].map(|i| (0..3).map(|a| side[a] * g[a][i]).sum::<f64>());
            let dg = [gradient(phi, n), gradient(phi, m)];
            let (qn, qs) = (project(&dg[0]), project(&dg[1]));
            let mut crack = Crack {
                q: [[qn[0], qs[0]], [qn[1], qs[1]]],
                t: project(&stress),
                strength: value("tensile_strength"),
                energy: value("fracture_energy"),
                b2: value("shear_ratio").powi(2),
                closed: false,
            };
            traction = crack.t;
            let [tn, ts] = crack.t;
            let load = tn.max(0.0).powi(2) + ts * ts / crack.b2;
            if old > 0.0 || load > crack.strength.powi(2) {
                (w, k) = crack.solve(old);
                if w[0] < 0.0 {
                    crack.closed = true;
                    (w, k) = crack.solve(old);
                }
                let s = crack.secant(k);
                let normal = match crack.closed {
                    true => tn - crack.q[0][1] * w[1],
                    false => s * w[0],
                };
                traction = [normal, crack.b2 * s * w[1]];
                // Q + dt/dw
                let mut h = crack.q;
                h[0][0] += s;
                h[1][1] += crack.b2 * s;
                if k > old {
                    let r = [w[0] / k, crack.b2 * w[1] / k];
                    let slope = -s * (crack.strength * k / crack.energy + 1.0);
                    (0..4).for_each(|i| h[i / 2][i % 2] += slope * r[i / 2] * r[i % 2]);
                }
                let det = h[0][0] * h[1][1] - h[0][1] * h[1][0];
                for ds in &mut ds {
                    let t = project(ds);
                    let dw = match crack.closed {
                        true => [0.0, t[1] / h[1][1]],
                        false => [
                            (h[1][1] * t[0] - h[0][1] * t[1]) / det,
                            (h[0][0] * t[1] - h[1][0] * t[0]) / det,
                        ],
                    };
                    (0..3).for_each(|i| ds[i] -= dg[0][i] * dw[0] + dg[1][i] * dw[1]);
                }
                (0..3).for_each(|i| stress[i] -= dg[0][i] * w[0] + dg[1][i] * w[1]);
            }
        }

        let force = |s: &V3, i: usize| {
            let g = g[i / 2];
            vol * match i % 2 {
                0 => g[0] * s[0] + g[1] * s[2],
                _ => g[1] * s[1] + g[0] * s[2],
            }
        };
        out.re = (0..6).map(|i| force(&stress, i)).collect();
        out.ke = (0..36).map(|ij| force(&ds[ij % 6], ij / 6)).collect();
        let full = vec![stress[0], stress[1], 0.0, stress[2], 0.0, 0.0];
        for (name, v) in [
            ("stress", full),
            ("crack_opening", w.to_vec()),
            ("crack_traction", traction.to_vec()),
            ("crack_max_opening", vec![k]),
        ] {
            out.field_writes.push((name.into(), v));
        }
    }
}

/// Twice the area and the gradients of the shape functions.
fn gradients(x: [&[f64]; 3]) -> (f64, [V2; 3]) {
    let d = |a: usize, b: usize, i: usize| x[a][i] - x[b][i];
    let det = d(1, 0, 0) * d(2, 0, 1) - d(1, 0, 1) * d(2, 0, 0);
    let g = [(2, 1), (0, 2), (1, 0)].map(|(a, b)| [-d(a, b, 1) / det, d(a, b, 0) / det]);
    (det, g)
}

/// Accept the last assembled state, which must be an equilibrium: from now on
/// cracks remember their opening.
pub fn commit(data: &mut GlobalData) -> Result<()> {
    let k = data.field("crack_max_opening")?.data.clone();
    data.field_mut("crack_history")?.data = k;
    Ok(())
}

/// Plugin providing [`EmbeddedCrack`].
pub struct EmbeddedCrackPlugin;

impl Plugin for EmbeddedCrackPlugin {
    fn name(&self) -> &str {
        "t3_embedded_crack"
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![Arc::new(EmbeddedCrack)]
    }
}
