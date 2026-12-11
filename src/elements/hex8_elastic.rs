//! 8-node trilinear hexahedron, small-strain isotropic linear elasticity,
//! 2x2x2 Gauss quadrature.
//!
//! Node order (natural coordinates):
//! `(-,-,-) (+,-,-) (+,+,-) (-,+,-) (-,-,+) (+,-,+) (+,+,+) (-,+,+)`.
//!
//! Reads:  `coords`, `displacement`, `youngs_modulus` (elem), `poisson_ratio` (elem)
//! Writes: `R += f_int`, `K += k_e`, `stress` (elem, Voigt xx yy zz xy yz xz,
//!         averaged over Gauss points).

use crate::data::{GlobalData, names};
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput};
use crate::plugin::Plugin;
use std::sync::Arc;

pub const KERNEL_NAME: &str = "hex8_elastic";

pub const WGSL: &str = r#"
const HEX8_GP: real = 0.5773502691896258;

// natural coordinates of node a (also used for Gauss point q)
fn hex8_sign(a: u32) -> vec3<real> {
    return vec3<real>(
        select(real(-1.0), real(1.0), ((a + 1u) & 2u) != 0u),
        select(real(-1.0), real(1.0), (a & 2u) != 0u),
        select(real(-1.0), real(1.0), a >= 4u));
}

fn hex8_dshape(s: vec3<real>, xi: vec3<real>) -> vec3<real> {
    return 0.125 * vec3<real>(
        s.x * (1.0 + s.y * xi.y) * (1.0 + s.z * xi.z),
        s.y * (1.0 + s.x * xi.x) * (1.0 + s.z * xi.z),
        s.z * (1.0 + s.x * xi.x) * (1.0 + s.y * xi.y));
}

fn outer3(p: vec3<real>, q: vec3<real>) -> mat3x3<real> {
    // m[col k][row i] = p_i q_k
    return mat3x3<real>(p * q.x, p * q.y, p * q.z);
}

fn element_kernel(e: u32) {
    let E  = youngs_modulus_get(e, 0u);
    let nu = poisson_ratio_get(e, 0u);
    let lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu  = E / (2.0 * (1.0 + nu));
    let I3 = mat3x3<real>(vec3<real>(1.0, 0.0, 0.0), vec3<real>(0.0, 1.0, 0.0), vec3<real>(0.0, 0.0, 1.0));

    var x: array<vec3<real>, 8>;
    var u: array<vec3<real>, 8>;
    for (var a = 0u; a < 8u; a++) {
        let n = node_of(e, a);
        x[a] = vec3<real>(coords_get(n, 0u), coords_get(n, 1u), coords_get(n, 2u));
        u[a] = vec3<real>(displacement_get(n, 0u), displacement_get(n, 1u), displacement_get(n, 2u));
    }

    var g: array<vec3<real>, 64>;   // g[q*8+a] = grad N_a at Gauss point q
    var w: array<real, 8>;          // det J (unit Gauss weights)
    var fint: array<vec3<real>, 8>;
    var sig_avg: array<real, 6>;

    for (var q = 0u; q < 8u; q++) {
        let xi = hex8_sign(q) * HEX8_GP;
        var dn: array<vec3<real>, 8>;
        var c0 = vec3<real>(0.0);
        var c1 = vec3<real>(0.0);
        var c2 = vec3<real>(0.0);
        for (var a = 0u; a < 8u; a++) {
            let d = hex8_dshape(hex8_sign(a), xi);
            dn[a] = d;
            c0 += x[a] * d.x;  c1 += x[a] * d.y;  c2 += x[a] * d.z;   // columns of J
        }
        let detj = dot(c0, cross(c1, c2));
        let jit = mat3x3<real>(cross(c1, c2), cross(c2, c0), cross(c0, c1)) * (1.0 / detj); // J^{-T}
        w[q] = detj;

        var H = mat3x3<real>(vec3<real>(0.0), vec3<real>(0.0), vec3<real>(0.0)); // H[j][i] = du_i/dx_j
        for (var a = 0u; a < 8u; a++) {
            let ga = jit * dn[a];
            g[q * 8u + a] = ga;
            H += outer3(u[a], ga);
        }
        let eps = 0.5 * (H + transpose(H));
        let sig = lam * (H[0][0] + H[1][1] + H[2][2]) * I3 + 2.0 * mu * eps;
        for (var a = 0u; a < 8u; a++) {
            fint[a] += (sig * g[q * 8u + a]) * detj;
        }
        sig_avg[0] += 0.125 * sig[0][0];  sig_avg[1] += 0.125 * sig[1][1];
        sig_avg[2] += 0.125 * sig[2][2];  sig_avg[3] += 0.125 * sig[1][0];
        sig_avg[4] += 0.125 * sig[2][1];  sig_avg[5] += 0.125 * sig[2][0];
    }

    for (var a = 0u; a < 8u; a++) {
        for (var i = 0u; i < 3u; i++) { add_r(e, 3u * a + i, fint[a][i]); }
    }
    // K_{ai,bk} = sum_q w (lam ga_i gb_k + mu (delta_ik ga.gb + ga_k gb_i))
    for (var a = 0u; a < 8u; a++) {
        for (var b = 0u; b < 8u; b++) {
            var kab = mat3x3<real>(vec3<real>(0.0), vec3<real>(0.0), vec3<real>(0.0));
            for (var q = 0u; q < 8u; q++) {
                let ga = g[q * 8u + a];
                let gb = g[q * 8u + b];
                kab += w[q] * (lam * outer3(ga, gb) + mu * (dot(ga, gb) * I3 + outer3(gb, ga)));
            }
            for (var i = 0u; i < 3u; i++) {
                for (var k = 0u; k < 3u; k++) { add_k(e, 3u * a + i, 3u * b + k, kab[k][i]); }
            }
        }
    }
    for (var c = 0u; c < 6u; c++) { stress_set(e, c, sig_avg[c]); }
}
"#;

pub struct Hex8Elastic;

impl ElementKernel for Hex8Elastic {
    fn name(&self) -> &str {
        KERNEL_NAME
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some(8)
    }
    fn dim(&self) -> Option<usize> {
        Some(3)
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            FieldSpec::element("youngs_modulus", 1).with_default(1.0),
            FieldSpec::element("poisson_ratio", 1).with_default(0.3),
            FieldSpec::element("stress", 6),
        ]
    }
    fn wgsl(&self) -> String {
        WGSL.to_string()
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        Some(self)
    }
}

fn sign(a: usize) -> [f64; 3] {
    let s = |b: bool| if b { 1.0 } else { -1.0 };
    [s((a + 1) & 2 != 0), s(a & 2 != 0), s(a >= 4)]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl CpuElementKernel for Hex8Elastic {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let em = data.field("youngs_modulus").unwrap().get(e, 0);
        let nu = data.field("poisson_ratio").unwrap().get(e, 0);
        let lam = em * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let mu = em / (2.0 * (1.0 + nu));
        let xf = data.coords();
        let uf = data.field(names::DISPLACEMENT).unwrap();
        let nodes = data.element_nodes(e);
        let x: Vec<[f64; 3]> = nodes
            .iter()
            .map(|&n| [0, 1, 2].map(|c| xf.get(n as usize, c)))
            .collect();
        let u: Vec<[f64; 3]> = nodes
            .iter()
            .map(|&n| [0, 1, 2].map(|c| uf.get(n as usize, c)))
            .collect();

        let gp = 1.0 / 3f64.sqrt();
        let mut g = [[[0.0; 3]; 8]; 8];
        let mut w = [0.0; 8];
        out.ke = vec![0.0; 24 * 24];
        out.re = vec![0.0; 24];
        let mut sig_avg = [0.0; 6];
        for q in 0..8 {
            let xi = sign(q).map(|v| v * gp);
            let mut cols = [[0.0; 3]; 3];
            let mut dn = [[0.0; 3]; 8];
            for a in 0..8 {
                let s = sign(a);
                dn[a] = [
                    0.125 * s[0] * (1.0 + s[1] * xi[1]) * (1.0 + s[2] * xi[2]),
                    0.125 * s[1] * (1.0 + s[0] * xi[0]) * (1.0 + s[2] * xi[2]),
                    0.125 * s[2] * (1.0 + s[0] * xi[0]) * (1.0 + s[1] * xi[1]),
                ];
                for j in 0..3 {
                    for i in 0..3 {
                        cols[j][i] += x[a][i] * dn[a][j];
                    }
                }
            }
            let det = dot(cols[0], cross(cols[1], cols[2]));
            let jit = [
                cross(cols[1], cols[2]),
                cross(cols[2], cols[0]),
                cross(cols[0], cols[1]),
            ];
            w[q] = det;
            let mut h = [[0.0; 3]; 3]; // h[i][j] = du_i/dx_j
            for a in 0..8 {
                let mut ga = [0.0; 3];
                for j in 0..3 {
                    for i in 0..3 {
                        ga[i] += jit[j][i] * dn[a][j] / det;
                    }
                }
                g[q][a] = ga;
                for i in 0..3 {
                    for j in 0..3 {
                        h[i][j] += u[a][i] * ga[j];
                    }
                }
            }
            let tr = h[0][0] + h[1][1] + h[2][2];
            let mut sig = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    sig[i][j] = mu * (h[i][j] + h[j][i]) + if i == j { lam * tr } else { 0.0 };
                }
            }
            for a in 0..8 {
                for i in 0..3 {
                    out.re[3 * a + i] += dot(sig[i], g[q][a]) * det;
                }
            }
            for (k, (i, j)) in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
                .into_iter()
                .enumerate()
            {
                sig_avg[k] += 0.125 * sig[i][j];
            }
        }
        for a in 0..8 {
            for b in 0..8 {
                for q in 0..8 {
                    let (ga, gb) = (g[q][a], g[q][b]);
                    let gg = dot(ga, gb);
                    for i in 0..3 {
                        for k in 0..3 {
                            let v = lam * ga[i] * gb[k]
                                + mu * (if i == k { gg } else { 0.0 } + ga[k] * gb[i]);
                            out.ke[(3 * a + i) * 24 + 3 * b + k] += w[q] * v;
                        }
                    }
                }
            }
        }
        out.field_writes.push(("stress".into(), sig_avg.to_vec()));
    }
}

/// Plugin providing [`Hex8Elastic`].
pub struct ElasticityPlugin;

impl Plugin for ElasticityPlugin {
    fn name(&self) -> &str {
        "linear-elasticity"
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![Arc::new(Hex8Elastic)]
    }
}
