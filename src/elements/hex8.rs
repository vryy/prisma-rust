//! 8-node trilinear hexahedron, small strain, 2x2x2 Gauss quadrature, with any
//! [`ConstitutiveLaw`].
//!
//! Node order (natural coordinates):
//! `(-,-,-) (+,-,-) (+,+,-) (-,+,-) (-,-,+) (+,-,+) (+,+,+) (-,+,+)`.
//! Gauss points are numbered the same way.
//!
//! For a law named `foo` the kernel is `hex8_foo`.
//!
//! Reads:  `coords`, `displacement`, the law's fields, `hex8_foo_state_old`
//! Writes: `R += f_int`, `K += k_e`, `stress` (elem, Voigt xx yy zz xy yz xz,
//!         averaged over Gauss points), `hex8_foo_state`
//!
//! The two state fields (elem, `8 * num_state`, Gauss point major) exist only
//! for laws with history. Such a law also needs the kernel `hex8_foo_commit`
//! on the block, which copies `state` to `state_old` in the
//! [`COMMIT_STATE`] stage.

use crate::constitutive::{COMMIT_STATE, ConstitutiveLaw, MaterialPoint, material_point_wgsl};
use crate::data::{GlobalData, names};
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput, Stage};
use crate::materials::LinearElastic;
use crate::plugin::Plugin;
use std::sync::Arc;

const NQP: usize = 8;

const WGSL: &str = r#"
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

fn element_kernel(e: u32) {
    var x: array<vec3<real>, 8>;
    var u: array<vec3<real>, 8>;
    for (var a = 0u; a < 8u; a++) {
        let n = node_of(e, a);
        x[a] = vec3<real>(coords_get(n, 0u), coords_get(n, 1u), coords_get(n, 2u));
        u[a] = vec3<real>(displacement_get(n, 0u), displacement_get(n, 1u), displacement_get(n, 2u));
    }

    var g: array<vec3<real>, 64>;   // g[q*8+a] = grad N_a at Gauss point q
    // det J * tangent (unit Gauss weights), row i at q*6+i, split by strain columns
    var wcn: array<vec3<real>, 48>; // xx yy zz
    var wcs: array<vec3<real>, 48>; // xy yz xz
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

        var h0 = vec3<real>(0.0);   // hj = du/dx_j
        var h1 = vec3<real>(0.0);
        var h2 = vec3<real>(0.0);
        for (var a = 0u; a < 8u; a++) {
            let ga = jit * dn[a];
            g[q * 8u + a] = ga;
            h0 += u[a] * ga.x;  h1 += u[a] * ga.y;  h2 += u[a] * ga.z;
        }

        var mp = MaterialPoint();
        mp.elem = e;
        mp.qp = q;
        mp.strain[0] = h0.x;         mp.strain[1] = h1.y;         mp.strain[2] = h2.z;
        mp.strain[3] = h1.x + h0.y;  mp.strain[4] = h2.y + h1.z;  mp.strain[5] = h2.x + h0.z;
        hex8_load_state(&mp);
        constitutive_law(&mp);
        hex8_store_state(&mp);

        let s0 = vec3<real>(mp.stress[0], mp.stress[3], mp.stress[5]);
        let s1 = vec3<real>(mp.stress[3], mp.stress[1], mp.stress[4]);
        let s2 = vec3<real>(mp.stress[5], mp.stress[4], mp.stress[2]);
        for (var a = 0u; a < 8u; a++) {
            let ga = g[q * 8u + a];
            fint[a] += (s0 * ga.x + s1 * ga.y + s2 * ga.z) * detj;
        }
        for (var c = 0u; c < 6u; c++) { sig_avg[c] += 0.125 * mp.stress[c]; }
        for (var i = 0u; i < 6u; i++) {
            let c = 6u * i;
            wcn[q * 6u + i] = detj * vec3<real>(mp.tangent[c], mp.tangent[c + 1u], mp.tangent[c + 2u]);
            wcs[q * 6u + i] = detj * vec3<real>(mp.tangent[c + 3u], mp.tangent[c + 4u], mp.tangent[c + 5u]);
        }
    }

    for (var a = 0u; a < 8u; a++) {
        for (var i = 0u; i < 3u; i++) { add_r(e, 3u * a + i, fint[a][i]); }
    }
    // K_ab = sum_q B_a^T (w C) B_b; C may be unsymmetric
    var cb: array<vec3<real>, 48>;  // cb[q*6+i] = row i of w C B_b
    for (var b = 0u; b < 8u; b++) {
        for (var q = 0u; q < 8u; q++) {
            let gb = g[q * 8u + b];
            for (var i = 0u; i < 6u; i++) {
                let n = wcn[q * 6u + i];
                let s = wcs[q * 6u + i];
                cb[q * 6u + i] = n * gb + s.xxy * gb.yxy + s.zyz * gb.zzx;
            }
        }
        for (var a = 0u; a < 8u; a++) {
            var k0 = vec3<real>(0.0);   // ki = row i of K_ab
            var k1 = vec3<real>(0.0);
            var k2 = vec3<real>(0.0);
            for (var q = 0u; q < 8u; q++) {
                let ga = g[q * 8u + a];
                let r = q * 6u;
                k0 += ga.x * cb[r]      + ga.y * cb[r + 3u] + ga.z * cb[r + 5u];
                k1 += ga.y * cb[r + 1u] + ga.x * cb[r + 3u] + ga.z * cb[r + 4u];
                k2 += ga.z * cb[r + 2u] + ga.y * cb[r + 4u] + ga.x * cb[r + 5u];
            }
            for (var k = 0u; k < 3u; k++) {
                add_k(e, 3u * a,      3u * b + k, k0[k]);
                add_k(e, 3u * a + 1u, 3u * b + k, k1[k]);
                add_k(e, 3u * a + 2u, 3u * b + k, k2[k]);
            }
        }
    }
    for (var c = 0u; c < 6u; c++) { stress_set(e, c, sig_avg[c]); }
}
"#;

/// Hex8 element with a given constitutive law.
pub struct Hex8 {
    name: String,
    law: Arc<dyn ConstitutiveLaw>,
}

impl Hex8 {
    pub fn new(law: impl ConstitutiveLaw + 'static) -> Self {
        Self::from_arc(Arc::new(law))
    }
    pub fn from_arc(law: Arc<dyn ConstitutiveLaw>) -> Self {
        Self {
            name: format!("hex8_{}", law.name()),
            law,
        }
    }
    fn state(&self) -> String {
        format!("{}_state", self.name)
    }
    fn state_old(&self) -> String {
        format!("{}_state_old", self.name)
    }
    fn commit_name(&self) -> String {
        format!("{}_commit", self.name)
    }
    /// The kernel that commits the history, if the law has any.
    fn commit_kernel(&self) -> Option<CommitState> {
        let ns = self.law.num_state();
        (ns > 0).then(|| CommitState {
            name: self.commit_name(),
            state: self.state(),
            state_old: self.state_old(),
            ncomp: NQP * ns,
        })
    }
}

impl ElementKernel for Hex8 {
    fn name(&self) -> &str {
        &self.name
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some(8)
    }
    fn dim(&self) -> Option<usize> {
        Some(3)
    }
    fn fields(&self) -> Vec<FieldSpec> {
        let mut f = self.law.fields();
        f.push(FieldSpec::element("stress", 6));
        if let Some(c) = self.commit_kernel() {
            f.extend(c.fields());
        }
        f
    }
    fn required_kernels(&self) -> Vec<String> {
        self.commit_kernel().map(|c| c.name).into_iter().collect()
    }
    fn wgsl(&self) -> String {
        let ns = self.law.num_state();
        let (load, store) = if ns == 0 {
            (String::new(), String::new())
        } else {
            let each = |body: String| format!("for (var i = 0u; i < NUM_STATE; i++) {{ {body} }}");
            let at = "(*mp).elem, (*mp).qp * NUM_STATE + i";
            (
                each(format!("(*mp).state[i] = {}_get({at});", self.state_old())),
                each(format!("{}_set({at}, (*mp).state[i]);", self.state())),
            )
        };
        format!(
            "{}fn hex8_load_state(mp: ptr<function, MaterialPoint>) {{ {load} }}\n\
             fn hex8_store_state(mp: ptr<function, MaterialPoint>) {{ {store} }}\n\
             // ---- constitutive law ----\n{}\n// ---- element ----\n{WGSL}",
            material_point_wgsl(ns),
            self.law.wgsl(),
        )
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        self.law.cpu().map(|_| self as &dyn CpuElementKernel)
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

/// Voigt index of the stress component `(i, j)`.
const VOIGT: [[usize; 3]; 3] = [[0, 3, 5], [3, 1, 4], [5, 4, 2]];

impl CpuElementKernel for Hex8 {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let law = self.law.cpu().expect("checked in ElementKernel::cpu");
        let ns = self.law.num_state();
        let state_old = match ns {
            0 => &[][..],
            _ => data.field(&self.state_old()).unwrap().entity(e),
        };
        let mut state = Vec::with_capacity(NQP * ns);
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
        out.ke = vec![0.0; 24 * 24];
        out.re = vec![0.0; 24];
        let mut sig_avg = [0.0; 6];
        for q in 0..NQP {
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
            let mut g = [[0.0; 3]; 8];
            let mut h = [[0.0; 3]; 3]; // h[i][j] = du_i/dx_j
            for a in 0..8 {
                let mut ga = [0.0; 3];
                for j in 0..3 {
                    for i in 0..3 {
                        ga[i] += jit[j][i] * dn[a][j] / det;
                    }
                }
                g[a] = ga;
                for i in 0..3 {
                    for j in 0..3 {
                        h[i][j] += u[a][i] * ga[j];
                    }
                }
            }
            let mut mp = MaterialPoint {
                elem: e,
                qp: q,
                strain: [
                    h[0][0],
                    h[1][1],
                    h[2][2],
                    h[0][1] + h[1][0],
                    h[1][2] + h[2][1],
                    h[0][2] + h[2][0],
                ],
                stress: [0.0; 6],
                tangent: [[0.0; 6]; 6],
                state: state_old[q * ns..(q + 1) * ns].to_vec(),
            };
            law.evaluate(data, &mut mp);
            assert_eq!(mp.state.len(), ns, "{}: state resized", self.name);
            state.extend_from_slice(&mp.state);

            for a in 0..8 {
                for i in 0..3 {
                    for j in 0..3 {
                        out.re[3 * a + i] += mp.stress[VOIGT[i][j]] * g[a][j] * det;
                    }
                }
            }
            for c in 0..6 {
                sig_avg[c] += 0.125 * mp.stress[c];
            }
            // K_{ai,bk} += w g_aj C_{ij,kl} g_bl
            for b in 0..8 {
                let mut cb = [[0.0; 3]; 6]; // w C B_b
                for (row, c) in cb.iter_mut().zip(&mp.tangent) {
                    for k in 0..3 {
                        for l in 0..3 {
                            row[k] += det * c[VOIGT[k][l]] * g[b][l];
                        }
                    }
                }
                for a in 0..8 {
                    for i in 0..3 {
                        for k in 0..3 {
                            for j in 0..3 {
                                out.ke[(3 * a + i) * 24 + 3 * b + k] +=
                                    g[a][j] * cb[VOIGT[i][j]][k];
                            }
                        }
                    }
                }
            }
        }
        out.field_writes.push(("stress".into(), sig_avg.to_vec()));
        if ns > 0 {
            out.field_writes.push((self.state(), state));
        }
    }
}

/// Accepts the current history: `state_old = state`.
struct CommitState {
    name: String,
    state: String,
    state_old: String,
    ncomp: usize,
}

impl ElementKernel for CommitState {
    fn name(&self) -> &str {
        &self.name
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some(8)
    }
    fn dim(&self) -> Option<usize> {
        Some(3)
    }
    fn stage(&self) -> Stage {
        COMMIT_STATE
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            FieldSpec::element(&self.state, self.ncomp),
            FieldSpec::element(&self.state_old, self.ncomp),
        ]
    }
    fn wgsl(&self) -> String {
        format!(
            "fn element_kernel(e: u32) {{
    for (var i = 0u; i < {n}u; i++) {{ {old}_set(e, i, {new}_get(e, i)); }}
}}",
            n = self.ncomp,
            old = self.state_old,
            new = self.state,
        )
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        Some(self)
    }
}

impl CpuElementKernel for CommitState {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let s = data.field(&self.state).unwrap().entity(e).to_vec();
        out.field_writes.push((self.state_old.clone(), s));
    }
}

/// Plugin providing [`Hex8`] with a constitutive law: the kernel `hex8_<law>`
/// and, for laws with history, `hex8_<law>_commit`.
pub struct Hex8Plugin {
    name: String,
    law: Arc<dyn ConstitutiveLaw>,
}

impl Hex8Plugin {
    pub fn new(law: impl ConstitutiveLaw + 'static) -> Self {
        Self {
            name: format!("hex8-{}", law.name()),
            law: Arc::new(law),
        }
    }
}

impl Plugin for Hex8Plugin {
    fn name(&self) -> &str {
        &self.name
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        let elem = Hex8::from_arc(self.law.clone());
        let mut k: Vec<Arc<dyn ElementKernel>> = Vec::new();
        if let Some(c) = elem.commit_kernel() {
            k.push(Arc::new(c));
        }
        k.push(Arc::new(elem));
        k
    }
}

/// Plugin providing `hex8_elastic`: [`Hex8`] with [`LinearElastic`].
pub struct ElasticityPlugin;

impl Plugin for ElasticityPlugin {
    fn name(&self) -> &str {
        "linear-elasticity"
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![Arc::new(Hex8::new(LinearElastic))]
    }
}
