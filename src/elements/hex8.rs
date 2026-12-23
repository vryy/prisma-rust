//! 8-node trilinear hexahedron, 2x2x2 Gauss quadrature, with any
//! [`Kinematics`] and [`ConstitutiveLaw`].
//!
//! Node order (natural coordinates):
//! `(-,-,-) (+,-,-) (+,+,-) (-,+,-) (-,-,+) (+,-,+) (+,+,+) (-,+,+)`.
//! Gauss points are numbered the same way.
//!
//! For a law named `foo` the kernel is `hex8_foo` in small strain, and
//! `hex8_<kinematics>_foo` when built with [`Hex8::with_kinematics`].
//!
//! Reads:  `coords`, `displacement`, the fields of the law and the kinematics,
//!         `hex8_foo_state_old`
//! Writes: `R += f_int`, `K += k_e`, `stress` (elem, Voigt xx yy zz xy yz xz,
//!         averaged over Gauss points; the measure the law returns),
//!         `hex8_foo_state`
//!
//! The two state fields (elem, Gauss point major, the kinematics' history
//! before the law's) exist only if either has history. The block then also needs the kernel `hex8_foo_commit`
//! on the block, which copies `state` to `state_old` in the
//! [`COMMIT_STATE`] stage.

use crate::constitutive::{COMMIT_STATE, ConstitutiveLaw, MaterialPoint, material_point_wgsl};
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput, Stage};
use crate::kinematics::{IDENTITY, KinematicPoint, Kinematics, SmallStrain, kinematic_point_wgsl};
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

    var g: array<vec3<real>, 64>;   // g[q*8+a] = grad_map * grad N_a at Gauss point q
    var wsig: array<mat3x3<real>, 8>;   // w * stress
    var amap: array<mat3x3<real>, 8>;   // disp_map
    // w * tangent, row i at q*6+i, split by strain columns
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

        var kp = kinematic_point(e, q, mat3x3<real>(h0, h1, h2));
        var mp = MaterialPoint();
        hex8_load_state(e, q, &kp, &mp);
        kinematics(&kp);
        mp.elem = e;
        mp.qp = q;
        mp.strain = kp.strain;
        mp.def_grad = kp.def_grad;
        constitutive_law(&mp);
        hex8_store_state(e, q, &kp, &mp);
        let w = detj * kp.vol;      // unit Gauss weights

        let s0 = vec3<real>(mp.stress[0], mp.stress[3], mp.stress[5]);
        let s1 = vec3<real>(mp.stress[3], mp.stress[1], mp.stress[4]);
        let s2 = vec3<real>(mp.stress[5], mp.stress[4], mp.stress[2]);
        let ws = mat3x3<real>(s0, s1, s2) * w;
        if (USE_GEOMETRIC) { wsig[q] = ws; }
        if (USE_DISP_MAP) { amap[q] = kp.disp_map; }
        for (var a = 0u; a < 8u; a++) {
            if (USE_GRAD_MAP) { g[q * 8u + a] = kp.grad_map * g[q * 8u + a]; }
            var f = ws * g[q * 8u + a];
            if (USE_DISP_MAP) { f = kp.disp_map * f; }
            fint[a] += f;
        }
        for (var c = 0u; c < 6u; c++) { sig_avg[c] += 0.125 * mp.stress[c]; }
        for (var i = 0u; i < 6u; i++) {
            let c = 6u * i;
            wcn[q * 6u + i] = w * vec3<real>(mp.tangent[c], mp.tangent[c + 1u], mp.tangent[c + 2u]);
            wcs[q * 6u + i] = w * vec3<real>(mp.tangent[c + 3u], mp.tangent[c + 4u], mp.tangent[c + 5u]);
        }
    }

    for (var a = 0u; a < 8u; a++) {
        for (var i = 0u; i < 3u; i++) { add_r(e, 3u * a + i, fint[a][i]); }
    }
    // K_ab = sum_q A B_a^T (w C) B_b A^T + (g_a . w sigma g_b) I; C may be unsymmetric
    var cb: array<vec3<real>, 48>;  // cb[q*6+i] = row i of w C B_b A^T
    var sg: array<vec3<real>, 8>;   // w sigma g_b
    for (var b = 0u; b < 8u; b++) {
        for (var q = 0u; q < 8u; q++) {
            let gb = g[q * 8u + b];
            if (USE_GEOMETRIC) { sg[q] = wsig[q] * gb; }
            for (var i = 0u; i < 6u; i++) {
                let n = wcn[q * 6u + i];
                let s = wcs[q * 6u + i];
                var row = n * gb + s.xxy * gb.yxy + s.zyz * gb.zzx;
                if (USE_DISP_MAP) { row = amap[q] * row; }
                cb[q * 6u + i] = row;
            }
        }
        for (var a = 0u; a < 8u; a++) {
            var k0 = vec3<real>(0.0);   // ki = row i of K_ab
            var k1 = vec3<real>(0.0);
            var k2 = vec3<real>(0.0);
            for (var q = 0u; q < 8u; q++) {
                let ga = g[q * 8u + a];
                let r = q * 6u;
                let d0 = ga.x * cb[r]      + ga.y * cb[r + 3u] + ga.z * cb[r + 5u];
                let d1 = ga.y * cb[r + 1u] + ga.x * cb[r + 3u] + ga.z * cb[r + 4u];
                let d2 = ga.z * cb[r + 2u] + ga.y * cb[r + 4u] + ga.x * cb[r + 5u];
                if (USE_DISP_MAP) {
                    let m = amap[q];
                    k0 += m[0][0] * d0 + m[1][0] * d1 + m[2][0] * d2;
                    k1 += m[0][1] * d0 + m[1][1] * d1 + m[2][1] * d2;
                    k2 += m[0][2] * d0 + m[1][2] * d1 + m[2][2] * d2;
                } else {
                    k0 += d0;  k1 += d1;  k2 += d2;
                }
                if (USE_GEOMETRIC) {
                    let s = dot(ga, sg[q]);
                    k0.x += s;  k1.y += s;  k2.z += s;
                }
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

/// Hex8 element with given kinematics and constitutive law.
pub struct Hex8 {
    name: String,
    kin: Arc<dyn Kinematics>,
    law: Arc<dyn ConstitutiveLaw>,
}

impl Hex8 {
    /// Small-strain element `hex8_<law>`. Panics if the law does not accept
    /// [`StrainMeasure::Small`](crate::StrainMeasure::Small).
    pub fn new(law: impl ConstitutiveLaw + 'static) -> Self {
        let name = format!("hex8_{}", law.name());
        Self::build(name, Arc::new(SmallStrain), Arc::new(law)).unwrap_or_else(|e| panic!("{e}"))
    }
    /// Element `hex8_<kinematics>_<law>`. Fails if the law does not accept the
    /// kinematics' strain measure.
    pub fn with_kinematics(
        kin: impl Kinematics + 'static,
        law: impl ConstitutiveLaw + 'static,
    ) -> Result<Self> {
        let name = format!("hex8_{}_{}", kin.name(), law.name());
        Self::build(name, Arc::new(kin), Arc::new(law))
    }
    fn build(
        name: String,
        kin: Arc<dyn Kinematics>,
        law: Arc<dyn ConstitutiveLaw>,
    ) -> Result<Self> {
        if !law.accepts(kin.strain_measure()) {
            return Err(Error::Kinematics(format!(
                "law '{}' does not accept the strain measure {:?} of kinematics '{}'",
                law.name(),
                kin.strain_measure(),
                kin.name()
            )));
        }
        Ok(Self { name, kin, law })
    }
    /// History variables per Gauss point: kinematics, then law.
    fn num_state(&self) -> usize {
        self.kin.num_state() + self.law.num_state()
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
    /// The kernel that commits the history, if there is any.
    fn commit_kernel(&self) -> Option<CommitState> {
        let ns = self.num_state();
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
        f.extend(self.kin.fields());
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
        let (nk, nl) = (self.kin.num_state(), self.law.num_state());
        let (mut load, mut store) = (String::new(), String::new());
        for (n, ptr, ofs) in [(nk, "kp", 0), (nl, "mp", nk)] {
            if n > 0 {
                let at = format!("e, {}u * q + {ofs}u + i", nk + nl);
                let head = format!("for (var i = 0u; i < {n}u; i++)");
                let (old, new) = (self.state_old(), self.state());
                load += &format!(" {head} {{ (*{ptr}).state[i] = {old}_get({at}); }}");
                store += &format!(" {head} {{ {new}_set({at}, (*{ptr}).state[i]); }}");
            }
        }
        let args =
            "e: u32, q: u32, kp: ptr<function, KinematicPoint>, mp: ptr<function, MaterialPoint>";
        format!(
            "{}{}fn hex8_load_state({args}) {{{load} }}\n\
             fn hex8_store_state({args}) {{{store} }}\n\
             // ---- kinematics ----\n{}\n\
             // ---- constitutive law ----\n{}\n// ---- element ----\n{WGSL}",
            kinematic_point_wgsl(self.kin.as_ref()),
            material_point_wgsl(nl),
            self.kin.wgsl(),
            self.law.wgsl(),
        )
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        (self.kin.cpu().is_some() && self.law.cpu().is_some())
            .then_some(self as &dyn CpuElementKernel)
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

fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

/// `integral(N_a) dV` for each node of a Hex8, the consistent nodal weights of
/// a uniform body force. `None` if the element is inverted at a Gauss point.
pub(crate) fn nodal_volumes(x: &[[f64; 3]; 8]) -> Option<[f64; 8]> {
    let gp = 1.0 / 3f64.sqrt();
    let mut v = [0.0; 8];
    for q in 0..NQP {
        let xi = sign(q).map(|s| s * gp);
        // f[a] = 1 + s_a xi, per direction
        let f = |a: usize| [0, 1, 2].map(|i| 1.0 + sign(a)[i] * xi[i]);
        let mut cols = [[0.0; 3]; 3];
        for a in 0..8 {
            let (s, f) = (sign(a), f(a));
            let dn = [s[0] * f[1] * f[2], s[1] * f[0] * f[2], s[2] * f[0] * f[1]];
            for j in 0..3 {
                for i in 0..3 {
                    cols[j][i] += 0.125 * dn[j] * x[a][i];
                }
            }
        }
        let det = dot(cols[0], cross(cols[1], cols[2]));
        if det.is_nan() || det <= 0.0 {
            return None;
        }
        for (a, v) in v.iter_mut().enumerate() {
            *v += 0.125 * f(a).iter().product::<f64>() * det;
        }
    }
    Some(v)
}

/// Voigt index of the stress component `(i, j)`.
const VOIGT: [[usize; 3]; 3] = [[0, 3, 5], [3, 1, 4], [5, 4, 2]];

impl CpuElementKernel for Hex8 {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let kin = self.kin.cpu().expect("checked in ElementKernel::cpu");
        let law = self.law.cpu().expect("checked in ElementKernel::cpu");
        let terms = self.kin.terms();
        let (nk, ns) = (self.kin.num_state(), self.num_state());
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
            let (kin_old, law_old) = state_old[q * ns..(q + 1) * ns].split_at(nk);
            let mut kp = KinematicPoint::new(e, q, h, kin_old.to_vec());
            kin.evaluate(data, &mut kp);
            assert!(
                (terms.grad_map || kp.grad_map == IDENTITY)
                    && (terms.disp_map || kp.disp_map == IDENTITY),
                "{}: kinematics sets a map that its terms() leave off",
                self.name
            );
            let mut mp = MaterialPoint {
                elem: e,
                qp: q,
                strain: kp.strain,
                def_grad: kp.def_grad,
                stress: [0.0; 6],
                tangent: [[0.0; 6]; 6],
                state: law_old.to_vec(),
            };
            law.evaluate(data, &mut mp);
            state.extend_from_slice(&kp.state);
            state.extend_from_slice(&mp.state);
            assert_eq!(state.len(), (q + 1) * ns, "{}: state resized", self.name);

            let w = det * kp.vol; // unit Gauss weights
            if terms.grad_map {
                g = g.map(|v| mat_vec(&kp.grad_map, v));
            }
            // sg[a] = w sigma g_a
            let sg = g.map(|v| {
                [0, 1, 2].map(|i| {
                    (0..3)
                        .map(|j| w * mp.stress[VOIGT[i][j]] * v[j])
                        .sum::<f64>()
                })
            });
            for a in 0..8 {
                let f = if terms.disp_map {
                    mat_vec(&kp.disp_map, sg[a])
                } else {
                    sg[a]
                };
                for i in 0..3 {
                    out.re[3 * a + i] += f[i];
                }
            }
            for c in 0..6 {
                sig_avg[c] += 0.125 * mp.stress[c];
            }
            // K_ab += A B_a^T (w C) B_b A^T + (g_a . w sigma g_b) I
            for b in 0..8 {
                let mut cb = [[0.0; 3]; 6]; // w C B_b A^T
                for (row, c) in cb.iter_mut().zip(&mp.tangent) {
                    for k in 0..3 {
                        for l in 0..3 {
                            row[k] += w * c[VOIGT[k][l]] * g[b][l];
                        }
                    }
                    if terms.disp_map {
                        *row = mat_vec(&kp.disp_map, *row);
                    }
                }
                for a in 0..8 {
                    let geo = if terms.geometric {
                        dot(g[a], sg[b])
                    } else {
                        0.0
                    };
                    for k in 0..3 {
                        let mut col = [0.0; 3];
                        for i in 0..3 {
                            for j in 0..3 {
                                col[i] += g[a][j] * cb[VOIGT[i][j]][k];
                            }
                        }
                        if terms.disp_map {
                            col = mat_vec(&kp.disp_map, col);
                        }
                        col[k] += geo;
                        for i in 0..3 {
                            out.ke[(3 * a + i) * 24 + 3 * b + k] += col[i];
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

/// Plugin providing one [`Hex8`] element: its kernel and, if the law or the
/// kinematics has history, the kernel `<name>_commit`.
pub struct Hex8Plugin(Arc<Hex8>);

impl Hex8Plugin {
    /// See [`Hex8::new`].
    pub fn new(law: impl ConstitutiveLaw + 'static) -> Self {
        Self(Arc::new(Hex8::new(law)))
    }
    /// See [`Hex8::with_kinematics`].
    pub fn with_kinematics(
        kin: impl Kinematics + 'static,
        law: impl ConstitutiveLaw + 'static,
    ) -> Result<Self> {
        Ok(Self(Arc::new(Hex8::with_kinematics(kin, law)?)))
    }
}

impl Plugin for Hex8Plugin {
    fn name(&self) -> &str {
        &self.0.name
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        let mut k: Vec<Arc<dyn ElementKernel>> = vec![self.0.clone()];
        if let Some(c) = self.0.commit_kernel() {
            k.push(Arc::new(c));
        }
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
