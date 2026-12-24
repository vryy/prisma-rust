//! What every solid element shares: evaluating kinematics and law at an
//! integration point, assembling its contribution, and the history fields.

use crate::constitutive::{COMMIT_STATE, ConstitutiveLaw, MaterialPoint, material_point_wgsl};
use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput, Stage};
use crate::kinematics::{IDENTITY, KinematicPoint, Kinematics, kinematic_point_wgsl};
use crate::tensor::mat3;
use std::sync::Arc;

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

pub(crate) fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// Voigt index of the stress component `(i, j)`.
const VOIGT: [[usize; 3]; 3] = [[0, 3, 5], [3, 1, 4], [5, 4, 2]];

/// Kinematics and law of an element, known to be compatible.
pub(crate) struct Formulation {
    pub kin: Arc<dyn Kinematics>,
    pub law: Arc<dyn ConstitutiveLaw>,
    /// Let the thickness strain adjust itself so that `stress_zz = 0`.
    pub plane_stress: bool,
}

/// Iterations for the thickness strain in plane stress.
const MAX_THICKNESS_ITER: usize = 40;

/// WGSL twin of [`Formulation::evaluate`].
const POINT_WGSL: &str = r#"
// kinematics and law at an integration point, starting from the committed history
fn PREFIX_point(e: u32, q: u32, grad_u: mat3x3<real>,
                kp: ptr<function, KinematicPoint>, mp: ptr<function, MaterialPoint>) {
    var h = grad_u;
    var last = real(0.0);
    for (var iter = 0u; ; iter++) {
        *kp = kinematic_point(e, q, h);
        *mp = MaterialPoint();
        PREFIX_load_state(e, q, kp, mp);
        kinematics(kp);
        (*mp).elem = e;
        (*mp).qp = q;
        (*mp).strain = (*kp).strain;
        (*mp).def_grad = (*kp).def_grad;
        constitutive_law(mp);
        if (!PLANE_STRESS) { return; }

        // Newton step for h_zz
        let s = (*mp).stress[2];
        let ap = (*kp).disp_map[2][2] * (*kp).grad_map[2][2];
        var step = -s / (ap * (*mp).tangent[14]);
        var d = abs(step);
        if (USE_GEOMETRIC) {
            let f = 1.0 + h[2][2];
            let p = ap * s * f;
            let g = (*kp).grad_map[2][2] * f;
            let x = clamp(-p / (ap * ap * f * f * (*mp).tangent[14] + g * g * s + p), real(-1.0), real(1.0));
            step = f * x / (1.0 - 0.5 * x);
            d = abs(x);
        }
        var size = real(0.0);
        for (var i = 0u; i < 3u; i++) {
            for (var j = 0u; j < 3u; j++) { size = max(size, abs(h[i][j])); }
        }
        if (d <= 64.0 * REAL_EPSILON * size
            || (iter > 1u && d >= 0.5 * last && d <= 1e-3 * size)) { break; }
        if (iter + 1u == MAX_THICKNESS_ITER || !(d <= 1e30)) {   // no solution: not finite
            for (var i = 0u; i < 6u; i++) { (*mp).stress[i] = 1.0 / max(-d, real(0.0)); }
            return;
        }
        last = d;
        h[2][2] += step;
    }
    (*mp).stress[2] = 0.0;
    var c = (*mp).tangent;
    for (var i = 0u; i < 6u; i++) {
        for (var j = 0u; j < 6u; j++) {
            (*mp).tangent[6u * i + j] = c[6u * i + j] - c[6u * i + 2u] * c[12u + j] / c[14];
        }
    }
}
"#;

/// Out-of-plane displacement gradient of an axisymmetric element,
/// `h_zz = sum_a n[a] u_a[0]`, with `n = N_a / r`.
pub(crate) type Hoop<'a> = Option<&'a [f64]>;

impl Formulation {
    pub fn new(kin: Arc<dyn Kinematics>, law: Arc<dyn ConstitutiveLaw>) -> Result<Self> {
        if !law.accepts(kin.strain_measure()) {
            return Err(Error::Kinematics(format!(
                "law '{}' does not accept the strain measure {:?} of kinematics '{}'",
                law.name(),
                kin.strain_measure(),
                kin.name()
            )));
        }
        Ok(Self {
            kin,
            law,
            plane_stress: false,
        })
    }
    pub fn has_cpu(&self) -> bool {
        self.kin.cpu().is_some() && self.law.cpu().is_some()
    }
    pub fn fields(&self) -> Vec<FieldSpec> {
        let mut f = self.law.fields();
        f.extend(self.kin.fields());
        f
    }
    /// History variables per integration point: kinematics, then law.
    pub fn num_state(&self) -> usize {
        self.kin.num_state() + self.law.num_state()
    }

    /// The kernel that commits the history of the element `name`, if there is any.
    pub fn commit_kernel(
        &self,
        name: &str,
        dim: usize,
        nen: usize,
        nqp: usize,
    ) -> Option<CommitState> {
        let ns = self.num_state();
        (ns > 0).then(|| CommitState {
            name: format!("{name}_commit"),
            state: format!("{name}_state"),
            state_old: format!("{name}_state_old"),
            ncomp: nqp * ns,
            nen,
            dim,
        })
    }

    /// Everything the element's WGSL needs ahead of it: the point structs,
    /// `<prefix>_load_state`, `<prefix>_store_state`, kinematics, law,
    /// `<prefix>_point`, which evaluates both, and `<prefix>_shear_modulus(e)`,
    /// the law's shear modulus at zero strain.
    pub fn wgsl(&self, name: &str, prefix: &str) -> String {
        let (nk, nl) = (self.kin.num_state(), self.law.num_state());
        let (mut load, mut store) = (String::new(), String::new());
        for (n, ptr, ofs) in [(nk, "kp", 0), (nl, "mp", nk)] {
            if n > 0 {
                let at = format!("e, {}u * q + {ofs}u + i", nk + nl);
                let head = format!("for (var i = 0u; i < {n}u; i++)");
                load += &format!(" {head} {{ (*{ptr}).state[i] = {name}_state_old_get({at}); }}");
                store += &format!(" {head} {{ {name}_state_set({at}, (*{ptr}).state[i]); }}");
            }
        }
        let args =
            "e: u32, q: u32, kp: ptr<function, KinematicPoint>, mp: ptr<function, MaterialPoint>";
        format!(
            "{}{}fn {prefix}_load_state({args}) {{{load} }}\n\
             fn {prefix}_store_state({args}) {{{store} }}\n\
             // ---- kinematics ----\n{}\n\
             // ---- constitutive law ----\n{}\n\
             fn {prefix}_shear_modulus(e: u32) -> real {{
    var mp = MaterialPoint();
    mp.elem = e;
    mp.def_grad = mat3x3<real>(vec3<real>(1.0, 0.0, 0.0), vec3<real>(0.0, 1.0, 0.0), vec3<real>(0.0, 0.0, 1.0));
    constitutive_law(&mp);
    return (mp.tangent[21] + mp.tangent[28] + mp.tangent[35]) / 3.0;
}}
const PLANE_STRESS: bool = {};
const MAX_THICKNESS_ITER: u32 = {MAX_THICKNESS_ITER}u;{}",
            kinematic_point_wgsl(self.kin.as_ref()),
            material_point_wgsl(nl),
            self.kin.wgsl(),
            self.law.wgsl(),
            self.plane_stress,
            POINT_WGSL.replace("PREFIX", prefix),
        )
    }

    /// The law's shear modulus at zero strain.
    pub fn shear_modulus(&self, data: &GlobalData, e: usize) -> f64 {
        let mut mp = MaterialPoint {
            elem: e,
            qp: 0,
            strain: [0.0; 6],
            def_grad: IDENTITY,
            stress: [0.0; 6],
            tangent: [[0.0; 6]; 6],
            state: vec![0.0; self.law.num_state()],
        };
        let law = self.law.cpu().expect("checked in ElementKernel::cpu");
        law.evaluate(data, &mut mp);
        (3..6).map(|i| mp.tangent[i][i]).sum::<f64>() / 3.0
    }

    /// Kinematics and law for the displacement gradient `h` at integration
    /// point `q`, from the committed history of the point.
    ///
    /// In plane stress `h_zz` is found by Newton's method on the out-of-plane
    /// force, and the tangent is condensed. The maps of the kinematics must not
    /// mix the z direction with the others. If there is no solution the stress
    /// is not finite, like that of an inverted element.
    fn evaluate(
        &self,
        name: &str,
        data: &GlobalData,
        (e, q): (usize, usize),
        mut h: [[f64; 3]; 3],
        state_old: &[f64],
    ) -> (KinematicPoint, MaterialPoint) {
        let kin = self.kin.cpu().expect("checked in ElementKernel::cpu");
        let law = self.law.cpu().expect("checked in ElementKernel::cpu");
        let terms = self.kin.terms();
        let (kin_old, law_old) = state_old.split_at(self.kin.num_state());
        let mut last = 0.0;
        for iter in 0.. {
            let mut kp = KinematicPoint::new(e, q, h, kin_old.to_vec());
            kin.evaluate(data, &mut kp);
            assert!(
                (terms.grad_map || kp.grad_map == IDENTITY)
                    && (terms.disp_map || kp.disp_map == IDENTITY),
                "{name}: kinematics sets a map that its terms() leave off"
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
            if !self.plane_stress {
                return (kp, mp);
            }

            // the out-of-plane force is A P s, its derivative A^2 P^2 C + P^2 s
            let (s, c) = (mp.stress[2], mp.tangent[2][2]);
            let ap = kp.disp_map[2][2] * kp.grad_map[2][2];
            // `d` is relative to F_zz: the stress also vanishes for F_zz -> 0
            let (step, d) = if terms.geometric {
                // for ln(F_zz) and F_zz times the force, which cannot overshoot
                // to F_zz < 0
                let f = 1.0 + h[2][2];
                let p = ap * s * f;
                let g = kp.grad_map[2][2] * f;
                let x = (-p / (ap * ap * f * f * c + g * g * s + p)).clamp(-1.0, 1.0);
                (f * x / (1.0 - 0.5 * x), x.abs())
            } else {
                let step = -s / (ap * c);
                (step, step.abs())
            };
            let size = max_abs(h.as_flattened());
            if d <= 64.0 * f64::EPSILON * size || (iter > 1 && d >= 0.5 * last && d <= 1e-3 * size)
            {
                mp.stress[2] = 0.0;
                let c = mp.tangent;
                mp.tangent = std::array::from_fn(|i| {
                    std::array::from_fn(|j| c[i][j] - c[i][2] * c[2][j] / c[2][2])
                });
                return (kp, mp);
            }
            if iter + 1 == MAX_THICKNESS_ITER || d.is_nan() || d > 1e30 {
                mp.stress = [f64::NEG_INFINITY; 6];
                return (kp, mp);
            }
            last = d;
            h[2][2] += step;
        }
        unreachable!()
    }

    /// Evaluate integration point `q` and add its force and stiffness to `out`,
    /// for the first `dim` displacement components.
    ///
    /// `g` holds the gradients `dN_a/dX`, `hoop` the out-of-plane part, `vol` the
    /// volume of the point, and `state_old` the committed history of the whole
    /// element. The updated
    /// history is appended to `state`. Returns the stress.
    #[allow(clippy::too_many_arguments)]
    pub fn add_point(
        &self,
        name: &str,
        data: &GlobalData,
        (e, q): (usize, usize),
        dim: usize,
        u: &[[f64; 3]],
        g: &mut [[f64; 3]],
        hoop: Hoop,
        vol: f64,
        state_old: &[f64],
        state: &mut Vec<f64>,
        out: &mut ElementOutput,
    ) -> [f64; 6] {
        let terms = self.kin.terms();
        let (ns, nen, nd) = (self.num_state(), g.len(), g.len() * dim);

        let mut h = mat3(|i, j| (0..nen).map(|a| u[a][i] * g[a][j]).sum()); // du_i/dx_j
        if let Some(n) = hoop {
            h[2][2] = n.iter().zip(u).map(|(n, u)| n * u[0]).sum();
        }
        let old = &state_old[q * ns..(q + 1) * ns];
        let (kp, mp) = self.evaluate(name, data, (e, q), h, old);
        state.extend_from_slice(&kp.state);
        state.extend_from_slice(&mp.state);
        assert_eq!(state.len(), (q + 1) * ns, "{name}: state resized");

        let w = vol * kp.vol;
        let ap = kp.disp_map[2][2] * kp.grad_map[2][2]; // d strain_zz / d h_zz
        if terms.grad_map {
            g.iter_mut().for_each(|v| *v = mat_vec(&kp.grad_map, *v));
        }
        // sg[a] = w sigma g_a
        let sg: Vec<[f64; 3]> = g
            .iter()
            .map(|v| {
                [0, 1, 2].map(|i| {
                    (0..3)
                        .map(|j| w * mp.stress[VOIGT[i][j]] * v[j])
                        .sum::<f64>()
                })
            })
            .collect();
        for a in 0..nen {
            let f = if terms.disp_map {
                mat_vec(&kp.disp_map, sg[a])
            } else {
                sg[a]
            };
            for i in 0..dim {
                out.re[dim * a + i] += f[i];
            }
            if let Some(n) = hoop {
                out.re[dim * a] += n[a] * w * ap * mp.stress[2];
            }
        }
        // K_ab += A B_a^T (w C) B_b A^T + (g_a . w sigma g_b) I
        for b in 0..nen {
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
                if let Some(n) = hoop {
                    row[0] += w * c[2] * ap * n[b];
                }
            }
            for a in 0..nen {
                let geo = if terms.geometric {
                    dot(g[a], sg[b])
                } else {
                    0.0
                };
                for k in 0..dim {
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
                    if let Some(n) = hoop {
                        col[0] += n[a] * ap * cb[2][k];
                        if terms.geometric && k == 0 {
                            let p = kp.grad_map[2][2];
                            col[0] += n[a] * n[b] * p * p * w * mp.stress[2];
                        }
                    }
                    for i in 0..dim {
                        out.ke[(dim * a + i) * nd + dim * b + k] += col[i];
                    }
                }
            }
        }
        mp.stress
    }
}

/// Accepts the current history: `state_old = state`.
pub(crate) struct CommitState {
    pub name: String,
    pub state: String,
    pub state_old: String,
    ncomp: usize,
    nen: usize,
    dim: usize,
}

impl ElementKernel for CommitState {
    fn name(&self) -> &str {
        &self.name
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some(self.nen)
    }
    fn dim(&self) -> Option<usize> {
        Some(self.dim)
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
