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

/// Voigt index of the stress component `(i, j)`.
const VOIGT: [[usize; 3]; 3] = [[0, 3, 5], [3, 1, 4], [5, 4, 2]];

/// Kinematics and law of an element, known to be compatible.
pub(crate) struct Formulation {
    pub kin: Arc<dyn Kinematics>,
    pub law: Arc<dyn ConstitutiveLaw>,
}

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
        Ok(Self { kin, law })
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
    /// `<prefix>_load_state`, `<prefix>_store_state`, kinematics, law and
    /// `<prefix>_shear_modulus(e)`, the law's shear modulus at zero strain.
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
}}\n",
            kinematic_point_wgsl(self.kin.as_ref()),
            material_point_wgsl(nl),
            self.kin.wgsl(),
            self.law.wgsl(),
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

    /// Evaluate integration point `q` and add its force and stiffness to `out`,
    /// for the first `dim` displacement components.
    ///
    /// `g` holds the gradients `dN_a/dX`, `vol` the volume of the point, and
    /// `state_old` the committed history of the whole element. The updated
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
        vol: f64,
        state_old: &[f64],
        state: &mut Vec<f64>,
        out: &mut ElementOutput,
    ) -> [f64; 6] {
        let kin = self.kin.cpu().expect("checked in ElementKernel::cpu");
        let law = self.law.cpu().expect("checked in ElementKernel::cpu");
        let terms = self.kin.terms();
        let (ns, nen, nd) = (self.num_state(), g.len(), g.len() * dim);

        let h = mat3(|i, j| (0..nen).map(|a| u[a][i] * g[a][j]).sum()); // du_i/dx_j
        let (kin_old, law_old) = state_old[q * ns..(q + 1) * ns].split_at(self.kin.num_state());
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
        state.extend_from_slice(&kp.state);
        state.extend_from_slice(&mp.state);
        assert_eq!(state.len(), (q + 1) * ns, "{name}: state resized");

        let w = vol * kp.vol;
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
