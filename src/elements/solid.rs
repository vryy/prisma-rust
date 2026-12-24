//! Fully integrated solid elements of any [`Shape`] with any [`Kinematics`]
//! and [`ConstitutiveLaw`]: Q4, Q8, Q9 (plane strain), T4, T10, H20, H27.
//!
//! Node order and quadrature are described in [`shape`](super::shape). For a
//! law named `foo` the kernel is `h20_foo` in small strain, and
//! `h20_<kinematics>_foo` when built with [`Solid::with_kinematics`]; likewise
//! for the other shapes.
//!
//! Reads:  `coords`, `displacement`, the fields of the law and the kinematics,
//!         `h20_foo_state_old`, `thickness` (elem, 2-D only, default 1)
//! Writes: `R += f_int`, `K += k_e`, `stress` (elem, Voigt xx yy zz xy yz xz,
//!         volume average; the measure the law returns), `h20_foo_state`
//!
//! History works as for [`Hex8`](super::Hex8): if there is any, the block also
//! needs the kernel `h20_foo_commit`.
//!
//! # Plane strain
//!
//! The 2-D shapes are for models with two coordinates and two displacements
//! per node. They pass the law a three-dimensional strain whose z components
//! are zero (`F_zz = 1` in finite strain), so every law works unchanged, and
//! `stress` includes the out-of-plane `zz`. Plane stress is not available.
//!
//! # Tables
//!
//! The shape function derivatives and weights at the integration points are
//! global fields, `h20_dshape` and `h20_weight`, filled when the kernel is set
//! up. The shader reads them, so [`Shape`] is their only definition.

use super::common::{CommitState, Formulation};
use super::shape::{Shape, gradients};
use crate::constitutive::ConstitutiveLaw;
use crate::data::{GlobalData, names};
use crate::error::Result;
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput};
use crate::kinematics::{Kinematics, SmallStrain};
use crate::plugin::Plugin;
use std::sync::Arc;

// Gradients are not stored but recomputed as gmap[q] * dN_a, which keeps the
// function-local memory small: an H27 has 27 x 27 of them.
const WGSL: &str = r#"
// derivatives of shape function a in natural coordinates at integration point q
fn solid_dshape(q: u32, a: u32) -> vec3<real> {
    let i = (q * NEN + a) * DIM;
    var d = vec3<real>(0.0);
    for (var c = 0u; c < DIM; c++) { d[c] = SHAPE_dshape_get(0u, i + c); }
    return d;
}

fn element_kernel(e: u32) {
    var x: array<vec3<real>, NEN>;
    var u: array<vec3<real>, NEN>;
    for (var a = 0u; a < NEN; a++) {
        let n = node_of(e, a);
        for (var c = 0u; c < DIM; c++) {
            x[a][c] = coords_get(n, c);
            u[a][c] = displacement_get(n, c);
        }
    }

    var gmap: array<mat3x3<real>, NQP>;      // g_a = gmap * dN_a: grad_map * J^{-T}
    var wsig: array<mat3x3<real>, NQP_GEO>;  // w * stress
    var amap: array<mat3x3<real>, NQP_DISP>; // disp_map
    var wc: array<array<real, 36>, NQP>;     // w * tangent
    var fint: array<vec3<real>, NEN>;
    var sig: array<real, 6>;                 // integral of the stress
    var volume = real(0.0);

    for (var q = 0u; q < NQP; q++) {
        var c0 = vec3<real>(0.0);   // columns of J
        var c1 = vec3<real>(0.0);
        var c2 = vec3<real>(0.0);
        if (DIM == 2u) { c2.z = 1.0; }
        var d0 = vec3<real>(0.0);   // columns of du/dxi
        var d1 = vec3<real>(0.0);
        var d2 = vec3<real>(0.0);
        for (var a = 0u; a < NEN; a++) {
            let d = solid_dshape(q, a);
            c0 += x[a] * d.x;  c1 += x[a] * d.y;  c2 += x[a] * d.z;
            d0 += u[a] * d.x;  d1 += u[a] * d.y;  d2 += u[a] * d.z;
        }
        let det = dot(c0, cross(c1, c2));
        let jit = mat3x3<real>(cross(c1, c2), cross(c2, c0), cross(c0, c1)) * (1.0 / det);
        let dvol = det * SHAPE_weight_get(0u, q) * THICKNESS;

        var kp = kinematic_point(e, q, mat3x3<real>(d0, d1, d2) * transpose(jit));
        var mp = MaterialPoint();
        solid_load_state(e, q, &kp, &mp);
        kinematics(&kp);
        mp.elem = e;
        mp.qp = q;
        mp.strain = kp.strain;
        mp.def_grad = kp.def_grad;
        constitutive_law(&mp);
        solid_store_state(e, q, &kp, &mp);
        let w = dvol * kp.vol;

        let ws = mat3x3<real>(
            vec3<real>(mp.stress[0], mp.stress[3], mp.stress[5]),
            vec3<real>(mp.stress[3], mp.stress[1], mp.stress[4]),
            vec3<real>(mp.stress[5], mp.stress[4], mp.stress[2])) * w;
        if (USE_GRAD_MAP) { gmap[q] = kp.grad_map * jit; } else { gmap[q] = jit; }
        if (USE_GEOMETRIC) { wsig[q] = ws; }
        if (USE_DISP_MAP) { amap[q] = kp.disp_map; }
        var fmap = ws * gmap[q];
        if (USE_DISP_MAP) { fmap = kp.disp_map * fmap; }
        for (var a = 0u; a < NEN; a++) { fint[a] += fmap * solid_dshape(q, a); }
        for (var c = 0u; c < 6u; c++) { sig[c] += dvol * mp.stress[c]; }
        for (var c = 0u; c < 36u; c++) { wc[q][c] = w * mp.tangent[c]; }
        volume += dvol;
    }

    for (var a = 0u; a < NEN; a++) {
        for (var i = 0u; i < DIM; i++) { add_r(e, DIM * a + i, fint[a][i]); }
    }
    // K_ab = sum_q A B_a^T (w C) B_b A^T + (g_a . w sigma g_b) I; C may be unsymmetric
    var cb: array<array<vec3<real>, 6>, NQP>;   // w C B_b A^T
    var sg: array<vec3<real>, NQP_GEO>;         // w sigma g_b
    for (var b = 0u; b < NEN; b++) {
        for (var q = 0u; q < NQP; q++) {
            let gb = gmap[q] * solid_dshape(q, b);
            if (USE_GEOMETRIC) { sg[q] = wsig[q] * gb; }
            for (var i = 0u; i < 6u; i++) {
                let r = 6u * i;
                let n = vec3<real>(wc[q][r], wc[q][r + 1u], wc[q][r + 2u]);
                let s = vec3<real>(wc[q][r + 3u], wc[q][r + 4u], wc[q][r + 5u]);
                var row = n * gb + s.xxy * gb.yxy + s.zyz * gb.zzx;
                if (USE_DISP_MAP) { row = amap[q] * row; }
                cb[q][i] = row;
            }
        }
        for (var a = 0u; a < NEN; a++) {
            var k0 = vec3<real>(0.0);   // ki = row i of K_ab
            var k1 = vec3<real>(0.0);
            var k2 = vec3<real>(0.0);
            for (var q = 0u; q < NQP; q++) {
                let ga = gmap[q] * solid_dshape(q, a);
                let r0 = ga.x * cb[q][0] + ga.y * cb[q][3] + ga.z * cb[q][5];
                let r1 = ga.y * cb[q][1] + ga.x * cb[q][3] + ga.z * cb[q][4];
                let r2 = ga.z * cb[q][2] + ga.y * cb[q][4] + ga.x * cb[q][5];
                if (USE_DISP_MAP) {
                    let m = amap[q];
                    k0 += m[0][0] * r0 + m[1][0] * r1 + m[2][0] * r2;
                    k1 += m[0][1] * r0 + m[1][1] * r1 + m[2][1] * r2;
                    k2 += m[0][2] * r0 + m[1][2] * r1 + m[2][2] * r2;
                } else {
                    k0 += r0;  k1 += r1;  k2 += r2;
                }
                if (USE_GEOMETRIC) {
                    let s = dot(ga, sg[q]);
                    k0.x += s;  k1.y += s;  k2.z += s;
                }
            }
            for (var k = 0u; k < DIM; k++) {
                add_k(e, DIM * a,      DIM * b + k, k0[k]);
                add_k(e, DIM * a + 1u, DIM * b + k, k1[k]);
                if (DIM == 3u) { add_k(e, DIM * a + 2u, DIM * b + k, k2[k]); }
            }
        }
    }
    for (var c = 0u; c < 6u; c++) { stress_set(e, c, sig[c] / volume); }
}
"#;

/// Solid element of a given shape, kinematics and constitutive law; see the
/// [module docs](self).
pub struct Solid {
    name: String,
    shape: Shape,
    form: Formulation,
    /// Weight and shape function derivatives at each integration point.
    points: Vec<(f64, Vec<[f64; 3]>)>,
}

impl Solid {
    /// Small-strain element `<shape>_<law>`. Panics if the law does not accept
    /// [`StrainMeasure::Small`](crate::StrainMeasure::Small).
    pub fn new(shape: Shape, law: impl ConstitutiveLaw + 'static) -> Self {
        let name = format!("{}_{}", shape.name(), law.name());
        Self::build(name, shape, Arc::new(SmallStrain), Arc::new(law))
            .unwrap_or_else(|e| panic!("{e}"))
    }
    /// Element `<shape>_<kinematics>_<law>`. Fails if the law does not accept
    /// the kinematics' strain measure.
    pub fn with_kinematics(
        shape: Shape,
        kin: impl Kinematics + 'static,
        law: impl ConstitutiveLaw + 'static,
    ) -> Result<Self> {
        let name = format!("{}_{}_{}", shape.name(), kin.name(), law.name());
        Self::build(name, shape, Arc::new(kin), Arc::new(law))
    }
    fn build(
        name: String,
        shape: Shape,
        kin: Arc<dyn Kinematics>,
        law: Arc<dyn ConstitutiveLaw>,
    ) -> Result<Self> {
        let points = (shape.quadrature().into_iter())
            .map(|(x, w)| (w, shape.eval(x).1))
            .collect();
        Ok(Self {
            name,
            shape,
            form: Formulation::new(kin, law)?,
            points,
        })
    }
    pub fn shape(&self) -> Shape {
        self.shape
    }
    /// The kernel that commits the history, if there is any.
    fn commit_kernel(&self) -> Option<CommitState> {
        let (dim, nen) = (self.shape.dim(), self.shape.num_nodes());
        self.form
            .commit_kernel(&self.name, dim, nen, self.points.len())
    }
    fn dshape_field(&self) -> String {
        format!("{}_dshape", self.shape.name())
    }
    fn weight_field(&self) -> String {
        format!("{}_weight", self.shape.name())
    }
}

impl ElementKernel for Solid {
    fn name(&self) -> &str {
        &self.name
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some(self.shape.num_nodes())
    }
    fn dim(&self) -> Option<usize> {
        Some(self.shape.dim())
    }
    fn fields(&self) -> Vec<FieldSpec> {
        let nqp = self.points.len();
        let mut f = self.form.fields();
        f.push(FieldSpec::element("stress", 6));
        f.push(FieldSpec::global(
            self.dshape_field(),
            nqp * self.shape.num_nodes() * self.shape.dim(),
        ));
        f.push(FieldSpec::global(self.weight_field(), nqp));
        if self.shape.dim() == 2 {
            f.push(FieldSpec::element("thickness", 1).with_default(1.0));
        }
        if let Some(c) = self.commit_kernel() {
            f.extend(c.fields());
        }
        f
    }
    fn init_fields(&self, data: &mut GlobalData) -> Result<()> {
        let dim = self.shape.dim();
        data.field_mut(&self.dshape_field())?.data = (self.points.iter())
            .flat_map(|(_, dn)| dn.iter().flat_map(|d| d[..dim].to_vec()))
            .collect();
        data.field_mut(&self.weight_field())?.data = self.points.iter().map(|p| p.0).collect();
        Ok(())
    }
    fn required_kernels(&self) -> Vec<String> {
        self.commit_kernel().map(|c| c.name).into_iter().collect()
    }
    fn wgsl(&self) -> String {
        let nqp = self.points.len();
        let terms = self.form.kin.terms();
        let size = |used: bool| if used { nqp } else { 1 };
        let thickness = match self.shape.dim() {
            2 => "thickness_get(e, 0u)",
            _ => "1.0",
        };
        format!(
            "const NEN: u32 = {}u;\nconst NQP: u32 = {nqp}u;\n\
             const NQP_GEO: u32 = {}u;\nconst NQP_DISP: u32 = {}u;\n{}// ---- element ----\n{}",
            self.shape.num_nodes(),
            size(terms.geometric),
            size(terms.disp_map),
            self.form.wgsl(&self.name, "solid"),
            WGSL.replace("SHAPE", self.shape.name())
                .replace("THICKNESS", thickness),
        )
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        self.form.has_cpu().then_some(self as &dyn CpuElementKernel)
    }
}

impl CpuElementKernel for Solid {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let (dim, nen) = (self.shape.dim(), self.shape.num_nodes());
        let ns = self.form.num_state();
        let state_old = match ns {
            0 => &[][..],
            _ => {
                let name = format!("{}_state_old", self.name);
                data.field(&name).unwrap().entity(e)
            }
        };
        let thickness = match dim {
            2 => data.field("thickness").unwrap().get(e, 0),
            _ => 1.0,
        };
        let at_nodes = |name: &str| -> Vec<[f64; 3]> {
            let f = data.field(name).unwrap();
            (data.element_nodes(e).iter())
                .map(|&n| [0, 1, 2].map(|c| if c < dim { f.get(n as usize, c) } else { 0.0 }))
                .collect()
        };
        let (x, u) = (at_nodes(names::COORDS), at_nodes(names::DISPLACEMENT));

        out.ke = vec![0.0; (nen * dim) * (nen * dim)];
        out.re = vec![0.0; nen * dim];
        let mut state = Vec::with_capacity(self.points.len() * ns);
        let (mut sig, mut volume) = ([0.0; 6], 0.0);
        let mut g = vec![[0.0; 3]; nen];
        for (q, (weight, dn)) in self.points.iter().enumerate() {
            let vol = gradients(dim, &x, dn, &mut g) * weight * thickness;
            let stress = self.form.add_point(
                &self.name,
                data,
                (e, q),
                dim,
                &u,
                &mut g,
                vol,
                state_old,
                &mut state,
                out,
            );
            for c in 0..6 {
                sig[c] += vol * stress[c];
            }
            volume += vol;
        }
        let stress = sig.map(|s| s / volume).to_vec();
        out.field_writes.push(("stress".into(), stress));
        if ns > 0 {
            out.field_writes
                .push((format!("{}_state", self.name), state));
        }
    }
}

/// Plugin providing one [`Solid`] element: its kernel and, if the law or the
/// kinematics has history, the kernel `<name>_commit`.
pub struct SolidPlugin(Arc<Solid>);

impl SolidPlugin {
    /// See [`Solid::new`].
    pub fn new(shape: Shape, law: impl ConstitutiveLaw + 'static) -> Self {
        Solid::new(shape, law).into()
    }
    /// See [`Solid::with_kinematics`].
    pub fn with_kinematics(
        shape: Shape,
        kin: impl Kinematics + 'static,
        law: impl ConstitutiveLaw + 'static,
    ) -> Result<Self> {
        Ok(Solid::with_kinematics(shape, kin, law)?.into())
    }
}

impl From<Solid> for SolidPlugin {
    fn from(e: Solid) -> Self {
        Self(Arc::new(e))
    }
}

impl Plugin for SolidPlugin {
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
