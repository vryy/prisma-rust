//! Solid elements of any [`Shape`] with any [`Kinematics`]
//! and [`ConstitutiveLaw`]: Q4, Q8, Q9 (plane strain), T4, T10, H20, H27,
//! with full integration or, all but Q4 and T4, reduced ([`Solid::reduced`]).
//!
//! Node order and quadrature are described in [`shape`](super::shape). For a
//! law named `foo` the kernel is `h20_foo` in small strain, and
//! `h20_<kinematics>_foo` when built with [`Solid::with_kinematics`]; likewise
//! for the other shapes.
//! Reduced integration replaces `h20` by `h20r` in every name.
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
//! # Reduced integration
//!
//! Kinematics and law are evaluated at fewer points: 2x2 for Q8 and Q9, 2x2x2
//! for H20 and H27, one for T10. That is cheaper, softer and locks less, but
//! some deformation modes then produce no strain at any point. For Q8 and H20
//! they rarely spread through a mesh, and as is usual nothing is done about
//! them; a single element, or a poorly supported row, can still be singular.
//! For the others they are held by the elastic stiffness
//!
//! ```text
//! K_ab = c mu integral(D_a . D_b) dV I,   D_a = grad N_a - P(grad N_a)
//! ```
//!
//! integrated with the points of the full element, where `P` interpolates
//! linearly between the values at the reduced points (constant for T10) and
//! `mu` is the law's shear modulus at zero strain. It vanishes for
//! homogeneous deformation, is invariant under rigid rotation, also in finite
//! strain, and leaves only the rigid body modes without energy. On undistorted
//! Q8, Q9, H20 and H27 it also vanishes for quadratic displacements, so the
//! coefficient `c` matters little.
//!
//! **T10 is different:** with one point, everything beyond constant strain is
//! carried by this term, so its bending stiffness is set by `c`. It converges,
//! but needs at least two elements through a thickness that bends; the full
//! T10 is better in nearly every case.
//!
//! # Tables
//!
//! The shape function derivatives and weights at the integration points are
//! global fields, `h20_dshape` and `h20_weight`, filled when the kernel is set
//! up. The shader reads them, so [`Shape`] is their only definition.

use super::common::{CommitState, Formulation, dot};
use super::shape::{Shape, gradients};
use crate::constitutive::ConstitutiveLaw;
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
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

SOLID_HOURGLASS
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
    var jred: array<mat3x3<real>, NQP_HG>;   // J^{-T}
    var khg: array<real, NEN2_HG>;           // hourglass stiffness of node pairs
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
        if (USE_HOURGLASS) { jred[q] = jit; }
        if (USE_GEOMETRIC) { wsig[q] = ws; }
        if (USE_DISP_MAP) { amap[q] = kp.disp_map; }
        var fmap = ws * gmap[q];
        if (USE_DISP_MAP) { fmap = kp.disp_map * fmap; }
        for (var a = 0u; a < NEN; a++) { fint[a] += fmap * solid_dshape(q, a); }
        for (var c = 0u; c < 6u; c++) { sig[c] += dvol * mp.stress[c]; }
        for (var c = 0u; c < 36u; c++) { wc[q][c] = w * mp.tangent[c]; }
        volume += dvol;
    }

    if (USE_HOURGLASS) {
        solid_hourglass(e, &x, &jred, &khg);
        for (var a = 0u; a < NEN; a++) {
            for (var b = 0u; b < NEN; b++) { fint[a] += khg[NEN * a + b] * u[b]; }
        }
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
            if (USE_HOURGLASS) {
                let s = khg[NEN * a + b];
                k0.x += s;  k1.y += s;  k2.z += s;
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

// The part of grad N_a that interpolation from the reduced points misses, at the
// points of full integration: K_ab = c mu integral(D_a . D_b)
const HOURGLASS_WGSL: &str = r#"
fn solid_hourglass(e: u32, x: ptr<function, array<vec3<real>, NEN>>,
                   jred: ptr<function, array<mat3x3<real>, NQP_HG>>,
                   khg: ptr<function, array<real, NEN2_HG>>) {
    let cmu = HOURGLASS * solid_shear_modulus(e);
    for (var p = 0u; p < NFULL; p++) {
        var dn: array<vec3<real>, NEN>;
        var c0 = vec3<real>(0.0);   // columns of J
        var c1 = vec3<real>(0.0);
        var c2 = vec3<real>(0.0);
        if (DIM == 2u) { c2.z = 1.0; }
        for (var a = 0u; a < NEN; a++) {
            for (var c = 0u; c < DIM; c++) { dn[a][c] = FULL_dshape_get(0u, (p * NEN + a) * DIM + c); }
            let d = dn[a];
            c0 += (*x)[a] * d.x;  c1 += (*x)[a] * d.y;  c2 += (*x)[a] * d.z;
        }
        let det = dot(c0, cross(c1, c2));
        let jit = mat3x3<real>(cross(c1, c2), cross(c2, c0), cross(c0, c1)) * (1.0 / det);
        for (var a = 0u; a < NEN; a++) {
            var d = jit * dn[a];
            for (var q = 0u; q < NQP; q++) {
                d -= SHAPE_project_get(0u, p * NQP + q) * ((*jred)[q] * solid_dshape(q, a));
            }
            dn[a] = d;
        }
        let w = cmu * det * FULL_weight_get(0u, p) * THICKNESS;
        for (var a = 0u; a < NEN; a++) {
            for (var b = 0u; b < NEN; b++) { (*khg)[NEN * a + b] += w * dot(dn[a], dn[b]); }
        }
    }
}
"#;
/// Stands in for [`HOURGLASS_WGSL`] when there is no hourglass control.
const NO_HOURGLASS_WGSL: &str = "
fn solid_hourglass(e: u32, x: ptr<function, array<vec3<real>, NEN>>,
                   jred: ptr<function, array<mat3x3<real>, NQP_HG>>,
                   khg: ptr<function, array<real, NEN2_HG>>) {}
";

/// Weight and shape function derivatives at integration points.
type Points = Vec<(f64, Vec<[f64; 3]>)>;

fn tabulate(shape: Shape, quadrature: Vec<([f64; 3], f64)>) -> Points {
    let row = |(x, w)| (w, shape.eval(x).1);
    quadrature.into_iter().map(row).collect()
}

/// Hourglass control of a reduced element.
struct Hourglass {
    coefficient: f64,
    /// Points of full integration.
    full: Points,
    /// Interpolation to each of them from the reduced points.
    project: Vec<Vec<f64>>,
}

impl Hourglass {
    /// Force and stiffness; `mu` is the shear modulus times the thickness and
    /// `reduced` holds the gradients at the reduced points.
    fn add(
        &self,
        mu: f64,
        dim: usize,
        x: &[[f64; 3]],
        u: &[[f64; 3]],
        reduced: &[Vec<[f64; 3]>],
        out: &mut ElementOutput,
    ) {
        let (nen, nd) = (x.len(), x.len() * dim);
        let mut g = vec![[0.0; 3]; nen];
        for ((weight, dn), project) in self.full.iter().zip(&self.project) {
            let w = self.coefficient * mu * weight * gradients(dim, x, dn, &mut g);
            for (gr, p) in reduced.iter().zip(project) {
                for (g, gr) in g.as_flattened_mut().iter_mut().zip(gr.as_flattened()) {
                    *g -= p * gr;
                }
            }
            for a in 0..nen {
                for b in 0..nen {
                    let k = w * dot(g[a], g[b]);
                    for i in 0..dim {
                        out.re[dim * a + i] += k * u[b][i];
                        out.ke[(dim * a + i) * nd + dim * b + i] += k;
                    }
                }
            }
        }
    }
}

/// Solid element of a given shape, kinematics and constitutive law; see the
/// [module docs](self).
pub struct Solid {
    name: String,
    shape: Shape,
    form: Formulation,
    /// Where kinematics and law are evaluated.
    points: Points,
    reduced: bool,
    hourglass: Option<Hourglass>,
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
        Ok(Self {
            name,
            shape,
            form: Formulation::new(kin, law)?,
            points: tabulate(shape, shape.quadrature()),
            reduced: false,
            hourglass: None,
        })
    }
    /// The same element with reduced integration and the default hourglass
    /// control of its shape; `h20r_...` instead of `h20_...`. See the
    /// [module docs](self). Fails for Q4 and T4.
    pub fn reduced(self) -> Result<Self> {
        let c = self.shape.hourglass();
        self.reduced_with(c)
    }
    /// [`Solid::reduced`] with another hourglass coefficient, zero for none.
    pub fn reduced_with(mut self, hourglass: f64) -> Result<Self> {
        let shape = self.shape;
        let Some(quadrature) = shape.reduced_quadrature() else {
            return Err(Error::Mesh(format!(
                "{}: there is no reduced integration for this shape",
                self.name
            )));
        };
        if !self.reduced {
            self.name = self.name.replacen(shape.name(), &self.prefix(true), 1);
        }
        self.reduced = true;
        self.points = tabulate(shape, quadrature);
        self.hourglass = (hourglass != 0.0).then(|| Hourglass {
            coefficient: hourglass,
            full: tabulate(shape, shape.quadrature()),
            project: (shape.quadrature().iter())
                .map(|(x, _)| shape.reduced_weights(*x))
                .collect(),
        });
        Ok(self)
    }
    /// Start of the kernel name and of the names of the tables.
    fn prefix(&self, reduced: bool) -> String {
        format!("{}{}", self.shape.name(), if reduced { "r" } else { "" })
    }
    /// Every table: name and values.
    fn tables(&self) -> Vec<(String, Vec<f64>)> {
        let dim = self.shape.dim();
        let mut t = Vec::new();
        let mut add = |prefix: String, points: &Points| {
            let dshape = (points.iter())
                .flat_map(|(_, dn)| dn.iter().flat_map(|d| d[..dim].to_vec()))
                .collect();
            t.push((format!("{prefix}_dshape"), dshape));
            t.push((
                format!("{prefix}_weight"),
                points.iter().map(|p| p.0).collect(),
            ));
        };
        add(self.prefix(self.reduced), &self.points);
        if let Some(h) = &self.hourglass {
            add(self.prefix(false), &h.full);
            t.push((format!("{}_project", self.prefix(true)), h.project.concat()));
        }
        t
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
        let mut f = self.form.fields();
        f.push(FieldSpec::element("stress", 6));
        f.extend((self.tables().into_iter()).map(|(name, v)| FieldSpec::global(name, v.len())));
        if self.shape.dim() == 2 {
            f.push(FieldSpec::element("thickness", 1).with_default(1.0));
        }
        if let Some(c) = self.commit_kernel() {
            f.extend(c.fields());
        }
        f
    }
    fn init_fields(&self, data: &mut GlobalData) -> Result<()> {
        for (name, values) in self.tables() {
            data.field_mut(&name)?.data = values;
        }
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
        let hourglass = match self.hourglass {
            Some(_) => HOURGLASS_WGSL,
            None => NO_HOURGLASS_WGSL,
        };
        let nen = self.shape.num_nodes();
        let on = self.hourglass.is_some();
        format!(
            "const NEN: u32 = {nen}u;\nconst NQP: u32 = {nqp}u;\n\
             const NQP_GEO: u32 = {}u;\nconst NQP_DISP: u32 = {}u;\n\
             const USE_HOURGLASS: bool = {on};\nconst HOURGLASS: real = {:?};\n\
             const NFULL: u32 = {}u;\nconst NQP_HG: u32 = {}u;\nconst NEN2_HG: u32 = {}u;\n\
             {}// ---- element ----\n{}",
            size(terms.geometric),
            size(terms.disp_map),
            self.hourglass.as_ref().map_or(0.0, |h| h.coefficient),
            self.hourglass.as_ref().map_or(0, |h| h.full.len()),
            size(on),
            if on { nen * nen } else { 1 },
            self.form.wgsl(&self.name, "solid"),
            WGSL.replace("SOLID_HOURGLASS", hourglass)
                .replace("SHAPE", &self.prefix(self.reduced))
                .replace("FULL_", &format!("{}_", self.prefix(false)))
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
        let mut reduced = Vec::new(); // gradients at the reduced points
        for (q, (weight, dn)) in self.points.iter().enumerate() {
            let vol = gradients(dim, &x, dn, &mut g) * weight * thickness;
            if self.hourglass.is_some() {
                reduced.push(g.clone());
            }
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
        if let Some(h) = &self.hourglass {
            let mu = self.form.shear_modulus(data, e) * thickness;
            h.add(mu, dim, &x, &u, &reduced, out);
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
