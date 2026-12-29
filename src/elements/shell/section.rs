//! What the shells share: the constitutive law in plane stress at points through the
//! thickness, for small and for finite strain, with its history.

use crate::constitutive::{ConstitutiveLaw, MaterialPoint};
use crate::data::GlobalData;
use crate::elements::solid::{CommitState, Formulation};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::ElementOutput;
use crate::kinematics::{SmallStrain, StrainMeasure, TotalLagrangian};
use crate::materials::PullBack;
use crate::tensor::Mat3;
use std::sync::Arc;

const WGSL: &str = r#"
// sqrt(1 + x) - 1
fn root_change(x: real) -> real { return x / (1.0 + sqrt(1.0 + x)); }
// F - I for the upper triangular F with F^T F = I + 2 E, for the strains 11, 22, 2 12, 2 13, 2 23
fn upper_triangular(e: array<real, 5>) -> mat3x3<real> {
    let h11 = root_change(2.0 * e[0]);
    let f12 = e[2] / (1.0 + h11);
    let f13 = e[3] / (1.0 + h11);
    let h22 = root_change(2.0 * e[1] - f12 * f12);
    let f23 = (e[4] - f12 * f13) / (1.0 + h22);
    let area = h11 + h22 + h11 * h22;
    // the first guess for the thickness keeps the volume
    return mat3x3<real>(vec3<real>(h11, 0.0, 0.0), vec3<real>(f12, h22, 0.0),
                        vec3<real>(f13, f23, -area / (1.0 + area)));
}
// displacement gradient that gives the law these strains
fn law_gradient(e: array<real, 5>) -> mat3x3<real> {
    if (FINITE_LAW) { return upper_triangular(e); }
    return mat3x3<real>(vec3<real>(e[0], 0.0, 0.0), vec3<real>(e[2], e[1], 0.0), vec3<real>(e[3], e[4], 0.0));
}
"#;

/// `n` points and weights of Gauss on -1 to 1.
pub fn gauss(n: usize) -> Vec<(f64, f64)> {
    let mut points: Vec<_> = (0..n)
        .map(|i| {
            // Newton's method for the zeros of the Legendre polynomial
            let mut x = -(std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut slope = 1.0;
            for _ in 0..20 {
                let (mut p, mut last) = (1.0, 0.0);
                for k in 0..n {
                    let k = k as f64;
                    (p, last) = (((2.0 * k + 1.0) * x * p - k * last) / (k + 1.0), p);
                }
                slope = n as f64 * (x * p - last) / (x * x - 1.0);
                x -= p / slope;
            }
            (x, 2.0 / ((1.0 - x * x) * slope * slope))
        })
        .collect();
    // exactly symmetric, so that bending does not stretch the surface by round-off
    for i in 0..n / 2 {
        points[n - 1 - i] = (-points[i].0, points[i].1);
    }
    if n % 2 == 1 {
        points[n / 2].0 = 0.0;
    }
    points
}

/// `F - I` for the upper triangular `F` with `F^T F = I + 2 E`, for the strains 11, 22,
/// 2 12, 2 13, 2 23. The component 33 is a guess that keeps the volume.
pub fn upper_triangular(e: [f64; 5]) -> Mat3 {
    let root_change = |x: f64| x / (1.0 + (1.0 + x).sqrt()); // sqrt(1 + x) - 1
    let h11 = root_change(2.0 * e[0]);
    let (f12, f13) = (e[2] / (1.0 + h11), e[3] / (1.0 + h11));
    let h22 = root_change(2.0 * e[1] - f12 * f12);
    let f23 = (e[4] - f12 * f13) / (1.0 + h22);
    let area = h11 + h22 + h11 * h22;
    [
        [h11, f12, f13],
        [0.0, h22, f23],
        [0.0, 0.0, -area / (1.0 + area)],
    ]
}

/// Large rotation, and the stress in the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lagrangian {
    Total,
    Updated,
}

/// Law and integration points of a shell.
/// Shells have no dof for the variable of a nonlocal law.
fn local_only(law: &dyn ConstitutiveLaw) -> Result<()> {
    match law.nonlocal() {
        true => Err(Error::Mesh(format!(
            "shells do not support nonlocal laws: '{}'",
            law.name()
        ))),
        false => Ok(()),
    }
}

#[derive(Clone)]
pub struct Section {
    form: Formulation,
    kinematics: Option<Lagrangian>,
    /// Points through the thickness on -1 to 1, with weights.
    pub thickness: Vec<(f64, f64)>,
}

impl Section {
    pub fn small_strain(law: impl ConstitutiveLaw + 'static) -> Result<Self> {
        local_only(&law)?;
        let form = Formulation::new(Arc::new(SmallStrain), Arc::new(law))?;
        Ok(Self::new(form, None))
    }
    /// For a law for the total or for the updated Lagrangian formulation.
    pub fn finite_strain(law: impl ConstitutiveLaw + 'static) -> Result<Self> {
        local_only(&law)?;
        let spatial = law.accepts(StrainMeasure::Almansi);
        let law: Arc<dyn ConstitutiveLaw> = match law.accepts(StrainMeasure::GreenLagrange) {
            false if spatial => Arc::new(PullBack(law)),
            _ => Arc::new(law),
        };
        let form = Formulation::new(Arc::new(TotalLagrangian), law)?;
        Ok(Self::new(form, Some(Lagrangian::Total)))
    }
    fn new(mut form: Formulation, kinematics: Option<Lagrangian>) -> Self {
        form.plane_stress = true;
        let points = if form.num_state() > 0 { 5 } else { 2 };
        Self {
            form,
            kinematics,
            thickness: gauss(points),
        }
    }
    /// The same law for large rotation.
    pub fn output(mut self, kinematics: Lagrangian) -> Self {
        self.kinematics = Some(kinematics);
        self
    }
    pub fn set_points(&mut self, n: usize) -> Result<()> {
        if !(2..=20).contains(&n) {
            return Err(Error::Mesh(format!(
                "{n} points through the thickness of a shell, not 2 to 20"
            )));
        }
        self.thickness = gauss(n);
        Ok(())
    }

    /// Whether the rotation may be large.
    pub fn finite(&self) -> bool {
        self.kinematics.is_some()
    }
    /// Whether the output is the Cauchy stress of a large deformation.
    pub fn cauchy(&self) -> bool {
        self.kinematics == Some(Lagrangian::Updated)
    }
    fn finite_law(&self) -> bool {
        self.form.kin.strain_measure() == StrainMeasure::GreenLagrange
    }
    /// `<prefix>_<law>`, `<prefix>_tl_<law>` or `<prefix>_ul_<law>`. A law for small strain
    /// can have the name of one for finite strain, so with large rotation it is
    /// `small_<law>`.
    pub fn kernel_name(&self, prefix: &str) -> String {
        let kinematics = match self.kinematics {
            None => "",
            Some(Lagrangian::Total) => "tl_",
            Some(Lagrangian::Updated) => "ul_",
        };
        let law = match self.finite() && !self.finite_law() {
            true => "small_",
            false => "",
        };
        format!("{prefix}_{kinematics}{law}{}", self.form.law.name())
    }

    /// Those of the law, the thickness and the output.
    pub fn fields(&self) -> Vec<FieldSpec> {
        let mut f = self.form.fields();
        f.extend([
            FieldSpec::element("thickness", 1).with_default(1.0),
            FieldSpec::element("stress_top", 6),
            FieldSpec::element("stress_bottom", 6),
        ]);
        f
    }
    /// The kernel that commits the history, if there is any, for `points` integration
    /// points in the surface. The two faces have a point each for the output.
    pub fn commit_kernel(&self, name: &str, nen: usize, points: usize) -> Option<CommitState> {
        let points = points * self.thickness.len() + 2;
        self.form.commit_kernel(name, 3, nen, points)
    }
    pub fn has_cpu(&self) -> bool {
        self.form.has_cpu()
    }
    pub fn shear_modulus(&self, data: &GlobalData, e: usize) -> f64 {
        self.form.shear_modulus(data, e)
    }

    /// Constants and functions ahead of the WGSL of the element. The law is evaluated by
    /// `shell_point`, see [`Formulation::wgsl`].
    pub fn wgsl(&self, name: &str) -> String {
        format!(
            "const FINITE_LAW: bool = {};\nconst FINITE: bool = {};\nconst CAUCHY: bool = {};\n\
             const NT: u32 = {}u;\nconst NAVG1: u32 = {}u;\n{}\n{WGSL}",
            self.finite_law(),
            self.finite(),
            self.cauchy(),
            self.thickness.len(),
            self.form.law.averages().len().max(1),
            self.form.wgsl(name, "shell"),
        )
    }
    /// Replace `T_POINTS`, `T_WEIGHTS`, `SHELL_ADD_AVERAGES` and `SHELL_STORE_AVERAGES` in
    /// the source of an element.
    pub fn fill(&self, source: &str) -> String {
        let (mut add, mut store) = (String::new(), String::new());
        for (i, (name, var)) in self.form.law.averages().iter().enumerate() {
            add += &format!("        avg[{i}] += w * mp.state[{var}];\n");
            store += &format!("    {name}_set(e, 0u, avg[{i}] / volume);\n");
        }
        let list = |f: fn(&(f64, f64)) -> f64| {
            let values = self.thickness.iter().map(|p| format!("{:?}", f(p)));
            values.collect::<Vec<_>>().join(", ")
        };
        source
            .replace("T_POINTS", &list(|p| p.0))
            .replace("T_WEIGHTS", &list(|p| p.1))
            .replace("SHELL_ADD_AVERAGES", &add)
            .replace("SHELL_STORE_AVERAGES", &store)
    }

    /// The material points of element `e` of the kernel `name`.
    pub fn points<'a>(&'a self, name: &'a str, data: &'a GlobalData, e: usize) -> Points<'a> {
        let state_old = match self.form.num_state() {
            0 => &[][..],
            _ => data.field(&format!("{name}_state_old")).unwrap().entity(e),
        };
        Points {
            section: self,
            name,
            data,
            e,
            state_old,
            state: Vec::with_capacity(state_old.len()),
            averages: vec![0.0; self.form.law.averages().len()],
            volume: 0.0,
        }
    }
}

/// History and averages of an element during its assembly.
pub struct Points<'a> {
    section: &'a Section,
    name: &'a str,
    data: &'a GlobalData,
    e: usize,
    state_old: &'a [f64],
    state: Vec<f64>,
    averages: Vec<f64>,
    volume: f64,
}

impl Points<'_> {
    /// The law at point `q`, called in the order of the points, for the strains 11, 22,
    /// 2 12, 2 13, 2 23. Also returns the strain 33.
    pub fn evaluate(&mut self, q: usize, e: [f64; 5]) -> (MaterialPoint, f64) {
        let form = &self.section.form;
        let h = match self.section.finite_law() {
            true => upper_triangular(e),
            false => [[e[0], e[2], e[3]], [0.0, e[1], e[4]], [0.0; 3]],
        };
        let ns = form.num_state();
        let old = &self.state_old[q * ns..(q + 1) * ns];
        let (kp, mp) = form.evaluate(self.name, self.data, (self.e, q), h, old);
        self.state.extend_from_slice(&mp.state);
        assert_eq!(
            self.state.len(),
            (q + 1) * ns,
            "{}: state resized",
            self.name
        );
        (mp, kp.strain[2])
    }
    /// Add a point with the volume `w` to the averages of the history.
    pub fn average(&mut self, w: f64, mp: &MaterialPoint) {
        let names = self.section.form.law.averages();
        for (a, (_, var)) in self.averages.iter_mut().zip(names) {
            *a += w * mp.state[var];
        }
        self.volume += w;
    }
    /// Write history and averages.
    pub fn finish(self, out: &mut ElementOutput) {
        let names = self.section.form.law.averages();
        for ((name, _), a) in names.iter().zip(self.averages) {
            let write = (name.to_string(), vec![a / self.volume]);
            out.field_writes.push(write);
        }
        if !self.state.is_empty() {
            let write = (format!("{}_state", self.name), self.state);
            out.field_writes.push(write);
        }
    }
}
