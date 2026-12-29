//! Ductile damage of metals by voids: the model of Gurson, Tvergaard and Needleman (GTN),
//! in small and in finite strain.
//!
//! Metals contain small voids, or particles around which voids open. Under tension the
//! voids grow, which softens the material, and in the end they join and it breaks. With
//! the von Mises stress `q`, the mean stress `m`, the yield stress `s` of the matrix
//! between the voids and the porosity `f` (volume of the voids over the total one),
//!
//! ```text
//! yield function  (q/s)^2 + 2 q1 f* cosh(3/2 q2 m/s) - 1 - q3 f*^2 = 0
//! ```
//!
//! Plastic flow is associated with it, so voids under tension increase the volume. Without
//! voids this is von Mises plasticity. The matrix hardens by its own equivalent plastic
//! strain `p`, see [`IsotropicHardening`], and does all the plastic work,
//! `(1 - f) s dp = sigma : deps_p`. The porosity changes by
//!
//! | | |
//! |---|---|
//! | growth | `df = (1 - f) tr(deps_p)`, as the matrix keeps its volume |
//! | nucleation | `df = A(p) dp`, only under tension; `A` is the normal distribution with mean `nucleation_strain`, standard deviation `nucleation_deviation` and the sum `nucleated_porosity` |
//! | coalescence | from the critical porosity on, `f*` rises faster than `f`, so that the strength is gone at the porosity of failure |
//!
//! # Failure
//!
//! `f*` is limited such that broken material keeps the fraction
//! [`residual_strength`](GtnParameters::residual_strength) of its strength. Without that,
//! `K` would become singular. Elements are not removed.
//!
//! # Stress update
//!
//! Backward Euler from the committed history, but with the exact integrals of growth and
//! nucleation, so that the porosity fits the plastic volume and never more voids nucleate
//! than there are particles, whatever the size of the increments. That leaves three
//! equations at each point, solved with Newton's method, and for large increments by
//! following the solution from first yield to the full strain. The stress is not finite if
//! both fail; use a smaller increment then. The tangent is the exact derivative of
//! the update.
//!
//! * **Unsymmetric tangent,** because the porosity depends on both parts of the flow.
//!   Conjugate gradients do not apply. Use
//!   [`solve_ilu_gmres`](crate::statics::solve_ilu_gmres) or
//!   [`solve_amg_gmres`](crate::statics::solve_amg_gmres) with
//!   [`Statics`](crate::statics::Statics), and
//!   [`Criterion::Residual`](crate::newton::Criterion::Residual) for its line search.
//! * **The mesh matters.** The material softens, so the strain concentrates in one row of
//!   elements, however thin. The force after the start of fracture, and the energy spent,
//!   depend on the size of the elements, which has to be chosen as a parameter of the
//!   material (often the distance of the voids), unless the nonlocal version is used.
//!
//! * **Closed voids.** Beyond a pressure of about eight times the yield stress the yield
//!   function no longer depends on it, because the porosity would have to be resolved to
//!   less than 4e-6.
//!
//! # Finite strain
//!
//! As for [metals without voids](crate::materials::plasticity), `F = F_e F_p` with a linear
//! law between the Kirchhoff stress and the logarithmic elastic strain. The yield function
//! takes the **Cauchy stress**, as in [`FiniteMohrCoulomb`](crate::materials::FiniteMohrCoulomb),
//! because the volume changes. The porosity then satisfies
//! `det F_p = (1 - f0) / (1 - f)` exactly if no voids nucleate.
//!
//! # History
//!
//! | | |
//! |---|---|
//! | 0-5 | small strain: plastic strain, Voigt, engineering shear |
//! | | finite strain: `C_p^-1 - I` with `C_p = F_p^T F_p`, Voigt, tensor shear |
//! | 6 | `p` of the matrix, element average in the field `equivalent_plastic_strain` |
//! | 7 | porosity `f`, element average in the field `porosity`; zero before the first assembly stands for the initial one |
//!
//! Commit it after every converged increment, see [`crate::constitutive`].
//!
//! # Nonlocal version
//!
//! [`Gtn::nonlocal`] takes the porosity from the neighbourhood of the point by gradient theory
//! ([`crate::elements::implicit_gradient`]), so force and energy of the fracture do not depend on the
//! mesh once the elements are small compared with the internal length `l`. The variable that is
//! averaged is the **logarithmic porosity**
//!
//! ```text
//! kappa = -ln(1 - f)
//! local         d kappa = tr(deps_p) + A(p) dp / (1 - f)      from  df = (1 - f) tr(deps_p) + A(p) dp
//! nonlocal      phi - l^2 div(grad(phi)) = kappa
//! porosity      f = 1 - exp(-phi)
//! ```
//!
//! and this `f` is used everywhere in the equations above. Where the strain is uniform,
//! `phi = kappa`, and the model is exactly the local one.
//!
//! * **Why not the porosity itself?** It cannot exceed 1. In a row of elements that opens like a
//!   crack its average then stops rising while the row is still thin, and the finer the mesh, the
//!   less the strength falls: the results depend on the mesh again. `kappa`
//!   grows with the opening without limit, so its average does not depend on how wide the row is.
//! * **The strain itself** is not averaged. With `f` given the matrix still hardens, which spreads the
//!   strain; if it hardens little, the strain near the end can still concentrate in few elements.
//!   Force, energy and porosity do not.
//! * **`l`** is a material parameter, of the order of the distance of the voids. It adds to
//!   the energy of fracture. Local constants need to be fitted again with it.
//! * **Output:** `porosity` is `f`, `void_strain` the local `kappa`. In the history 7 is `kappa` and
//!   8 is `f`.
//!
//! # Locking
//!
//! Prefer reduced integration, as for [metals](crate::materials::plasticity). Incompatible
//! modes solve for some strains locally, from zero every time. With this law that fails
//! already at a few percent of strain. Plane stress does not have this limit.
//!
//! # Literature
//!
//! Quoted from memory, please check: A. L. Gurson, J. Eng. Mater. Technol. 99, 2-15 (1977);
//! V. Tvergaard and A. Needleman, Acta Metall. 32, 157-169 (1984); N. Aravas, IJNME 24,
//! 1395-1416 (1987). Gradient-enhanced versions with a nonlocal volumetric plastic strain, to
//! which this one is similar: T. Linse, G. Hütter and M. Kuna, Eng. Fract. Mech. 95, 13-28 (2012).

use crate::constitutive::{ConstitutiveLaw, CpuConstitutiveLaw, MaterialPoint, NonlocalPoint};
use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kinematics::StrainMeasure;
use crate::materials::log_strain::{LOG_STRAIN_WGSL, LogStrain, MATH_WGSL};
use crate::materials::{FlowStress, IsotropicHardening, LinearElastic};
use crate::tensor::{EIGEN_WGSL, Mat3, cofactor, mat3};
use std::ops::Range;

/// Plasticity with voids; see the [module docs](self).
///
/// Reads `youngs_modulus`, `poisson_ratio`, the fields of the [`IsotropicHardening`] of the
/// matrix and `gtn`, which [`GtnParameters::apply`] sets (elem). Writes
/// `equivalent_plastic_strain` and `porosity` (elem, averages).
///
/// ```no_run
/// # use prisma::{*, elements::*, materials::*};
/// # fn f(plugins: &mut PluginManager) -> Result<()> {
/// let law = Gtn::small_strain(IsotropicHardening::linear());
/// plugins.add(SolidPlugin::from(Solid::new(Shape::Q8, law).reduced()?))?;    // "q8r_gtn"
/// let law = Gtn::finite_strain(IsotropicHardening::linear());
/// let steel = Solid::with_kinematics(Shape::Q8, UpdatedLagrangian, law)?;
/// plugins.add(SolidPlugin::from(steel.reduced()?))?;                         // "q8r_ul_gtn"
/// # Ok(()) }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gtn {
    hardening: IsotropicHardening,
    finite: bool,
    nonlocal: bool,
}

impl Gtn {
    /// For [`SmallStrain`](crate::SmallStrain).
    pub fn small_strain(hardening: IsotropicHardening) -> Self {
        Self {
            hardening,
            finite: false,
            nonlocal: false,
        }
    }
    /// For [`UpdatedLagrangian`](crate::UpdatedLagrangian). The stress is the Cauchy
    /// stress.
    pub fn finite_strain(hardening: IsotropicHardening) -> Self {
        Self {
            hardening,
            finite: true,
            nonlocal: false,
        }
    }
    /// The nonlocal version, `gtn_nonlocal`; see [Nonlocal version](self#nonlocal-version). Needs
    /// one more dof per node and [`set_length`](crate::elements::implicit_gradient::set_length).
    pub fn nonlocal(self) -> Self {
        Self {
            nonlocal: true,
            ..self
        }
    }
}

/// Voids and their effect, for [`Gtn`]. The default are the constants that Tvergaard and
/// Needleman used for the cup-cone fracture of a round bar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GtnParameters {
    /// Factors in the yield function; `q3` is usually `q1^2` and must not be larger.
    pub q1: f64,
    pub q2: f64,
    pub q3: f64,
    pub initial_porosity: f64,
    /// Porosity that nucleates in total, zero for none.
    pub nucleated_porosity: f64,
    /// Plastic strain of the matrix at which most voids nucleate, and its standard
    /// deviation.
    pub nucleation_strain: f64,
    pub nucleation_deviation: f64,
    /// Porosity at which voids begin to join, and at which the material has failed.
    /// `None` leaves `f* = f`.
    pub coalescence: Option<(f64, f64)>,
    /// Fraction of the strength in shear that failed material keeps, above 0 and below 1.
    pub residual_strength: f64,
}

impl Default for GtnParameters {
    fn default() -> Self {
        Self {
            q1: 1.5,
            q2: 1.0,
            q3: 2.25,
            initial_porosity: 0.0,
            nucleated_porosity: 0.04,
            nucleation_strain: 0.3,
            nucleation_deviation: 0.1,
            coalescence: Some((0.15, 0.25)),
            residual_strength: 0.02,
        }
    }
}

impl GtnParameters {
    /// Start value of the variable of the [nonlocal version](self#nonlocal-version), for
    /// [`set_value`](crate::elements::implicit_gradient::set_value).
    pub fn initial_nonlocal_value(&self) -> f64 {
        -(-self.initial_porosity).ln_1p()
    }
    /// Set the field `gtn` of `elems`. Fails if the parameters make no sense.
    pub fn apply(&self, data: &mut GlobalData, elems: Range<usize>) -> Result<()> {
        let bad = |m: &str| Err(Error::Mesh(format!("GTN: {m}: {self:?}")));
        let (q1, q3) = (self.q1, self.q3);
        // round-off in q3 = q1^2
        let root = q1 * q1 - q3;
        let root = if root.abs() < 1e-12 * q1 * q1 {
            0.0
        } else {
            root
        };
        if !(q1 > 0.0 && q1.is_finite() && self.q2 > 0.0 && self.q2.is_finite())
            || !(q3 >= 0.0 && root >= 0.0)
        {
            return bad("needs q1, q2 > 0 and 0 <= q3 <= q1^2");
        }
        if !(self.residual_strength > 0.0 && self.residual_strength < 1.0) {
            return bad("the residual strength must be between 0 and 1");
        }
        let (f0, f_n, s_n) = (
            self.initial_porosity,
            self.nucleated_porosity,
            self.nucleation_deviation,
        );
        if !((0.0..1.0).contains(&f0) && f_n >= 0.0 && f0 + f_n < 1.0) {
            return bad("the porosities must not be negative and their sum below 1");
        }
        if f_n > 0.0 && !(s_n > 0.0 && s_n.is_finite() && self.nucleation_strain.is_finite()) {
            return bad("the standard deviation of the nucleation strain must be positive");
        }
        // The smallest f* without any strength, the root of 1 + q3 f*^2 = 2 q1 f*. At f*
        // = x the strength in shear is sqrt(1 + q3 x^2 - 2 q1 x) of the matrix.
        let ultimate = 1.0 / (q1 + root.sqrt());
        let r2 = self.residual_strength.powi(2);
        let limit = (1.0 - r2) / (q1 + (root + q3 * r2).sqrt());
        let (critical, slope) = match self.coalescence {
            None => (1.0, 1.0),
            Some((c, f)) => {
                if !(c >= 0.0 && c < f && f < 1.0 && c < ultimate) {
                    return bad("needs 0 <= critical < failure porosity < 1");
                }
                (c, (ultimate - c) / (f - c))
            }
        };
        let values = [
            q1,
            self.q2,
            q3,
            f0,
            f_n,
            self.nucleation_strain,
            if f_n > 0.0 { s_n } else { 1.0 },
            critical,
            slope,
            limit,
        ];
        let field = data.field_mut("gtn")?;
        elems.for_each(|e| field.entity_mut(e).copy_from_slice(&values));
        Ok(())
    }
}

/// History variables.
const P: usize = 6;
const POROSITY: usize = 7;
const NONLOCAL: usize = 8;
/// Newton iterations of the stress update, and how often a step is halved.
const MAX_ITER: usize = 50;
const MAX_HALVINGS: usize = 12;
/// Largest number of steps in [`Point::follow`].
const MAX_FOLLOW: usize = 100;
/// Largest argument of sinh and cosh in the yield function, a mean stress of about eight
/// times the yield stress. A porosity below 4e-6, which would matter beyond, is that of
/// voids that have closed under pressure; it cannot be resolved next to the solid volume.
const MAX_ARGUMENT: f64 = 12.0;
/// Accuracy of yield function and flow rule relative to cosh, from the round-off in the
/// porosity.
const COSH_ACCURACY: f64 = 1e-5;

const WGSL: &str = r#"
struct GtnPoint {
    e: u32,
    k: real,            // bulk modulus
    g3: real,           // three times the shear modulus
    scale: real,        // factor of the yield stress: J for Kirchhoff stresses
    p: real,            // history at the start of the increment
    f: real,
    mean: real,         // mean and von Mises stress of the elastic trial state
    q: real,
    value: real,        // nonlocal variable, and the local one at the start
    source: real,
}
// The equations at one iterate and their derivatives by the unknowns, and by the trial
// mean stress, the trial von Mises stress and ln J: [column][equation]
struct GtnEquations {
    r: vec3<real>,
    jacobian: mat3x3<real>,
    parameters: mat3x3<real>,
    s: real,            // yield stress and its slope
    h: real,
    f: real,
    cosh_w: real,
    by_value: vec3<real>,   // derivatives by the nonlocal variable
}
struct GtnSolution {
    ok: bool,
    z: vec3<real>,
    eq: GtnEquations,
}
struct GtnUpdate {
    ok: bool,
    mean: real,
    theta: real,
    d_mean: vec3<real>,
    d_theta: vec3<real>,
    volume: real,
    shape: real,
    p: real,
    f: real,
    source: real,           // local variable of the nonlocal version
    d_source: vec3<real>,
    by_value: vec3<real>,   // derivatives of mean, theta and source by the nonlocal variable
}

fn gtn_erf(x: real) -> real {
    if (abs(x) > 6.0) { return select(real(-1.0), real(1.0), x > 0.0); }
    var term = x;
    var sum = x;
    for (var n = 1u; n < 200u; n++) {
        term *= 2.0 * x * x / real(2u * n + 1u);
        sum += term;
        if (abs(term) <= 0.1 * REAL_EPSILON * abs(sum)) { break; }
    }
    return 1.1283791670955126 * pl_exp(-x * x) * sum;
}
fn gtn_solve(a: mat3x3<real>, b: vec3<real>) -> vec3<real> {
    let c = cross(a[1], a[2]);
    return vec3<real>(dot(c, b), dot(cross(a[2], a[0]), b), dot(cross(a[0], a[1]), b)) * (1.0 / dot(c, a[0]));
}
fn gtn_yield_stress(pt: GtnPoint, dp: real) -> vec2<real> {
    return pt.scale * flow_stress(pt.e, pt.p, dp, real(0.0));
}
// f* and its derivative
fn gtn_effective(e: u32, f: real) -> vec2<real> {
    let critical = gtn_get(e, 7u);
    var x = vec2<real>(f, 1.0);
    if (f > critical) {
        let slope = gtn_get(e, 8u);
        x = vec2<real>(critical + slope * (f - critical), slope);
    }
    let limit = gtn_get(e, 9u);
    if (x.x < limit) { return x; }
    return vec2<real>(limit, 0.0);
}
// 1 - exp(-x), in f32 without losing the small porosities
fn gtn_grown(x: real) -> real {
    if (REAL_EPSILON > 1e-10 && abs(x) < 0.1) {
        return x * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x / 120.0))));
    }
    return 1.0 - pl_exp(-x);
}
// porosity that nucleates in the increment and its derivative by dp
fn gtn_nucleated(pt: GtnPoint, dp: real) -> vec2<real> {
    let total = gtn_get(pt.e, 4u);
    if (pt.mean <= 0.0 || total <= 0.0) { return vec2<real>(); }
    let width = gtn_get(pt.e, 6u) * 1.4142135623730951;
    let z0 = (pt.p - gtn_get(pt.e, 5u)) / width;
    let z1 = (pt.p + dp - gtn_get(pt.e, 5u)) / width;
    return vec2<real>(0.5 * total * (gtn_erf(z1) - gtn_erf(z0)),
                      0.5 * total * 1.1283791670955126 * pl_exp(-z1 * z1) / width);
}
// f and its derivatives by the plastic volume strain and dp
fn gtn_porosity(pt: GtnPoint, volume: real, dp: real) -> vec3<real> {
    if (GTN_NONLOCAL) { return vec3<real>(pt.f, 0.0, 0.0); }
    let total = gtn_get(pt.e, 4u);
    if (pt.f == 0.0 && (pt.mean <= 0.0 || total == 0.0)) { return vec3<real>(); }
    let solid = (1.0 - pt.f) * pl_exp(-volume);
    var f = vec3<real>(1.0 - solid, solid, 0.0);
    // in f32, 1 - solid would lose the small porosities
    if (REAL_EPSILON > 1e-10 && abs(volume) < 0.1) { f.x = pt.f + (1.0 - pt.f) * gtn_grown(volume); }
    let n = gtn_nucleated(pt, dp);
    f.x += n.x;
    f.z = n.y;
    return f;
}
// sinh and cosh
fn gtn_hyperbolic(w: real) -> vec2<real> {
    let e = pl_exp(clamp(w, real(-GTN_MAX_ARGUMENT), real(GTN_MAX_ARGUMENT)));
    return 0.5 * vec2<real>(e - 1.0 / e, e + 1.0 / e);
}
fn gtn_yield_function(e: u32, mean: real, q: real, s: real, fs: real) -> real {
    let c = gtn_hyperbolic(1.5 * gtn_get(e, 1u) * mean / s).y;
    return q / s * (q / s) + 2.0 * gtn_get(e, 0u) * fs * c - 1.0 - gtn_get(e, 2u) * fs * fs;
}

struct GtnTerms {
    q1: real, q3: real, a: real, dp: real, x: real, y: real,
    ms: real,           // m / s
    fs: real, slope: real, sinh_w: real, cosh_w: real,
}
// Derivatives of the equations from those of volume, f, w and y, and of what appears
// explicitly
fn gtn_row(t: GtnTerms, v: real, f: real, w: real, y: real, rest: real) -> vec3<real> {
    let fs = t.slope * f;
    return vec3<real>(
        2.0 * t.y * y + 2.0 * t.q1 * (fs * t.cosh_w + t.fs * t.sinh_w * w) - 2.0 * t.q3 * t.fs * fs,
        v - t.x * t.a * t.q1 * (fs * t.sinh_w + t.fs * t.cosh_w * w),
        -f * t.dp - t.ms * v - 2.0 * t.x * t.y * y + rest);
}
// Unknowns: the plastic multiplier x, the mean stress m, and dp
fn gtn_equations(pt: GtnPoint, z: vec3<real>) -> GtnEquations {
    let sh = gtn_yield_stress(pt, z.z);
    let s = sh.x;
    let h = sh.y;
    let m = z.y;
    let volume = (pt.mean - m) / pt.k;
    let f = gtn_porosity(pt, volume, z.z);
    let fm = -f.y / pt.k;
    let fs = gtn_effective(pt.e, f.x);
    let b = s + pt.g3 * z.x;

    var t: GtnTerms;
    t.q1 = gtn_get(pt.e, 0u);
    t.q3 = gtn_get(pt.e, 2u);
    t.a = 1.5 * gtn_get(pt.e, 1u);
    t.dp = z.z;
    t.x = z.x;
    t.y = pt.q / b;
    t.ms = m / s;
    t.fs = fs.x;
    t.slope = fs.y;
    let w = t.a * m / s;
    let hyp = gtn_hyperbolic(w);
    t.sinh_w = hyp.x;
    t.cosh_w = hyp.y;
    var free = real(1.0);       // no change beyond the limit
    if (abs(w) >= GTN_MAX_ARGUMENT) { free = real(0.0); }
    let c = t.q1 * t.a * t.fs;
    let y = t.y;

    var eq: GtnEquations;
    eq.r = vec3<real>(
        y * y + 2.0 * t.q1 * t.fs * hyp.y - 1.0 - t.q3 * t.fs * t.fs,
        volume - z.x * c * hyp.x,
        (1.0 - f.x) * z.z - t.ms * volume - z.x * y * y);
    let o = real(0.0);
    eq.jacobian[0] = gtn_row(t, o, o, o, -y * pt.g3 / b, -y * y);
    eq.jacobian[0].y = -c * hyp.x;
    eq.jacobian[1] = gtn_row(t, -1.0 / pt.k, fm, free * t.a / s, o, -volume / s);
    eq.jacobian[2] = gtn_row(t, o, f.z, -free * w * h / s, -y * h / b, 1.0 - f.x + t.ms * volume * h / s);
    eq.parameters[0] = gtn_row(t, 1.0 / pt.k, -fm, o, o, o);
    eq.parameters[1] = gtn_row(t, o, o, o, 1.0 / b, o);
    eq.parameters[2] = gtn_row(t, o, o, -free * w, -y * s / b, t.ms * volume);
    if (GTN_NONLOCAL && pt.value > 0.0) { eq.by_value = gtn_row(t, o, 1.0 - f.x, o, o, o); }
    eq.s = s;
    eq.h = h;
    eq.f = f.x;
    eq.cosh_w = hyp.y;
    return eq;
}

// Factor that scales the trial stress back to the yield surface of the last increment
fn gtn_first_yield(pt: GtnPoint, s: real, fs: real) -> real {
    let q1 = gtn_get(pt.e, 0u);
    let q3 = gtn_get(pt.e, 2u);
    let w = 1.5 * gtn_get(pt.e, 1u) * abs(pt.mean) / s;
    let y = pt.q / s;
    var t = real(1.0);
    if (y > 1.0) { t = 1.0 / y; }
    if (fs > 0.0 && w > 0.0) {
        let c = (1.0 + q3 * fs * fs) / (2.0 * q1 * fs);
        t = min(t, pl_log(c + sqrt(max(c * c - 1.0, real(0.0)))) / w);
    }
    for (var i = 0u; i < 8u; i++) {
        let r = gtn_yield_function(pt.e, t * pt.mean, t * pt.q, s, fs);
        let d = 2.0 * y * y * t + 2.0 * q1 * fs * w * gtn_hyperbolic(w * t).x;
        if (!(d > 0.0)) { break; }
        t = clamp(t - r / d, 1e-3 * t, t);
    }
    return t;
}

fn gtn_limit(pt: GtnPoint, z: vec3<real>) -> vec3<real> {
    let o = real(0.0);
    return vec3<real>(max(z.x, o), clamp(z.y, min(pt.mean, o), max(pt.mean, o)), max(z.z, o));
}
fn gtn_merit(eq: GtnEquations, size: real) -> real {
    var accuracy = real(1e-5);
    if (REAL_EPSILON > 1e-10) { accuracy = real(1e-2); }
    return max(max(abs(eq.r.x), abs(eq.r.y) / size) / (1.0 + accuracy * eq.cosh_w), abs(eq.r.z) / size);
}
fn gtn_newton(pt: GtnPoint, guess: vec3<real>) -> GtnSolution {
    // the largest strain that can become plastic
    let size = abs(pt.mean) / pt.k + pt.q / pt.g3;
    var z = gtn_limit(pt, guess);
    var eq = gtn_equations(pt, z);
    var error = gtn_merit(eq, size);
    for (var i = 0u; i < GTN_MAX_ITER; i++) {
        if (error <= 4.0 * REAL_EPSILON) { break; }
        let dz = gtn_solve(eq.jacobian, eq.r);
        var step = real(1.0);
        var better = false;
        for (var j = 0u; j < GTN_MAX_HALVINGS; j++) {
            let next = gtn_limit(pt, z - step * dz);
            let new_eq = gtn_equations(pt, next);
            let new_error = gtn_merit(new_eq, size);
            if (new_error < error) {
                z = next;
                eq = new_eq;
                error = new_error;
                better = true;
                break;
            }
            step *= 0.5;
        }
        if (!better) { break; }
    }
    var tol = real(1e-10);
    if (REAL_EPSILON > 1e-10) { tol = real(2e-5); }
    var u: GtnSolution;
    u.ok = error <= tol;
    u.z = z;
    u.eq = eq;
    return u;
}
// For increments for which that fails: the solution for the trial stress times t, followed
// from first yield to t = 1
fn gtn_follow(pt: GtnPoint, first: real) -> GtnSolution {
    var u: GtnSolution;
    u.ok = false;
    var t = first;
    var z = vec3<real>(0.0, t * pt.mean, 0.0);
    var dz = vec3<real>(0.0, pt.mean, 0.0);
    var dt = 0.1 * (1.0 - t);
    for (var i = 0u; i < GTN_MAX_FOLLOW && dt > 1e-4 * (1.0 - first); i++) {
        var next = real(1.0);
        if (t + dt < 1.0) { next = t + dt; }
        var scaled = pt;
        scaled.mean = next * pt.mean;
        scaled.q = next * pt.q;
        u = gtn_newton(scaled, z + (next - t) * dz);
        if (!u.ok) {
            dt *= 0.25;
            continue;
        }
        if (next == 1.0) { return u; }
        dz = gtn_solve(u.eq.jacobian, -(u.eq.parameters[0] * pt.mean + u.eq.parameters[1] * pt.q));
        t = next;
        z = u.z;
        dt *= 2.0;
    }
    u.ok = false;
    return u;
}

// Stress `mean I + theta (trial deviator)` with the derivatives by the trial mean stress,
// the trial von Mises stress and ln J. Advances p and f in the history.
fn gtn_update(mp: ptr<function, MaterialPoint>, k: real, g: real, scale: real, mean: real, q: real) -> GtnUpdate {
    let e = (*mp).elem;
    if ((*mp).state[7] == 0.0) {
        (*mp).state[7] = gtn_get(e, 3u);
        if (GTN_NONLOCAL) { (*mp).state[7] = -pl_log(1.0 - gtn_get(e, 3u)); }
    }
    var pt = GtnPoint(e, k, 3.0 * g, scale, (*mp).state[6], (*mp).state[7], mean, q, real(0.0), real(0.0));
    if (GTN_NONLOCAL) {
        pt.source = (*mp).state[7];
        pt.value = gtn_value(mp);
        pt.f = gtn_grown(max(pt.value, real(0.0)));
        gtn_keep(mp, pt.f);
    }
    var u: GtnUpdate;
    u.ok = gtn_get(e, 0u) > 0.0;
    u.mean = mean;
    u.theta = 1.0;
    u.d_mean = vec3<real>(1.0, 0.0, 0.0);
    u.source = pt.source;
    let s = gtn_yield_stress(pt, real(0.0)).x;
    let fs = gtn_effective(e, pt.f).x;
    if (!u.ok || gtn_yield_function(e, mean, q, s, fs) <= 0.0) { return u; }

    let t = gtn_first_yield(pt, s, fs);
    let volume = (1.0 - t) * mean / k;
    let work = t * (mean * volume + q * q * (1.0 - t) / pt.g3);
    var sol = gtn_newton(pt, vec3<real>((1.0 / t - 1.0) * s / pt.g3, t * mean, work / ((1.0 - pt.f) * s)));
    if (!sol.ok) { sol = gtn_follow(pt, t); }
    u.ok = sol.ok;
    if (!u.ok) { return u; }
    let x = sol.z.x;
    let b = sol.eq.s + pt.g3 * x;
    let voids = gtn_nucleated(pt, sol.z.z);
    let nucleation = voids.y / (1.0 - pt.f + voids.x);
    for (var i = 0u; i < 3u; i++) {
        let d = gtn_solve(sol.eq.jacobian, -sol.eq.parameters[i]);
        var ds = sol.eq.h * d.z;
        if (i == 2u) { ds += sol.eq.s; }
        u.d_mean[i] = d.y;
        u.d_theta[i] = pt.g3 * (x * ds - sol.eq.s * d.x) / (b * b);
        u.d_source[i] = (select(real(0.0), real(1.0), i == 0u) - d.y) / k + nucleation * d.z;
    }
    if (GTN_NONLOCAL) {
        let d = gtn_solve(sol.eq.jacobian, -sol.eq.by_value);
        var direct = real(0.0);
        if (pt.value > 0.0) { direct = voids.x / (1.0 - pt.f + voids.x); }
        u.by_value = vec3<real>(d.y, pt.g3 * (x * sol.eq.h * d.z - sol.eq.s * d.x) / (b * b),
                                nucleation * d.z - d.y / k + direct);
        u.source += (mean - sol.z.y) / k + pl_log(1.0 + voids.x / (1.0 - pt.f));
    }
    u.mean = sol.z.y;
    u.theta = sol.eq.s / b;
    u.volume = (mean - sol.z.y) / k;
    u.shape = 1.5 * x / b;
    u.p = sol.z.z;
    (*mp).state[6] += sol.z.z;
    u.f = sol.eq.f;
    (*mp).state[7] = select(u.f, u.source, GTN_NONLOCAL);
    return u;
}
// The stress is not finite if the parameters are not set or the update fails
fn gtn_failed(mp: ptr<function, MaterialPoint>) {
    let zero = max(-abs((*mp).state[7]), real(0.0));
    for (var i = 0u; i < 6u; i++) { (*mp).stress[i] = -1.0 / zero; }
}
"#;

const SMALL_WGSL: &str = r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let E = youngs_modulus_get((*mp).elem, 0u);
    let nu = poisson_ratio_get((*mp).elem, 0u);
    let G = E / (2.0 * (1.0 + nu));
    let K = E / (3.0 * (1.0 - 2.0 * nu));
    var s: array<real, 6>;      // elastic strain, then the trial deviator
    for (var i = 0u; i < 6u; i++) { s[i] = (*mp).strain[i] - (*mp).state[i]; }
    let tr = s[0] + s[1] + s[2];
    for (var i = 0u; i < 3u; i++) {
        s[i] = 2.0 * G * (s[i] - tr / 3.0);
        s[i + 3u] = G * s[i + 3u];
    }
    let q = sqrt(1.5 * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2])
                 + 3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]));
    let u = gtn_update(mp, K, G, real(1.0), K * tr, q);
    if (!u.ok) { gtn_failed(mp); return; }
    var dq = real(0.0);         // d q / d strain_j = dq s_j
    if (q > 0.0) { dq = 3.0 * G / q; }
    for (var i = 0u; i < 6u; i++) {
        let unit = select(real(0.0), real(1.0), i < 3u);
        (*mp).state[i] += unit * u.volume / 3.0 + (2.0 - unit) * u.shape * s[i];
        (*mp).stress[i] = unit * u.mean + u.theta * s[i];
        for (var j = 0u; j < 6u; j++) {
            let v = select(real(0.0), K, j < 3u);
            var c = unit * (u.d_mean.x * v + u.d_mean.y * dq * s[j])
                    + s[i] * (u.d_theta.x * v + u.d_theta.y * dq * s[j]);
            if (i < 3u && j < 3u) { c -= 2.0 * G * u.theta / 3.0; }
            if (i == j) { c += (1.0 + unit) * G * u.theta; }
            (*mp).tangent[6u * i + j] = c;
        }
    }
GTN_SMALL_NONLOCAL}
"#;

const FINITE_WGSL: &str = r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let E = youngs_modulus_get((*mp).elem, 0u);
    let nu = poisson_ratio_get((*mp).elem, 0u);
    let G = E / (2.0 * (1.0 + nu));
    let K = E / (3.0 * (1.0 - 2.0 * nu));
    let t = ls_trial(mp);
    if (!t.valid) { return; }
    let tr = t.eps.x + t.eps.y + t.eps.z;
    let s = 2.0 * G * (t.eps - vec3<real>(tr / 3.0));
    let q = sqrt(1.5 * dot(s, s));
    // Kirchhoff stresses, so the yield stress takes the factor J
    let u = gtn_update(mp, K, G, t.j, K * tr, q);
    if (!u.ok) { gtn_failed(mp); return; }
    if (u.p > 0.0) { ls_flow(mp, t, vec3<real>(u.volume / 3.0) + u.shape * s); }
    var dq = real(0.0);
    if (q > 0.0) { dq = 3.0 * G / q; }
    // the principal strains change ln J by the same amount
    let dm = u.d_mean.x * K + u.d_mean.z;
    let dt = u.d_theta.x * K + u.d_theta.z;
    var c: mat3x3<real>;
    for (var l = 0u; l < 3u; l++) {
        c[l] = vec3<real>(dm + u.d_mean.y * dq * s[l] - 2.0 * G * u.theta / 3.0)
               + s * (dt + u.d_theta.y * dq * s[l]);
        c[l][l] += 2.0 * G * u.theta;
    }
    ls_output(mp, t, u.theta * s + vec3<real>(u.mean), c, vec3<real>(G * u.theta));
GTN_FINITE_NONLOCAL}
"#;

/// What the nonlocal version adds to the end of [`SMALL_WGSL`].
const SMALL_NONLOCAL_WGSL: &str = r#"
    gtn_source(mp, E, u);
    for (var i = 0u; i < 6u; i++) {
        let unit = select(real(0.0), real(1.0), i < 3u);
        (*mp).nl.stress[i] = unit * u.by_value.x + u.by_value.y * s[i];
        (*mp).nl.source_strain[i] = unit * u.d_source.x * K + u.d_source.y * dq * s[i];
    }
"#;
/// The same for [`FINITE_WGSL`].
const FINITE_NONLOCAL_WGSL: &str = r#"
    gtn_source(mp, E, u);
    (*mp).nl.stress = ls_tensor(t, (vec3<real>(u.by_value.x) + u.by_value.y * s) * (1.0 / t.j));
    (*mp).nl.source_strain = ls_tensor(t, vec3<real>(u.d_source.x * K + u.d_source.z) + u.d_source.y * dq * s);
"#;
const LOCAL_WGSL: &str = "
const GTN_NONLOCAL = false;
fn gtn_value(mp: ptr<function, MaterialPoint>) -> real { return 0.0; }
fn gtn_keep(mp: ptr<function, MaterialPoint>, f: real) {}
";
const NONLOCAL_WGSL: &str = "
const GTN_NONLOCAL = true;
fn gtn_value(mp: ptr<function, MaterialPoint>) -> real { return (*mp).nl.value; }
fn gtn_keep(mp: ptr<function, MaterialPoint>, f: real) { (*mp).state[8] = f; }
";
const SOURCE_WGSL: &str = "
fn gtn_source(mp: ptr<function, MaterialPoint>, E: real, u: GtnUpdate) {
    (*mp).nl.source = u.source;
    (*mp).nl.source_value = u.by_value.z;
    (*mp).nl.scale = E;
}
";

/// Error function.
fn erf(x: f64) -> f64 {
    if x.abs() > 6.0 {
        return x.signum();
    }
    // 2/sqrt(pi) exp(-x^2) (x + 2 x^3 / 3 + 4 x^5 / 15 + ...), all of one sign
    let (mut term, mut sum) = (x, x);
    for n in 1..200 {
        term *= 2.0 * x * x / (2 * n + 1) as f64;
        sum += term;
        if term.abs() <= 0.1 * f64::EPSILON * sum.abs() {
            break;
        }
    }
    std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp() * sum
}

/// Limited, for sinh and cosh.
fn argument(w: f64) -> f64 {
    w.clamp(-MAX_ARGUMENT, MAX_ARGUMENT)
}

/// A point with its trial state and history.
#[derive(Clone, Copy)]
struct Point<'a> {
    law: &'a IsotropicHardening,
    data: &'a GlobalData,
    e: usize,
    gtn: &'a [f64],
    /// Bulk modulus and three times the shear modulus.
    k: f64,
    g3: f64,
    /// Factor of the yield stress: `J` for Kirchhoff stresses.
    scale: f64,
    /// `p` and `f` at the start of the increment.
    p: f64,
    f: f64,
    /// Mean and von Mises stress of the elastic trial state.
    mean: f64,
    q: f64,
    /// The variable of the neighbourhood, in the nonlocal version. `f` is then the porosity
    /// that belongs to it, and is given.
    value: Option<f64>,
}

/// The equations at one iterate, with their derivatives.
struct Equations {
    r: [f64; 3],
    /// `[equation][unknown]`
    jacobian: Mat3,
    /// `[equation][parameter]`: trial mean stress, trial von Mises stress, `ln J`.
    parameters: Mat3,
    /// Derivatives by the nonlocal variable.
    by_value: [f64; 3],
    /// Yield stress and its slope.
    s: f64,
    h: f64,
    f: f64,
    cosh: f64,
}

/// Stress after the update: `mean I + theta (trial deviator)`. The derivatives are by the
/// trial mean stress, the trial von Mises stress and `ln J`.
struct Update {
    mean: f64,
    theta: f64,
    d_mean: [f64; 3],
    d_theta: [f64; 3],
    /// Increments of the plastic volume strain and of the deviatoric one, the latter as
    /// a multiple of the trial deviator.
    volume: f64,
    shape: f64,
    p: f64,
    f: f64,
    /// Increment of the local variable of the nonlocal version, see [`Point::source`].
    source: f64,
    d_source: [f64; 3],
    /// Derivatives of `mean`, `theta` and `source` by the nonlocal variable.
    by_value: [f64; 3],
}

fn solve3(a: &Mat3, b: [f64; 3]) -> [f64; 3] {
    let c = cofactor(a);
    let det: f64 = (0..3).map(|j| a[0][j] * c[0][j]).sum();
    [0, 1, 2].map(|i| (0..3).map(|j| c[j][i] * b[j]).sum::<f64>() / det)
}

impl Point<'_> {
    fn yield_stress(&self, dp: f64) -> [f64; 2] {
        (self.law.evaluate(self.data, self.e, self.p, dp, 0.0)).map(|s| self.scale * s)
    }
    /// `f*` and its derivative.
    fn effective(&self, f: f64) -> [f64; 2] {
        let (critical, slope, limit) = (self.gtn[7], self.gtn[8], self.gtn[9]);
        let [x, d] = match f > critical {
            true => [critical + slope * (f - critical), slope],
            false => [f, 1.0],
        };
        if x < limit { [x, d] } else { [limit, 0.0] }
    }
    /// Porosity that nucleates in the increment, and its derivative by `dp`.
    fn nucleated(&self, dp: f64) -> [f64; 2] {
        let (f_n, e_n, s_n) = (self.gtn[4], self.gtn[5], self.gtn[6]);
        if self.mean <= 0.0 || f_n <= 0.0 {
            return [0.0; 2];
        }
        let width = s_n * std::f64::consts::SQRT_2;
        let z = |p: f64| (p - e_n) / width;
        let (z0, z1) = (z(self.p), z(self.p + dp));
        let density = 0.5 * f_n * std::f64::consts::FRAC_2_SQRT_PI * (-z1 * z1).exp() / width;
        [0.5 * f_n * (erf(z1) - erf(z0)), density]
    }
    /// Increment of the local variable `-ln(1 - f)`, and its derivatives by the plastic volume
    /// strain, `dp` and the nonlocal variable. See [Nonlocal version](self#nonlocal-version).
    fn source(&self, volume: f64, dp: f64) -> [f64; 4] {
        let ([n, d_n], solid) = (self.nucleated(dp), 1.0 - self.f);
        let explicit = match self.value {
            Some(value) if value > 0.0 => n / (solid + n),
            _ => 0.0,
        };
        let source = volume + (n / solid).ln_1p();
        [source, 1.0, d_n / (solid + n), explicit]
    }
    /// Porosity for the increments `volume` of the plastic volume strain and `dp`, and its
    /// derivatives by them.
    fn porosity(&self, volume: f64, dp: f64) -> [f64; 3] {
        if self.value.is_some() {
            return [self.f, 0.0, 0.0];
        }
        // No voids, and none nucleate. The equations would also allow voids to grow from
        // nothing.
        if self.f == 0.0 && (self.mean <= 0.0 || self.gtn[4] == 0.0) {
            return [0.0; 3];
        }
        let solid = (1.0 - self.f) * (-volume).exp(); // volume of the matrix
        let [n, d_n] = self.nucleated(dp);
        [1.0 - solid + n, solid, d_n]
    }
    fn yield_function(&self, mean: f64, q: f64, s: f64, fs: f64) -> f64 {
        let (q1, q2, q3) = (self.gtn[0], self.gtn[1], self.gtn[2]);
        (q / s).powi(2) + 2.0 * q1 * fs * argument(1.5 * q2 * mean / s).cosh() - 1.0 - q3 * fs * fs
    }

    /// Unknowns `z`: the plastic multiplier `x`, the mean stress `m` and the increment `dp`.
    /// The flow rule gives the plastic strain increments `x q / s` and
    /// `V = x (3/2 q1 q2 f*) sinh(w)`, `w = 3/2 q2 m / s`, so that `q = q_trial s / (s + 3 G x)`
    /// is explicit and nothing is divided by a stress that can be zero.
    fn equations(&self, [x, m, dp]: [f64; 3]) -> Equations {
        let (q1, a, q3) = (self.gtn[0], 1.5 * self.gtn[1], self.gtn[2]);
        let [s, h] = self.yield_stress(dp);
        let volume = (self.mean - m) / self.k;
        let [f, f_v, f_p] = self.porosity(volume, dp);
        let f_m = -f_v / self.k;
        let [fs, slope] = self.effective(f);

        let w = a * m / s;
        let (sinh, cosh) = (argument(w).sinh(), argument(w).cosh());
        // no change beyond the limit
        let free = if w.abs() < MAX_ARGUMENT { 1.0 } else { 0.0 };
        let b = s + self.g3 * x;
        let y = self.q / b; // q / s
        let c = q1 * a * fs;
        let r = [
            y * y + 2.0 * q1 * fs * cosh - 1.0 - q3 * fs * fs,
            volume - x * c * sinh,
            (1.0 - f) * dp - m / s * volume - x * y * y,
        ];
        // from the derivatives of volume, f, w and y, and of what appears explicitly
        let row = |v: f64, f: f64, w_d: f64, y_d: f64, explicit: f64| {
            let fs_d = slope * f;
            [
                2.0 * y * y_d + 2.0 * q1 * (fs_d * cosh + fs * sinh * w_d) - 2.0 * q3 * fs * fs_d,
                v - x * a * q1 * (fs_d * sinh + fs * cosh * w_d),
                -f * dp - m / s * v - 2.0 * x * y * y_d + explicit,
            ]
        };
        let columns = [
            row(0.0, 0.0, 0.0, -y * self.g3 / b, -y * y),
            row(-1.0 / self.k, f_m, free * a / s, 0.0, -volume / s),
            row(
                0.0,
                f_p,
                -free * w * h / s,
                -y * h / b,
                1.0 - f + m * volume * h / (s * s),
            ),
        ];
        let parameters = [
            row(1.0 / self.k, -f_m, 0.0, 0.0, 0.0),
            row(0.0, 0.0, 0.0, 1.0 / b, 0.0),
            row(0.0, 0.0, -free * w, -y * s / b, m * volume / s),
        ];
        let mut jacobian = mat3(|i, j| columns[j][i]);
        jacobian[1][0] = -c * sinh;
        Equations {
            r,
            jacobian,
            parameters: mat3(|i, j| parameters[j][i]),
            by_value: match self.value {
                Some(value) if value > 0.0 => row(0.0, 1.0 - f, 0.0, 0.0, 0.0),
                _ => [0.0; 3],
            },
            s,
            h,
            f,
            cosh,
        }
    }

    /// Factor that scales the trial stress back to the yield surface of the last increment.
    fn first_yield(&self) -> f64 {
        let s = self.yield_stress(0.0)[0];
        let fs = self.effective(self.f)[0];
        let (q1, q2, q3) = (self.gtn[0], self.gtn[1], self.gtn[2]);
        let w = 1.5 * q2 * self.mean.abs() / s;
        let y = self.q / s;
        // Newton's method from outside, where the yield function is convex: no more than
        // the largest mean stress and the largest q
        let mut t = 1.0f64;
        if y > 0.0 {
            t = t.min(1.0 / y);
        }
        if fs > 0.0 && w > 0.0 {
            let c = (1.0 + q3 * fs * fs) / (2.0 * q1 * fs);
            t = t.min((c + (c * c - 1.0).max(0.0).sqrt()).ln() / w);
        }
        for _ in 0..8 {
            let r = self.yield_function(t * self.mean, t * self.q, s, fs);
            let d = 2.0 * y * y * t + 2.0 * q1 * fs * w * argument(w * t).sinh();
            if d.is_nan() || d <= 0.0 {
                break;
            }
            t = (t - r / d).clamp(1e-3 * t, t);
        }
        t
    }
    fn start(&self) -> [f64; 3] {
        let s = self.yield_stress(0.0)[0];
        let t = self.first_yield();
        let volume = (1.0 - t) * self.mean / self.k;
        let work = t * (self.mean * volume + self.q * self.q * (1.0 - t) / self.g3);
        [
            (1.0 / t - 1.0) * s / self.g3,
            t * self.mean,
            work / ((1.0 - self.f) * s),
        ]
    }

    /// Newton's method with backtracking from `z`. `None` if it does not converge.
    fn newton(&self, mut z: [f64; 3]) -> Option<([f64; 3], Equations)> {
        // the largest strain that can become plastic
        let size = self.mean.abs() / self.k + self.q / self.g3;
        let merit = |eq: &Equations| {
            let [a, b, c] = eq.r.map(f64::abs);
            (a.max(b / size) / (1.0 + COSH_ACCURACY * eq.cosh)).max(c / size)
        };
        let limit = |z: [f64; 3]| {
            // signs of the solution
            let m = z[1].clamp(self.mean.min(0.0), self.mean.max(0.0));
            [z[0].max(0.0), m, z[2].max(0.0)]
        };
        z = limit(z);
        let mut eq = self.equations(z);
        let mut error = merit(&eq);
        for _ in 0..MAX_ITER {
            if error <= 4.0 * f64::EPSILON {
                break;
            }
            let dz = solve3(&eq.jacobian, eq.r);
            let mut step = 1.0;
            let mut better = false;
            for _ in 0..MAX_HALVINGS {
                let next = limit([0, 1, 2].map(|i| z[i] - step * dz[i]));
                let new = self.equations(next);
                let new_error = merit(&new);
                if new_error < error {
                    (z, eq, error, better) = (next, new, new_error, true);
                    break;
                }
                step *= 0.5;
            }
            if !better {
                break;
            }
        }
        (error <= 1e-10).then_some((z, eq))
    }

    /// The same for increments for which that fails: the solution for the trial stress
    /// times `t`, followed from first yield to `t = 1`.
    fn follow(&self) -> Option<([f64; 3], Equations)> {
        let at = |t: f64| Point {
            mean: t * self.mean,
            q: t * self.q,
            ..*self
        };
        let first = self.first_yield();
        let mut t = first;
        let mut z = [0.0, t * self.mean, 0.0];
        let mut dz = [0.0, self.mean, 0.0];
        let mut dt = 0.1 * (1.0 - t);
        for _ in 0..MAX_FOLLOW {
            if dt <= 1e-4 * (1.0 - first) {
                break;
            }
            let next = (t + dt).min(1.0);
            let guess = [0, 1, 2].map(|i| z[i] + (next - t) * dz[i]);
            let point = at(next);
            let Some((x, eq)) = point.newton(guess) else {
                dt *= 0.25;
                continue;
            };
            if next == 1.0 {
                return Some((x, eq));
            }
            let r =
                [0, 1, 2].map(|r| -eq.parameters[r][0] * self.mean - eq.parameters[r][1] * self.q);
            (t, z, dz) = (next, x, solve3(&eq.jacobian, r));
            dt *= 2.0;
        }
        None
    }

    /// `Ok(None)` if the point does not yield, an error if the iteration fails.
    fn update(&self) -> std::result::Result<Option<Update>, ()> {
        let s = self.yield_stress(0.0)[0];
        let fs = self.effective(self.f)[0];
        if self.yield_function(self.mean, self.q, s, fs) <= 0.0 {
            return Ok(None);
        }
        let (z, eq) = (self.newton(self.start()))
            .or_else(|| self.follow())
            .ok_or(())?;

        // derivatives by the implicit function theorem
        let ([x, m, dp], b) = (z, eq.s + self.g3 * z[0]);
        let mut d_mean = [0.0; 3];
        let mut d_theta = [0.0; 3];
        let mut d_source = [0.0; 3];
        let source = self.source((self.mean - m) / self.k, dp);
        let derivative = |rhs: [f64; 3], mean: f64, scale: f64| {
            let d = solve3(&eq.jacobian, rhs.map(|r| -r));
            let s_d = eq.h * d[2] + scale;
            let theta = self.g3 * (x * s_d - eq.s * d[0]) / (b * b);
            let source = source[1] * (mean - d[1]) / self.k + source[2] * d[2];
            [d[1], theta, source]
        };
        for i in 0..3 {
            let (mean, scale) = [(1.0, 0.0), (0.0, 0.0), (0.0, eq.s)][i];
            [d_mean[i], d_theta[i], d_source[i]] =
                derivative([0, 1, 2].map(|r| eq.parameters[r][i]), mean, scale);
        }
        let mut by_value = derivative(eq.by_value, 0.0, 0.0);
        by_value[2] += source[3];
        Ok(Some(Update {
            mean: m,
            theta: eq.s / b,
            d_mean,
            d_theta,
            volume: (self.mean - m) / self.k,
            shape: 1.5 * x / b, // 3/2 (x q / s) / q_trial
            p: dp,
            f: eq.f,
            source: source[0],
            d_source,
            by_value,
        }))
    }
}

impl Gtn {
    /// The update for the given trial state, with the history of `mp`. `None` if the
    /// parameters are not set or it fails. Without yielding it returns the trial state.
    fn update(
        &self,
        data: &GlobalData,
        mp: &mut MaterialPoint,
        [k, g, scale]: [f64; 3],
        [mean, q]: [f64; 2],
        value: Option<f64>,
    ) -> Option<Update> {
        let gtn = data
            .field("gtn")
            .expect("registered by the law")
            .entity(mp.elem);
        if gtn[0] <= 0.0 || !(mean + q).is_finite() {
            return None;
        }
        // the local variable in the nonlocal version
        let f = &mut mp.state[POROSITY];
        if *f == 0.0 {
            *f = match value {
                None => gtn[3],
                Some(_) => -(-gtn[3]).ln_1p(),
            };
        }
        let f = match value {
            None => *f,
            Some(value) => -(-value.max(0.0)).exp_m1(), // coarse meshes undershoot
        };
        let point = Point {
            law: &self.hardening,
            data,
            e: mp.elem,
            gtn,
            k,
            g3: 3.0 * g,
            scale,
            p: mp.state[P],
            f,
            mean,
            q,
            value,
        };
        let u = point.update().ok()?.unwrap_or(Update {
            mean,
            theta: 1.0,
            d_mean: [1.0, 0.0, 0.0],
            d_theta: [0.0; 3],
            volume: 0.0,
            shape: 0.0,
            p: 0.0,
            f: point.f,
            source: 0.0,
            d_source: [0.0; 3],
            by_value: [0.0; 3],
        });
        mp.state[P] += u.p;
        match value {
            None => mp.state[POROSITY] = u.f,
            Some(_) => {
                mp.state[POROSITY] += u.source;
                mp.state[NONLOCAL] = u.f;
            }
        }
        Some(u)
    }

    fn small(
        &self,
        data: &GlobalData,
        mp: &mut MaterialPoint,
        [g, k]: [f64; 2],
        nl: Option<&mut NonlocalPoint>,
    ) -> Option<()> {
        let ee: [f64; 6] = std::array::from_fn(|i| mp.strain[i] - mp.state[i]);
        let tr = ee[0] + ee[1] + ee[2];
        let s: [f64; 6] = std::array::from_fn(|i| match i {
            0..3 => 2.0 * g * (ee[i] - tr / 3.0),
            _ => g * ee[i],
        });
        let square = |r: Range<usize>| s[r].iter().map(|s| s * s).sum::<f64>();
        let q = (1.5 * square(0..3) + 3.0 * square(3..6)).sqrt();
        let value = nl.as_ref().map(|nl| nl.value);
        let u = self.update(data, mp, [k, g, 1.0], [k * tr, q], value)?;
        // d q_trial / d strain
        let dq = s.map(|s| if q > 0.0 { 3.0 * g * s / q } else { 0.0 });
        for i in 0..6 {
            let unit = if i < 3 { 1.0 } else { 0.0 };
            mp.state[i] += unit * u.volume / 3.0 + (2.0 - unit) * u.shape * s[i];
            mp.stress[i] = unit * u.mean + u.theta * s[i];
            for j in 0..6 {
                let volumetric = if j < 3 { k } else { 0.0 };
                let mut c = unit * (u.d_mean[0] * volumetric + u.d_mean[1] * dq[j])
                    + s[i] * (u.d_theta[0] * volumetric + u.d_theta[1] * dq[j]);
                if i < 3 && j < 3 {
                    c -= 2.0 * g * u.theta / 3.0;
                }
                if i == j {
                    c += (1.0 + unit) * g * u.theta;
                }
                mp.tangent[i][j] = c;
            }
        }
        if let Some(nl) = nl {
            let unit = |i: usize| if i < 3 { 1.0 } else { 0.0 };
            nl.stress = std::array::from_fn(|i| unit(i) * u.by_value[0] + u.by_value[1] * s[i]);
            nl.source_strain =
                std::array::from_fn(|j| unit(j) * u.d_source[0] * k + u.d_source[1] * dq[j]);
            (nl.source, nl.source_value) = (mp.state[POROSITY], u.by_value[2]);
        }
        Some(())
    }

    fn finite(
        &self,
        data: &GlobalData,
        mp: &mut MaterialPoint,
        [g, k]: [f64; 2],
        nl: Option<&mut NonlocalPoint>,
    ) -> Option<()> {
        let trial = LogStrain::trial(mp)?;
        let tr: f64 = trial.strain.iter().sum();
        let s = trial.strain.map(|e| 2.0 * g * (e - tr / 3.0));
        let q = (1.5 * s.iter().map(|s| s * s).sum::<f64>()).sqrt();
        // Kirchhoff stresses, so the yield stress takes the factor J
        let value = nl.as_ref().map(|nl| nl.value);
        let u = self.update(data, mp, [k, g, trial.j], [k * tr, q], value)?;
        if u.p > 0.0 {
            let dp = s.map(|s| u.volume / 3.0 + u.shape * s);
            trial.flow(&mut mp.state, dp);
        }
        let dq = s.map(|s| if q > 0.0 { 3.0 * g * s / q } else { 0.0 });
        // the principal strains change ln J by the same amount
        let (m, t) = (u.d_mean, u.d_theta);
        let c = mat3(|i, l| {
            let c = (m[0] * k + m[2] + m[1] * dq[l]) + s[i] * (t[0] * k + t[2] + t[1] * dq[l]);
            c + 2.0 * g * u.theta * (f64::from(i == l) - 1.0 / 3.0)
        });
        let tau = s.map(|s| u.mean + u.theta * s);
        trial.output(mp, tau, &c, [g * u.theta; 3]);
        if let Some(nl) = nl {
            nl.stress = trial.tensor(s.map(|s| (u.by_value[0] + u.by_value[1] * s) / trial.j));
            let volumetric = u.d_source[0] * k + u.d_source[2];
            nl.source_strain = trial.tensor(dq.map(|dq| volumetric + u.d_source[1] * dq));
            (nl.source, nl.source_value) = (mp.state[POROSITY], u.by_value[2]);
        }
        Some(())
    }
}

impl ConstitutiveLaw for Gtn {
    fn name(&self) -> &str {
        if self.nonlocal { "gtn_nonlocal" } else { "gtn" }
    }
    fn accepts(&self, measure: StrainMeasure) -> bool {
        measure
            == match self.finite {
                false => StrainMeasure::Small,
                true => StrainMeasure::Almansi,
            }
    }
    fn fields(&self) -> Vec<FieldSpec> {
        let mut f = LinearElastic.fields();
        f.extend(self.hardening.fields());
        f.push(FieldSpec::element("gtn", 10));
        f
    }
    fn num_state(&self) -> usize {
        POROSITY + 1 + usize::from(self.nonlocal)
    }
    fn averages(&self) -> Vec<(&str, usize)> {
        let strain = ("equivalent_plastic_strain", P);
        match self.nonlocal {
            false => vec![strain, ("porosity", POROSITY)],
            true => vec![strain, ("porosity", NONLOCAL), ("void_strain", POROSITY)],
        }
    }
    fn nonlocal(&self) -> bool {
        self.nonlocal
    }
    fn wgsl(&self) -> String {
        let (small, finite, version, source) = match self.nonlocal {
            false => ("", "", LOCAL_WGSL, ""),
            true => (
                SMALL_NONLOCAL_WGSL,
                FINITE_NONLOCAL_WGSL,
                NONLOCAL_WGSL,
                SOURCE_WGSL,
            ),
        };
        let law = match self.finite {
            false => SMALL_WGSL.replace("GTN_SMALL_NONLOCAL", small),
            true => {
                let law = FINITE_WGSL.replace("GTN_FINITE_NONLOCAL", finite);
                format!("{EIGEN_WGSL}{LOG_STRAIN_WGSL}{law}")
            }
        };
        format!(
            "const GTN_MAX_ITER: u32 = {MAX_ITER}u;
const GTN_MAX_HALVINGS: u32 = {MAX_HALVINGS}u;
const GTN_MAX_FOLLOW: u32 = {MAX_FOLLOW}u;
const GTN_MAX_ARGUMENT = {MAX_ARGUMENT:?};
{version}{MATH_WGSL}{}{WGSL}{source}{law}",
            self.hardening.wgsl()
        )
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl CpuConstitutiveLaw for Gtn {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        self.evaluate_nonlocal(data, mp, &mut NonlocalPoint::default());
    }
    fn evaluate_nonlocal(&self, data: &GlobalData, mp: &mut MaterialPoint, nl: &mut NonlocalPoint) {
        let field = |name: &str| {
            data.field(name)
                .expect("registered by the law")
                .get(mp.elem, 0)
        };
        let (young, nu) = (field("youngs_modulus"), field("poisson_ratio"));
        let (g, k) = (young / (2.0 * (1.0 + nu)), young / (3.0 * (1.0 - 2.0 * nu)));
        nl.scale = young;
        let nl = self.nonlocal.then_some(nl);
        let result = match self.finite {
            false => self.small(data, mp, [g, k], nl),
            true => self.finite(data, mp, [g, k], nl),
        };
        if result.is_none() {
            mp.stress = [f64::NEG_INFINITY; 6];
        }
    }
}
