//! Interface law for masonry: tension cut-off and Coulomb friction, both with softening.
//!
//! For the detailed micro-model, in which units (bricks) and mortar are solids and
//! [`Interface`](crate::elements::Interface) elements between them carry the bond. This is the
//! multisurface plasticity of Lourenço and Rots (J. Eng. Mech. 123, 1997; quoted from memory)
//! without its compression cap: that one stands for the crushing of the masonry in the
//! *simplified* micro-model, where the mortar has no elements. Here crushing belongs to the
//! materials of the units and the mortar.
//!
//! With the traction `t_n` (tension positive) and `t_s` along the interface:
//!
//! ```text
//! elasticity   t = K (w - w_p)                     w: jump, K = diag(k_n, k_s, k_s)
//! tension      f1 = t_n - f_t(k)                   <= 0
//! shear        f2 = |t_s| + t_n mu(k) - c(k)       <= 0
//! flow         dw_p = dl1 n + dl2 (t_s / |t_s| + tan(psi) n)
//! softening    f_t = f_t0 exp(-k)     c = c_0 exp(-k)     mu = mu_r + (mu_0 - mu_r) exp(-k)
//!              dk = sqrt( (f_t0 dl1 / G_I)^2 + (c_0 dl2 / G_II)^2 )
//! ```
//!
//! One variable `k` drives both modes, so a joint that has lost its bond in shear has also lost it
//! in tension. In pure tension the area under the curve is `G_I`; in pure shear without
//! normal traction it is `G_II`. What remains of a broken joint is friction, `|t_s| = -mu_r t_n`.
//! The output `interface_damage` is `1 - exp(-k)`.
//!
//! * **Dilatancy** ends with the bond: `tan(psi) = tan(psi_0) exp(-k_s)`, where `k_s` is `k` with
//!   only the slip of the present increment added. The uplift of a joint that shears off is thus at
//!   most `tan(psi_0) G_II / c_0`. The default is none, usual for masonry under compression.
//! * **Compression** is linear with `k_n`.
//! * **Dry joints** have `f_t0 = c_0 = 0`.
//! * **Cracks in units:** the same law with the strength of the unit, on interfaces that are put
//!   where units may crack, usually through their middle.
//!
//! # Stress update
//!
//! Backward Euler. In the direction of the trial shear traction only one scalar equation is left,
//! for `dl2` if the joint slips and for `k` if the tension cut-off is active, with or without slip.
//! Each has a bracket, and Newton's method safeguarded by bisection solves it, for a step of any
//! size. The solution is unique if the interface is stiff enough,
//!
//! ```text
//! sqrt( (f_t0^2 / (G_I k_n))^2 + (c_0^2 / (G_II k_s))^2 ) < 1
//! ```
//!
//! which [`MasonryJointParameters::apply`] checks. If friction also softens, `mu_r < mu_0`, large
//! compression asks for more: `k_s > (c_0 + (mu_0 - mu_r) |t_n|) c_0 / G_II`.
//!
//! # Tangent
//!
//! The tangent is the exact derivative by default. It is unsymmetric unless friction equals dilatancy, and
//! not positive definite in softening: use
//! [`solve_ilu_gmres`](crate::statics::solve_ilu_gmres) and
//! [`Criterion::Residual`](crate::newton::Criterion::Residual).
//!
//! With it Newton's method converges quadratically or, in a wall with many joints, not at
//! all: where both faces of a thin layer of mortar soften, the exact tangent can send the mortar into
//! the brick, the stiff contact sends it back, and so on for ever. A line search does not help,
//! because every overlap raises the residual. [`set_tangent`] with 0 leaves the softening out of the
//! tangent (not out of the law), as if the strength stayed what it is after the iteration. The
//! convergence is then linear, but fast, as softening is slow compared to the stiffness of
//! mortar and brick, and there is no such cycle. The example `masonry_wall` tries the exact
//! one first.
//!
//! # Limits
//!
//! Unloading is elastic, with `k_n` and `k_s`. So a crack that closes again transfers
//! compression before its faces meet, at the plastic opening. That does not matter as long as loads
//! grow, but the law is not for load cycles that open and close joints.

use super::log_strain::MATH_WGSL;
use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::interface::{CpuInterfaceLaw, InterfaceLaw, InterfacePoint};
use std::ops::Range;

const FIELD: &str = "masonry_joint";
const NUM_PARAMETERS: usize = 9;
/// Global field: part of the softening that the tangent contains, 1 by default; see
/// [`set_tangent`].
const TANGENT: &str = "masonry_joint_tangent";
/// Limit of the scalar iteration; bisection alone reaches round-off within it.
const MAX_ITER: usize = 80;

/// The law; see the [module docs](self). Reads the element field `masonry_joint`, set by
/// [`MasonryJointParameters::apply`]. Until that is done the traction is zero.
///
/// History: plastic jump `[n, s, t]`, then `k`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MasonryJoint;

/// Parameters of [`MasonryJoint`], in consistent units, such as N and mm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MasonryJointParameters {
    /// Stress per opening `k_n`. In the detailed micro-model the mortar has its own elasticity, so
    /// this is only a penalty: large against the modulus of the mortar over its thickness.
    pub normal_stiffness: f64,
    /// Stress per slip `k_s`.
    pub shear_stiffness: f64,
    /// Bond strength `f_t0`.
    pub tensile_strength: f64,
    /// Fracture energy `G_I` per area, in tension.
    pub mode_1_energy: f64,
    /// Shear strength without normal traction, `c_0`.
    pub cohesion: f64,
    /// Fracture energy `G_II` per area, in shear without normal traction.
    pub mode_2_energy: f64,
    /// Coefficient of friction at first, `mu_0 = tan(phi_0)`.
    pub friction: f64,
    /// The same without bond, `mu_r`.
    pub residual_friction: f64,
    /// `tan(psi_0)`, uplift per slip at first; at most `friction`.
    pub dilatancy: f64,
}

impl MasonryJointParameters {
    fn check(&self) -> std::result::Result<(), String> {
        let p = self.values();
        if p.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
            return Err("all parameters must be finite and not negative".into());
        }
        if self.normal_stiffness == 0.0 || self.shear_stiffness == 0.0 {
            return Err("the stiffnesses must be positive".into());
        }
        for (name, strength, energy) in [
            ("mode_1_energy", self.tensile_strength, self.mode_1_energy),
            ("mode_2_energy", self.cohesion, self.mode_2_energy),
        ] {
            if strength > 0.0 && energy == 0.0 {
                return Err(format!("{name} must be positive"));
            }
        }
        if self.dilatancy > self.friction {
            return Err("dilatancy must not exceed friction".into());
        }
        let mu = self.friction.max(self.residual_friction);
        if self.tensile_strength * mu > self.cohesion * (1.0 + 1e-12) {
            return Err(format!(
                "tensile_strength must not exceed cohesion / friction = {}, where the friction \
                 line ends",
                self.cohesion / mu
            ));
        }
        let brittle = |strength: f64, energy: f64, k: f64| match strength > 0.0 {
            true => strength * strength / (energy * k),
            false => 0.0,
        };
        let b = brittle(
            self.tensile_strength,
            self.mode_1_energy,
            self.normal_stiffness,
        )
        .hypot(brittle(
            self.cohesion,
            self.mode_2_energy,
            self.shear_stiffness,
        ));
        if b >= 1.0 {
            return Err(format!(
                "the joint would snap: raise the stiffnesses or the fracture energies by more \
                 than a factor of {b:.3}"
            ));
        }
        Ok(())
    }
    fn values(&self) -> [f64; NUM_PARAMETERS] {
        [
            self.normal_stiffness,
            self.shear_stiffness,
            self.tensile_strength,
            self.mode_1_energy,
            self.cohesion,
            self.mode_2_energy,
            self.friction,
            self.residual_friction,
            self.dilatancy,
        ]
    }
    /// Set the field `masonry_joint` of `elems`. Fails if the parameters make no sense.
    pub fn apply(&self, data: &mut GlobalData, elems: Range<usize>) -> Result<()> {
        (self.check()).map_err(|e| Error::Input(format!("masonry joint: {e}: {self:?}")))?;
        let f = data.field_mut(FIELD)?;
        elems.for_each(|e| f.entity_mut(e).copy_from_slice(&self.values()));
        Ok(())
    }
}

/// How much of the softening the tangent contains, from 0 to 1; see the [module
/// docs](self#tangent). The traction does not depend on it. With a GPU upload the field
/// `masonry_joint_tangent` afterwards.
pub fn set_tangent(data: &mut GlobalData, part: f64) -> Result<()> {
    if !(0.0..=1.0).contains(&part) {
        let e = format!("masonry joint: the part of the softening in the tangent is {part}");
        return Err(Error::Input(e));
    }
    data.field_mut(TANGENT)?.fill(part);
    Ok(())
}

/// `(1 - exp(-x)) / x`, the mean of `exp(-x)` over a step.
fn mean_exp(x: f64) -> f64 {
    match x < 1e-2 {
        true => 1.0 - x / 2.0 * (1.0 - x / 3.0 * (1.0 - x / 4.0 * (1.0 - x / 5.0))),
        false => (1.0 - (-x).exp()) / x,
    }
}

/// The scalar problem in the direction of the trial shear traction.
struct Update {
    kn: f64,
    ks: f64,
    ft: f64,
    c: f64,
    mu_0: f64,
    mu_r: f64,
    /// Rates of `k`: `f_t0 / G_I` and `c_0 / G_II`.
    a1: f64,
    a2: f64,
    /// Dilatancy at the start of the step.
    psi: f64,
    /// Part of the softening in the tangent.
    part: f64,
    /// Trial tractions and committed `k`.
    tn: f64,
    ts: f64,
    old: f64,
}

/// Plastic multipliers for a given `k`, if the tension cut-off is active, with the derivatives by
/// `k` and the trial tractions.
struct Cut {
    l1: f64,
    l2: f64,
    l1_k: f64,
    l2_k: f64,
    l1_n: f64,
    l1_s: f64,
    l2_s: f64,
    /// Increment of `k` that follows, and the same derivatives.
    dk: f64,
    dk_k: f64,
    dk_n: f64,
    dk_s: f64,
}

impl Update {
    /// `mu`, `exp(-k)`.
    fn softened(&self, k: f64) -> (f64, f64) {
        let s = (-k).exp();
        (self.mu_r + (self.mu_0 - self.mu_r) * s, s)
    }
    /// Uplift by the slip `l2`, and its derivative.
    fn uplift(&self, l2: f64) -> (f64, f64) {
        let x = self.a2 * l2;
        (self.psi * l2 * mean_exp(x), self.psi * (-x).exp())
    }
    /// `f2` after the slip `l2` without crack opening, its derivative, and the part of that which
    /// comes from softening.
    fn slip(&self, l2: f64) -> (f64, f64, f64) {
        let (mu, s) = self.softened(self.old + self.a2 * l2);
        let (d, d_l) = self.uplift(l2);
        let tn = self.tn - self.kn * d;
        let mu_l = -(self.mu_0 - self.mu_r) * s * self.a2;
        let softening = tn * mu_l + self.c * s * self.a2;
        (
            self.ts - self.ks * l2 + tn * mu - self.c * s,
            -self.ks - self.kn * d_l * mu + softening,
            softening,
        )
    }
    fn cut(&self, k: f64) -> Cut {
        let (mu, s) = self.softened(k);
        let ft = self.ft * s;
        let mu_k = -(self.mu_0 - self.mu_r) * s;
        // largest shear traction next to the cut-off
        let limit = self.c * s - mu * ft;
        let limit_k = -limit - mu_k * ft;
        let l2 = ((self.ts - limit) / self.ks).max(0.0);
        let on2 = f64::from(u8::from(l2 > 0.0));
        let (l2_k, l2_s) = (-on2 * limit_k / self.ks, on2 / self.ks);
        let (d, d_l) = self.uplift(l2);
        let l1 = ((self.tn - ft) / self.kn - d).max(0.0);
        let on1 = f64::from(u8::from(l1 > 0.0));
        let (l1_k, l1_n, l1_s) = (
            on1 * (ft / self.kn - d_l * l2_k),
            on1 / self.kn,
            -on1 * d_l * l2_s,
        );
        let (p, q) = (self.a1 * l1, self.a2 * l2);
        let dk = p.hypot(q);
        let (e1, e2) = match dk > 0.0 {
            true => (self.a1 * p / dk, self.a2 * q / dk),
            false => (0.0, 0.0),
        };
        Cut {
            l1,
            l2,
            l1_k,
            l2_k,
            l1_n,
            l1_s,
            l2_s,
            dk,
            dk_k: e1 * l1_k + e2 * l2_k,
            dk_n: e1 * l1_n,
            dk_s: e1 * l1_s + e2 * l2_s,
        }
    }
}

/// Root of `f`, which is positive at `lo` and not at `hi`.
fn root(f: impl Fn(f64) -> (f64, f64), mut lo: f64, mut hi: f64) -> f64 {
    let mut x = lo;
    for _ in 0..MAX_ITER {
        let (v, slope) = f(x);
        if v > 0.0 {
            lo = x
        } else {
            hi = x
        }
        let mut next = x - v / slope;
        // also if it is not a number
        if !(next >= lo && next <= hi) {
            next = 0.5 * (lo + hi);
        }
        let done = (next - x).abs() <= 2.0 * f64::EPSILON * next.abs();
        x = next;
        if done {
            break;
        }
    }
    x
}

impl CpuInterfaceLaw for MasonryJoint {
    fn evaluate(&self, data: &GlobalData, ip: &mut InterfacePoint) {
        let p = data.field(FIELD).unwrap().entity(ip.elem);
        let ratio = |a: f64, b: f64| if a > 0.0 { a / b } else { 0.0 };
        let old = ip.state[3];
        let ts = [1, 2].map(|i| p[1] * (ip.jump[i] - ip.state[i]));
        let u = Update {
            kn: p[0],
            ks: p[1],
            ft: p[2],
            c: p[4],
            mu_0: p[6],
            mu_r: p[7],
            a1: ratio(p[2], p[3]),
            a2: ratio(p[4], p[5]),
            psi: p[8] * (-old).exp(),
            part: data.field(TANGENT).unwrap().get(0, 0),
            tn: p[0] * (ip.jump[0] - ip.state[0]),
            ts: ts[0].hypot(ts[1]),
            old,
        };
        let m = match u.ts > 0.0 {
            true => ts.map(|t| t / u.ts),
            false => [1.0, 0.0],
        };
        let (mu, s) = u.softened(old);
        let (f1, f2) = (u.tn - u.ft * s, u.ts + u.tn * mu - u.c * s);

        // multipliers, k, and derivatives of the multipliers by the trial tractions
        let (mut l1, mut l2, mut k) = (0.0, 0.0, old);
        let (mut d1, mut d2) = ([0.0; 2], [0.0; 2]);
        if f1 > 0.0 || f2 > 0.0 {
            let mut slips = false;
            let end = u.ts / u.ks;
            if f2 > 0.0 && u.slip(end).0 <= 0.0 {
                l2 = root(
                    |x| {
                        let f = u.slip(x);
                        (f.0, f.1)
                    },
                    0.0,
                    end,
                );
                k = old + u.a2 * l2;
                let (mu, s) = u.softened(k);
                slips = u.tn - u.kn * u.uplift(l2).0 <= u.ft * s;
                let (_, slope, softening) = u.slip(l2);
                let h = (1.0 - u.part) * softening - slope;
                d2 = [mu / h, 1.0 / h];
            }
            if !slips {
                let most = (u.a1 * u.tn.max(0.0) / u.kn).hypot(u.a2 * end);
                k = root(
                    |k| {
                        let c = u.cut(k);
                        (old - k + c.dk, c.dk_k - 1.0)
                    },
                    old,
                    old + most,
                );
                let c = u.cut(k);
                let k_t = [c.dk_n, c.dk_s].map(|d| u.part * d / (1.0 - c.dk_k));
                (l1, l2) = (c.l1, c.l2);
                d1 = [c.l1_n + c.l1_k * k_t[0], c.l1_s + c.l1_k * k_t[1]];
                d2 = [c.l2_k * k_t[0], c.l2_s + c.l2_k * k_t[1]];
            }
        }
        let (d, d_l) = u.uplift(l2);
        let tn = u.tn - u.kn * (l1 + d);
        let size = u.ts - u.ks * l2;
        // derivatives by the trial tractions: normal, then shear
        let n = [
            1.0 - u.kn * (d1[0] + d_l * d2[0]),
            -u.kn * (d1[1] + d_l * d2[1]),
        ];
        let t = [-u.ks * d2[0], 1.0 - u.ks * d2[1]];
        let turn = if u.ts > 0.0 { size / u.ts } else { 1.0 };
        ip.traction = [tn, size * m[0], size * m[1]];
        ip.tangent[0] = [n[0] * u.kn, n[1] * u.ks * m[0], n[1] * u.ks * m[1]];
        for i in 0..2 {
            ip.tangent[i + 1][0] = t[0] * u.kn * m[i];
            for j in 0..2 {
                let one = f64::from(u8::from(i == j));
                ip.tangent[i + 1][j + 1] = u.ks * (t[1] * m[i] * m[j] + turn * (one - m[i] * m[j]));
            }
        }
        ip.state[0] += l1 + d;
        ip.state[1] += l2 * m[0];
        ip.state[2] += l2 * m[1];
        ip.state[3] = k;
        ip.damage = 1.0 - (-k).exp();
    }
}

const WGSL: &str = r#"
var<private> mj_kn: real;
var<private> mj_ks: real;
var<private> mj_ft: real;
var<private> mj_c: real;
var<private> mj_mu_0: real;
var<private> mj_mu_r: real;
var<private> mj_a1: real;
var<private> mj_a2: real;
var<private> mj_psi: real;
var<private> mj_tn: real;
var<private> mj_ts: real;
var<private> mj_old: real;
var<private> mj_part: real;

fn mj_mean_exp(x: real) -> real {
    if (x < 0.01) { return 1.0 - x / 2.0 * (1.0 - x / 3.0 * (1.0 - x / 4.0 * (1.0 - x / 5.0))); }
    return (1.0 - pl_exp(-x)) / x;
}
fn mj_hypot(a: real, b: real) -> real {
    let m = max(abs(a), abs(b));
    if (m == 0.0) { return real(0.0); }
    let x = a / m;
    let y = b / m;
    return m * sqrt(x * x + y * y);
}
fn mj_ratio(a: real, b: real) -> real {
    if (a > 0.0) { return a / b; }
    return real(0.0);
}
// mu, exp(-k)
fn mj_softened(k: real) -> vec2<real> {
    let s = pl_exp(-k);
    return vec2<real>(mj_mu_r + (mj_mu_0 - mj_mu_r) * s, s);
}
fn mj_uplift(l2: real) -> vec2<real> {
    let x = mj_a2 * l2;
    return vec2<real>(mj_psi * l2 * mj_mean_exp(x), mj_psi * pl_exp(-x));
}
fn mj_slip(l2: real) -> vec3<real> {
    let m = mj_softened(mj_old + mj_a2 * l2);
    let d = mj_uplift(l2);
    let tn = mj_tn - mj_kn * d.x;
    let mu_l = -(mj_mu_0 - mj_mu_r) * m.y * mj_a2;
    let softening = tn * mu_l + mj_c * m.y * mj_a2;
    return vec3<real>(mj_ts - mj_ks * l2 + tn * m.x - mj_c * m.y,
        -mj_ks - mj_kn * d.y * m.x + softening, softening);
}
struct MjCut {
    l1: real, l2: real, l1_k: real, l2_k: real, l1_n: real, l1_s: real, l2_s: real,
    dk: real, dk_k: real, dk_n: real, dk_s: real,
}
fn mj_cut(k: real) -> MjCut {
    var o: MjCut;
    let m = mj_softened(k);
    let ft = mj_ft * m.y;
    let mu_k = -(mj_mu_0 - mj_mu_r) * m.y;
    let limit = mj_c * m.y - m.x * ft;
    let limit_k = -limit - mu_k * ft;
    o.l2 = max((mj_ts - limit) / mj_ks, real(0.0));
    let on2 = select(real(0.0), real(1.0), o.l2 > 0.0);
    o.l2_k = -on2 * limit_k / mj_ks;
    o.l2_s = on2 / mj_ks;
    let d = mj_uplift(o.l2);
    o.l1 = max((mj_tn - ft) / mj_kn - d.x, real(0.0));
    let on1 = select(real(0.0), real(1.0), o.l1 > 0.0);
    o.l1_k = on1 * (ft / mj_kn - d.y * o.l2_k);
    o.l1_n = on1 / mj_kn;
    o.l1_s = -on1 * d.y * o.l2_s;
    let p = mj_a1 * o.l1;
    let q = mj_a2 * o.l2;
    o.dk = mj_hypot(p, q);
    var e1 = real(0.0);
    var e2 = real(0.0);
    if (o.dk > 0.0) { e1 = mj_a1 * p / o.dk; e2 = mj_a2 * q / o.dk; }
    o.dk_k = e1 * o.l1_k + e2 * o.l2_k;
    o.dk_n = e1 * o.l1_n;
    o.dk_s = e1 * o.l1_s + e2 * o.l2_s;
    return o;
}
fn mj_equation(slip: bool, x: real) -> vec2<real> {
    if (slip) { return mj_slip(x).xy; }
    let c = mj_cut(x);
    return vec2<real>(mj_old - x + c.dk, c.dk_k - 1.0);
}
// root of an equation that is positive at `first` and not at `last`
fn mj_root(slip: bool, first: real, last: real) -> real {
    var lo = first;
    var hi = last;
    var x = first;
    for (var i = 0u; i < MJ_MAX_ITER; i++) {
        let f = mj_equation(slip, x);
        if (f.x > 0.0) { lo = x; } else { hi = x; }
        var next = 0.5 * (lo + hi);
        if (f.y != 0.0) {
            let newton = x - f.x / f.y;
            if (newton >= lo && newton <= hi) { next = newton; }
        }
        let done = abs(next - x) <= 2.0 * REAL_EPSILON * abs(next);
        x = next;
        if (done) { break; }
    }
    return x;
}

fn interface_law(ip: ptr<function, InterfacePoint>) {
    let e = (*ip).elem;
    mj_kn = masonry_joint_get(e, 0u);
    mj_ks = masonry_joint_get(e, 1u);
    mj_ft = masonry_joint_get(e, 2u);
    mj_c = masonry_joint_get(e, 4u);
    mj_mu_0 = masonry_joint_get(e, 6u);
    mj_mu_r = masonry_joint_get(e, 7u);
    mj_a1 = mj_ratio(mj_ft, masonry_joint_get(e, 3u));
    mj_a2 = mj_ratio(mj_c, masonry_joint_get(e, 5u));
    mj_old = (*ip).state[3];
    mj_part = masonry_joint_tangent_get(0u, 0u);
    mj_psi = masonry_joint_get(e, 8u) * pl_exp(-mj_old);
    mj_tn = mj_kn * ((*ip).jump[0] - (*ip).state[0]);
    let ts = vec2<real>(mj_ks * ((*ip).jump[1] - (*ip).state[1]),
        mj_ks * ((*ip).jump[2] - (*ip).state[2]));
    mj_ts = mj_hypot(ts.x, ts.y);
    var m = array<real, 2>(real(1.0), real(0.0));
    if (mj_ts > 0.0) { m[0] = ts.x / mj_ts; m[1] = ts.y / mj_ts; }
    let start = mj_softened(mj_old);
    let f1 = mj_tn - mj_ft * start.y;
    let f2 = mj_ts + mj_tn * start.x - mj_c * start.y;

    var l1 = real(0.0);
    var l2 = real(0.0);
    var k = mj_old;
    var d1 = vec2<real>(0.0, 0.0);
    var d2 = vec2<real>(0.0, 0.0);
    if (f1 > 0.0 || f2 > 0.0) {
        var slips = false;
        let end = mj_ts / mj_ks;
        if (f2 > 0.0 && mj_slip(end).x <= 0.0) {
            l2 = mj_root(true, real(0.0), end);
            k = mj_old + mj_a2 * l2;
            let now = mj_softened(k);
            slips = mj_tn - mj_kn * mj_uplift(l2).x <= mj_ft * now.y;
            let f = mj_slip(l2);
            let h = (1.0 - mj_part) * f.z - f.y;
            d2 = vec2<real>(now.x / h, 1.0 / h);
        }
        if (!slips) {
            let most = mj_hypot(mj_a1 * max(mj_tn, real(0.0)) / mj_kn, mj_a2 * end);
            k = mj_root(false, mj_old, mj_old + most);
            let c = mj_cut(k);
            let kn = mj_part * c.dk_n / (1.0 - c.dk_k);
            let ks = mj_part * c.dk_s / (1.0 - c.dk_k);
            l1 = c.l1;
            l2 = c.l2;
            d1 = vec2<real>(c.l1_n + c.l1_k * kn, c.l1_s + c.l1_k * ks);
            d2 = vec2<real>(c.l2_k * kn, c.l2_s + c.l2_k * ks);
        }
    }
    let d = mj_uplift(l2);
    let size = mj_ts - mj_ks * l2;
    let n0 = 1.0 - mj_kn * (d1.x + d.y * d2.x);
    let n1 = -mj_kn * (d1.y + d.y * d2.y);
    let t0 = -mj_ks * d2.x;
    let t1 = 1.0 - mj_ks * d2.y;
    var turn = real(1.0);
    if (mj_ts > 0.0) { turn = size / mj_ts; }
    (*ip).traction[0] = mj_tn - mj_kn * (l1 + d.x);
    (*ip).tangent[0] = n0 * mj_kn;
    for (var i = 0u; i < 2u; i++) {
        (*ip).traction[i + 1u] = size * m[i];
        (*ip).tangent[i + 1u] = n1 * mj_ks * m[i];
        (*ip).tangent[3u * i + 3u] = t0 * mj_kn * m[i];
        for (var j = 0u; j < 2u; j++) {
            let one = select(real(0.0), real(1.0), i == j);
            (*ip).tangent[3u * i + j + 4u] = mj_ks * (t1 * m[i] * m[j] + turn * (one - m[i] * m[j]));
        }
        (*ip).state[i + 1u] += l2 * m[i];
    }
    (*ip).state[0] += l1 + d.x;
    (*ip).state[3] = k;
    (*ip).damage = 1.0 - pl_exp(-k);
}
"#;

impl InterfaceLaw for MasonryJoint {
    fn name(&self) -> &str {
        "masonry_joint"
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            FieldSpec::element(FIELD, NUM_PARAMETERS),
            FieldSpec::global(TANGENT, 1).with_default(1.0),
        ]
    }
    fn num_state(&self) -> usize {
        4
    }
    fn wgsl(&self) -> String {
        format!("{MATH_WGSL}const MJ_MAX_ITER: u32 = {MAX_ITER}u;\n{WGSL}")
    }
    fn cpu(&self) -> Option<&dyn CpuInterfaceLaw> {
        Some(self)
    }
}
