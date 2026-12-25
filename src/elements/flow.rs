//! Element of the Navier-Stokes equations for any Mach number.
//!
//! Conservation of mass, momentum and total energy,
//!
//! ```text
//! d rho/dt     + div(rho u)              = 0
//! d (rho u)/dt + div(rho u u) + grad p   = div tau
//! d (rho E)/dt + div(rho u (h + u^2/2))  = div(tau u + k grad T)     E = e + u^2/2
//! ```
//!
//! are solved together for the pressure, the velocity and the temperature. Unlike
//! the conserved quantities, these unknowns stay meaningful when the Mach number
//! goes to zero, so the same element covers liquids and slow and supersonic gas:
//!
//! | `gas_constant` | fluid | density |
//! |---|---|---|
//! | `R > 0` | ideal gas, `e = cv T` | `(reference_pressure + p) / (R T)` |
//! | 0 (default) | incompressible liquid, `e = c T`; Mach number 0 | `density` |
//!
//! `p` is measured from `reference_pressure`, which avoids round-off at low Mach
//! numbers. The viscosity comes from a [`ViscosityLaw`], so the fluid may be
//! non-Newtonian; in every case including compressible flow.
//!
//! # Discretisation
//!
//! * **Q4 and H8** with the same interpolation for all unknowns.
//! * **Fluxes and conserved quantities** are interpolated from their nodal values
//!   (group finite elements). The scheme is then conservative, as shocks require,
//!   while the equations are not integrated by parts, except for the viscous part.
//! * **Boundary conditions** therefore are: what is prescribed at the nodes, and
//!   zero viscous stress and heat flux where nothing is. See [`crate::flow`].
//! * **Stabilisation** (SUPG, PSPG and the least-squares term on continuity) by the
//!   variational multiscale idea: the unresolved part of `(p, u, T)` is `-tau` times
//!   the residual. The sound speed in `tau` is replaced by the flow speed at low
//!   Mach numbers, as in low Mach number preconditioning. Without that the scheme
//!   would be far too dissipative there.
//!   The viscous part of the residual needs second derivatives, which vanish in
//!   these elements. It is found from nodal averages of the viscous flux instead,
//!   field `flow_viscous` (Jansen et al., 1999).
//! * **Shock capturing** adds the diffusivity
//!   `|residual| / |gradient|`, limited to that of upwinding and multiplied by
//!   `shock_capturing` (default 1). A sensor fades it out like `M^3` in slow flow
//!   without shocks, and it is always zero for liquids.
//! * **Time** is discretised as `w0 U + w1 U_old + w2 U_old2`: backward Euler or
//!   BDF2.
//!
//! The stabilisation and shock capturing coefficients are evaluated for the state
//! in `flow_frozen`, not for the unknowns. `K` is then the exact derivative of `R`
//! and Newton's method converges quadratically; the solver updates `flow_frozen`
//! and `flow_viscous`.
//!
//! | field | | |
//! |---|---|---|
//! | `displacement` | node, dim + 2 | the primary unknowns `p`, `u`, `T` |
//! | `flow_old`, `flow_old2` | node, dim + 2 | those of the last two time steps |
//! | `flow_frozen` | node, dim + 2 | see above |
//! | `flow_viscous` | node, (dim + 1) dim | nodal averages of `viscous_flux` |
//! | `time_weights` | global, 3 | `w0, w1, w2`; all 0 is the steady state |
//! | `reference_pressure` | global | added to `p`, default 0 |
//! | `gas_constant`, `density` | element | see above |
//! | `heat_capacity` | element | `cv` of the gas or `c` of the liquid, default 1 |
//! | `conductivity` | element | `k`; if 0 (default), `k = cp mu / Pr` |
//! | `prandtl_number` | element | `Pr`, default 1 |
//! | `shock_capturing` | element | coefficient, default 1 |
//! | `viscous_flux` | element, (dim + 1) dim | output of the assembly, mean of `tau` and then `tau u + k grad T`, row by row |
//! | `shear_rate`, `apparent_viscosity` | element | output of the assembly, mean values |
//!
//! The rest are those of the viscosity law.

use super::Shape;
use super::common::{cross, dot};
use super::shape::gradients;
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput};
use crate::materials::viscosity::ViscosityLaw;
use crate::plugin::Plugin;
use std::sync::Arc;

/// `x^p` for `real`; the built-in `pow` has no f64 version.
const POW_WGSL: &str = r#"
fn flow_exp(x: real) -> real {
    let n = round(f32(x * 1.4426950408889634));
    let r = x - real(n) * 0.6931471805599453;
    var s = real(1.0);
    for (var i = 14u; i > 0u; i--) { s = 1.0 + s * r / real(i); }
    var scale = real(1.0);
    let factor = select(real(0.5), real(2.0), n > 0.0);
    for (var i = 0u; i < u32(abs(n)); i++) { scale *= factor; }
    return s * scale;
}
fn pow_real(x: real, p: real) -> real {
    if (REAL_EPSILON > 1e-10) { return real(pow(f32(x), f32(p))); }
    let l = real(log(f32(x)));
    let e = flow_exp(l);        // one Halley step makes the logarithm exact
    return flow_exp(p * (l + 2.0 * (x - e) / (x + e)));
}
"#;

const WGSL: &str = r#"
// Components: 0 is the pressure or mass, 1..DIM the velocity or momentum, and
// DIM + 1 the temperature or energy.
const M: u32 = DIM + 2u;
const EQ_E: u32 = DIM + 1u;

struct FlowState {
    p: real, u: vec3<real>, t: real,
    rho: real, rho_p: real, rho_t: real,
    e: real, h: real,           // with the kinetic energy
    cv: real, cp: real, h_p: real,
};

fn flow_state(e: u32, y: array<real, M>) -> FlowState {
    var s: FlowState;
    s.p = y[0];
    s.u = vec3<real>(0.0);
    for (var i = 0u; i < DIM; i++) { s.u[i] = y[i + 1u]; }
    s.t = y[EQ_E];
    s.cv = heat_capacity_get(e, 0u);
    let gas = gas_constant_get(e, 0u);
    let kinetic = 0.5 * dot(s.u, s.u);
    if (gas > 0.0) {
        s.rho_p = 1.0 / (gas * s.t);
        s.rho = (reference_pressure_get(0u, 0u) + s.p) * s.rho_p;
        s.rho_t = -s.rho / s.t;
        s.cp = s.cv + gas;
        s.h_p = 0.0;
    } else {
        s.rho = density_get(e, 0u);
        s.rho_p = 0.0;
        s.rho_t = 0.0;
        s.cp = s.cv;
        s.h_p = 1.0 / s.rho;
    }
    s.e = s.cv * s.t + kinetic;
    s.h = s.cp * s.t + s.h_p * s.p + kinetic;
    return s;
}

// c U + g_j F_j
fn flow_flux(s: FlowState, c: real, g: vec3<real>) -> array<real, M> {
    var f: array<real, M>;
    let un = dot(s.u, g);
    f[0] = s.rho * (c + un);
    for (var i = 0u; i < DIM; i++) { f[i + 1u] = s.rho * s.u[i] * (c + un) + s.p * g[i]; }
    f[EQ_E] = s.rho * (c * s.e + un * s.h);
    return f;
}

// its derivative by (p, u, T)
fn flow_jacobian(s: FlowState, c: real, g: vec3<real>) -> array<array<real, M>, M> {
    var a: array<array<real, M>, M>;
    let un = dot(s.u, g);
    let v = c + un;
    let eh = c * s.e + un * s.h;
    a[0][0] = s.rho_p * v;
    a[0][EQ_E] = s.rho_t * v;
    a[EQ_E][0] = s.rho_p * eh + s.rho * un * s.h_p;
    a[EQ_E][EQ_E] = s.rho_t * eh + s.rho * (c * s.cv + un * s.cp);
    for (var i = 0u; i < DIM; i++) {
        a[0][i + 1u] = s.rho * g[i];
        a[i + 1u][0] = s.rho_p * s.u[i] * v + g[i];
        a[i + 1u][EQ_E] = s.rho_t * s.u[i] * v;
        a[EQ_E][i + 1u] = s.rho * (v * s.u[i] + g[i] * s.h);
        for (var k = 0u; k < DIM; k++) { a[i + 1u][k + 1u] = s.rho * s.u[i] * g[k]; }
        a[i + 1u][i + 1u] += s.rho * v;
    }
    return a;
}

// unresolved (p, u, T), times -1, for the residual z
fn flow_subscale(s: FlowState, tau: vec4<real>, z: array<real, M>) -> array<real, M> {
    var y: array<real, M>;
    var re = z[EQ_E] - s.h * z[0];
    for (var i = 0u; i < DIM; i++) {
        let rm = z[i + 1u] - s.u[i] * z[0];
        re -= s.u[i] * rm;
        y[i + 1u] = tau.y * rm / s.rho;
    }
    let rcp = 1.0 / (s.rho * s.cp);
    y[0] = tau.x * (z[0] - s.rho_t * rcp * re);
    y[EQ_E] = rcp * (tau.z * re + (1.0 - s.rho * s.h_p) * y[0]);
    return y;
}

fn element_kernel(e: u32) {
    let c0 = time_weights_get(0u, 0u);
    let c1 = time_weights_get(0u, 1u);
    let c2 = time_weights_get(0u, 2u);
    let prandtl = prandtl_number_get(e, 0u);
    let conductivity = conductivity_get(e, 0u);
    let gas = gas_constant_get(e, 0u);

    var x: array<vec3<real>, NEN>;
    var y: array<array<real, M>, NEN>;
    var yf: array<array<real, M>, NEN>;
    var now: array<FlowState, NEN>;
    var frozen: array<FlowState, NEN>;
    var past: array<array<real, M>, NEN>;       // c1 U_old + c2 U_old2
    for (var a = 0u; a < NEN; a++) {
        let node = node_of(e, a);
        x[a] = vec3<real>(0.0);
        for (var i = 0u; i < DIM; i++) { x[a][i] = coords_get(node, i); }
        var y1: array<real, M>;
        var y2: array<real, M>;
        for (var i = 0u; i < M; i++) {
            y[a][i] = displacement_get(node, i);
            yf[a][i] = flow_frozen_get(node, i);
            y1[i] = flow_old_get(node, i);
            y2[i] = flow_old2_get(node, i);
        }
        now[a] = flow_state(e, y[a]);
        frozen[a] = flow_state(e, yf[a]);
        let u1 = flow_flux(flow_state(e, y1), c1, vec3<real>(0.0));
        let u2 = flow_flux(flow_state(e, y2), c2, vec3<real>(0.0));
        for (var i = 0u; i < M; i++) { past[a][i] = u1[i] + u2[i]; }
    }

    var viscous: array<array<vec3<real>, DIM + 1u>, NEN>;   // nodal flux, frozen
    for (var a = 0u; a < NEN; a++) {
        for (var i = 0u; i < DIM + 1u; i++) {
            for (var j = 0u; j < DIM; j++) {
                viscous[a][i][j] = flow_viscous_get(node_of(e, a), i * DIM + j);
            }
        }
    }
    var mean_flux: array<vec3<real>, DIM + 1u>;
    var mean_rate = real(0.0);
    var mean_viscosity = real(0.0);
    var r: array<array<real, M>, NEN>;
    var ke: array<array<real, NEN * M>, NEN * M>;
    for (var q = 0u; q < NQP; q++) {
        // ---- geometry ----
        var j0 = vec3<real>(0.0);   // columns of J
        var j1 = vec3<real>(0.0);
        var j2 = vec3<real>(0.0);
        if (DIM == 2u) { j2.z = 1.0; }
        var n: array<real, NEN>;
        var g: array<vec3<real>, NEN>;
        for (var a = 0u; a < NEN; a++) {
            g[a] = vec3<real>(0.0);
            for (var i = 0u; i < DIM; i++) { g[a][i] = SHAPE_dshape_get(0u, (q * NEN + a) * DIM + i); }
            j0 += x[a] * g[a].x;  j1 += x[a] * g[a].y;  j2 += x[a] * g[a].z;
            n[a] = SHAPE_shape_get(0u, q * NEN + a);
        }
        let det = dot(j0, cross(j1, j2));
        let jit = mat3x3<real>(cross(j1, j2), cross(j2, j0), cross(j0, j1)) * (1.0 / det);
        let w = det * SHAPE_weight_get(0u, q);
        for (var a = 0u; a < NEN; a++) { g[a] = jit * g[a]; }

        // ---- state at the point ----
        var yh: array<real, M>;
        var yfh: array<real, M>;
        var grad: array<vec3<real>, M>;
        var rate2f = real(0.0);
        var z: array<real, M>;              // residual without the viscous part
        var zf: array<real, M>;             // that of the frozen state
        var du: array<vec3<real>, M>;       // gradient of U
        var duf: array<vec3<real>, M>;
        var gradf: array<vec3<real>, M>;
        for (var a = 0u; a < NEN; a++) {
            let za = flow_flux(now[a], c0 * n[a], g[a]);
            let zfa = flow_flux(frozen[a], c0 * n[a], g[a]);
            let ua = flow_flux(now[a], real(1.0), vec3<real>(0.0));
            let ufa = flow_flux(frozen[a], real(1.0), vec3<real>(0.0));
            for (var i = 0u; i < M; i++) {
                yh[i] += n[a] * y[a][i];
                yfh[i] += n[a] * yf[a][i];
                grad[i] += g[a] * y[a][i];
                gradf[i] += g[a] * yf[a][i];
                z[i] += za[i] + n[a] * past[a][i];
                zf[i] += zfa[i] + n[a] * past[a][i];
                du[i] += g[a] * ua[i];
                duf[i] += g[a] * ufa[i];
            }
        }
        var z_viscous: array<real, M>;
        for (var i = 0u; i < DIM + 1u; i++) {
            for (var a = 0u; a < NEN; a++) { z_viscous[i + 1u] -= dot(g[a], viscous[a][i]); }
            zf[i + 1u] += z_viscous[i + 1u];
        }
        let s = flow_state(e, yh);
        let f = flow_state(e, yfh);

        // ---- viscous stress mu sd and heat flux ----
        var sd = flow_strain(grad);
        let law = viscosity_law(e, flow_rate2(sd), s.t);
        mean_rate += sqrt(flow_rate2(sd)) / real(NQP);
        mean_viscosity += law.x / real(NQP);
        let heat = select(s.cp * law.x / prandtl, conductivity, conductivity > 0.0);
        let dheat = select(s.cp / prandtl, real(0.0), conductivity > 0.0);

        for (var i = 0u; i < DIM; i++) { mean_flux[i] += law.x * sd[i] / real(NQP); }
        mean_flux[DIM] += (law.x * (sd * s.u) + heat * grad[EQ_E]) / real(NQP);

        // ---- stabilisation, from the frozen state ----
        let lawf = viscosity_law(e, flow_rate2(flow_strain(gradf)), f.t);
        let heatf = select(f.cp * lawf.x / prandtl, conductivity, conductivity > 0.0);
        let metric = jit * transpose(jit);      // with natural coordinates in [-1, 1]
        var trace = metric[0][0] + metric[1][1];
        var gg = dot(metric[0].xy, metric[0].xy) + dot(metric[1].xy, metric[1].xy);
        if (DIM == 3u) {
            trace += metric[2][2];
            gg = dot(metric[0], metric[0]) + dot(metric[1], metric[1]) + dot(metric[2], metric[2]);
        }
        let speed2 = dot(f.u, f.u);
        let nu = lawf.x / f.rho;
        let diff = heatf / (f.rho * f.cp);
        let sound2 = f.cp / f.cv * gas * f.t;
        var beta2 = speed2 + nu * nu * trace;
        if (gas > 0.0) { beta2 = min(beta2, sound2); }
        let advective = dot(f.u, metric * f.u);
        let tiny = real(1e-30);
        let tau_m = 1.0 / sqrt(4.0 * c0 * c0 + advective + beta2 * trace / real(DIM) + 9.0 * nu * nu * gg + tiny);
        let tau_e = 1.0 / sqrt(4.0 * c0 * c0 + advective + 9.0 * diff * diff * gg + tiny);
        let tau_p = 1.0 / sqrt(4.0 * c0 * c0 + advective + beta2 * trace / real(DIM) + tiny);
        let tau = vec4<real>(tau_p * beta2, tau_m, tau_e, real(0.0));

        // ---- shock capturing ----
        var nudc = real(0.0);
        if (gas > 0.0 && shock_capturing_get(e, 0u) > 0.0) {
            let sound = sqrt(sound2);
            let speed = sqrt(speed2);
            var zz = real(0.0);
            var dd = real(0.0);
            for (var i = 0u; i < M; i++) {
                var scale = f.rho;
                if (i > 0u) { scale = f.rho * (speed + sound); }
                if (i == EQ_E) { scale = f.rho * f.h; }
                zz += zf[i] * zf[i] / (scale * scale);
                dd += dot(duf[i], metric * duf[i]) / (scale * scale);
            }
            let dp = gradf[0] / (f.rho * gas * f.t);
            let jump = 4.0 * dot(dp, dp) / trace * real(DIM);
            let mach2 = speed2 / sound2;
            let sensor = min(mach2 * sqrt(mach2) + jump, real(1.0));
            let upwind = (speed + sound) / sqrt(trace / real(DIM));
            let smallest = SMOOTH_JUMP * trace / (2.0 * real(DIM));
            nudc = shock_capturing_get(e, 0u) * sensor * min(sqrt(zz / (dd + smallest * smallest)), upwind);
        }

        // ---- residual and tangent ----
        var sub: array<array<real, M>, M>;      // columns: subscales of unit residuals
        for (var i = 0u; i < M; i++) {
            var unit: array<real, M>;
            unit[i] = 1.0;
            sub[i] = flow_subscale(f, tau, unit);
        }
        var dz: array<array<array<real, M>, M>, NEN>;
        for (var b = 0u; b < NEN; b++) { dz[b] = flow_jacobian(now[b], c0 * n[b], g[b]); }
        for (var a = 0u; a < NEN; a++) {
            let adv = flow_jacobian(f, real(0.0), g[a]);
            var test: array<array<real, M>, M>;     // w (N I + dN_j A_j tau)
            var viscous_part: array<real, M>;       // only in the stabilisation
            for (var i = 0u; i < M; i++) {
                for (var j = 0u; j < M; j++) {
                    for (var k = 0u; k < M; k++) { test[i][j] += w * adv[i][k] * sub[j][k]; }
                }
                for (var j = 0u; j < M; j++) { viscous_part[i] += test[i][j] * z_viscous[j]; }
                test[i][i] += w * n[a];
            }
            let sg = sd * g[a];
            for (var i = 0u; i < M; i++) {
                r[a][i] += w * nudc * dot(g[a], du[i]) + viscous_part[i];
                for (var j = 0u; j < M; j++) { r[a][i] += test[i][j] * z[j]; }
            }
            for (var i = 0u; i < DIM; i++) { r[a][i + 1u] += w * law.x * sg[i]; }
            r[a][EQ_E] += w * (law.x * dot(s.u, sg) + heat * dot(g[a], grad[EQ_E]));

            let ut = dot(s.u, sg);
            let gt = dot(g[a], grad[EQ_E]);
            for (var b = 0u; b < NEN; b++) {
                let gab = dot(g[a], g[b]);
                let cap = flow_jacobian(now[b], nudc * gab, vec3<real>(0.0));
                for (var i = 0u; i < M; i++) {
                    for (var j = 0u; j < M; j++) {
                        var v = w * cap[i][j];
                        for (var k = 0u; k < M; k++) { v += test[i][k] * dz[b][k][j]; }
                        ke[a * M + i][b * M + j] += v;
                    }
                }
                let sb = 2.0 * law.y * (sd * g[b]);
                for (var k = 0u; k < DIM; k++) {
                    var power = real(0.0);
                    for (var i = 0u; i < DIM; i++) {
                        var v = law.x * (g[b][i] * g[a][k] - 2.0 / 3.0 * g[a][i] * g[b][k]) + sg[i] * sb[k];
                        if (i == k) { v += law.x * gab; }
                        power += s.u[i] * v;
                        ke[a * M + i + 1u][b * M + k + 1u] += w * v;
                    }
                    ke[a * M + EQ_E][b * M + k + 1u] += w * (power + n[b] * law.x * sg[k] + gt * dheat * sb[k]);
                    ke[a * M + k + 1u][b * M + EQ_E] += w * n[b] * law.z * sg[k];
                }
                ke[a * M + EQ_E][b * M + EQ_E] += w * (n[b] * law.z * (ut + gt * dheat) + heat * gab);
            }
        }
    }
    for (var i = 0u; i < DIM + 1u; i++) {
        for (var j = 0u; j < DIM; j++) { viscous_flux_set(e, i * DIM + j, mean_flux[i][j]); }
    }
    shear_rate_set(e, 0u, mean_rate);
    apparent_viscosity_set(e, 0u, mean_viscosity);
    for (var i = 0u; i < NEN * M; i++) {
        add_r(e, i, r[i / M][i % M]);
        for (var j = 0u; j < NEN * M; j++) { add_k(e, i, j, ke[i][j]); }
    }
}

// grad u + grad u^T - 2/3 div u I
fn flow_strain(grad: array<vec3<real>, M>) -> mat3x3<real> {
    var s = mat3x3<real>(vec3<real>(0.0), vec3<real>(0.0), vec3<real>(0.0));
    var div = real(0.0);
    for (var i = 0u; i < DIM; i++) {
        div += grad[i + 1u][i];
        for (var j = 0u; j < DIM; j++) { s[i][j] = grad[i + 1u][j] + grad[j + 1u][i]; }
    }
    for (var i = 0u; i < 3u; i++) { s[i][i] -= 2.0 / 3.0 * div; }
    return s;
}
fn flow_rate2(s: mat3x3<real>) -> real {
    return 0.5 * (dot(s[0], s[0]) + dot(s[1], s[1]) + dot(s[2], s[2]));
}
"#;

/// Relative change over an element that needs no shock capturing. Without this limit
/// the diffusivity in uniform flow would be a quotient of round-off errors.
const SMOOTH_JUMP: f64 = 1e-3;

/// Largest number of unknowns per node.
const MAX: usize = 5;
type Vector = [f64; MAX];
type Matrix = [[f64; MAX]; MAX];

/// Thermodynamic state for given `(p, u, T)`; see the shader.
#[derive(Clone, Copy, Debug)]
pub(crate) struct State {
    pub p: f64,
    pub u: [f64; 3],
    pub t: f64,
    pub rho: f64,
    rho_p: f64,
    rho_t: f64,
    e: f64,
    h: f64,
    cv: f64,
    cp: f64,
    h_p: f64,
}

/// Equation of state of an element.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fluid {
    dim: usize,
    reference: f64,
    pub gas: f64,
    density: f64,
    cv: f64,
}

impl Fluid {
    pub fn new(data: &GlobalData, e: usize) -> Self {
        let at = |name: &str, i| {
            data.field(name)
                .expect("registered by the kernel")
                .get(i, 0)
        };
        Self {
            dim: data.dim,
            reference: at("reference_pressure", 0),
            gas: at("gas_constant", e),
            density: at("density", e),
            cv: at("heat_capacity", e),
        }
    }
    pub fn state(&self, y: &[f64]) -> State {
        let (p, t) = (y[0], y[self.dim + 1]);
        let u = [0, 1, 2].map(|i| if i < self.dim { y[i + 1] } else { 0.0 });
        let kinetic = 0.5 * dot(u, u);
        let (rho, rho_p, rho_t, cp, h_p) = if self.gas > 0.0 {
            let rho_p = 1.0 / (self.gas * t);
            let rho = (self.reference + p) * rho_p;
            (rho, rho_p, -rho / t, self.cv + self.gas, 0.0)
        } else {
            (self.density, 0.0, 0.0, self.cv, 1.0 / self.density)
        };
        State {
            p,
            u,
            t,
            rho,
            rho_p,
            rho_t,
            e: self.cv * t + kinetic,
            h: cp * t + h_p * p + kinetic,
            cv: self.cv,
            cp,
            h_p,
        }
    }
    /// Density and heat capacity (at constant pressure for a gas) per volume.
    pub fn capacity(&self, s: &State) -> [f64; 2] {
        [s.rho, s.rho * s.cp]
    }
    /// Zero for a liquid.
    pub fn mach(&self, s: &State) -> f64 {
        if self.gas > 0.0 {
            (dot(s.u, s.u) / self.sound2(s)).sqrt()
        } else {
            0.0
        }
    }
    fn sound2(&self, s: &State) -> f64 {
        s.cp / s.cv * self.gas * s.t
    }
}

impl State {
    /// `c U + g_j F_j`
    fn flux(&self, dim: usize, c: f64, g: [f64; 3]) -> Vector {
        let un = dot(self.u, g);
        let mut f = [0.0; MAX];
        f[0] = self.rho * (c + un);
        for i in 0..dim {
            f[i + 1] = self.rho * self.u[i] * (c + un) + self.p * g[i];
        }
        f[dim + 1] = self.rho * (c * self.e + un * self.h);
        f
    }
    /// Derivative of [`flux`](Self::flux) by `(p, u, T)`.
    fn jacobian(&self, dim: usize, c: f64, g: [f64; 3]) -> Matrix {
        let en = dim + 1;
        let mut a = [[0.0; MAX]; MAX];
        let un = dot(self.u, g);
        let v = c + un;
        let eh = c * self.e + un * self.h;
        a[0][0] = self.rho_p * v;
        a[0][en] = self.rho_t * v;
        a[en][0] = self.rho_p * eh + self.rho * un * self.h_p;
        a[en][en] = self.rho_t * eh + self.rho * (c * self.cv + un * self.cp);
        for i in 0..dim {
            a[0][i + 1] = self.rho * g[i];
            a[i + 1][0] = self.rho_p * self.u[i] * v + g[i];
            a[i + 1][en] = self.rho_t * self.u[i] * v;
            a[en][i + 1] = self.rho * (v * self.u[i] + g[i] * self.h);
            for k in 0..dim {
                a[i + 1][k + 1] = self.rho * self.u[i] * g[k];
            }
            a[i + 1][i + 1] += self.rho * v;
        }
        a
    }
    /// Unresolved `(p, u, T)`, times -1, for the residual `z`.
    fn subscale(&self, dim: usize, tau: [f64; 3], z: &Vector) -> Vector {
        let mut y = [0.0; MAX];
        let mut re = z[dim + 1] - self.h * z[0];
        for i in 0..dim {
            let rm = z[i + 1] - self.u[i] * z[0];
            re -= self.u[i] * rm;
            y[i + 1] = tau[1] * rm / self.rho;
        }
        let rcp = 1.0 / (self.rho * self.cp);
        y[0] = tau[0] * (z[0] - self.rho_t * rcp * re);
        y[dim + 1] = rcp * (tau[2] * re + (1.0 - self.rho * self.h_p) * y[0]);
        y
    }
}

/// `grad u + grad u^T - 2/3 div u I` from the gradients of `(p, u, T)`.
fn strain(dim: usize, grad: &[[f64; 3]; MAX]) -> [[f64; 3]; 3] {
    let mut s = [[0.0; 3]; 3];
    let div: f64 = (0..dim).map(|i| grad[i + 1][i]).sum();
    for i in 0..dim {
        for j in 0..dim {
            s[i][j] = grad[i + 1][j] + grad[j + 1][i];
        }
    }
    (0..3).for_each(|i| s[i][i] -= 2.0 / 3.0 * div);
    s
}
fn rate2(s: &[[f64; 3]; 3]) -> f64 {
    0.5 * s.iter().map(|r| dot(*r, *r)).sum::<f64>()
}
fn mul(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

fn positions(data: &GlobalData, e: usize) -> Vec<[f64; 3]> {
    (data.element_nodes(e).iter())
        .map(|&n| {
            let x = data.coords().entity(n as usize);
            [0, 1, 2].map(|i| x.get(i).copied().unwrap_or(0.0))
        })
        .collect()
}

/// Volume, or area in 2-D, of the Q4 or H8 element `e`.
pub(crate) fn volume(data: &GlobalData, e: usize) -> f64 {
    let shape = if data.dim == 2 { Shape::Q4 } else { Shape::H8 };
    let nodal = shape.nodal_volumes(&positions(data, e), false);
    nodal.map_or(0.0, |v| v.iter().sum())
}

/// Corners of the faces of Q4 and H8, counter-clockwise seen from outside.
const EDGES: [[usize; 2]; 4] = [[0, 1], [1, 2], [2, 3], [3, 0]];
const FACES: [[usize; 4]; 6] = [
    [0, 3, 2, 1],
    [4, 5, 6, 7],
    [0, 1, 5, 4],
    [1, 2, 6, 5],
    [2, 3, 7, 6],
    [3, 0, 4, 7],
];

/// `integral p n` over the faces of element `e` whose nodes are all `selected`, with
/// the outward normal `n`. A face between two elements cancels.
pub(crate) fn pressure_force(data: &GlobalData, e: usize, selected: &[bool]) -> [f64; 3] {
    let nodes = data.element_nodes(e);
    let y = data.field(names::DISPLACEMENT).expect("always registered");
    let p = |a: usize| y.get(nodes[a] as usize, 0);
    let on = |a: &usize| selected[nodes[*a] as usize];
    let x = positions(data, e);
    let mut force = [0.0; 3];
    if data.dim == 2 {
        for [a, b] in EDGES.iter().filter(|f| f.iter().all(on)) {
            let mean = 0.5 * (p(*a) + p(*b));
            force[0] += mean * (x[*b][1] - x[*a][1]);
            force[1] -= mean * (x[*b][0] - x[*a][0]);
        }
        return force;
    }
    for face in FACES.iter().filter(|f| f.iter().all(on)) {
        for (xi, w) in Shape::Q4.quadrature() {
            let (n, dn) = Shape::Q4.eval(xi);
            let sum = |f: &dyn Fn(usize) -> f64| -> f64 { (0..4).map(f).sum() };
            let ph = sum(&|a| n[a] * p(face[a]));
            let tangent = |d: usize| [0, 1, 2].map(|i| sum(&|a| dn[a][d] * x[face[a]][i]));
            let normal = cross(tangent(0), tangent(1));
            (0..3).for_each(|i| force[i] += w * ph * normal[i]);
        }
    }
    force
}

/// Navier-Stokes element `<shape>_flow_<law>`; see the [module docs](self).
pub struct Flow {
    name: String,
    shape: Shape,
    law: Box<dyn ViscosityLaw>,
}

impl Flow {
    /// `shape` must be Q4 or H8: the stabilisation leaves out second derivatives
    /// of the velocity, which would cost quadratic elements their accuracy, and
    /// the quadrature of T4 has too few points.
    pub fn new(shape: Shape, law: impl ViscosityLaw + 'static) -> Result<Self> {
        Self::from_box(shape, Box::new(law))
    }
    /// [`new`](Self::new) for a law that is chosen at run time.
    pub fn from_box(shape: Shape, law: Box<dyn ViscosityLaw>) -> Result<Self> {
        let name = format!("{}_flow_{}", shape.name(), law.name());
        if !matches!(shape, Shape::Q4 | Shape::H8) {
            return Err(Error::Mesh(format!("{name}: only Q4 and H8 are supported")));
        }
        Ok(Self { name, shape, law })
    }

    /// Shape functions, their derivatives and the weights. Name and layout are
    /// those of the tables of [`Solid`](super::Solid), so both can share them.
    fn tables(&self) -> [(String, Vec<f64>); 3] {
        let dim = self.shape.dim();
        let (mut n, mut dn, mut w) = (Vec::new(), Vec::new(), Vec::new());
        for (x, weight) in self.shape.quadrature() {
            let (shape, dshape) = self.shape.eval(x);
            n.extend(shape);
            dn.extend(dshape.iter().flat_map(|d| d[..dim].to_vec()));
            w.push(weight);
        }
        let s = self.shape.name();
        [
            (format!("{s}_shape"), n),
            (format!("{s}_dshape"), dn),
            (format!("{s}_weight"), w),
        ]
    }
}

impl ElementKernel for Flow {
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
        let m = self.shape.dim() + 2;
        let mut f = vec![
            // a conflict if the model does not have dim + 2 dofs per node
            FieldSpec::node(names::DISPLACEMENT, m),
            FieldSpec::node("flow_old", m),
            FieldSpec::node("flow_old2", m),
            FieldSpec::node("flow_frozen", m),
            FieldSpec::node("flow_viscous", (m - 1) * (m - 2)),
            FieldSpec::global("time_weights", 3),
            FieldSpec::global("reference_pressure", 1),
            FieldSpec::element("viscous_flux", (m - 1) * (m - 2)),
            FieldSpec::element("shear_rate", 1),
            FieldSpec::element("apparent_viscosity", 1),
        ];
        for (name, default) in [
            ("gas_constant", 0.0),
            ("density", 1.0),
            ("heat_capacity", 1.0),
            ("conductivity", 0.0),
            ("prandtl_number", 1.0),
            ("shock_capturing", 1.0),
        ] {
            f.push(FieldSpec::element(name, 1).with_default(default));
        }
        f.extend(self.law.fields());
        f.extend((self.tables().into_iter()).map(|(name, v)| FieldSpec::global(name, v.len())));
        f
    }
    fn init_fields(&self, data: &mut GlobalData) -> Result<()> {
        for (name, values) in self.tables() {
            data.field_mut(&name)?.data = values;
        }
        Ok(())
    }
    fn wgsl(&self) -> String {
        format!(
            "const NEN: u32 = {}u;\nconst NQP: u32 = {}u;\n\
             const SMOOTH_JUMP: real = {SMOOTH_JUMP:?};\n{POW_WGSL}\n\
             // ---- viscosity law ----\n{}\n{}",
            self.shape.num_nodes(),
            self.shape.quadrature().len(),
            self.law.wgsl(),
            WGSL.replace("SHAPE", self.shape.name()),
        )
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        Some(self)
    }
}

impl CpuElementKernel for Flow {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let (dim, nen) = (self.shape.dim(), self.shape.num_nodes());
        let (m, en, nd) = (dim + 2, dim + 1, nen * (dim + 2));
        let field = |name: &str| data.field(name).expect("registered by the kernel");
        let at = |name: &str| field(name).get(e, 0);
        let c = field("time_weights").entity(0);
        let c0 = c[0];
        let fluid = Fluid::new(data, e);
        let (prandtl, conductivity) = (at("prandtl_number"), at("conductivity"));
        let capturing = at("shock_capturing");
        let conduct = |cp: f64, mu: f64| match conductivity > 0.0 {
            true => (conductivity, 0.0),
            false => (cp * mu / prandtl, cp / prandtl),
        };
        let x = positions(data, e);
        let nodal = |name: &str| -> Vec<&[f64]> {
            let f = field(name);
            let nodes = data.element_nodes(e).iter();
            nodes.map(|&n| f.entity(n as usize)).collect()
        };
        let states = |y: &[&[f64]]| y.iter().map(|y| fluid.state(y)).collect::<Vec<State>>();
        let (y, yf) = (nodal(names::DISPLACEMENT), nodal("flow_frozen"));
        let (now, frozen) = (states(&y), states(&yf));
        let (old, old2) = (states(&nodal("flow_old")), states(&nodal("flow_old2")));
        let past: Vec<Vector> = (old.iter().zip(&old2))
            .map(|(a, b)| {
                let (a, b) = (a.flux(dim, c[1], [0.0; 3]), b.flux(dim, c[2], [0.0; 3]));
                std::array::from_fn(|i| a[i] + b[i])
            })
            .collect();

        out.ke = vec![0.0; nd * nd];
        out.re = vec![0.0; nd];
        let mut g = vec![[0.0; 3]; nen];
        let viscous = nodal("flow_viscous");
        let mut mean_flux = vec![0.0; (dim + 1) * dim];
        let (mut mean_rate, mut mean_viscosity) = (0.0, 0.0);
        let points = self.shape.quadrature();
        for &(xi, weight) in &points {
            let (n, dn) = self.shape.eval(xi);
            let w = weight * gradients(dim, &x, &dn, &mut g);

            let (mut yh, mut yfh) = ([0.0; MAX], [0.0; MAX]);
            let (mut grad, mut gradf) = ([[0.0; 3]; MAX], [[0.0; 3]; MAX]);
            let (mut du, mut duf) = ([[0.0; 3]; MAX], [[0.0; 3]; MAX]);
            let (mut z, mut zf) = ([0.0; MAX], [0.0; MAX]);
            for a in 0..nen {
                let za = now[a].flux(dim, c0 * n[a], g[a]);
                let zfa = frozen[a].flux(dim, c0 * n[a], g[a]);
                let ua = now[a].flux(dim, 1.0, [0.0; 3]);
                let ufa = frozen[a].flux(dim, 1.0, [0.0; 3]);
                for i in 0..m {
                    yh[i] += n[a] * y[a][i];
                    yfh[i] += n[a] * yf[a][i];
                    z[i] += za[i] + n[a] * past[a][i];
                    zf[i] += zfa[i] + n[a] * past[a][i];
                    for j in 0..dim {
                        grad[i][j] += g[a][j] * y[a][i];
                        gradf[i][j] += g[a][j] * yf[a][i];
                        du[i][j] += g[a][j] * ua[i];
                        duf[i][j] += g[a][j] * ufa[i];
                    }
                }
            }
            let mut z_viscous = [0.0; MAX];
            for i in 0..=dim {
                for a in 0..nen {
                    let flux = &viscous[a][i * dim..(i + 1) * dim];
                    z_viscous[i + 1] -= (0..dim).map(|j| g[a][j] * flux[j]).sum::<f64>();
                }
                zf[i + 1] += z_viscous[i + 1];
            }
            let (s, f) = (fluid.state(&yh), fluid.state(&yfh));
            let sd = strain(dim, &grad);
            let law = self.law.evaluate(data, e, rate2(&sd), s.t);
            let (heat, dheat) = conduct(s.cp, law.mu);
            mean_rate += rate2(&sd).sqrt() / points.len() as f64;
            mean_viscosity += law.mu / points.len() as f64;
            let su = mul(&sd, s.u);
            for j in 0..dim {
                for i in 0..dim {
                    mean_flux[i * dim + j] += law.mu * sd[i][j] / points.len() as f64;
                }
                let q = law.mu * su[j] + heat * grad[en][j];
                mean_flux[dim * dim + j] += q / points.len() as f64;
            }

            // stabilisation, from the frozen state
            let muf = (self.law)
                .evaluate(data, e, rate2(&strain(dim, &gradf)), f.t)
                .mu;
            let metric = metric(dim, &x, &dn);
            let trace: f64 = (0..dim).map(|i| metric[i][i]).sum();
            let gg: f64 = metric.iter().map(|r| dot(*r, *r)).sum();
            let speed2 = dot(f.u, f.u);
            let nu = muf / f.rho;
            let diff = conduct(f.cp, muf).0 / (f.rho * f.cp);
            let sound2 = fluid.sound2(&f);
            let mut beta2 = speed2 + nu * nu * trace;
            if fluid.gas > 0.0 {
                beta2 = beta2.min(sound2);
            }
            let advective = dot(f.u, mul(&metric, f.u)) + 4.0 * c0 * c0 + 1e-30;
            let acoustic = beta2 * trace / dim as f64;
            let tau = [
                beta2 / (advective + acoustic).sqrt(),
                1.0 / (advective + acoustic + 9.0 * nu * nu * gg).sqrt(),
                1.0 / (advective + 9.0 * diff * diff * gg).sqrt(),
            ];

            let mut nudc = 0.0;
            if fluid.gas > 0.0 && capturing > 0.0 {
                let wave = speed2.sqrt() + sound2.sqrt();
                let (mut zz, mut dd) = (0.0, 0.0);
                for i in 0..m {
                    let scale = match i {
                        0 => f.rho,
                        i if i == en => f.rho * f.h,
                        _ => f.rho * wave,
                    };
                    zz += (zf[i] / scale).powi(2);
                    dd += dot(duf[i], mul(&metric, duf[i])) / (scale * scale);
                }
                let dp = gradf[0].map(|v| v / (f.rho * fluid.gas * f.t));
                let jump = 4.0 * dot(dp, dp) / trace * dim as f64;
                let sensor = ((speed2 / sound2).sqrt().powi(3) + jump).min(1.0);
                let upwind = wave / (trace / dim as f64).sqrt();
                let smallest = SMOOTH_JUMP * trace / (2.0 * dim as f64);
                nudc = capturing * sensor * (zz / (dd + smallest * smallest)).sqrt().min(upwind);
            }

            let sub: Vec<Vector> = (0..m)
                .map(|i| f.subscale(dim, tau, &std::array::from_fn(|j| f64::from(i == j))))
                .collect();
            let dz: Vec<Matrix> = (0..nen)
                .map(|b| now[b].jacobian(dim, c0 * n[b], g[b]))
                .collect();
            for a in 0..nen {
                let adv = f.jacobian(dim, 0.0, g[a]);
                let mut test = [[0.0; MAX]; MAX];
                let mut viscous_part = [0.0; MAX]; // only in the stabilisation
                for i in 0..m {
                    for j in 0..m {
                        test[i][j] = w * (0..m).map(|k| adv[i][k] * sub[j][k]).sum::<f64>();
                    }
                    viscous_part[i] = (0..m).map(|j| test[i][j] * z_viscous[j]).sum();
                    test[i][i] += w * n[a];
                }
                let sg = mul(&sd, g[a]);
                let (ut, gt) = (dot(s.u, sg), dot(g[a], grad[en]));
                for i in 0..m {
                    let r = &mut out.re[a * m + i];
                    *r += w * nudc * dot(g[a], du[i]) + viscous_part[i];
                    *r += (0..m).map(|j| test[i][j] * z[j]).sum::<f64>();
                    if (1..=dim).contains(&i) {
                        *r += w * law.mu * sg[i - 1];
                    }
                }
                out.re[a * m + en] += w * (law.mu * ut + heat * gt);
                for b in 0..nen {
                    let mut add = |i: usize, j: usize, v: f64| {
                        out.ke[(a * m + i) * nd + b * m + j] += v;
                    };
                    let gab = dot(g[a], g[b]);
                    let cap = now[b].jacobian(dim, nudc * gab, [0.0; 3]);
                    for i in 0..m {
                        for j in 0..m {
                            let v: f64 = (0..m).map(|k| test[i][k] * dz[b][k][j]).sum();
                            add(i, j, v + w * cap[i][j]);
                        }
                    }
                    let sb = mul(&sd, g[b]).map(|v| 2.0 * law.d_rate2 * v);
                    let dt = n[b] * law.d_temperature;
                    for k in 0..dim {
                        let mut power = 0.0;
                        for i in 0..dim {
                            let mut v =
                                law.mu * (g[b][i] * g[a][k] - 2.0 / 3.0 * g[a][i] * g[b][k]);
                            v += sg[i] * sb[k];
                            if i == k {
                                v += law.mu * gab;
                            }
                            power += s.u[i] * v;
                            add(i + 1, k + 1, w * v);
                        }
                        power += n[b] * law.mu * sg[k] + gt * dheat * sb[k];
                        add(en, k + 1, w * power);
                        add(k + 1, en, w * dt * sg[k]);
                    }
                    add(en, en, w * (dt * (ut + gt * dheat) + heat * gab));
                }
            }
        }
        (out.field_writes).push(("viscous_flux".into(), mean_flux));
        (out.field_writes).push(("shear_rate".into(), vec![mean_rate]));
        (out.field_writes).push(("apparent_viscosity".into(), vec![mean_viscosity]));
    }
}

/// `sum_k dxi_k/dx_i dxi_k/dx_j`; the element is about `2 / sqrt(metric)` long.
fn metric(dim: usize, x: &[[f64; 3]], dn: &[[f64; 3]]) -> [[f64; 3]; 3] {
    // the gradients of functions with the natural derivatives e_k
    let unit = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut inverse = [[0.0; 3]; 3];
    let mut columns = [[0.0; 3]; 3]; // of J
    for (x, d) in x.iter().zip(dn) {
        for k in 0..dim {
            (0..dim).for_each(|i| columns[k][i] += x[i] * d[k]);
        }
    }
    gradients(dim, &columns, &unit, &mut inverse);
    let mut m = [[0.0; 3]; 3];
    for r in inverse.iter().take(dim) {
        for i in 0..dim {
            (0..dim).for_each(|l| m[i][l] += r[i] * r[l]);
        }
    }
    m
}

/// Plugin providing one [`Flow`] element.
pub struct FlowPlugin(Arc<Flow>);

impl FlowPlugin {
    /// See [`Flow::new`].
    pub fn new(shape: Shape, law: impl ViscosityLaw + 'static) -> Result<Self> {
        Ok(Self(Arc::new(Flow::new(shape, law)?)))
    }
    /// See [`Flow::from_box`].
    pub fn from_box(shape: Shape, law: Box<dyn ViscosityLaw>) -> Result<Self> {
        Ok(Self(Arc::new(Flow::from_box(shape, law)?)))
    }
}

impl Plugin for FlowPlugin {
    fn name(&self) -> &str {
        &self.0.name
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![self.0.clone()]
    }
}
