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
//! * **Every [`Shape`]**, with the same interpolation for all unknowns. Quadratic ones
//!   need fewer nodes in smooth flow. Linear ones are better for shocks, next to which
//!   the others overshoot more.
//!   Tetrahedra, wedges and pyramids have more integration points than in
//!   [`Solid`](super::Solid), because there is a mass matrix.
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
//!   Lengths in `tau` are those between nodes. The viscous part of the residual needs
//!   second derivatives, which are zero in linear elements. It is found from nodal
//!   averages of the viscous flux instead, field `flow_viscous` (Jansen et al., 1999).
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
//! | `viscous_flux` | element, (dim + 1) dim | output of the assembly, `tau` and then `tau u + k grad T`, row by row: the mean value in linear elements, that at each node (one after the other) in quadratic ones |
//! | `shear_rate`, `apparent_viscosity` | element | output of the assembly, mean values |
//!
//! The rest are those of the viscosity law.

use super::Shape;
use super::common::{dot, mat_vec};
use super::shape::{gradients, triangle_points};
use crate::data::{GlobalData, names};
use crate::error::Result;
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
    var mean_rate = real(0.0);
    var mean_viscosity = real(0.0);
    var mean_flux: array<vec3<real>, DIM + 1u>;
    var r: array<array<real, M>, NEN>;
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
        let metric = flow_metric(jit);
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
                var k_ab: array<array<real, M>, M>;
                for (var i = 0u; i < M; i++) {
                    for (var j = 0u; j < M; j++) {
                        var v = w * cap[i][j];
                        for (var k = 0u; k < M; k++) { v += test[i][k] * dz[b][k][j]; }
                        k_ab[i][j] += v;
                    }
                }
                let sb = 2.0 * law.y * (sd * g[b]);
                for (var k = 0u; k < DIM; k++) {
                    var power = real(0.0);
                    for (var i = 0u; i < DIM; i++) {
                        var v = law.x * (g[b][i] * g[a][k] - 2.0 / 3.0 * g[a][i] * g[b][k]) + sg[i] * sb[k];
                        if (i == k) { v += law.x * gab; }
                        power += s.u[i] * v;
                        k_ab[i + 1u][k + 1u] += w * v;
                    }
                    k_ab[EQ_E][k + 1u] += w * (power + n[b] * law.x * sg[k] + gt * dheat * sb[k]);
                    k_ab[k + 1u][EQ_E] += w * n[b] * law.z * sg[k];
                }
                k_ab[EQ_E][EQ_E] += w * (n[b] * law.z * (ut + gt * dheat) + heat * gab);
                for (var i = 0u; i < M; i++) {
                    for (var j = 0u; j < M; j++) { add_k(e, a * M + i, b * M + j, k_ab[i][j]); }
                }
            }
        }
    }
    if (QUADRATIC) {
        for (var c = 0u; c < NEN; c++) { flow_nodal_flux(e, c, x, y, prandtl, conductivity); }
    } else {
        for (var i = 0u; i < DIM + 1u; i++) {
            for (var j = 0u; j < DIM; j++) { viscous_flux_set(e, i * DIM + j, mean_flux[i][j]); }
        }
    }
    shear_rate_set(e, 0u, mean_rate);
    apparent_viscosity_set(e, 0u, mean_viscosity);
    for (var i = 0u; i < NEN * M; i++) { add_r(e, i, r[i / M][i % M]); }
}

// viscous stress and heat flux at node c
fn flow_nodal_flux(e: u32, c: u32, x: array<vec3<real>, NEN>, y: array<array<real, M>, NEN>,
                   prandtl: real, conductivity: real) {
    var j0 = vec3<real>(0.0);
    var j1 = vec3<real>(0.0);
    var j2 = vec3<real>(0.0);
    if (DIM == 2u) { j2.z = 1.0; }
    var g: array<vec3<real>, NEN>;
    for (var a = 0u; a < NEN; a++) {
        g[a] = vec3<real>(0.0);
        for (var i = 0u; i < DIM; i++) { g[a][i] = SHAPE_nodal_get(0u, (c * NEN + a) * DIM + i); }
        j0 += x[a] * g[a].x;  j1 += x[a] * g[a].y;  j2 += x[a] * g[a].z;
    }
    let jit = mat3x3<real>(cross(j1, j2), cross(j2, j0), cross(j0, j1)) * (1.0 / dot(j0, cross(j1, j2)));
    var grad: array<vec3<real>, M>;
    for (var a = 0u; a < NEN; a++) {
        let ga = jit * g[a];
        for (var i = 0u; i < M; i++) { grad[i] += ga * y[a][i]; }
    }
    let s = flow_state(e, y[c]);
    let sd = flow_strain(grad);
    let mu = viscosity_law(e, flow_rate2(sd), s.t).x;
    let heat = select(s.cp * mu / prandtl, conductivity, conductivity > 0.0);
    let q = mu * (sd * s.u) + heat * grad[EQ_E];
    for (var j = 0u; j < DIM; j++) {
        for (var i = 0u; i < DIM; i++) { viscous_flux_set(e, (c * (DIM + 1u) + i) * DIM + j, mu * sd[i][j]); }
        viscous_flux_set(e, (c * (DIM + 1u) + DIM) * DIM + j, q[j]);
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

fn positions(data: &GlobalData, e: usize) -> Vec<[f64; 3]> {
    (data.element_nodes(e).iter())
        .map(|&n| {
            let x = data.coords().entity(n as usize);
            [0, 1, 2].map(|i| x.get(i).copied().unwrap_or(0.0))
        })
        .collect()
}

/// The shape with this many nodes.
fn shape_of(data: &GlobalData, e: usize) -> Shape {
    let n = data.element_nodes(e).len();
    (Shape::ALL.into_iter())
        .find(|s| s.dim() == data.dim && s.num_nodes() == n)
        .expect("the element kernel has checked the number of nodes")
}

/// Volume, or area in 2-D, of element `e`.
pub(crate) fn volume(data: &GlobalData, e: usize) -> f64 {
    let nodal = shape_of(data, e).nodal_volumes(&positions(data, e), false);
    nodal.map_or(0.0, |v| v.iter().sum())
}

/// Faces of an element, edges in 2-D: for each the integration points with the
/// outward normal in natural coordinates, times the weight.
fn faces(shape: Shape) -> Vec<Vec<([f64; 3], [f64; 3])>> {
    let unit = |k: usize, v: f64| [0, 1, 2].map(|i| if i == k { v } else { 0.0 });
    if shape.is_tetrahedron() {
        let triangle = triangle_points();
        let side = |k: usize| {
            let place = move |[a, b]: [f64; 2]| match k {
                0 => [0.0, a, b],
                1 => [a, 0.0, b],
                _ => [a, b, 0.0],
            };
            (triangle.iter())
                .map(|(x, w)| (place(*x), unit(k, -w)))
                .collect()
        };
        let slanted = (triangle.iter())
            .map(|(x, w)| ([x[0], x[1], 1.0 - x[0] - x[1]], [*w; 3]))
            .collect();
        return vec![side(0), side(1), side(2), slanted];
    }
    let g = 0.6f64.sqrt();
    let line = [(-g, 5.0 / 9.0), (0.0, 8.0 / 9.0), (g, 5.0 / 9.0)];
    if shape.is_triangle() {
        let edge = |place: fn(f64) -> [f64; 3], normal: [f64; 3]| {
            line.map(|(a, w)| (place(0.5 * (1.0 + a)), normal.map(|n| 0.5 * w * n)))
                .to_vec()
        };
        return vec![
            edge(|a| [a, 0.0, 0.0], unit(1, -1.0)),
            edge(|a| [1.0 - a, a, 0.0], [1.0, 1.0, 0.0]),
            edge(|a| [0.0, a, 0.0], unit(0, -1.0)),
        ];
    }
    // both coordinates from -1 to 1
    let square =
        || (line.into_iter()).flat_map(move |(a, wa)| line.map(|(b, wb)| ([a, b], wa * wb)));
    if shape.is_wedge() {
        let triangle = |t: f64| {
            (triangle_points().into_iter())
                .map(|([r, s], w)| ([r, s, t], unit(2, t * w)))
                .collect()
        };
        // the line from `start` to `end`, with the outward normal
        let side = |start: [f64; 2], end: [f64; 2], normal: [f64; 2]| {
            square()
                .map(|([a, t], w)| {
                    let at = |i: usize| start[i] + 0.5 * (1.0 + a) * (end[i] - start[i]);
                    let [n0, n1] = normal.map(|n| 0.5 * w * n);
                    ([at(0), at(1), t], [n0, n1, 0.0])
                })
                .collect()
        };
        return vec![
            triangle(-1.0),
            triangle(1.0),
            side([0.0, 0.0], [1.0, 0.0], [0.0, -1.0]),
            side([1.0, 0.0], [0.0, 1.0], [1.0, 1.0]),
            side([0.0, 1.0], [0.0, 0.0], [-1.0, 0.0]),
        ];
    }
    if shape.is_pyramid() {
        let base = square().map(|([a, b], w)| ([a, b, 0.0], unit(2, -w)));
        let mut faces: Vec<Vec<_>> = vec![base.collect()];
        for (k, sign) in [(0, -1.0), (0, 1.0), (1, -1.0), (1, 1.0)] {
            // the plane `sign x_k + t = 1`, seen along x_k
            let place = |([r, s], w): ([f64; 2], f64)| {
                let (mut x, mut normal) = ([0.0, 0.0, s], [0.0, 0.0, 2.0 * w]);
                (x[k], x[1 - k]) = (sign * (1.0 - s), 2.0 * r + s - 1.0);
                normal[k] = sign * 2.0 * w;
                (x, normal)
            };
            faces.push(triangle_points().into_iter().map(place).collect());
        }
        return faces;
    }
    let mut faces = Vec::new();
    for k in 0..shape.dim() {
        for s in [-1.0, 1.0] {
            let mut face = Vec::new();
            for (a, wa) in line {
                let across: &[(f64, f64)] = if shape.dim() == 3 {
                    &line
                } else {
                    &[(0.0, 1.0)]
                };
                for &(b, wb) in across {
                    let mut x = [0.0; 3];
                    let others = [(k + 1) % shape.dim(), (k + 2) % 3];
                    if shape.dim() == 3 {
                        x[others[1]] = b;
                    }
                    x[others[0]] = a;
                    x[k] = s;
                    face.push((x, unit(k, s * wa * wb)));
                }
            }
            faces.push(face);
        }
    }
    faces
}

/// `integral p n` over the faces of element `e` whose nodes are all `selected`, with
/// the outward normal `n`. A face between two elements cancels.
pub(crate) fn pressure_force(data: &GlobalData, e: usize, selected: &[bool]) -> [f64; 3] {
    let nodes = data.element_nodes(e);
    let mut force = [0.0; 3];
    if nodes.iter().filter(|n| selected[**n as usize]).count() < data.dim {
        return force;
    }
    let shape = shape_of(data, e);
    let y = data.field(names::DISPLACEMENT).expect("always registered");
    let x = positions(data, e);
    let mut g = vec![[0.0; 3]; nodes.len()];
    for face in faces(shape) {
        // a face contains the nodes at zero distance along its normal
        let (at, normal) = face[0];
        let on = |x: &[f64; 3]| {
            (0..3)
                .map(|i| (x[i] - at[i]) * normal[i])
                .sum::<f64>()
                .abs()
                < 1e-12
        };
        let whole =
            (shape.node_coords().iter().zip(nodes)).all(|(x, n)| !on(x) || selected[*n as usize]);
        if !whole {
            continue;
        }
        for (xi, normal) in face {
            let (n, dn) = shape.eval(xi);
            let p: f64 = (n.iter().zip(nodes))
                .map(|(n, &node)| n * y.get(node as usize, 0))
                .sum();
            // n dA = det(J) J^-T N dA, and N is the gradient of a linear function
            let det = gradients(data.dim, &x, &dn, &mut g);
            let linear = shape.node_coords();
            for i in 0..3 {
                force[i] += p
                    * det
                    * (g.iter().zip(&linear))
                        .map(|(g, x)| g[i] * dot(*x, normal))
                        .sum::<f64>();
            }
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
    pub fn new(shape: Shape, law: impl ViscosityLaw + 'static) -> Self {
        Self::from_box(shape, Box::new(law))
    }
    /// [`new`](Self::new) for a law that is chosen at run time.
    pub fn from_box(shape: Shape, law: Box<dyn ViscosityLaw>) -> Self {
        let name = format!("{}_flow_{}", shape.name(), law.name());
        Self { name, shape, law }
    }

    /// Of the field `viscous_flux`.
    fn flux_components(&self) -> usize {
        let dim = self.shape.dim();
        let places = match self.shape.is_quadratic() {
            true => self.shape.num_nodes(),
            false => 1,
        };
        places * (dim + 1) * dim
    }

    /// Shape functions, their derivatives and the weights at the integration points,
    /// and the derivatives at the nodes.
    fn tables(&self) -> [(String, Vec<f64>); 4] {
        let dim = self.shape.dim();
        let (mut n, mut dn, mut w) = (Vec::new(), Vec::new(), Vec::new());
        let flat = |d: Vec<[f64; 3]>| d.into_iter().flat_map(move |d| d.into_iter().take(dim));
        for (x, weight) in self.shape.mass_quadrature() {
            let (shape, dshape) = self.shape.eval(x);
            n.extend(shape);
            dn.extend(flat(dshape));
            w.push(weight);
        }
        let nodes = self.shape.node_coords().into_iter();
        let nodal = nodes.flat_map(|x| flat(self.shape.eval(x).1)).collect();
        let s = self.shape.name();
        [
            (format!("{s}_flow_shape"), n),
            (format!("{s}_flow_dshape"), dn),
            (format!("{s}_flow_weight"), w),
            (format!("{s}_flow_nodal"), nodal),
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
            FieldSpec::element("viscous_flux", self.flux_components()),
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
             const QUADRATIC: bool = {};\n\
             const SMOOTH_JUMP: real = {SMOOTH_JUMP:?};\n{POW_WGSL}\n\
             // ---- viscosity law ----\n{}\n{}\n{}",
            self.shape.num_nodes(),
            self.shape.mass_quadrature().len(),
            self.shape.is_quadratic(),
            self.law.wgsl(),
            metric_wgsl(self.shape),
            WGSL.replace("SHAPE", &format!("{}_flow", self.shape.name())),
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
        // of the stress and heat flux in `fluxes`, for a state and its gradient
        let add_flux = |fluxes: &mut [f64], w: f64, s: &State, grad: &[[f64; 3]; MAX]| {
            let sd = strain(dim, grad);
            let mu = self.law.evaluate(data, e, rate2(&sd), s.t).mu;
            let heat = conduct(s.cp, mu).0;
            let su = mat_vec(&sd, s.u);
            for j in 0..dim {
                for i in 0..dim {
                    fluxes[i * dim + j] += w * mu * sd[i][j];
                }
                fluxes[dim * dim + j] += w * (mu * su[j] + heat * grad[en][j]);
            }
        };
        let mut fluxes = vec![0.0; self.flux_components()];
        let (mut mean_rate, mut mean_viscosity) = (0.0, 0.0);
        let points = self.shape.mass_quadrature();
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
            if !self.shape.is_quadratic() {
                add_flux(&mut fluxes, 1.0 / points.len() as f64, &s, &grad);
            }

            // stabilisation, from the frozen state
            let muf = (self.law)
                .evaluate(data, e, rate2(&strain(dim, &gradf)), f.t)
                .mu;
            let metric = metric(self.shape, &x, &dn);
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
            let advective = dot(f.u, mat_vec(&metric, f.u)) + 4.0 * c0 * c0 + 1e-30;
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
                    dd += dot(duf[i], mat_vec(&metric, duf[i])) / (scale * scale);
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
                let sg = mat_vec(&sd, g[a]);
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
                    let sb = mat_vec(&sd, g[b]).map(|v| 2.0 * law.d_rate2 * v);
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
        if self.shape.is_quadratic() {
            let nodes = self.shape.node_coords();
            for (c, fluxes) in fluxes.chunks_mut((dim + 1) * dim).enumerate() {
                gradients(dim, &x, &self.shape.eval(nodes[c]).1, &mut g);
                let mut grad = [[0.0; 3]; MAX];
                for (g, y) in g.iter().zip(&y) {
                    for i in 0..m {
                        (0..dim).for_each(|j| grad[i][j] += g[j] * y[i]);
                    }
                }
                add_flux(fluxes, 1.0, &now[c], &grad);
            }
        }
        (out.field_writes).push(("viscous_flux".into(), fluxes));
        (out.field_writes).push(("shear_rate".into(), vec![mean_rate]));
        (out.field_writes).push(("apparent_viscosity".into(), vec![mean_viscosity]));
    }
}

/// Linear functions of the natural coordinates whose gradients make up the [`metric`], each
/// with a factor for those that do not go from -1 to 1 or have nodes between. Triangles and
/// tetrahedra have all barycentric coordinates, so that all corners are equal.
fn metric_functions(shape: Shape) -> Vec<([f64; 3], f64)> {
    let (x, y, z) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    let mut f = if shape.is_wedge() {
        vec![(x, 2.0), (y, 2.0), ([1.0, 1.0, 0.0], 2.0), (z, 1.0)]
    } else if shape.is_pyramid() {
        vec![(x, 1.0), (y, 1.0), (z, 4.0)]
    } else {
        let mut all = [x, y, z][..shape.dim()].to_vec();
        if shape.is_simplex() {
            all.push([0, 1, 2].map(|i| if i < shape.dim() { 1.0 } else { 0.0 }));
        }
        let factor = if shape.is_simplex() { 2.0 } else { 1.0 };
        all.into_iter().map(|c| (c, factor)).collect()
    };
    // (number of intervals between the nodes of an edge)^2
    let order = match shape {
        Shape::T15 => 16.0,
        s if s.is_quadratic() => 4.0,
        _ => 1.0,
    };
    f.iter_mut().for_each(|f| f.1 *= order);
    f
}

/// WGSL twin of [`metric`], from the gradients of the natural coordinates in the columns.
fn metric_wgsl(shape: Shape) -> String {
    let sum: String = (metric_functions(shape).iter())
        .map(|([x, y, z], factor)| {
            format!(
                "    g = jit * vec3<real>({x:?}, {y:?}, {z:?});\n    \
                 m += mat3x3<real>(g * g.x, g * g.y, g * g.z) * real({factor:?});\n"
            )
        })
        .collect();
    format!(
        "fn flow_metric(jit: mat3x3<real>) -> mat3x3<real> {{\n    \
         var m = mat3x3<real>();\n    var g: vec3<real>;\n{sum}    return m;\n}}"
    )
}

/// `sum_k factor_k df_k/dx_i df_k/dx_j` over the [functions](metric_functions) of the natural
/// coordinates: nodes are about `2 / sqrt(metric)` apart.
fn metric(shape: Shape, x: &[[f64; 3]], dn: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let dim = shape.dim();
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
    for (c, factor) in metric_functions(shape) {
        let r = [0, 1, 2].map(|i| (0..dim).map(|k| c[k] * inverse[k][i]).sum::<f64>());
        for i in 0..dim {
            (0..dim).for_each(|l| m[i][l] += factor * r[i] * r[l]);
        }
    }
    m
}

/// Plugin providing one [`Flow`] element.
pub struct FlowPlugin(Arc<Flow>);

impl FlowPlugin {
    /// See [`Flow::new`].
    pub fn new(shape: Shape, law: impl ViscosityLaw + 'static) -> Self {
        Self(Arc::new(Flow::new(shape, law)))
    }
    /// See [`Flow::from_box`].
    pub fn from_box(shape: Shape, law: Box<dyn ViscosityLaw>) -> Self {
        Self(Arc::new(Flow::from_box(shape, law)))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangles_and_tetrahedra_are_integrated_exactly() {
        let factorial = |n: i32| (1..=n).map(f64::from).product::<f64>();
        for (shape, order) in [
            (Shape::T3, 2),
            (Shape::T6, 5),
            (Shape::T15, 8),
            (Shape::T4, 2),
            (Shape::T10, 5),
        ] {
            for i in 0..=order {
                for j in 0..=order - i {
                    for k in 0..=if shape.dim() == 3 { order - i - j } else { 0 } {
                        let q: f64 = (shape.mass_quadrature().iter())
                            .map(|(x, w)| w * x[0].powi(i) * x[1].powi(j) * x[2].powi(k))
                            .sum();
                        let exact = factorial(i) * factorial(j) * factorial(k)
                            / factorial(i + j + k + shape.dim() as i32);
                        assert!(
                            (q - exact).abs() < 1e-14,
                            "{shape:?} {i}{j}{k}: {q} {exact}"
                        );
                    }
                }
            }
        }
    }

    /// Divergence theorem: the pressure force on the whole surface is the integral of
    /// the pressure gradient. One face alone has its own area.
    #[test]
    fn pressure_force_is_exact_on_every_face() {
        for shape in Shape::ALL {
            let dim = shape.dim();
            let (mut x, conn) = crate::mesh_gen::box_mesh(shape, [2; 3], [1.0, 2.0, 3.0]);
            let slope = [0.7, -0.4, 0.3];
            for x in x.chunks_mut(dim) {
                x[0] += 0.2 * x[1]; // sheared
            }
            let mut data = GlobalData::new(dim, dim + 2, x.clone()).unwrap();
            data.add_block("m", shape.num_nodes(), &conn, &[]).unwrap();
            let y = data.field_mut(names::DISPLACEMENT).unwrap();
            for (n, x) in x.chunks(dim).enumerate() {
                y.entity_mut(n)[0] = 5.0 + x.iter().zip(slope).map(|(x, s)| x * s).sum::<f64>();
            }
            let total = |on: &dyn Fn(&[f64]) -> bool| {
                let selected: Vec<bool> = x.chunks(dim).map(on).collect();
                let forces = (0..data.num_elements()).map(|e| pressure_force(&data, e, &selected));
                forces.fold([0.0; 3], |a, b| [0, 1, 2].map(|i| a[i] + b[i]))
            };
            let volume = if dim == 2 { 2.0 } else { 6.0 };
            let all = total(&|_| true);
            for i in 0..dim {
                assert!(
                    (all[i] - slope[i] * volume).abs() < 1e-12,
                    "{shape:?} {all:?}"
                );
            }
            let bottom = total(&|x| x[1] == 0.0);
            let depth = if dim == 2 { 1.0 } else { 3.0 };
            let mean = 5.0 + 0.5 * slope[0] + if dim == 2 { 0.0 } else { 1.5 * slope[2] };
            assert!(
                (bottom[1] + mean * depth).abs() < 1e-12,
                "{shape:?} {bottom:?}"
            );
            assert!(bottom[0].abs() < 1e-12 && bottom[2].abs() < 1e-12);
        }
    }
}
