//! Solid elements of any [`Shape`] with any [`Kinematics`]
//! and [`ConstitutiveLaw`]: T3, T6, T15, Q4, Q8, Q9 (plane strain, plane stress or
//! axisymmetric), T4, T10, H8, H20, H27, W6, W15, P5, P13, with full integration, reduced
//! integration (Q8, Q9, T10, H8, H20, H27; [`Solid::reduced`]), incompatible
//! modes (Q4, H8; [`Solid::incompatible`]), mean dilatation, which is B-bar and F-bar
//! (Q4, H8; [`Solid::mean_dilatation`]), or modified for contact and plastic flow
//! (T6, T10; [`Solid::modified`]).
//!
//! Node order and quadrature are described in [`shape`](super::shape). For a
//! law named `foo` the kernel is `h20_foo` in small strain, and
//! `h20_<kinematics>_foo` when built with [`Solid::with_kinematics`]; likewise
//! for the other shapes. The start of the name changes with the options:
//!
//! | | |
//! |---|---|
//! | reduced integration | `q8r_foo` |
//! | incompatible modes | `q4i_foo` |
//! | mean dilatation | `q4b_foo`, `h8b_foo` |
//! | modified | `t6m_foo`, `t10m_foo` |
//! | plane stress | `q8_ps_foo`, `q8r_ps_foo` |
//! | axisymmetric | `q8_ax_foo`, `q8r_ax_foo` |
//!
//! Reads:  `coords`, `displacement`, the fields of the law and the kinematics,
//!         `h20_foo_state_old`, `thickness` (elem, plane strain and plane
//!         stress only, default 1)
//! Writes: `R += f_int`, `K += k_e`, `stress` (elem, Voigt xx yy zz xy yz xz,
//!         volume average; the measure the law returns), `h20_foo_state`, and the
//!         averages of history variables that the law asks for
//!         ([`ConstitutiveLaw::averages`])
//!
//! The two state fields (elem, integration point major, the kinematics' history
//! before the law's) exist only if either has history. The block then also
//! needs the kernel `h20_foo_commit`, which copies `state` to `state_old` in
//! the [`COMMIT_STATE`] stage.
//!
//! # Two dimensions
//!
//! The 2-D shapes are for models with two coordinates and two displacements
//! per node. They pass the law a three-dimensional strain, so every law works
//! unchanged, and `stress` includes the out-of-plane `zz`. They differ in the
//! out-of-plane displacement gradient `h_zz`, see [`StressState`]:
//!
//! * **Plane strain** (default): zero.
//! * **Plane stress** ([`Solid::plane_stress`]): whatever makes `stress_zz`
//!   vanish. It is found at every integration point by a local Newton
//!   iteration, and the law's tangent is condensed. In finite strain the
//!   thickness changes with it; the field `thickness` is the undeformed one.
//!   The law must not couple the plane to out-of-plane shear.
//! * **Axisymmetric** ([`Solid::axisymmetric`]): `x` is the radius, `y` the axis
//!   of revolution, and `h_zz = u_x / x` the hoop strain. Integrals extend over
//!   the whole circumference, so nodal forces are totals for the ring. All
//!   radii must be positive or zero. Nodes on the axis need `u_x = 0`.
//!
//! # Further dofs
//!
//! A node may have more dofs than displacements, which come first. The element leaves
//! the others alone; they belong to another kernel on the same block, such as
//! [`PoreWater`](super::PoreWater).
//!
//! With a nonlocal law, see [`nonlocal`](super::implicit_gradient), the element itself has one more dof
//! at its corners.
//!
//! # Incompatible modes
//!
//! Q4 and H8 are too stiff in bending, because their edges stay straight, and
//! lock near incompressibility. [`Solid::incompatible`] adds the displacement
//! gradient
//!
//! ```text
//! H+ = sum_m xi_m (j0 / j) a_m (x) grad0(xi_m)
//! ```
//!
//! of modes `xi_m^2` that are zero at the nodes (Wilson; Taylor, Beresford and
//! Wilson, IJNME 10, 1976), with the Jacobian taken at the centre, index 0, so
//! that the patch test is passed. It is the enhanced strain element of Simo
//! and Rifai (IJNME 29, 1990). In finite strain `H+` is added to the
//! displacement gradient (Simo and Armero, IJNME 33, 1992).
//! Axisymmetric elements use `j r` for `j` and have a fifth mode,
//! `xi eta` in the hoop strain, without which they would lock.
//!
//! The amplitudes `a_m` belong to one element. They are found by a local Newton
//! iteration, always from zero, and condensed: nothing is stored, and `R` and
//! `K` depend on the nodal displacement only. In strong compression elements of
//! this kind can develop hourglass patterns that are not physical.
//!
//! # Mean dilatation: B-bar and F-bar
//!
//! Q4 and H8 lock near incompressibility and in plastic flow, because each of their points
//! asks for a volume change of its own. [`Solid::mean_dilatation`] gives all points the
//! average volume change of the element, and leaves the rest of the strain as it is:
//!
//! ```text
//! small strain    eps_bar = eps + 1/3 (mean(div u) - div u) I         B-bar
//! finite strain   F_bar   = (J_mean / J)^(1/3) F,  J_mean = v / V     F-bar
//! ```
//!
//! with the undeformed and deformed volumes `V` and `v`. The first is the B-bar method of
//! Hughes (IJNME 15, 1980), the second its extension to finite strain. Kinematics and law are
//! evaluated with `eps_bar` or `F_bar`, so any of them can be used.
//!
//! The forces follow from the energy `integral(W(F_bar)) dV`. So `K` is symmetric if that of
//! the law is, distorted meshes pass the patch test, and F-bar becomes B-bar for small
//! strain. The F-bar element of de Souza Neto et al. (IJSS 33, 1996) is not the same: it
//! takes `J` at the centre and leaves the forces as they are, which makes `K` unsymmetric.
//!
//! In plane strain `eps_bar_zz` is not zero at a point, but its average is. Plane stress does
//! not lock and is not supported. Thin elements stay too stiff in bending (shear locking);
//! that is what incompatible modes are for. The pressure can alternate between
//! neighbouring elements, as with every element of constant pressure.
//!
//! The equations: with `t = 1/3 ln(J_mean / J)`, so that `F_bar = exp(t) F`, the element makes
//! the energy `sum_q dV W(F_bar)` stationary. With the spatial gradients `z_a = F^-T G_a`,
//! their average `m_a = sum_q J dV z_a / v`, and `y_a = (m_a - z_a) / 3`, the variations are
//!
//! ```text
//! dt         = sum_a y_a . du_a
//! dF_bar     = exp(t) (dF + dt F)
//! d strain   = B(g_a) A^T du_a + D dt      g_a = exp(t) P G_a,  D = sym(A^T F_bar P^T)
//! ```
//!
//! where `P`, `A` and `vol` are those of the [kinematics](crate::kinematics) at `F_bar`. `D` is
//! the unit tensor for spatial kinematics and `F_bar^T F_bar` for the total Lagrangian one.
//! With `w = vol dV`, `f_a = w A sigma g_a` and `p = w sigma : D`
//!
//! ```text
//! R_a  = sum_q f_a + p y_a
//! K_ab = sum_q w (d strain_a)^T C (d strain_b) + (g_a . w sigma g_b) I
//!              + 2 y_a f_b^T + 2 f_a y_b^T + 2 p y_a y_b^T + p d2t_ab
//! ```
//!
//! `d2t` is the second variation of `t`. It contains an average over the element, so its
//! sum over the points needs `sum_q p` first. In small strain `F_bar` becomes
//! `grad u + 1/3 (mean(div u) - div u) I` and only `C` is left in `K`: this is B-bar.
//!
//! An axisymmetric element has the further gradient `h_zz = sum_a n_a u_a[0]`, which adds
//! `n_a / F_zz` to the first component of `z_a`.
//!
//! # Modified triangle and tetrahedron
//!
//! A uniform pressure on a side of a T10 gives no force at its corners, and on a T6 four times as
//! much in the middle as at the ends. Contact needs forces that are positive and alike.
//! [`Solid::modified`] makes the element of linear ones, four triangles or twelve tetrahedra
//! that meet in a further node at the centre, the mean of the six midside nodes. The shape
//! functions `N_a` are thus linear between neighbouring nodes, on the sides too, and all their
//! integrals are positive: of pressure, weight and mass. The parts alone would lock, so
//! the points of the full element get averages of the gradients,
//!
//! ```text
//! G_a(q) = integral(l_q grad N_a) dV / w_q,   w_q = integral(l_q) dV
//! ```
//!
//! with the linear functions `l_q` that are one at point `q` and zero at the others.
//! `sum_q w_q G_a(q)` is the integral of `grad N_a`, and `G` is exact for linear displacements,
//! so the patch test is passed. Axisymmetric elements have the radius in the integrals, and
//! their hoop strain uses `integral(l_q N_a / r) dV / w_q`.
//!
//! This follows the composite elements of Guo, Ortiz, Belytschko and Repetto (IJNME 47, 2000)
//! and Thoutireddy et al. (IJNME 53, 2002). It serves the purpose of `CPE6M` and `C3D10M` in
//! Abaqus, whose formulation is not published in full: it is **not the same element**.
//!
//! * **T6** is the ordinary one with other midside nodes, if its edges are straight and it is
//!   not axisymmetric: what these move away from the line between the corners is 4/3 of what it
//!   is in the ordinary element. The corners and the stress are the same under
//!   a uniform pressure. So it bends as well, and it has no spurious modes.
//! * **T10** also gets the [mean dilatation](#mean-dilatation-b-bar-and-f-bar), without which it
//!   locks near incompressibility. Three modes of a single element then have no energy, in
//!   which the volume changes linearly and nothing else does. The hourglass stiffness below holds them, where `D_a` is the
//!   part of `grad N_a` that `G` misses and `c` = 0.01. It stays elastic, so in large plastic
//!   strain it makes the element a little too stiff.
//! * **Bending:** a single T10 through the thickness is too soft, by about 40 %, two by 3 %.
//! * Curved sides are replaced by straight lines between the nodes, so a round body loses volume.
//! * [`PoreWater`](super::PoreWater) and nonlocal laws are for the ordinary elements.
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
//! **H8 is different:** it becomes the uniform strain element of Flanagan and
//! Belytschko (IJNME 17, 1981). Its one point sees the volume average `G_a` of
//! the gradients. It is cheap and does not lock. The 12 modes without strain are
//! held by
//!
//! ```text
//! K_ab = c mu V (sum_c G_c . G_c) (gamma_a . gamma_b) I
//! gamma_a = h_a - sum_c h_c (x_c . G_a),   h_a = (s2 s3, s3 s1, s1 s2, s1 s2 s3)
//! ```
//!
//! with the corner signs `s` of node `a` and the volume `V`. `gamma` is
//! orthogonal to every linear displacement field, so this term too vanishes for
//! homogeneous deformation and is invariant under rigid rotation. Use at least
//! four elements through a thickness that bends.
//!
//! **T10 is different:** with one point, everything beyond constant strain is
//! carried by this term, so its bending stiffness is set by `c`. It converges,
//! but needs at least two elements through a thickness that bends; the full
//! T10 is better in nearly every case.
//!
//! # Tables
//!
//! The shape function derivatives and weights at the integration points are
//! global fields, `h20_dshape` and `h20_weight`, and for axisymmetric elements
//! also the shape functions, `q8_shape`. They are filled when the kernel is set
//! up. The shader reads them, so [`Shape`] is their only definition.

use super::common::{dot, mat_vec};
use super::implicit_gradient;
use super::shape::{CompositePoint, Shape, gradients, radius};
use crate::constitutive::{
    COMMIT_STATE, ConstitutiveLaw, MaterialPoint, NONLOCAL_SUFFIX, NonlocalPoint, point_wgsl,
};
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput, HostPoints, HostWrites, Stage};
use crate::kinematics::{IDENTITY, KinematicPoint, Kinematics, SmallStrain, kinematic_point_wgsl};
use crate::materials::LinearElastic;
use crate::plugin::Plugin;
use crate::tensor::{cofactor, mat3, mul, transpose, voigt_strain};
use rayon::prelude::*;
use std::borrow::Cow;
use std::f64::consts::TAU;
use std::ops::Range;
use std::sync::Arc;

/// Equation of the nonlocal variable and its coupling, at the integration point `q`; WGSL twin
/// of [`Nonlocal::add_point`].
const NONLOCAL_WGSL: &str = r#"
                {
                    let nl = mp.nl;
                    let sv = mat3x3<real>(
                        vec3<real>(nl.stress[0], nl.stress[3], nl.stress[5]),
                        vec3<real>(nl.stress[3], nl.stress[1], nl.stress[4]),
                        vec3<real>(nl.stress[5], nl.stress[4], nl.stress[2]));
                    let qs = mat3x3<real>(
                        vec3<real>(nl.source_strain[0], nl.source_strain[3], nl.source_strain[5]),
                        vec3<real>(nl.source_strain[3], nl.source_strain[1], nl.source_strain[4]),
                        vec3<real>(nl.source_strain[5], nl.source_strain[4], nl.source_strain[2]));
                    let ap = kp.disp_map[2][2] * kp.grad_map[2][2];
                    let m = dvol * nl.scale;
                    let l2 = nonlocal_length_get(e, 0u) * nonlocal_length_get(e, 0u);
                    var h: array<vec3<real>, NC>;       // gradients in the undeformed body
                    var grad = vec3<real>(0.0);
                    for (var a = 0u; a < NC; a++) {
                        h[a] = jit * solid_dcorner(q, a);
                        grad += h[a] * displacement_get(node_of(e, a), DIM);
                    }
                    for (var a = 0u; a < NC; a++) {
                        let n = solid_corner(q, a);
                        let row = NDOF_PER_NODE * a + DIM;
                        add_r(e, row, m * (n * (nl.value - nl.source) + l2 * dot(h[a], grad)));
                        for (var b = 0u; b < NC; b++) {
                            let k = n * solid_corner(q, b) * (1.0 - nl.source_value) + l2 * dot(h[a], h[b]);
                            add_k(e, row, NDOF_PER_NODE * b + DIM, m * k);
                        }
                    }
                    for (var b = 0u; b < NEN; b++) {
                        let gb = gmap[q] * solid_natural(q, b, &mean);
                        var ds = kp.disp_map * (sv * gb);
                        var df = kp.disp_map * (qs * gb);
                        if (AXISYMMETRIC) {
                            let hb = solid_shape(q, b) * rinv[q] * ap;
                            ds.x += hb * sv[2][2];
                            df.x += hb * qs[2][2];
                        }
                        for (var a = 0u; a < NC; a++) {
                            let n = solid_corner(q, a);
                            for (var i = 0u; i < DIM; i++) {
                                add_k(e, NDOF_PER_NODE * b + i, NDOF_PER_NODE * a + DIM, w * n * ds[i]);
                                add_k(e, NDOF_PER_NODE * a + DIM, NDOF_PER_NODE * b + i, -m * n * df[i]);
                            }
                        }
                    }
                }
"#;
/// The shape functions of the nonlocal variable and its value.
const CORNER_WGSL: &str = "
fn solid_corner(q: u32, a: u32) -> real { return SHAPE_corner_get(0u, q * NC + a); }
fn solid_dcorner(q: u32, a: u32) -> vec3<real> {
    var d = vec3<real>(0.0);
    for (var c = 0u; c < DIM; c++) { d[c] = SHAPE_dcorner_get(0u, (q * NC + a) * DIM + c); }
    return d;
}
fn solid_nonlocal(e: u32, q: u32) -> real {
    var v = real(0.0);
    for (var a = 0u; a < NC; a++) { v += solid_corner(q, a) * displacement_get(node_of(e, a), DIM); }
    return v;
}
";

/// Of every solid element but the modified ones.
const DSHAPE_WGSL: &str = "
fn solid_weight(q: u32) -> real { return SHAPE_weight_get(0u, q); }
fn solid_prepare(x: ptr<function, array<vec3<real>, NEN>>) {}
// derivatives of shape function a in natural coordinates at integration point q
fn solid_dshape(q: u32, a: u32) -> vec3<real> {
    let i = (q * NEN + a) * DIM;
    var d = vec3<real>(0.0);
    for (var c = 0u; c < DIM; c++) { d[c] = SHAPE_dshape_get(0u, i + c); }
    return d;
}
";

/// Stands in for [`DSHAPE_WGSL`] in modified elements, WGSL twin of [`Composite::points`].
const COMPOSITE_WGSL: &str = "
var<private> solid_cw: array<real, NQP>;
var<private> solid_cn: array<real, NQP * NEN>;
var<private> solid_cg: array<vec3<real>, NQP * NEN>;
fn solid_weight(q: u32) -> real { return solid_cw[q]; }
fn solid_dshape(q: u32, a: u32) -> vec3<real> { return solid_cg[q * NEN + a]; }
fn solid_prepare(x: ptr<function, array<vec3<real>, NEN>>) {
    for (var q = 0u; q < NQP; q++) {
        solid_cw[q] = 0.0;
        for (var a = 0u; a < NEN; a++) {
            solid_cn[q * NEN + a] = 0.0;
            solid_cg[q * NEN + a] = vec3<real>(0.0);
        }
    }
    for (var p = 0u; p < NFULL; p++) {
        var dn: array<vec3<real>, NEN>;
        var c0 = vec3<real>(0.0);   // columns of J
        var c1 = vec3<real>(0.0);
        var c2 = vec3<real>(0.0);
        if (DIM == 2u) { c2.z = 1.0; }
        var r = real(0.0);
        for (var a = 0u; a < NEN; a++) {
            for (var c = 0u; c < DIM; c++) { dn[a][c] = SHAPE_dshape_get(0u, (p * NEN + a) * DIM + c); }
            let d = dn[a];
            c0 += (*x)[a] * d.x;  c1 += (*x)[a] * d.y;  c2 += (*x)[a] * d.z;
            if (AXISYMMETRIC) { r += solid_shape_full(p, a) * (*x)[a].x; }
        }
        if (!AXISYMMETRIC) { r = 1.0; }
        let weight = SHAPE_weight_get(0u, p);
        let det = dot(c0, cross(c1, c2));
        let cof = mat3x3<real>(cross(c1, c2), cross(c2, c0), cross(c0, c1));
        for (var q = 0u; q < NQP; q++) {
            let l = weight * SHAPE_project_get(0u, p * NQP + q);
            solid_cw[q] += l * det * r;
            for (var a = 0u; a < NEN; a++) {
                solid_cn[q * NEN + a] += l * det * solid_shape_full(p, a);
                solid_cg[q * NEN + a] += (l * r) * (cof * dn[a]);
            }
        }
    }
    for (var q = 0u; q < NQP; q++) {
        for (var a = 0u; a < NEN; a++) {
            solid_cn[q * NEN + a] /= solid_cw[q];
            solid_cg[q * NEN + a] *= 1.0 / solid_cw[q];
        }
    }
}
";

// Gradients are not stored but recomputed as gmap[q] * dN_a, which keeps the
// function-local memory small: an H27 has 27 x 27 of them.
const HELPERS_WGSL: &str = r#"
// element dof of displacement i; a node may have more dofs than displacements
fn solid_dof(i: u32) -> u32 { return i / DIM * NDOF_PER_NODE + i % DIM; }

SOLID_HOURGLASS

// Solves for the unknowns of the first NA columns of m by elimination with
// pivoting; the other columns are right-hand sides and return the solutions.
fn solid_solve(m: ptr<function, array<array<real, NAUG>, NA1>>) {
    for (var s = 0u; s < NA; s++) {
        var p = s;
        for (var i = s + 1u; i < NA; i++) {
            if (abs((*m)[i][s]) > abs((*m)[p][s])) { p = i; }
        }
        let d = 1.0 / (*m)[p][s];
        for (var j = s; j < NAUG; j++) {
            let t = (*m)[p][j];
            (*m)[p][j] = (*m)[s][j];
            (*m)[s][j] = t * d;
        }
        for (var i = 0u; i < NA; i++) {
            let f = (*m)[i][s];
            if (i == s || f == 0.0) { continue; }
            for (var j = s; j < NAUG; j++) { (*m)[i][j] -= f * (*m)[s][j]; }
        }
    }
}

SOLID_MEAN

// what gmap[q] maps to the gradient of shape function a
fn solid_natural(q: u32, a: u32, mean: ptr<function, array<vec3<real>, NEN_MEAN>>) -> vec3<real> {
    if (MEAN) { return (*mean)[a % NEN_MEAN]; }
    return solid_dshape(q, a);
}
"#;

const WGSL: &str = r#"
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

    solid_prepare(&x);

    // one point with gradients averaged over the element, instead of J^{-T} dN
    var mean: array<vec3<real>, NEN_MEAN>;
    let vmean = solid_mean(&x, &mean);

    var gmap: array<mat3x3<real>, NQP>;      // g_a = gmap * dN_a: grad_map * J^{-T}
    var wsig: array<mat3x3<real>, NQP_GEO>;  // w * stress
    var amap: array<mat3x3<real>, NQP_DISP>; // disp_map
    var wc: array<array<real, 36>, NQP>;     // w * tangent
    var jred: array<mat3x3<real>, NQP_HG>;   // J^{-T}
    var khg: array<real, NEN2_HG>;           // hourglass stiffness of node pairs
    var fint: array<vec3<real>, NT>;
    var sig: array<real, 6>;                 // integral of the stress
    var avg: array<real, NAVG1>;             // integrals of history variables
    var volume = real(0.0);
    var rinv: array<real, NQP_AX>;           // 1 / radius
    var hoop: array<vec2<real>, NQP_AX>;     // d strain_zz / d h_zz, geometric stiffness

    // Incompatible modes: nodes NEN .. NT without a position. Their gradients
    // vary with the integration point, those of the others are gmap * dN_a.
    var alpha: array<vec3<real>, NIM1>;
    var ginc: array<array<vec3<real>, NIM1>, NQP_INC>;  // grad_map * gradient
    var gamp: array<real, NQP_INC>;                     // hoop part of the last mode
    var gxi: mat3x3<real>;                              // grad(xi_m) at the centre
    var det0 = real(0.0);                               // det J there, times the radius
    var r0 = real(1.0);
    if (INCOMPATIBLE) {
        // the average over the points is the value at the centre
        var c0 = vec3<real>(0.0);
        var c1 = vec3<real>(0.0);
        var c2 = vec3<real>(0.0);
        if (DIM == 2u) { c2.z = 1.0; }
        if (AXISYMMETRIC) { r0 = 0.0; }
        for (var q = 0u; q < NQP; q++) {
            for (var a = 0u; a < NEN; a++) {
                let d = solid_natural(q, a, &mean) * (1.0 / real(NQP));
                c0 += x[a] * d.x;  c1 += x[a] * d.y;  c2 += x[a] * d.z;
                if (AXISYMMETRIC) { r0 += x[a].x * solid_shape(q, a) / real(NQP); }
            }
        }
        det0 = dot(c0, cross(c1, c2));
        gxi = mat3x3<real>(cross(c1, c2), cross(c2, c0), cross(c0, c1)) * (1.0 / det0);
        det0 *= r0;
    }
    var aug: array<array<real, NAUG>, NA1>;  // [K_aa | K_au | R_a] of the amplitudes
    var kua: array<array<real, NA1>, ND_INC>;
    var last = real(0.0);
    // With incompatible modes: Newton iteration for the amplitudes, then one
    // more pass for the full stiffness. Otherwise a single pass.
    var done = !INCOMPATIBLE;
    for (var iter = 0u; ; iter++) {
        if (!done || !INCOMPATIBLE) {
            for (var q = 0u; q < NQP; q++) {
                var c0 = vec3<real>(0.0);   // columns of J
                var c1 = vec3<real>(0.0);
                var c2 = vec3<real>(0.0);
                if (DIM == 2u) { c2.z = 1.0; }
                var d0 = vec3<real>(0.0);   // columns of du/dxi
                var d1 = vec3<real>(0.0);
                var d2 = vec3<real>(0.0);
                for (var a = 0u; a < NEN; a++) {
                    let d = solid_natural(q, a, &mean);
                    c0 += x[a] * d.x;  c1 += x[a] * d.y;  c2 += x[a] * d.z;
                    d0 += u[a] * d.x;  d1 += u[a] * d.y;  d2 += u[a] * d.z;
                }
                let det = dot(c0, cross(c1, c2));
                let jit = mat3x3<real>(cross(c1, c2), cross(c2, c0), cross(c0, c1)) * (1.0 / det);
                var dvol = det * THICKNESS;
                if (MEAN) { dvol *= vmean; } else { dvol *= solid_weight(q); }
                var grad_u = mat3x3<real>(d0, d1, d2) * transpose(jit);
                if (AXISYMMETRIC) {
                    var r = real(0.0);
                    var ur = real(0.0);
                    for (var a = 0u; a < NEN; a++) {
                        r += solid_shape(q, a) * x[a].x;
                        ur += solid_shape(q, a) * u[a].x;
                    }
                    dvol *= TAU * r;
                    rinv[q] = 1.0 / r;
                    grad_u[2][2] = ur / r;
                }
                if (INCOMPATIBLE) {
                    var scale = det0 / det;
                    if (AXISYMMETRIC) { scale *= rinv[q]; }
                    for (var m = 0u; m < DIM; m++) {
                        let g = gxi[m] * (scale * solid_xi(q, m));
                        ginc[q][m] = g;
                        grad_u += mat3x3<real>(alpha[m] * g.x, alpha[m] * g.y, alpha[m] * g.z);
                    }
                    if (AXISYMMETRIC) {
                        gamp[q] = scale * solid_xi(q, 0u) * solid_xi(q, 1u) / r0;
                        ginc[q][NIM1 - 1u] = vec3<real>(0.0);
                        grad_u[2][2] += gamp[q] * alpha[NIM1 - 1u].x;
                    }
                }

                var kp = KinematicPoint();
                var mp = MaterialPoint();
                solid_point(e, q, grad_u, &kp, &mp);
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
                for (var a = 0u; a < NEN; a++) { fint[a] += fmap * solid_natural(q, a, &mean); }
                if (INCOMPATIBLE) {
                    for (var m = 0u; m < NIM; m++) {
                        var f = ws * ginc[q][m];
                        if (USE_GRAD_MAP) {
                            ginc[q][m] = kp.grad_map * ginc[q][m];
                            f = ws * ginc[q][m];
                        }
                        if (USE_DISP_MAP) { f = kp.disp_map * f; }
                        fint[NEN + m] += f;
                    }
                }
                if (AXISYMMETRIC) {
                    let p = kp.grad_map[2][2];
                    let ap = kp.disp_map[2][2] * p;
                    hoop[q] = vec2<real>(ap, p * p * ws[2][2]);
                    for (var a = 0u; a < NEN; a++) { fint[a].x += solid_shape(q, a) * rinv[q] * ap * ws[2][2]; }
                    if (INCOMPATIBLE) { fint[NT - 1u].x += gamp[q] * ap * ws[2][2]; }
                }
                for (var c = 0u; c < 6u; c++) { sig[c] += dvol * mp.stress[c]; }
SOLID_ADD_NONLOCALSOLID_ADD_AVERAGES                for (var c = 0u; c < 36u; c++) { wc[q][c] = w * mp.tangent[c]; }
                volume += dvol;
            }

        }

        if (USE_HOURGLASS) {
            solid_hourglass(e, &x, &jred, &mean, vmean, &khg);
            for (var a = 0u; a < NEN; a++) {
                for (var b = 0u; b < NEN; b++) { fint[a] += khg[NEN * a + b] * u[b]; }
            }
        }
        // K_ab = sum_q A B_a^T (w C) B_b A^T + (g_a . w sigma g_b) I; C may be unsymmetric
        var cb: array<array<vec3<real>, 6>, NQP>;   // w C B_b A^T
        var sg: array<vec3<real>, NQP_GEO>;         // w sigma g_b
        let first = select(NEN, 0u, done);
        for (var b = first; b < NT; b++) {
            for (var q = 0u; q < NQP; q++) {
                var gb: vec3<real>;
                if (b < NEN) { gb = gmap[q] * solid_natural(q, b, &mean); } else { gb = ginc[q % NQP_INC][(b - NEN) % NIM1]; }
                if (USE_GEOMETRIC) { sg[q] = wsig[q] * gb; }
                for (var i = 0u; i < 6u; i++) {
                    let r = 6u * i;
                    let n = vec3<real>(wc[q][r], wc[q][r + 1u], wc[q][r + 2u]);
                    let s = vec3<real>(wc[q][r + 3u], wc[q][r + 4u], wc[q][r + 5u]);
                    var row = n * gb + s.xxy * gb.yxy + s.zyz * gb.zzx;
                    if (USE_DISP_MAP) { row = amap[q] * row; }
                    if (AXISYMMETRIC) { row.x += wc[q][r + 2u] * hoop[q].x * solid_hoop(q, b, &rinv, &gamp); }
                    cb[q][i] = row;
                }
            }
            for (var a = first; a < NT; a++) {
                var k0 = vec3<real>(0.0);   // ki = row i of K_ab
                var k1 = vec3<real>(0.0);
                var k2 = vec3<real>(0.0);
                for (var q = 0u; q < NQP; q++) {
                    var ga: vec3<real>;
                    if (a < NEN) { ga = gmap[q] * solid_natural(q, a, &mean); } else { ga = ginc[q % NQP_INC][(a - NEN) % NIM1]; }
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
                    if (AXISYMMETRIC) {
                        let ha = solid_hoop(q, a, &rinv, &gamp);
                        k0 += (ha * hoop[q].x) * cb[q][2];
                        if (USE_GEOMETRIC) { k0.x += ha * solid_hoop(q, b, &rinv, &gamp) * hoop[q].y; }
                    }
                }
                if (USE_HOURGLASS) {
                    let s = khg[NEN * a + b];
                    k0.x += s;  k1.y += s;  k2.z += s;
                }
                if (INCOMPATIBLE && (a >= NEN || b >= NEN)) {
                    let k = array<vec3<real>, 3>(k0, k1, k2);
                    for (var i = 0u; i < DIM; i++) {
                        for (var j = 0u; j < DIM; j++) {
                            let row = DIM * a + i;
                            let col = DIM * b + j;
                            // the hoop mode has one component only
                            if (row >= ND + NA || col >= ND + NA) { continue; }
                            if (row < ND) {
                                kua[row % ND_INC][(col - ND) % NA1] = k[i][j];
                            } else {
                                aug[(row - ND) % NA1][select(col - ND, NA + col, col < ND) % NAUG] = k[i][j];
                            }
                        }
                    }
                    continue;
                }
                for (var k = 0u; k < DIM; k++) {
                    let row = NDOF_PER_NODE * a;
                    let col = NDOF_PER_NODE * b + k;
                    add_k(e, row,      col, k0[k]);
                    add_k(e, row + 1u, col, k1[k]);
                    if (DIM == 3u) { add_k(e, row + 2u, col, k2[k]); }
                }
            }
        }
        if (!INCOMPATIBLE) { break; }

        for (var i = 0u; i < NA; i++) { aug[i][NAUG - 1u] = fint[NEN + i / DIM][i % DIM]; }
        solid_solve(&aug);
        if (done) { break; }
        var size = real(0.0);
        for (var a = 0u; a < NEN; a++) {
            for (var i = 0u; i < DIM; i++) { size = max(size, abs(u[a][i] - u[0][i])); }
        }
        var step = real(0.0);
        var bad = false;
        for (var i = 0u; i < NA; i++) {
            let d = abs(aug[i][NAUG - 1u]);
            size = max(size, abs(alpha[(i / DIM) % NIM1][i % DIM]));
            step = max(step, d);
            bad = bad || !(d <= 1e30);
        }
        if (step <= 64.0 * REAL_EPSILON * size || (iter > 1u && step >= 0.5 * last && step <= 1e-3 * size)) {
            done = true;
        } else if (bad || iter + 1u == MAX_MODE_ITER) {   // no solution: not finite
            for (var a = 0u; a < NEN; a++) { fint[a] += vec3<real>(1.0 / max(-step, real(0.0))); }
            done = true;
        } else {
            for (var i = 0u; i < NA; i++) { alpha[(i / DIM) % NIM1][i % DIM] -= aug[i][NAUG - 1u]; }
            last = step;
            for (var a = 0u; a < NT; a++) { fint[a] = vec3<real>(0.0); }
            sig = array<real, 6>();
            avg = array<real, NAVG1>();
            volume = 0.0;
        }
    }

    if (INCOMPATIBLE) {   // K_uu - K_ua K_aa^-1 K_au, and R_u likewise
        for (var i = 0u; i < ND; i++) {
            for (var j = 0u; j < ND; j++) {
                var s = real(0.0);
                for (var m = 0u; m < NA; m++) { s += kua[i % ND_INC][m] * aug[m][(NA + j) % NAUG]; }
                add_k(e, solid_dof(i), solid_dof(j), -s);
            }
            for (var m = 0u; m < NA; m++) {
                fint[i / DIM][i % DIM] -= kua[i % ND_INC][m] * aug[m][NAUG - 1u];
            }
        }
    }
    for (var a = 0u; a < NEN; a++) {
        for (var i = 0u; i < DIM; i++) { add_r(e, NDOF_PER_NODE * a + i, fint[a][i]); }
    }
    for (var c = 0u; c < 6u; c++) { stress_set(e, c, sig[c] / volume); }
SOLID_STORE_AVERAGES}
"#;

// The part of grad N_a that interpolation from the reduced points misses, at the
// points of full integration: K_ab = c mu integral(D_a . D_b)
const HOURGLASS_WGSL: &str = r#"
fn solid_hourglass(e: u32, x: ptr<function, array<vec3<real>, NEN>>,
                   jred: ptr<function, array<mat3x3<real>, NQP_HG>>,
                   mean: ptr<function, array<vec3<real>, NEN_MEAN>>, vmean: real,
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
        var w = cmu * det * FULL_weight_get(0u, p) * THICKNESS;
        if (AXISYMMETRIC) {
            var r = real(0.0);
            for (var a = 0u; a < NEN; a++) { r += solid_shape_full(p, a) * (*x)[a].x; }
            w *= TAU * r;
        }
        for (var a = 0u; a < NEN; a++) {
            for (var b = 0u; b < NEN; b++) { (*khg)[NEN * a + b] += w * dot(dn[a], dn[b]); }
        }
    }
}
"#;
// Volume average of the gradients, and the volume. Their Jacobian is the unit
// matrix, so that the rest of the element needs no distinction.
const MEAN_WGSL: &str = "
fn solid_mean(x: ptr<function, array<vec3<real>, NEN>>,
              g: ptr<function, array<vec3<real>, NEN_MEAN>>) -> real {
    var volume = real(0.0);
    for (var p = 0u; p < NFULL; p++) {
        var c0 = vec3<real>(0.0);   // columns of J
        var c1 = vec3<real>(0.0);
        var c2 = vec3<real>(0.0);
        for (var a = 0u; a < NEN; a++) {
            let d = solid_dshape(p, a);
            c0 += (*x)[a] * d.x;  c1 += (*x)[a] * d.y;  c2 += (*x)[a] * d.z;
        }
        let w = FULL_weight_get(0u, p);
        let cof = mat3x3<real>(cross(c1, c2), cross(c2, c0), cross(c0, c1)) * w;
        for (var a = 0u; a < NEN; a++) { (*g)[a] += cof * solid_dshape(p, a); }
        volume += w * dot(c0, cross(c1, c2));
    }
    for (var a = 0u; a < NEN; a++) { (*g)[a] *= 1.0 / volume; }
    return volume;
}
";
const NO_MEAN_WGSL: &str = "
fn solid_mean(x: ptr<function, array<vec3<real>, NEN>>,
              g: ptr<function, array<vec3<real>, NEN_MEAN>>) -> real { return 1.0; }
";
/// Hourglass control of the H8 with averaged gradients (Flanagan, Belytschko).
const GAMMA_WGSL: &str = "
fn solid_hourglass(e: u32, x: ptr<function, array<vec3<real>, NEN>>,
                   jred: ptr<function, array<mat3x3<real>, NQP_HG>>,
                   mean: ptr<function, array<vec3<real>, NEN_MEAN>>, vmean: real,
                   khg: ptr<function, array<real, NEN2_HG>>) {
    var gamma: array<vec4<real>, NEN>;
    var hx0 = vec4<real>(0.0);   // hxi = sum_a h_a x_a[i]
    var hx1 = vec4<real>(0.0);
    var hx2 = vec4<real>(0.0);
    var gg = real(0.0);
    for (var a = 0u; a < NEN; a++) {
        let s = vec3<real>(
            select(real(-1.0), real(1.0), ((a + 1u) & 2u) != 0u),
            select(real(-1.0), real(1.0), (a & 2u) != 0u),
            select(real(-1.0), real(1.0), a >= 4u));
        gamma[a] = vec4<real>(s.y * s.z, s.z * s.x, s.x * s.y, s.x * s.y * s.z);
        hx0 += gamma[a] * (*x)[a].x;  hx1 += gamma[a] * (*x)[a].y;  hx2 += gamma[a] * (*x)[a].z;
        gg += dot((*mean)[a], (*mean)[a]);
    }
    for (var a = 0u; a < NEN; a++) {
        gamma[a] -= hx0 * (*mean)[a].x + hx1 * (*mean)[a].y + hx2 * (*mean)[a].z;
    }
    let k = HOURGLASS * solid_shear_modulus(e) * vmean * gg;
    for (var a = 0u; a < NEN; a++) {
        for (var b = 0u; b < NEN; b++) { (*khg)[NEN * a + b] = k * dot(gamma[a], gamma[b]); }
    }
}
";
// The two-point rule numbers its points with the first coordinate fastest.
const XI_WGSL: &str = "
// natural coordinate m of integration point q of a Q4 or H8
fn solid_xi(q: u32, m: u32) -> real {
    return select(real(-0.5773502691896258), real(0.5773502691896258), ((q >> m) & 1u) != 0u);
}
";
const HOOP_WGSL: &str = "
// d h_zz / d u_r of node or incompatible mode a, axisymmetric only
fn solid_hoop(q: u32, a: u32, rinv: ptr<function, array<real, NQP_AX>>,
              gamp: ptr<function, array<real, NQP_INC>>) -> real {
    if (a < NEN) { return solid_shape(q, a) * (*rinv)[q % NQP_AX]; }
    if (a + 1u == NT) { return (*gamp)[q % NQP_INC]; }
    return 0.0;
}
";
/// Stands in for [`HOURGLASS_WGSL`] when there is no hourglass control.
const NO_HOURGLASS_WGSL: &str = "
fn solid_hourglass(e: u32, x: ptr<function, array<vec3<real>, NEN>>,
                   jred: ptr<function, array<mat3x3<real>, NQP_HG>>,
                   mean: ptr<function, array<vec3<real>, NEN_MEAN>>, vmean: real,
                   khg: ptr<function, array<real, NEN2_HG>>) {}
";

/// Where [`MEAN_DILATATION_WGSL`] goes on with the integration points.
const MEAN_DILATATION_POINTS: &str = "    var wsig: array<mat3x3<real>, NQP>;     // w * stress";
const MEAN_DILATATION_HELPERS_WGSL: &str = r#"
SOLID_HOURGLASS
// c with (1 + c)^3 = 1 + s
fn solid_cbrt_minus_one(s: real) -> real {
    var c = s / 3.0;
    for (var i = 0u; i < MAX_ROOT_ITER; i++) {
        let d = (((c + 3.0) * c + 3.0) * c - s) / (3.0 * (1.0 + c) * (1.0 + c));
        c -= d;
        if (abs(d) <= REAL_EPSILON * abs(c)) { break; }
    }
    return c;
}
"#;

/// The whole element with mean dilatation, WGSL twin of [`Solid::add_mean_dilatation`].
const MEAN_DILATATION_WGSL: &str = r#"
fn element_kernel(e: u32) {
    let I3 = mat3x3<real>(vec3<real>(1.0, 0.0, 0.0), vec3<real>(0.0, 1.0, 0.0), vec3<real>(0.0, 0.0, 1.0));
    var x: array<vec3<real>, NEN>;
    var u: array<vec3<real>, NEN>;
    for (var a = 0u; a < NEN; a++) {
        let n = node_of(e, a);
        for (var c = 0u; c < DIM; c++) {
            x[a][c] = coords_get(n, c);
            u[a][c] = displacement_get(n, c);
        }
    }

    solid_prepare(&x);

    var grad: array<mat3x3<real>, NQP>;     // du/dX
    var gmap: array<mat3x3<real>, NQP>;     // J^{-T}, then g_a = gmap * dN_a
    var zmap: array<mat3x3<real>, NQP>;     // z_a = zmap * dN_a, without the hoop part
    var rinv: array<real, NQP>;             // 1 / radius
    var hz: array<real, NQP>;               // hoop part of z_a over N_a
    var vol: array<real, NQP>;
    var dil: array<real, NQP>;              // div u or J - 1
    var volume = real(0.0);
    var mean = real(0.0);
    var inverted = false;
    for (var q = 0u; q < NQP; q++) {
        var c0 = vec3<real>(0.0);   // columns of J
        var c1 = vec3<real>(0.0);
        var c2 = vec3<real>(0.0);
        if (DIM == 2u) { c2.z = 1.0; }
        var d0 = vec3<real>(0.0);   // columns of du/dxi
        var d1 = vec3<real>(0.0);
        var d2 = vec3<real>(0.0);
        var r = real(0.0);
        var ur = real(0.0);
        for (var a = 0u; a < NEN; a++) {
            let d = solid_dshape(q, a);
            c0 += x[a] * d.x;  c1 += x[a] * d.y;  c2 += x[a] * d.z;
            d0 += u[a] * d.x;  d1 += u[a] * d.y;  d2 += u[a] * d.z;
            if (AXISYMMETRIC) { r += solid_shape(q, a) * x[a].x;  ur += solid_shape(q, a) * u[a].x; }
        }
        let det = dot(c0, cross(c1, c2));
        let jit = mat3x3<real>(cross(c1, c2), cross(c2, c0), cross(c0, c1)) * (1.0 / det);
        vol[q] = det * solid_weight(q) * THICKNESS;
        var h = mat3x3<real>(d0, d1, d2) * transpose(jit);
        if (AXISYMMETRIC) {
            vol[q] *= TAU * r;
            rinv[q] = 1.0 / r;
            h[2][2] = ur / r;
        }
        grad[q] = h;
        gmap[q] = jit;
        zmap[q] = jit;
        hz[q] = rinv[q];
        dil[q] = h[0][0] + h[1][1] + h[2][2];
        if (USE_GEOMETRIC) {
            // J - 1 = tr h + tr cof h + det h, without cancellation
            let cof = mat3x3<real>(cross(h[1], h[2]), cross(h[2], h[0]), cross(h[0], h[1]));
            dil[q] += cof[0][0] + cof[1][1] + cof[2][2] + dot(h[0], cof[0]);
            let f = I3 + h;
            let fit = mat3x3<real>(cross(f[1], f[2]), cross(f[2], f[0]), cross(f[0], f[1])) * (1.0 / (1.0 + dil[q]));
            zmap[q] = fit * jit;
            hz[q] = rinv[q] / f[2][2];
            if (!(dil[q] > -1.0)) { inverted = true; }
        }
        volume += vol[q];
        mean += vol[q] * dil[q];
    }
    mean *= 1.0 / volume;

    // average of the spatial gradients over the deformed element
    var share: array<real, NQP>;
    var m: array<vec3<real>, NEN>;
    for (var q = 0u; q < NQP; q++) {
        share[q] = vol[q] / volume;
        if (USE_GEOMETRIC) { share[q] *= (1.0 + dil[q]) / (1.0 + mean); }
        for (var a = 0u; a < NEN; a++) {
            m[a] += share[q] * (zmap[q] * solid_dshape(q, a));
            if (AXISYMMETRIC) { m[a].x += share[q] * hz[q] * solid_shape(q, a); }
        }
    }

    var wsig: array<mat3x3<real>, NQP>;     // w * stress
    var amap: array<mat3x3<real>, NQP>;     // disp_map
    var wc: array<array<real, 36>, NQP>;    // w * tangent
    var hoop: array<real, NQP>;             // hoop part of g_a over N_a
    var dt: array<array<real, 6>, NQP>;     // d strain / dt
    var pres: array<real, NQP>;             // w stress : (d strain / dt)
    var total = real(0.0);
    var fint: array<vec3<real>, NEN>;
    var sig: array<real, 6>;                // integral of the stress
    var avg: array<real, NAVG1>;            // integrals of history variables
    for (var q = 0u; q < NQP; q++) {
        let dvol = vol[q];
        var c = (mean - dil[q]) / 3.0;
        var h = grad[q];
        if (USE_GEOMETRIC) {
            c = solid_cbrt_minus_one((mean - dil[q]) / (1.0 + dil[q]));
            h += c * h;
            gmap[q] = gmap[q] * (1.0 + c);
            rinv[q] *= 1.0 + c;
        }
        h += c * I3;

        var kp = KinematicPoint();
        var mp = MaterialPoint();
        solid_point(e, q, h, &kp, &mp);
        solid_store_state(e, q, &kp, &mp);
        let w = dvol * kp.vol;
        wsig[q] = mat3x3<real>(
            vec3<real>(mp.stress[0], mp.stress[3], mp.stress[5]),
            vec3<real>(mp.stress[3], mp.stress[1], mp.stress[4]),
            vec3<real>(mp.stress[5], mp.stress[4], mp.stress[2])) * w;
        gmap[q] = kp.grad_map * gmap[q];
        hoop[q] = rinv[q] * kp.grad_map[2][2];
        amap[q] = kp.disp_map;
        var d = I3;
        if (USE_GEOMETRIC) { d = transpose(kp.disp_map) * (I3 + h) * transpose(kp.grad_map); }
        dt[q] = array<real, 6>(d[0][0], d[1][1], d[2][2],
            d[1][0] + d[0][1], d[2][1] + d[1][2], d[2][0] + d[0][2]);
        for (var i = 0u; i < 6u; i++) {
            pres[q] += w * mp.stress[i] * dt[q][i];
            sig[i] += dvol * mp.stress[i];
        }
        total += pres[q] / 3.0;
        for (var i = 0u; i < 36u; i++) { wc[q][i] = w * mp.tangent[i]; }
SOLID_ADD_AVERAGES    }

    var khg: array<real, NEN2_HG>;           // hourglass stiffness of node pairs
    if (USE_HOURGLASS) {
        var unit: array<mat3x3<real>, NQP_HG>;   // the gradients are those in space already
        for (var q = 0u; q < NQP_HG; q++) { unit[q] = I3; }
        var none: array<vec3<real>, NEN_MEAN>;
        solid_hourglass(e, &x, &unit, &none, 1.0, &khg);
        for (var a = 0u; a < NEN; a++) {
            for (var b = 0u; b < NEN; b++) { fint[a] += khg[(NEN * a + b) % NEN2_HG] * u[b]; }
        }
    }

    // K_ab, whose terms are explained in the module docs of solid.rs; C may be unsymmetric
    var cb: array<array<vec3<real>, 6>, NQP>;  // w C d strain_b
    var cd: array<vec3<real>, NQP>;            // what y_a multiplies
    var fb: array<vec3<real>, NQP>;            // force of the point on node b
    var yb: array<vec3<real>, NQP>;
    var sg: array<vec3<real>, NQP>;            // w stress g_b
    for (var b = 0u; b < NEN; b++) {
        for (var q = 0u; q < NQP; q++) {
            let dn = solid_dshape(q, b);
            let gb = gmap[q] * dn;
            var z = zmap[q] * dn;
            sg[q] = wsig[q] * gb;
            var f = amap[q] * sg[q];
            var hb = real(0.0);
            if (AXISYMMETRIC) {
                z.x += hz[q] * solid_shape(q, b);
                hb = amap[q][2][2] * hoop[q] * solid_shape(q, b);
                f.x += hb * wsig[q][2][2];
            }
            let y = (m[b] - z) * (real(1.0) / 3.0);
            yb[q] = y;
            fb[q] = f;
            fint[b] += f + pres[q] * y;
            var sum = vec3<real>(0.0);
            for (var i = 0u; i < 6u; i++) {
                let r = 6u * i;
                let n = vec3<real>(wc[q][r], wc[q][r + 1u], wc[q][r + 2u]);
                let s = vec3<real>(wc[q][r + 3u], wc[q][r + 4u], wc[q][r + 5u]);
                var row = amap[q] * (n * gb + s.xxy * gb.yxy + s.zyz * gb.zzx);
                row.x += n.z * hb;
                let t = n.x * dt[q][0] + n.y * dt[q][1] + n.z * dt[q][2]
                      + s.x * dt[q][3] + s.y * dt[q][4] + s.z * dt[q][5];
                row += t * y;
                cb[q][i] = row;
                sum += dt[q][i] * row;
            }
            if (USE_GEOMETRIC) { sum += 2.0 * f + (2.0 * pres[q]) * y; }
            cd[q] = sum;
        }
        for (var a = 0u; a < NEN; a++) {
            var k0 = vec3<real>(0.0);   // ki = row i of K_ab
            var k1 = vec3<real>(0.0);
            var k2 = vec3<real>(0.0);
            for (var q = 0u; q < NQP; q++) {
                let dn = solid_dshape(q, a);
                let ga = gmap[q] * dn;
                let z0 = zmap[q] * dn;
                var z = z0;
                var ha = real(0.0);
                if (AXISYMMETRIC) {
                    z.x += hz[q] * solid_shape(q, a);
                    ha = hoop[q] * solid_shape(q, a);
                }
                let y = (m[a] - z) * (real(1.0) / 3.0);
                let r0 = ga.x * cb[q][0] + ga.y * cb[q][3] + ga.z * cb[q][5];
                let r1 = ga.y * cb[q][1] + ga.x * cb[q][3] + ga.z * cb[q][4];
                let r2 = ga.z * cb[q][2] + ga.y * cb[q][4] + ga.x * cb[q][5];
                let am = amap[q];
                k0 += am[0][0] * r0 + am[1][0] * r1 + am[2][0] * r2 + y.x * cd[q];
                k1 += am[0][1] * r0 + am[1][1] * r1 + am[2][1] * r2 + y.y * cd[q];
                k2 += am[0][2] * r0 + am[1][2] * r1 + am[2][2] * r2 + y.z * cd[q];
                if (AXISYMMETRIC) { k0 += (am[2][2] * ha) * cb[q][2]; }
                if (USE_GEOMETRIC) {
                    var f = am * (wsig[q] * ga);
                    if (AXISYMMETRIC) { f.x += am[2][2] * ha * wsig[q][2][2]; }
                    let s = dot(ga, sg[q]);
                    let on_mean = total * share[q];
                    let on_point = pres[q] / 3.0 - on_mean;
                    let zb0 = zmap[q] * solid_dshape(q, b);
                    var zb = zb0;
                    if (AXISYMMETRIC) { zb.x += hz[q] * solid_shape(q, b); }
                    k0 += (2.0 * f.x) * yb[q] + (on_mean * z.x) * zb + (on_point * zb0.x) * z0;
                    k1 += (2.0 * f.y) * yb[q] + (on_mean * z.y) * zb + (on_point * zb0.y) * z0;
                    k2 += (2.0 * f.z) * yb[q] + (on_mean * z.z) * zb + (on_point * zb0.z) * z0;
                    k0.x += s;  k1.y += s;  k2.z += s;
                    if (AXISYMMETRIC) {
                        let nn = solid_shape(q, a) * solid_shape(q, b);
                        k0.x += nn * (hoop[q] * hoop[q] * wsig[q][2][2] + on_point * hz[q] * hz[q]);
                    }
                }
            }
            if (USE_GEOMETRIC) {
                k0 -= (total * m[a].x) * m[b];
                k1 -= (total * m[a].y) * m[b];
                k2 -= (total * m[a].z) * m[b];
            }
            if (USE_HOURGLASS) {
                let s = khg[(NEN * a + b) % NEN2_HG];
                k0.x += s;  k1.y += s;  k2.z += s;
            }
            for (var k = 0u; k < DIM; k++) {
                let row = NDOF_PER_NODE * a;
                let col = NDOF_PER_NODE * b + k;
                add_k(e, row,      col, k0[k]);
                add_k(e, row + 1u, col, k1[k]);
                if (DIM == 3u) { add_k(e, row + 2u, col, k2[k]); }
            }
        }
    }
    if (inverted) {   // the average would hide it: not finite
        for (var a = 0u; a < NEN; a++) { fint[a] = vec3<real>(1.0 / max(-volume, real(0.0))); }
    }
    for (var a = 0u; a < NEN; a++) {
        for (var i = 0u; i < DIM; i++) { add_r(e, NDOF_PER_NODE * a + i, fint[a][i]); }
    }
    for (var c = 0u; c < 6u; c++) { stress_set(e, c, sig[c] / volume); }
SOLID_STORE_AVERAGES}
"#;

/// `K v` of an element without its matrix: the derivative of the internal forces in the
/// direction `v`, point by point. The same terms as in [`WGSL`]; not for incompatible modes.
const PRODUCT_WGSL: &str = r#"
fn element_kernel(e: u32) {
    var x: array<vec3<real>, NEN>;
    var u: array<vec3<real>, NEN>;
    var v: array<vec3<real>, NEN>;
    for (var a = 0u; a < NEN; a++) {
        let n = node_of(e, a);
        for (var c = 0u; c < DIM; c++) {
            x[a][c] = coords_get(n, c);
            u[a][c] = displacement_get(n, c);
            v[a][c] = direction(e, NDOF_PER_NODE * a + c);
        }
    }
    solid_prepare(&x);
    var mean: array<vec3<real>, NEN_MEAN>;
    let vmean = solid_mean(&x, &mean);
    var jred: array<mat3x3<real>, NQP_HG>;   // J^{-T}
    var df: array<vec3<real>, NEN>;
    for (var q = 0u; q < NQP; q++) {
        var c0 = vec3<real>(0.0);   // columns of J
        var c1 = vec3<real>(0.0);
        var c2 = vec3<real>(0.0);
        if (DIM == 2u) { c2.z = 1.0; }
        var du = mat3x3<real>();    // du/dxi and dv/dxi
        var dv = mat3x3<real>();
        var r = real(1.0);
        var ur = real(0.0);
        var vr = real(0.0);
        for (var a = 0u; a < NEN; a++) {
            let d = solid_natural(q, a, &mean);
            c0 += x[a] * d.x;  c1 += x[a] * d.y;  c2 += x[a] * d.z;
            du[0] += u[a] * d.x;  du[1] += u[a] * d.y;  du[2] += u[a] * d.z;
            dv[0] += v[a] * d.x;  dv[1] += v[a] * d.y;  dv[2] += v[a] * d.z;
            if (AXISYMMETRIC) {
                let n = solid_shape(q, a);
                r += n * x[a].x;  ur += n * u[a].x;  vr += n * v[a].x;
            }
        }
        if (AXISYMMETRIC) { r -= 1.0; }
        let det = dot(c0, cross(c1, c2));
        let jit = mat3x3<real>(cross(c1, c2), cross(c2, c0), cross(c0, c1)) * (1.0 / det);
        var w = det * THICKNESS;
        if (MEAN) { w *= vmean; } else { w *= solid_weight(q); }
        var grad_u = du * transpose(jit);
        if (AXISYMMETRIC) {
            w *= TAU * r;
            grad_u[2][2] = ur / r;
        }

        var kp = KinematicPoint();
        var mp = MaterialPoint();
        solid_point(e, q, grad_u, &kp, &mp);
        w *= kp.vol;
        if (USE_HOURGLASS) { jred[q] = jit; }
        var gmap = jit;             // g_a = gmap * dN_a
        if (USE_GRAD_MAP) { gmap = kp.grad_map * jit; }
        let g = dv * transpose(gmap);           // sum of v_b g_b^T
        var h = g;
        if (USE_DISP_MAP) { h = transpose(kp.disp_map) * g; }
        // d strain_zz / d h_zz, as in the matrix
        let ap = kp.disp_map[2][2] * kp.grad_map[2][2];
        if (AXISYMMETRIC) { h[2][2] += ap * vr / r; }
        let s = solid_stress_increment(&mp, h, w);
        var fmap = s;
        if (USE_DISP_MAP) { fmap = kp.disp_map * s; }
        if (USE_GEOMETRIC) { fmap += g * solid_stress(&mp, w); }
        fmap = fmap * gmap;
        for (var a = 0u; a < NEN; a++) { df[a] += fmap * solid_natural(q, a, &mean); }
        if (AXISYMMETRIC) {
            var f = ap * s[2][2];
            if (USE_GEOMETRIC) { f += kp.grad_map[2][2] * kp.grad_map[2][2] * w * mp.stress[2] * vr / r; }
            for (var a = 0u; a < NEN; a++) { df[a].x += solid_shape(q, a) / r * f; }
        }
    }
    if (USE_HOURGLASS) {
        var khg: array<real, NEN2_HG>;
        solid_hourglass(e, &x, &jred, &mean, vmean, &khg);
        for (var a = 0u; a < NEN; a++) {
            for (var b = 0u; b < NEN; b++) { df[a] += khg[NEN * a + b] * v[b]; }
        }
    }
    for (var a = 0u; a < NEN; a++) {
        for (var i = 0u; i < DIM; i++) { add_product(e, NDOF_PER_NODE * a + i, df[a][i]); }
    }
}
"#;

/// Of both products: `w * stress`, and `w C de` for the strain `de` of `h`.
const INCREMENT_WGSL: &str = "
fn solid_stress(mp: ptr<function, MaterialPoint>, w: real) -> mat3x3<real> {
    return mat3x3<real>(
        vec3<real>((*mp).stress[0], (*mp).stress[3], (*mp).stress[5]),
        vec3<real>((*mp).stress[3], (*mp).stress[1], (*mp).stress[4]),
        vec3<real>((*mp).stress[5], (*mp).stress[4], (*mp).stress[2])) * w;
}
fn solid_stress_increment(mp: ptr<function, MaterialPoint>, h: mat3x3<real>, w: real) -> mat3x3<real> {
    let de = array<real, 6>(h[0][0], h[1][1], h[2][2],
        h[1][0] + h[0][1], h[2][1] + h[1][2], h[2][0] + h[0][2]);
    var s: array<real, 6>;
    for (var i = 0u; i < 6u; i++) {
        for (var j = 0u; j < 6u; j++) { s[i] += (*mp).tangent[6u * i + j] * de[j]; }
    }
    return mat3x3<real>(vec3<real>(s[0], s[3], s[5]), vec3<real>(s[3], s[1], s[4]),
        vec3<real>(s[5], s[4], s[2])) * w;
}
";

/// The same for the mean dilatation: the terms of [`MEAN_DILATATION_WGSL`], summed over the
/// nodes `b` with `v_b` first.
const MEAN_DILATATION_PRODUCT_WGSL: &str = r#"
    var v: array<vec3<real>, NEN>;
    var mv = real(0.0);                     // sum of m_b . v_b
    for (var a = 0u; a < NEN; a++) {
        for (var c = 0u; c < DIM; c++) { v[a][c] = direction(e, NDOF_PER_NODE * a + c); }
        mv += dot(m[a], v[a]);
    }
    var total = real(0.0);
    var zvs: array<mat3x3<real>, NQP>;      // sum of v_b z_b^T, without the hoop part
    var pressures: array<vec3<real>, NQP>;  // pres, sum of z_b . v_b, radial part of v
    var df: array<vec3<real>, NEN>;
    for (var q = 0u; q < NQP; q++) {
        var c = (mean - dil[q]) / 3.0;
        var h = grad[q];
        var gm = gmap[q];
        if (USE_GEOMETRIC) {
            c = solid_cbrt_minus_one((mean - dil[q]) / (1.0 + dil[q]));
            h += c * h;
            gm = gm * (1.0 + c);
            rinv[q] *= 1.0 + c;
        }
        h += c * I3;
        var kp = KinematicPoint();
        var mp = MaterialPoint();
        solid_point(e, q, h, &kp, &mp);
        let w = vol[q] * kp.vol;
        let ws = solid_stress(&mp, w);
        gm = kp.grad_map * gm;
        let hoop = rinv[q] * kp.grad_map[2][2];
        let am = kp.disp_map;
        var d = I3;                         // d strain / dt
        if (USE_GEOMETRIC) { d = transpose(am) * (I3 + h) * transpose(kp.grad_map); }
        var pres = real(0.0);               // w stress : d
        for (var i = 0u; i < 3u; i++) { pres += dot(ws[i], d[i]); }
        total += pres / 3.0;

        var dv = mat3x3<real>();            // sum of v_b dN_b^T
        var vr = real(0.0);
        for (var a = 0u; a < NEN; a++) {
            let n = solid_dshape(q, a);
            dv[0] += v[a] * n.x;  dv[1] += v[a] * n.y;  dv[2] += v[a] * n.z;
            if (AXISYMMETRIC) { vr += solid_shape(q, a) * v[a].x; }
        }
        let gv = dv * transpose(gm);        // sum of v_b g_b^T, and the same for z_b
        let zv = dv * transpose(zmap[q]);
        var z = zv[0][0] + zv[1][1] + zv[2][2];
        if (AXISYMMETRIC) { z += hz[q] * vr; }
        let y = (mv - z) / 3.0;             // increment of t
        var hv = transpose(am) * gv;
        if (AXISYMMETRIC) { hv[2][2] += am[2][2] * hoop * vr; }
        let s = solid_stress_increment(&mp, hv + d * y, w);
        var sum = real(0.0);
        for (var i = 0u; i < 3u; i++) { sum += dot(s[i], d[i]); }
        if (USE_GEOMETRIC) {
            var fv = real(0.0);             // sum of f_b . v_b
            for (var i = 0u; i < 3u; i++) { fv += dot(ws[i], hv[i]); }
            sum += 2.0 * fv + 2.0 * pres * y;
        }
        var fmap = am * s;
        if (USE_GEOMETRIC) { fmap += gv * ws + am * ws * (2.0 * y); }
        fmap = fmap * gm;
        var fr = am[2][2] * hoop * s[2][2];
        if (USE_GEOMETRIC) { fr += hoop * (hoop * vr + 2.0 * y * am[2][2]) * ws[2][2]; }
        for (var a = 0u; a < NEN; a++) {
            let n = solid_dshape(q, a);
            df[a] += fmap * n + (m[a] - zmap[q] * n) * (sum / 3.0);
            if (AXISYMMETRIC) { df[a].x += solid_shape(q, a) * (fr - hz[q] * sum / 3.0); }
        }
        zvs[q] = zv;
        pressures[q] = vec3<real>(pres, z, vr);
    }
    if (USE_GEOMETRIC) {
        for (var q = 0u; q < NQP; q++) {
            let on_mean = total * share[q];
            let on_point = pressures[q].x / 3.0 - on_mean;
            let vr = pressures[q].z;
            for (var a = 0u; a < NEN; a++) {
                let z0 = zmap[q] * solid_dshape(q, a);
                var z = z0;
                if (AXISYMMETRIC) { z.x += hz[q] * solid_shape(q, a); }
                df[a] += (on_mean * pressures[q].y) * z + on_point * (transpose(zvs[q]) * z0);
                if (AXISYMMETRIC) { df[a].x += on_point * hz[q] * hz[q] * vr * solid_shape(q, a); }
            }
        }
        for (var a = 0u; a < NEN; a++) { df[a] -= (total * mv) * m[a]; }
    }
    if (USE_HOURGLASS) {
        var khg: array<real, NEN2_HG>;
        var unit: array<mat3x3<real>, NQP_HG>;
        for (var q = 0u; q < NQP_HG; q++) { unit[q] = I3; }
        var none: array<vec3<real>, NEN_MEAN>;
        solid_hourglass(e, &x, &unit, &none, 1.0, &khg);
        for (var a = 0u; a < NEN; a++) {
            for (var b = 0u; b < NEN; b++) { df[a] += khg[(NEN * a + b) % NEN2_HG] * v[b]; }
        }
    }
    for (var a = 0u; a < NEN; a++) {
        for (var i = 0u; i < DIM; i++) { add_product(e, NDOF_PER_NODE * a + i, df[a][i]); }
    }
}
"#;

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// Voigt index of the stress component `(i, j)`.
const VOIGT: [[usize; 3]; 3] = [[0, 3, 5], [3, 1, 4], [5, 4, 2]];

/// The law's shear modulus at zero strain.
const SHEAR_MODULUS_WGSL: &str = "    var mp = MaterialPoint();
    mp.elem = e;
    mp.def_grad = mat3x3<real>(vec3<real>(1.0, 0.0, 0.0), vec3<real>(0.0, 1.0, 0.0), vec3<real>(0.0, 0.0, 1.0));
    constitutive_law(&mp);
    return (mp.tangent[21] + mp.tangent[28] + mp.tangent[35]) / 3.0;
";

/// Results of a law on the host for one element, on the device: for every point six stresses
/// and the tangent, of a symmetric one the upper half by rows. Then the shear modulus at zero
/// strain.
struct HostValues {
    nqp: usize,
    symmetric: bool,
}

impl HostValues {
    fn stride(&self) -> usize {
        6 + if self.symmetric { 21 } else { 36 }
    }
    fn len(&self) -> usize {
        self.nqp * self.stride() + 1
    }
    /// The same for all elements of this size, which share the field.
    fn name(&self) -> String {
        format!("host_points_{}", self.len())
    }
    fn write(&self, mp: &MaterialPoint, values: &mut [f64]) {
        let (stress, tangent) = values.split_at_mut(6);
        stress.copy_from_slice(&mp.stress);
        let entries = (0..6).flat_map(|i| {
            let first = if self.symmetric { i } else { 0 };
            mp.tangent[i][first..].iter().copied()
        });
        tangent.iter_mut().zip(entries).for_each(|(t, v)| *t = v);
    }
    fn wgsl(&self) -> String {
        let get = format!("{}_get", self.name());
        let (first, mirror) = match self.symmetric {
            true => ("i", " (*mp).tangent[6u * j + i] = v;"),
            false => ("0u", ""),
        };
        format!(
            "// computed on the host
fn constitutive_law(mp: ptr<function, MaterialPoint>) {{
    var at = {}u * (*mp).qp;
    for (var i = 0u; i < 6u; i++) {{ (*mp).stress[i] = {get}((*mp).elem, at + i); }}
    at += 6u;
    for (var i = 0u; i < 6u; i++) {{
        for (var j = {first}; j < 6u; j++) {{
            let v = {get}((*mp).elem, at);
            (*mp).tangent[6u * i + j] = v;{mirror}
            at++;
        }}
    }}
}}",
            self.stride()
        )
    }
}

fn mean_shear_modulus(mp: &MaterialPoint) -> f64 {
    (3..6).map(|i| mp.tangent[i][i]).sum::<f64>() / 3.0
}

/// Kinematics and law of an element, known to be compatible.
#[derive(Clone)]
pub(super) struct Formulation {
    pub kin: Arc<dyn Kinematics>,
    pub law: Arc<dyn ConstitutiveLaw>,
    /// Let the thickness strain adjust itself so that `stress_zz = 0`.
    pub plane_stress: bool,
}

/// Iterations for the thickness strain in plane stress.
const MAX_THICKNESS_ITER: usize = 60;

/// Safeguard of Newton's method for the strain through the thickness in plane stress.
///
/// The search starts from zero, where a law that softens, such as
/// [`Gtn`](crate::materials::Gtn), can have a stiffness that is negative or almost zero.
/// Newton's method alone then goes the wrong way or much too far. Its step is taken as it is
/// if it is sensible, so nothing changes for other laws.
#[derive(Default)]
struct ThicknessSearch {
    /// Displacement gradients with pressure and with tension, between which the solution is.
    lo: Option<f64>,
    hi: Option<f64>,
    /// The last one for which the law gave a stress.
    finite: Option<f64>,
}

impl ThicknessSearch {
    /// The step from `h` with the stress `s`. `size` is the largest displacement gradient.
    fn step(&mut self, h: f64, s: f64, newton: f64, size: f64, geometric: bool) -> f64 {
        if !s.is_finite() {
            // too far: halfway back
            return self.finite.map_or(newton, |f| 0.5 * (f - h));
        }
        self.finite = Some(h);
        if s > 0.0 {
            self.hi = Some(h);
        } else if s < 0.0 {
            self.lo = Some(h);
        }
        // tension makes the sheet thinner, by about as much as it is stretched
        let scale = size.max(1e-3);
        let mut step = newton.clamp(-4.0 * scale, 4.0 * scale);
        if step * s > 0.0 || !newton.is_finite() {
            step = if s > 0.0 { -scale } else { scale };
        }
        if geometric {
            step = step.max(-0.7 * (1.0 + h)); // F_zz stays positive
        }
        if let (Some(lo), Some(hi)) = (self.lo, self.hi)
            && !(lo..=hi).contains(&(h + step))
        {
            step = 0.5 * (lo + hi) - h;
        }
        step
    }
}

/// WGSL twin of [`Formulation::evaluate`].
const POINT_WGSL: &str = r#"
// WGSL twin of ThicknessSearch
struct PREFIX_Search {
    lo: real,
    hi: real,
    finite: real,
    has_lo: bool,
    has_hi: bool,
    has_finite: bool,
}
fn PREFIX_safe_step(k: ptr<function, PREFIX_Search>, h: real, s: real, newton: real, size: real) -> real {
    if (!(abs(s) <= 1e30)) {
        return select(newton, 0.5 * ((*k).finite - h), (*k).has_finite);
    }
    (*k).finite = h;
    (*k).has_finite = true;
    if (s > 0.0) { (*k).hi = h; (*k).has_hi = true; }
    if (s < 0.0) { (*k).lo = h; (*k).has_lo = true; }
    let scale = max(size, real(1e-3));
    var step = clamp(newton, -4.0 * scale, 4.0 * scale);
    if (step * s > 0.0 || !(abs(newton) <= 1e30)) { step = select(scale, -scale, s > 0.0); }
    if (USE_GEOMETRIC) { step = max(step, -0.7 * (1.0 + h)); }
    if ((*k).has_lo && (*k).has_hi && (h + step < (*k).lo || h + step > (*k).hi)) {
        step = 0.5 * ((*k).lo + (*k).hi) - h;
    }
    return step;
}
// kinematics and law at an integration point, starting from the committed history
fn PREFIX_point(e: u32, q: u32, grad_u: mat3x3<real>,
                kp: ptr<function, KinematicPoint>, mp: ptr<function, MaterialPoint>) {
    var h = grad_u;
    var last = real(1e30);
    var search = PREFIX_Search();
    for (var iter = 0u; ; iter++) {
        *kp = kinematic_point(e, q, h);
        *mp = MaterialPoint();
        PREFIX_load_state(e, q, kp, mp);
        kinematics(kp);
        (*mp).elem = e;
        (*mp).qp = q;
        (*mp).strain = (*kp).strain;
        (*mp).def_grad = (*kp).def_grad;
POINT_LOAD_NONLOCAL        constitutive_law(mp);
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
        let safe = PREFIX_safe_step(&search, h[2][2], s, step, size);
        // steps that no longer become shorter are round-off, but only short ones of Newton's method
        var newton = safe == step;
        if (!newton) { step = safe; d = abs(safe); }
        if (d <= 64.0 * REAL_EPSILON * size
            || (newton && iter > 1u && d >= 0.5 * last && d <= 3.0 * sqrt(max(REAL_EPSILON, 0.0 * size)) * size)) { break; }
        if (iter + 1u == MAX_THICKNESS_ITER || !(d <= 1e30)) {   // no solution: not finite
            for (var i = 0u; i < 6u; i++) { (*mp).stress[i] = 1.0 / max(-d, real(0.0)); }
            return;
        }
        if (newton && d >= 0.5 * last && search.has_lo && search.has_hi) {
            step = 0.5 * (search.lo + search.hi) - h[2][2];     // too slow
            newton = false;
        }
        last = select(real(1e30), d, newton);
        h[2][2] += step;
    }
    (*mp).stress[2] = 0.0;
    var c = (*mp).tangent;
    for (var i = 0u; i < 6u; i++) {
        for (var j = 0u; j < 6u; j++) {
            (*mp).tangent[6u * i + j] = c[6u * i + j] - c[6u * i + 2u] * c[12u + j] / c[14];
        }
    }
POINT_CONDENSE_NONLOCAL}
"#;

/// The same condensation for the derivatives of a nonlocal law.
const CONDENSE_NONLOCAL_WGSL: &str = "
    let nl = (*mp).nl;
    for (var i = 0u; i < 6u; i++) {
        (*mp).nl.stress[i] -= c[6u * i + 2u] * nl.stress[2] / c[14];
        (*mp).nl.source_strain[i] -= nl.source_strain[2] * c[12u + i] / c[14];
    }
    (*mp).nl.source_value -= nl.source_strain[2] * nl.stress[2] / c[14];
";

/// Out-of-plane displacement gradient of an axisymmetric element,
/// `h_zz = sum_a n[a] u_a[0]`, with `n = N_a / r`.
type Hoop<'a> = Option<&'a [f64]>;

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
        if law.nonlocal() && !law.name().ends_with(NONLOCAL_SUFFIX) {
            return Err(Error::Mesh(format!(
                "the name of the nonlocal law '{}' must end in '{NONLOCAL_SUFFIX}'",
                law.name()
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
        let average = |name: &str| FieldSpec {
            host_only: self.law.host().is_some(),
            ..FieldSpec::element(name, 1)
        };
        f.extend((self.law.averages().iter()).map(|(name, _)| average(name)));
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
            on_host: self.law.host().is_some(),
        })
    }

    /// Everything the element's WGSL needs ahead of it: the point structs,
    /// `<prefix>_load_state`, `<prefix>_store_state`, kinematics, law,
    /// `<prefix>_point`, which evaluates both, and `<prefix>_shear_modulus(e)`,
    /// the law's shear modulus at zero strain.
    pub fn wgsl(&self, name: &str, prefix: &str) -> String {
        self.wgsl_with(name, prefix, None)
    }
    /// The same for a law on the host, whose results are in `values`.
    fn wgsl_with(&self, name: &str, prefix: &str, values: Option<&HostValues>) -> String {
        let (nk, nl) = match values {
            Some(_) => (0, 0), // the history is on the host
            None => (self.kin.num_state(), self.law.num_state()),
        };
        let nonlocal = self.law.nonlocal();
        let (load_nonlocal, condense) = match nonlocal {
            true => (
                format!("        (*mp).nl.value = {prefix}_nonlocal(e, q);\n"),
                CONDENSE_NONLOCAL_WGSL,
            ),
            false => (String::new(), ""),
        };
        let (mut load, mut store) = (String::new(), String::new());
        for (n, ptr, ofs) in [(nk, "kp", 0), (nl, "mp", nk)] {
            if n > 0 {
                let at = format!("e, {}u * q + {ofs}u + i", nk + nl);
                let head = format!("for (var i = 0u; i < {n}u; i++)");
                load += &format!(" {head} {{ (*{ptr}).state[i] = {name}_state_old_get({at}); }}");
                store += &format!(" {head} {{ {name}_state_set({at}, (*{ptr}).state[i]); }}");
            }
        }
        let (law, shear_modulus) = match values {
            Some(v) => (
                v.wgsl(),
                format!("    return {}_get(e, {}u);\n", v.name(), v.len() - 1),
            ),
            None => (self.law.wgsl(), SHEAR_MODULUS_WGSL.to_string()),
        };
        let args =
            "e: u32, q: u32, kp: ptr<function, KinematicPoint>, mp: ptr<function, MaterialPoint>";
        format!(
            "{}{}fn {prefix}_load_state({args}) {{{load} }}\n\
             fn {prefix}_store_state({args}) {{{store} }}\n\
             // ---- kinematics ----\n{}\n\
             // ---- constitutive law ----\n{}\n\
             fn {prefix}_shear_modulus(e: u32) -> real {{
{shear_modulus}}}
const PLANE_STRESS: bool = {};
const MAX_THICKNESS_ITER: u32 = {MAX_THICKNESS_ITER}u;{}",
            kinematic_point_wgsl(self.kin.as_ref()),
            point_wgsl(nl, nonlocal),
            self.kin.wgsl(),
            law,
            self.plane_stress,
            (POINT_WGSL.replace("PREFIX", prefix))
                .replace("POINT_LOAD_NONLOCAL", &load_nonlocal)
                .replace("POINT_CONDENSE_NONLOCAL", condense),
        )
    }

    /// The law's shear modulus at zero strain.
    pub fn shear_modulus(&self, data: &GlobalData, e: usize) -> f64 {
        let mut mp = self.undeformed_point(e);
        let law = self.law.cpu().expect("checked in ElementKernel::cpu");
        law.evaluate(data, &mut mp);
        mean_shear_modulus(&mp)
    }
    /// A point without strain and history.
    fn undeformed_point(&self, e: usize) -> MaterialPoint {
        MaterialPoint {
            elem: e,
            qp: 0,
            strain: [0.0; 6],
            def_grad: IDENTITY,
            stress: [0.0; 6],
            tangent: [[0.0; 6]; 6],
            state: vec![0.0; self.law.num_state()],
        }
    }

    /// Kinematics and law for the displacement gradient `h` at integration
    /// point `q`, from the committed history of the point.
    ///
    /// In plane stress `h_zz` is found by Newton's method on the out-of-plane
    /// force, and the tangent is condensed. The maps of the kinematics must not
    /// mix the z direction with the others. If there is no solution the stress
    /// is not finite, like that of an inverted element.
    pub fn evaluate(
        &self,
        name: &str,
        data: &GlobalData,
        at: (usize, usize),
        h: [[f64; 3]; 3],
        state_old: &[f64],
    ) -> (KinematicPoint, MaterialPoint) {
        let (kp, mp, _) = self.evaluate_nonlocal(name, data, at, h, 0.0, state_old);
        (kp, mp)
    }

    /// The same for a law that may be nonlocal, with the nonlocal variable `value`.
    fn evaluate_nonlocal(
        &self,
        name: &str,
        data: &GlobalData,
        (e, q): (usize, usize),
        mut h: [[f64; 3]; 3],
        value: f64,
        state_old: &[f64],
    ) -> (KinematicPoint, MaterialPoint, NonlocalPoint) {
        let kin = self.kin.cpu().expect("checked in ElementKernel::cpu");
        let law = self.law.cpu().expect("checked in ElementKernel::cpu");
        let terms = self.kin.terms();
        let (kin_old, law_old) = state_old.split_at(self.kin.num_state());
        let mut last = f64::INFINITY;
        let mut search = ThicknessSearch::default();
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
            let mut nl = NonlocalPoint {
                value,
                ..Default::default()
            };
            match self.law.nonlocal() {
                true => law.evaluate_nonlocal(data, &mut mp, &mut nl),
                false => law.evaluate(data, &mut mp),
            }
            if !self.plane_stress {
                return (kp, mp, nl);
            }

            // the out-of-plane force is A P s, its derivative A^2 P^2 C + P^2 s
            let (s, c) = (mp.stress[2], mp.tangent[2][2]);
            let ap = kp.disp_map[2][2] * kp.grad_map[2][2];
            // `d` is relative to F_zz: the stress also vanishes for F_zz -> 0
            let (mut step, mut d) = if terms.geometric {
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
            let safe = search.step(h[2][2], s, step, size, terms.geometric);
            // steps that no longer become shorter are round-off, but only short ones of
            // Newton's method: a nearly failed point is elastic in a tiny range only
            let mut newton = safe == step;
            if !newton {
                (step, d) = (safe, safe.abs());
            }
            if d <= 64.0 * f64::EPSILON * size
                || (newton && iter > 1 && d >= 0.5 * last && d <= 3.0 * f64::EPSILON.sqrt() * size)
            {
                mp.stress[2] = 0.0;
                let c = mp.tangent;
                mp.tangent = std::array::from_fn(|i| {
                    std::array::from_fn(|j| c[i][j] - c[i][2] * c[2][j] / c[2][2])
                });
                let (stress, strain) = (nl.stress[2] / c[2][2], nl.source_strain[2]);
                for i in 0..6 {
                    nl.stress[i] -= c[i][2] * stress;
                    nl.source_strain[i] -= strain * c[2][i] / c[2][2];
                }
                nl.source_value -= strain * stress;
                return (kp, mp, nl);
            }
            if iter + 1 == MAX_THICKNESS_ITER || d.is_nan() || d > 1e30 {
                mp.stress = [f64::NEG_INFINITY; 6];
                return (kp, mp, nl);
            }
            if newton
                && d >= 0.5 * last
                && let (Some(lo), Some(hi)) = (search.lo, search.hi)
            {
                step = 0.5 * (lo + hi) - h[2][2]; // too slow
                newton = false;
            }
            last = if newton { d } else { f64::INFINITY };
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
    /// history is appended to `state`. Returns stress and strain.
    #[allow(clippy::too_many_arguments)]
    fn add_point(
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
        nonlocal: Option<&mut Nonlocal>,
        out: &mut ElementOutput,
    ) -> ([f64; 6], [f64; 6]) {
        let terms = self.kin.terms();
        let (ns, nen, nd) = (self.num_state(), g.len(), g.len() * dim);

        let mut h = mat3(|i, j| (0..nen).map(|a| u[a][i] * g[a][j]).sum()); // du_i/dx_j
        if let Some(n) = hoop {
            h[2][2] = n.iter().zip(u).map(|(n, u)| n * u[0]).sum();
        }
        let old = &state_old[q * ns..(q + 1) * ns];
        let value = nonlocal.as_ref().map_or(0.0, |n| n.value(q));
        let (kp, mp, nl) = self.evaluate_nonlocal(name, data, (e, q), h, value, old);
        state.extend_from_slice(&kp.state);
        state.extend_from_slice(&mp.state);
        assert_eq!(state.len(), (q + 1) * ns, "{name}: state resized");

        let w = vol * kp.vol;
        let ap = kp.disp_map[2][2] * kp.grad_map[2][2]; // d strain_zz / d h_zz
        let undeformed = nonlocal.is_some().then(|| g.to_vec());
        if terms.grad_map {
            g.iter_mut().for_each(|v| *v = mat_vec(&kp.grad_map, *v));
        }
        if let (Some(n), Some(g0)) = (nonlocal, undeformed) {
            let hoop = hoop.map(|n| n.iter().map(|n| n * ap).collect::<Vec<_>>());
            n.add_point(
                q,
                dim,
                &nl,
                &kp.disp_map,
                (&g0, g),
                hoop.as_deref(),
                [vol, w],
            );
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
        (mp.stress, kp.strain)
    }
}

/// The equation of the nonlocal variable in one element, see [`super::implicit_gradient`].
struct Nonlocal<'a> {
    /// Linear shape functions of the corners at the integration points, and their
    /// [weights](implicit_gradient::corner_weights).
    n: &'a [Vec<f64>],
    weights: &'a [Vec<f64>],
    /// Nonlocal variable at the corners.
    phi: Vec<f64>,
    length: f64,
    /// Residual and stiffness of the variable, and its coupling with the displacements:
    /// `[corner][corner]`, `[dof][corner]` and `[corner][dof]`.
    r: Vec<f64>,
    k: Vec<Vec<f64>>,
    k_up: Vec<Vec<f64>>,
    k_pu: Vec<Vec<f64>>,
}

impl<'a> Nonlocal<'a> {
    fn new(corners: &'a Corners, data: &GlobalData, e: usize, nd: usize) -> Self {
        let nc = corners.weights.len();
        let u = data.field(names::DISPLACEMENT).unwrap();
        let nodes = &data.element_nodes(e)[..nc];
        Self {
            n: &corners.n,
            weights: &corners.weights,
            phi: nodes.iter().map(|&n| u.get(n as usize, data.dim)).collect(),
            length: data.field(implicit_gradient::LENGTH).unwrap().get(e, 0),
            r: vec![0.0; nc],
            k: vec![vec![0.0; nc]; nc],
            k_up: vec![vec![0.0; nc]; nd],
            k_pu: vec![vec![0.0; nd]; nc],
        }
    }
    fn value(&self, q: usize) -> f64 {
        self.n[q].iter().zip(&self.phi).map(|(n, p)| n * p).sum()
    }
    /// `g0` are the gradients of the displacements' shape functions in the undeformed body, `g`
    /// those of the kinematics, `hoop` is `d strain_zz / d u_r`; `vol` and `w` are the
    /// undeformed volume and that of the stress.
    #[allow(clippy::too_many_arguments)]
    fn add_point(
        &mut self,
        q: usize,
        dim: usize,
        nl: &NonlocalPoint,
        disp_map: &[[f64; 3]; 3],
        (g0, g): (&[[f64; 3]], &[[f64; 3]]),
        hoop: Option<&[f64]>,
        [vol, w]: [f64; 2],
    ) {
        let (n, nc) = (&self.n[q], self.phi.len());
        let h: Vec<[f64; 3]> = (self.weights.iter())
            .map(|w| [0, 1, 2].map(|i| w.iter().zip(g0).map(|(w, g)| w * g[i]).sum()))
            .collect();
        let grad = [0, 1, 2].map(|i| h.iter().zip(&self.phi).map(|(h, p)| h[i] * p).sum());
        let (m, l2) = (vol * nl.scale, self.length * self.length);
        for a in 0..nc {
            self.r[a] += m * (n[a] * (nl.value - nl.source) + l2 * dot(h[a], grad));
            for b in 0..nc {
                let mass = n[a] * n[b] * (1.0 - nl.source_value);
                self.k[a][b] += m * (mass + l2 * dot(h[a], h[b]));
            }
        }
        for (b, g) in g.iter().enumerate() {
            let force = |s: &[f64; 6]| {
                let mut f = mat_vec(disp_map, mat_vec(&mat3(|i, j| s[VOIGT[i][j]]), *g));
                f[0] += hoop.map_or(0.0, |n| n[b] * s[2]);
                f
            };
            let (ds, df) = (force(&nl.stress), force(&nl.source_strain));
            for i in 0..dim {
                for a in 0..nc {
                    self.k_up[dim * b + i][a] += w * n[a] * ds[i];
                    self.k_pu[a][dim * b + i] -= m * n[a] * df[i];
                }
            }
        }
    }
    /// Add everything to the matrix of the element with `dim + 1` dofs per node.
    fn finish(&self, dim: usize, out: &mut ElementOutput) {
        let n = out.re.len();
        let at = |i: usize| i / dim * (dim + 1) + i % dim;
        for (a, r) in self.r.iter().enumerate() {
            let row = (dim + 1) * a + dim;
            out.re[row] += r;
            for (b, k) in self.k[a].iter().enumerate() {
                out.ke[row * n + (dim + 1) * b + dim] += k;
            }
            for (i, k) in self.k_pu[a].iter().enumerate() {
                out.ke[row * n + at(i)] += k;
                out.ke[at(i) * n + row] += self.k_up[i][a];
            }
        }
    }
}

/// Linear interpolation of the nonlocal variable between the corners of the element.
#[derive(Clone)]
struct Corners {
    /// Shape functions and their derivatives at the integration points.
    n: Vec<Vec<f64>>,
    dn: Vec<Vec<[f64; 3]>>,
    weights: Vec<Vec<f64>>,
}

/// An integration point and the shape functions there.
#[derive(Clone)]
struct Point {
    xi: [f64; 3],
    weight: f64,
    n: Vec<f64>,
    dn: Vec<[f64; 3]>,
}

fn tabulate(shape: Shape, quadrature: Vec<([f64; 3], f64)>) -> Vec<Point> {
    let point = |(xi, weight)| {
        let (n, dn) = shape.eval(xi);
        Point { xi, weight, n, dn }
    };
    quadrature.into_iter().map(point).collect()
}

/// What a 2-D element assumes about the third direction; see the
/// [module docs](self). Meaningless in 3-D, where it stays at the default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StressState {
    /// No strain out of the plane.
    #[default]
    PlaneStrain,
    /// No stress out of the plane.
    PlaneStress,
    /// Body of revolution about the second axis; the first is the radius.
    Axisymmetric,
}

/// How a [`Solid`] is integrated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Integration {
    #[default]
    Full,
    /// [`Solid::reduced`].
    Reduced,
    /// Full integration with incompatible modes, [`Solid::incompatible`].
    Incompatible,
    /// Full integration with the average volume change, B-bar in small and F-bar in finite
    /// strain, [`Solid::mean_dilatation`].
    MeanDilatation,
    /// T6 and T10 made of linear elements, with averaged gradients and volume change,
    /// [`Solid::modified`].
    Modified,
}

/// Iterations for the amplitudes of the incompatible modes.
const MAX_MODE_ITER: usize = 25;
/// Default hourglass coefficient of the [modified](Solid::modified) T10. Less lets it soften too
/// early in a neck, more makes it too stiff in plastic flow.
const MODIFIED_HOURGLASS: f64 = 0.01;

/// Volume average of the gradients `dN_a/dx`, and the volume.
fn mean_gradients(x: &[[f64; 3]], full: &[Point]) -> (Vec<[f64; 3]>, f64) {
    let mut g = vec![[0.0; 3]; x.len()];
    let (mut mean, mut volume) = (g.clone(), 0.0);
    for p in full {
        let w = p.weight * gradients(3, x, &p.dn, &mut g);
        for (m, g) in mean.as_flattened_mut().iter_mut().zip(g.as_flattened()) {
            *m += w * g;
        }
        volume += w;
    }
    mean.as_flattened_mut()
        .iter_mut()
        .for_each(|m| *m /= volume);
    (mean, volume)
}

/// Hourglass control of the reduced H8: `k` is coefficient times shear modulus
/// times volume, `g` the average gradients.
fn add_gamma_stabilization(
    k: f64,
    x: &[[f64; 3]],
    u: &[[f64; 3]],
    g: &[[f64; 3]],
    out: &mut ElementOutput,
) {
    let k = k * g.as_flattened().iter().map(|v| v * v).sum::<f64>();
    let h: Vec<[f64; 4]> = (Shape::H8.node_coords().iter())
        .map(|s| [s[1] * s[2], s[2] * s[0], s[0] * s[1], s[0] * s[1] * s[2]])
        .collect();
    let gamma: Vec<[f64; 4]> = (0..8)
        .map(|a| {
            [0, 1, 2, 3].map(|m| h[a][m] - (0..8).map(|b| h[b][m] * dot(x[b], g[a])).sum::<f64>())
        })
        .collect();
    for a in 0..8 {
        for b in 0..8 {
            let k = k * (0..4).map(|m| gamma[a][m] * gamma[b][m]).sum::<f64>();
            for i in 0..3 {
                out.re[3 * a + i] += k * u[b][i];
                out.ke[(3 * a + i) * 24 + 3 * b + i] += k;
            }
        }
    }
}

/// Hourglass control of a reduced element.
#[derive(Clone)]
struct Hourglass {
    coefficient: f64,
    /// Points of full integration.
    full: Vec<Point>,
    /// Interpolation to each of them from the reduced points.
    project: Vec<Vec<f64>>,
}

impl Hourglass {
    /// Force and stiffness; `mu` is the shear modulus times the thickness and
    /// `reduced` holds the gradients at the reduced points.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &self,
        mu: f64,
        dim: usize,
        axisymmetric: bool,
        x: &[[f64; 3]],
        u: &[[f64; 3]],
        reduced: &[Vec<[f64; 3]>],
        out: &mut ElementOutput,
    ) {
        let (nen, nd) = (x.len(), x.len() * dim);
        let mut g = vec![[0.0; 3]; nen];
        for (point, project) in self.full.iter().zip(&self.project) {
            let mut w = self.coefficient * mu * point.weight * gradients(dim, x, &point.dn, &mut g);
            if axisymmetric {
                w *= TAU * radius(&point.n, x);
            }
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
#[derive(Clone)]
pub struct Solid {
    pub(crate) output_stress: bool,
    pub(crate) output_strain: bool,
    name: String,
    /// End of the name: `<law>` or `<kinematics>_<law>`.
    suffix: String,
    shape: Shape,
    form: Formulation,
    /// Where kinematics and law are evaluated.
    points: Vec<Point>,
    integration: Integration,
    state: StressState,
    hourglass: Option<Hourglass>,
    /// Points over which the gradients are averaged, for the reduced H8.
    mean: Option<Vec<Point>>,
    /// Of the modified T6 and T10.
    composite: Option<Composite>,
}

/// Parts of a modified element, and the averages over them at its integration points.
#[derive(Clone)]
struct Composite {
    /// Points in the linear parts.
    full: Vec<Point>,
    /// For each of them, the functions whose averages belong to the integration points.
    project: Vec<Vec<f64>>,
}

impl Composite {
    fn new(shape: Shape, axisymmetric: bool) -> Self {
        // the radius makes the integrands quadratic
        let full: Vec<Point> = (shape.composite(axisymmetric).into_iter())
            .map(|CompositePoint { xi, weight, n, dn }| Point { xi, weight, n, dn })
            .collect();
        let project = full.iter().map(|p| shape.linear_at_points(p.xi)).collect();
        Self { full, project }
    }
    /// The averages for an element with the nodes `x`, as integration points whose natural
    /// coordinates are those of space. In axisymmetric elements the radius is part of the
    /// weight, and the shape functions are those over the radius, so it counts as one.
    fn points(&self, dim: usize, x: &[[f64; 3]], axisymmetric: bool) -> Vec<Point> {
        let nen = x.len();
        let mut points = vec![
            Point {
                xi: [0.0; 3],
                weight: 0.0,
                n: vec![0.0; nen],
                dn: vec![[0.0; 3]; nen],
            };
            self.project[0].len()
        ];
        let mut g = vec![[0.0; 3]; nen];
        for (part, project) in self.full.iter().zip(&self.project) {
            let area = part.weight * gradients(dim, x, &part.dn, &mut g);
            let r = if axisymmetric {
                radius(&part.n, x)
            } else {
                1.0
            };
            for (p, l) in points.iter_mut().zip(project) {
                p.weight += l * area * r;
                for a in 0..nen {
                    p.n[a] += l * area * part.n[a];
                    for i in 0..dim {
                        p.dn[a][i] += l * area * r * g[a][i];
                    }
                }
            }
        }
        for p in &mut points {
            p.n.iter_mut().for_each(|n| *n /= p.weight);
            (p.dn.as_flattened_mut().iter_mut()).for_each(|d| *d /= p.weight);
        }
        points
    }
}

impl Solid {
    /// Small-strain element `<shape>_<law>`. Panics if the law does not accept
    /// [`StrainMeasure::Small`](crate::StrainMeasure::Small).
    pub fn new(shape: Shape, law: impl ConstitutiveLaw + 'static) -> Self {
        Self::build(
            law.name().to_string(),
            shape,
            Arc::new(SmallStrain),
            Arc::new(law),
        )
        .unwrap_or_else(|e| panic!("{e}"))
    }
    /// Element `<shape>_<kinematics>_<law>`. Fails if the law does not accept
    /// the kinematics' strain measure.
    pub fn with_kinematics(
        shape: Shape,
        kin: impl Kinematics + 'static,
        law: impl ConstitutiveLaw + 'static,
    ) -> Result<Self> {
        let suffix = format!("{}_{}", kin.name(), law.name());
        Self::build(suffix, shape, Arc::new(kin), Arc::new(law))
    }
    fn build(
        suffix: String,
        shape: Shape,
        kin: Arc<dyn Kinematics>,
        law: Arc<dyn ConstitutiveLaw>,
    ) -> Result<Self> {
        let mut e = Self {
            name: String::new(),
            output_stress: false,
            output_strain: false,
            suffix,
            shape,
            form: Formulation::new(kin, law)?,
            points: tabulate(shape, shape.quadrature()),
            integration: Integration::Full,
            state: StressState::PlaneStrain,
            hourglass: None,
            mean: None,
            composite: None,
        };
        e.rename();
        Ok(e)
    }
    fn rename(&mut self) {
        let integration = match self.integration {
            Integration::Full => "",
            Integration::Reduced => "r",
            Integration::Incompatible => "i",
            Integration::MeanDilatation => "b",
            Integration::Modified => "m",
        };
        let state = match self.state {
            StressState::PlaneStrain => "",
            StressState::PlaneStress => "_ps",
            StressState::Axisymmetric => "_ax",
        };
        let shape = self.shape.name();
        let suffix = &self.suffix;
        self.name = format!("{shape}{integration}{state}_{suffix}");
    }
    /// Interpolation of the nonlocal variable, if the law has one.
    fn corners(&self) -> Option<Corners> {
        self.form.law.nonlocal().then(|| {
            let linear = self.shape.corners();
            let (n, dn) = self.points.iter().map(|p| linear.eval(p.xi)).unzip();
            Corners {
                n,
                dn,
                weights: implicit_gradient::corner_weights(self.shape),
            }
        })
    }
    fn invalid<T>(&self, what: &str) -> Result<T> {
        Err(Error::Mesh(format!("{}: {what}", self.name)))
    }
    /// The same element with reduced integration and the default hourglass
    /// control of its shape; `h20r_...` instead of `h20_...`. See the
    /// [module docs](self). Fails for T3, T6, T15, Q4, T4, wedges
    /// and pyramids. Replaces incompatible modes.
    pub fn reduced(self) -> Result<Self> {
        let c = self.shape.hourglass();
        self.reduced_with(c)
    }
    /// [`Solid::reduced`] with another hourglass coefficient, zero for none.
    pub fn reduced_with(mut self, hourglass: f64) -> Result<Self> {
        let shape = self.shape;
        if shape == Shape::H8 && self.form.law.nonlocal() {
            return self.invalid("one point cannot control the nonlocal variable; use h20r");
        }
        if shape == Shape::H8 {
            self.integration = Integration::Reduced;
            self.rename();
            self.points = tabulate(shape, vec![([0.0; 3], 8.0)]);
            self.mean = Some(tabulate(shape, shape.quadrature()));
            self.hourglass = (hourglass != 0.0).then(|| Hourglass {
                coefficient: hourglass,
                full: Vec::new(),
                project: Vec::new(),
            });
            return Ok(self);
        }
        self.composite = None;
        let Some(quadrature) = shape.reduced_quadrature() else {
            return self.invalid("there is no reduced integration for this shape");
        };
        self.integration = Integration::Reduced;
        self.rename();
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
    /// The same element with incompatible modes; `q4i_...` instead of `q4_...`.
    /// See the [module docs](self). Only for Q4 and H8. Replaces reduced
    /// integration.
    pub fn incompatible(mut self) -> Result<Self> {
        if !matches!(self.shape, Shape::Q4 | Shape::H8) {
            return self.invalid("there are no incompatible modes for this shape");
        }
        if self.form.law.nonlocal() {
            return self.invalid("incompatible modes do not support nonlocal laws");
        }
        self.integration = Integration::Incompatible;
        self.points = tabulate(self.shape, self.shape.quadrature());
        (self.hourglass, self.mean) = (None, None);
        self.rename();
        Ok(self)
    }
    /// The same element with the average volume change at all points: B-bar in small strain,
    /// F-bar in finite strain; `q4b_...` instead of `q4_...`. See the [module docs](self).
    /// Only for Q4 and H8, and not in plane stress. Replaces reduced integration and
    /// incompatible modes.
    pub fn mean_dilatation(mut self) -> Result<Self> {
        if !matches!(self.shape, Shape::Q4 | Shape::H8) {
            return self.invalid("B-bar and F-bar are only for Q4 and H8");
        }
        if self.form.law.nonlocal() {
            return self.invalid("B-bar and F-bar do not support nonlocal laws");
        }
        if self.state == StressState::PlaneStress {
            return self.invalid("B-bar and F-bar do not apply to plane stress");
        }
        self.integration = Integration::MeanDilatation;
        self.points = tabulate(self.shape, self.shape.quadrature());
        (self.hourglass, self.mean) = (None, None);
        self.rename();
        Ok(self)
    }
    /// The modified element, `t6m_...` instead of `t6_...`, for contact and plastic flow. See
    /// the [module docs](self). Only for T6 and T10. Replaces reduced integration.
    pub fn modified(self) -> Result<Self> {
        let c = match self.shape {
            Shape::T10 => MODIFIED_HOURGLASS,
            _ => 0.0,
        };
        self.modified_with(c)
    }
    /// [`Solid::modified`] with another hourglass coefficient, zero for none. The default is 0.01
    /// for T10 and zero for T6, which does not need it.
    pub fn modified_with(mut self, hourglass: f64) -> Result<Self> {
        if !matches!(self.shape, Shape::T6 | Shape::T10) {
            return self.invalid("only T6 and T10 can be modified");
        }
        if self.form.law.nonlocal() {
            return self.invalid("modified elements do not support nonlocal laws");
        }
        self.integration = Integration::Modified;
        self.points = tabulate(self.shape, self.shape.quadrature());
        self.hourglass = (hourglass != 0.0).then(|| Hourglass {
            coefficient: hourglass,
            full: Vec::new(),
            project: Vec::new(),
        });
        self.set_composite();
        self.rename();
        Ok(self)
    }
    /// The points in the parts of a modified element depend on the stress state.
    fn set_composite(&mut self) {
        let c = Composite::new(self.shape, self.is_axisymmetric());
        if let Some(h) = &mut self.hourglass {
            (h.full, h.project) = (c.full.clone(), c.project.clone());
        }
        self.composite = Some(c);
    }
    /// Whether all points get the average volume change.
    fn averages_dilatation(&self) -> bool {
        match self.integration {
            Integration::MeanDilatation => true,
            // the triangle has few enough points
            Integration::Modified => self.shape == Shape::T10,
            _ => false,
        }
    }
    /// The element with the given integration, [`Solid::reduced`], [`Solid::incompatible`],
    /// [`Solid::mean_dilatation`] or [`Solid::modified`].
    pub fn with_integration(self, integration: Integration) -> Result<Self> {
        match integration {
            Integration::Full => Ok(self),
            Integration::Reduced => self.reduced(),
            Integration::Incompatible => self.incompatible(),
            Integration::MeanDilatation => self.mean_dilatation(),
            Integration::Modified => self.modified(),
        }
    }
    /// The same element in plane stress; `q4_ps_...` instead of `q4_...`. See the
    /// [module docs](self). Fails for 3-D shapes.
    pub fn plane_stress(self) -> Result<Self> {
        self.with_stress_state(StressState::PlaneStress)
    }
    /// The same element for a body of revolution; `q4_ax_...` instead of
    /// `q4_...`. See the [module docs](self). Fails for 3-D shapes.
    pub fn axisymmetric(self) -> Result<Self> {
        self.with_stress_state(StressState::Axisymmetric)
    }
    /// The element in the given stress state. Fails for 3-D shapes, except with
    /// the default, and for plane stress with mean dilatation.
    pub fn with_stress_state(mut self, state: StressState) -> Result<Self> {
        if self.shape.dim() != 2 && state != StressState::default() {
            return self.invalid("plane stress and axisymmetry need a 2-D shape");
        }
        if self.integration == Integration::MeanDilatation && state == StressState::PlaneStress {
            return self.invalid("B-bar and F-bar do not apply to plane stress");
        }
        self.state = state;
        self.form.plane_stress = state == StressState::PlaneStress;
        if self.composite.is_some() {
            self.set_composite();
        }
        self.rename();
        Ok(self)
    }
    fn is_axisymmetric(&self) -> bool {
        self.state == StressState::Axisymmetric
    }
    /// Incompatible modes, each with the components of a displacement, and the
    /// number of amplitudes in use: the hoop mode, the last one, has one.
    fn num_modes(&self) -> (usize, usize) {
        let (dim, hoop) = (self.shape.dim(), usize::from(self.is_axisymmetric()));
        match self.integration {
            Integration::Incompatible => (dim + hoop, dim * dim + hoop),
            _ => (0, 0),
        }
    }
    /// Start of the names of the tables.
    fn prefix(&self, reduced: bool) -> String {
        let end = match (&self.composite, reduced) {
            (Some(_), _) => "m",
            (None, true) => "r",
            (None, false) => "",
        };
        format!("{}{end}", self.shape.name())
    }
    /// Every table: name and values.
    fn tables(&self) -> Vec<(String, Vec<f64>)> {
        let (dim, axisymmetric) = (self.shape.dim(), self.is_axisymmetric());
        let mut t = Vec::new();
        let mut add = |prefix: String, points: &[Point]| {
            let dshape = (points.iter())
                .flat_map(|p| p.dn.iter().flat_map(|d| d[..dim].to_vec()))
                .collect();
            t.push((format!("{prefix}_dshape"), dshape));
            t.push((
                format!("{prefix}_weight"),
                points.iter().map(|p| p.weight).collect(),
            ));
            if axisymmetric {
                let shape = points.iter().flat_map(|p| p.n.clone()).collect();
                t.push((format!("{prefix}_shape"), shape));
            }
        };
        if let Some(full) = &self.mean {
            add(self.prefix(false), full);
            return t;
        }
        if let Some(c) = &self.composite {
            add(self.prefix(false), &c.full);
            t.push((
                format!("{}_project", self.prefix(false)),
                c.project.concat(),
            ));
            return t;
        }
        let reduced = self.integration == Integration::Reduced;
        add(self.prefix(reduced), &self.points);
        if let Some(h) = &self.hourglass {
            add(self.prefix(false), &h.full);
            t.push((format!("{}_project", self.prefix(true)), h.project.concat()));
        }
        if let Some(c) = self.corners() {
            let prefix = self.prefix(reduced);
            let dn = (c.dn.iter().flatten()).flat_map(|d| d[..dim].to_vec());
            t.push((format!("{prefix}_corner"), c.n.concat()));
            t.push((format!("{prefix}_dcorner"), dn.collect()));
        }
        t
    }
    pub fn shape(&self) -> Shape {
        self.shape
    }
    /// Undeformed positions of the points of element `e` at which the law is evaluated, in
    /// the order of its history. Coordinates that the model does not have are zero.
    pub fn integration_points(&self, data: &GlobalData, e: usize) -> Vec<[f64; 3]> {
        let nodes = data.element_nodes(e);
        let at = |p: &Point, c: usize| -> f64 {
            let x = nodes.iter().map(|&n| data.coords().get(n as usize, c));
            x.zip(&p.n).map(|(x, n)| x * n).sum()
        };
        let dim = self.shape.dim();
        (self.points.iter())
            .map(|p| [0, 1, 2].map(|c| if c < dim { at(p, c) } else { 0.0 }))
            .collect()
    }
    /// Natural coordinates in the same order as integration_points and history.
    pub fn local_integration_points(&self) -> impl Iterator<Item = [f64; 3]> + '_ {
        self.points.iter().map(|p| p.xi)
    }
    /// Names of stored history components, in point-major storage order.
    pub fn history_names(&self) -> Vec<String> {
        let first = self.form.kin.num_state();
        let mut names: Vec<_> = (1..=self.form.num_state())
            .map(|i| format!("SDV{i}"))
            .collect();
        for (name, i) in self.form.law.averages() {
            names[first + i] = name.to_ascii_uppercase();
        }
        names
    }
    /// Shape functions of the nodes at each of the [`integration_points`](Self::integration_points).
    pub(crate) fn shape_values(&self) -> Vec<Vec<f64>> {
        self.points.iter().map(|p| p.n.clone()).collect()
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
        if self.output_stress {
            f.push(FieldSpec::element(
                format!("{}_ip_stress", self.name),
                6 * self.points.len(),
            ));
        }
        if self.output_strain {
            f.push(FieldSpec::element(
                format!("{}_ip_strain", self.name),
                6 * self.points.len(),
            ));
        }
        f.extend((self.tables().into_iter()).map(|(name, v)| FieldSpec::global(name, v.len())));
        if self.shape.dim() == 2 && !self.is_axisymmetric() {
            f.push(FieldSpec::element("thickness", 1).with_default(1.0));
        }
        if let Some(c) = self.commit_kernel() {
            f.extend(c.fields());
        }
        if self.form.law.nonlocal() {
            // fails unless the model has a dof for the nonlocal variable
            f.push(FieldSpec::node(names::DISPLACEMENT, self.shape.dim() + 1));
            f.push(FieldSpec::element(implicit_gradient::LENGTH, 1));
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
        self.source(false)
    }
    /// Not for incompatible modes, which are condensed with the matrix, nor for a dof
    /// besides the displacements.
    fn product_wgsl(&self) -> Option<String> {
        let supported = self.num_modes().0 == 0 && !self.form.law.nonlocal();
        supported.then(|| self.source(true))
    }
    fn on_device(&self) -> bool {
        self.form.law.host().is_none() || self.host_values().is_some()
    }
    fn host_points(&self) -> Option<&dyn HostPoints> {
        self.host_values().map(|_| self as &dyn HostPoints)
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        self.form.has_cpu().then_some(self as &dyn CpuElementKernel)
    }
}

impl Solid {
    /// Coordinates and displacements of the nodes, and the thickness.
    fn element_data(&self, data: &GlobalData, e: usize) -> (Vec<[f64; 3]>, Vec<[f64; 3]>, f64) {
        let dim = self.shape.dim();
        let at_nodes = |name: &str| -> Vec<[f64; 3]> {
            let f = data.field(name).unwrap();
            (data.element_nodes(e).iter())
                .map(|&n| [0, 1, 2].map(|c| if c < dim { f.get(n as usize, c) } else { 0.0 }))
                .collect()
        };
        let thickness = match dim {
            2 if !self.is_axisymmetric() => data.field("thickness").unwrap().get(e, 0),
            _ => 1.0,
        };
        (
            at_nodes(names::COORDS),
            at_nodes(names::DISPLACEMENT),
            thickness,
        )
    }
    /// How results of a law on the host get to the device. `None` if the law has WGSL, or if
    /// the element iterates with it: for incompatible modes and in plane stress.
    fn host_values(&self) -> Option<HostValues> {
        let law = self.form.law.host()?;
        let supported = self.num_modes().0 == 0
            && !self.form.plane_stress
            && !self.form.law.nonlocal()
            && self.form.kin.num_state() == 0;
        supported.then_some(HostValues {
            nqp: self.points.len(),
            symmetric: law.symmetric,
        })
    }
    fn form_wgsl(&self) -> String {
        (self.form).wgsl_with(&self.name, "solid", self.host_values().as_ref())
    }
    /// History variables whose averages the device computes.
    fn device_averages(&self) -> Vec<(&str, usize)> {
        match self.form.law.host() {
            Some(_) => Vec::new(),
            None => self.form.law.averages(),
        }
    }
    /// The displacement gradient that the law gets at every point, and the volume of the point.
    /// Not for incompatible modes.
    fn displacement_gradients(&self, data: &GlobalData, e: usize) -> Vec<([[f64; 3]; 3], f64)> {
        let (x, u, thickness) = self.element_data(data, e);
        let (dim, nen) = (self.shape.dim(), x.len());
        let axisymmetric = self.is_axisymmetric();
        let points: Cow<[Point]> = match &self.composite {
            Some(c) => c.points(dim, &x, axisymmetric).into(),
            None => self.points.as_slice().into(),
        };
        if self.averages_dilatation() {
            let finite = self.form.kin.terms().geometric;
            let points = self.dilatation_points(&points, (&x, &u), thickness);
            let (_, mean) = mean_dilatation(&points);
            return (points.iter())
                .map(|p| (p.averaged(mean, finite).1, p.vol))
                .collect();
        }
        let mean = self.mean.as_ref().map(|full| mean_gradients(&x, full));
        let mut g = vec![[0.0; 3]; nen];
        (points.iter())
            .map(|p| {
                let mut vol = thickness;
                match &mean {
                    Some((mean, volume)) => {
                        g.copy_from_slice(mean);
                        vol *= volume;
                    }
                    None => vol *= gradients(dim, &x, &p.dn, &mut g) * p.weight,
                }
                let mut h = mat3(|i, j| (0..nen).map(|a| u[a][i] * g[a][j]).sum());
                if axisymmetric {
                    let r = radius(&p.n, &x);
                    vol *= TAU * r;
                    h[2][2] = p.n.iter().zip(&u).map(|(n, u)| n / r * u[0]).sum();
                }
                (h, vol)
            })
            .collect()
    }
}

impl HostPoints for Solid {
    fn field(&self) -> FieldSpec {
        let v = self.host_values().expect("a law on the host");
        FieldSpec::element(v.name(), v.len())
    }
    fn parallel(&self) -> bool {
        self.form.law.host().is_some_and(|l| l.parallel)
    }
    fn evaluate(&self, data: &GlobalData, e: usize, values: &mut [f64]) -> HostWrites {
        let (mut points, volumes) = self.material_points(data, e);
        let law = self.form.law.cpu().expect("a law on the host");
        points.iter_mut().for_each(|mp| law.evaluate(data, mp));
        self.store_points(points, &volumes, values)
    }
    fn evaluate_all(
        &self,
        data: &GlobalData,
        elems: Range<usize>,
        values: &mut [f64],
    ) -> Vec<HostWrites> {
        let law = self.form.law.cpu().expect("a law on the host");
        let ncomp = self.field().ncomp;
        if !law.batches() {
            let run = |(i, v): (usize, &mut [f64])| self.evaluate(data, elems.start + i, v);
            return match self.parallel() {
                true => values.par_chunks_mut(ncomp).enumerate().map(run).collect(),
                false => values.chunks_mut(ncomp).enumerate().map(run).collect(),
            };
        }
        // all but the law on all cores
        let elements: Vec<_> = (elems.into_par_iter())
            .map(|e| self.material_points(data, e))
            .collect();
        let (points, volumes): (Vec<_>, Vec<_>) = elements.into_iter().unzip();
        let count = points.first().map_or(1, Vec::len);
        let mut points: Vec<MaterialPoint> = points.into_iter().flatten().collect();
        law.evaluate_batch(data, &mut points);
        (points.par_chunks(count))
            .zip(&volumes)
            .zip(values.par_chunks_mut(ncomp))
            .map(|((points, volumes), v)| self.store_points(points.to_vec(), volumes, v))
            .collect()
    }
}

impl Solid {
    /// The points of an element before the law is called, and their volumes. Hourglass control
    /// has one more, for the shear modulus.
    fn material_points(&self, data: &GlobalData, e: usize) -> (Vec<MaterialPoint>, Vec<f64>) {
        let ns = self.form.num_state(); // that of the law alone, see `host_values`
        let old = match ns {
            0 => &[][..],
            _ => {
                let name = format!("{}_state_old", self.name);
                data.field(&name).unwrap().entity(e)
            }
        };
        let kin = self.form.kin.cpu().expect("checked in ElementKernel::cpu");
        let (mut points, mut volumes) = (Vec::new(), Vec::new());
        for (q, (h, volume)) in (self.displacement_gradients(data, e).into_iter()).enumerate() {
            let mut kp = KinematicPoint::new(e, q, h, Vec::new());
            kin.evaluate(data, &mut kp);
            points.push(MaterialPoint {
                elem: e,
                qp: q,
                strain: kp.strain,
                def_grad: kp.def_grad,
                stress: [0.0; 6],
                tangent: [[0.0; 6]; 6],
                state: old[q * ns..(q + 1) * ns].to_vec(),
            });
            volumes.push(volume);
        }
        if self.hourglass.is_some() {
            points.push(self.form.undeformed_point(e));
        }
        (points, volumes)
    }

    /// The values for the device and those to store, from the results of the law.
    fn store_points(
        &self,
        mut points: Vec<MaterialPoint>,
        volumes: &[f64],
        values: &mut [f64],
    ) -> HostWrites {
        let layout = self.host_values().expect("a law on the host");
        let last = values.last_mut().expect("never empty");
        *last = match self.hourglass {
            Some(_) => mean_shear_modulus(&points.pop().expect("one more")),
            None => 0.0,
        };
        let averages = self.form.law.averages();
        let (mut avg, mut volume) = (vec![0.0; averages.len()], 0.0);
        let mut state = Vec::new();
        for ((mp, vol), out) in (points.into_iter().zip(volumes))
            .zip(values.chunks_mut(layout.stride()))
        {
            layout.write(&mp, out);
            for (a, (_, var)) in avg.iter_mut().zip(&averages) {
                *a += vol * mp.state[*var];
            }
            volume += vol;
            state.extend(mp.state);
        }
        let mut writes: HostWrites = (averages.iter().zip(avg))
            .map(|((name, _), a)| (name.to_string(), vec![a / volume]))
            .collect();
        if self.form.num_state() > 0 {
            writes.push((format!("{}_state", self.name), state));
        }
        writes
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
        let axisymmetric = self.is_axisymmetric();
        let (x, mut u, thickness) = self.element_data(data, e);

        // incompatible modes follow the nodes in `u`, `g` and the element matrix
        let (nim, na) = self.num_modes();
        let nt = nen + nim;
        u.resize(nt, [0.0; 3]);
        let modes = (nim > 0).then(|| Modes::new(self.shape, &x, &self.points, axisymmetric));

        let mean = self.mean.as_ref().map(|full| mean_gradients(&x, full));
        let points: Cow<[Point]> = match &self.composite {
            Some(c) => c.points(dim, &x, axisymmetric).into(),
            None => self.points.as_slice().into(),
        };

        let corners = self.corners();
        let mut nonlocal = (corners.as_ref()).map(|c| Nonlocal::new(c, data, e, nen * dim));

        let averages = self.form.law.averages();
        let first = self.form.kin.num_state(); // the law's history follows
        let mut last = 0.0;
        let (mut state, mut sig, mut avg, mut volume);
        for iter in 0.. {
            out.ke = vec![0.0; (nt * dim) * (nt * dim)];
            out.re = vec![0.0; nt * dim];
            state = Vec::with_capacity(self.points.len() * ns);
            (sig, volume) = ([0.0; 6], 0.0);
            avg = vec![0.0; averages.len()];
            let mut g = vec![[0.0; 3]; nt];
            let mut reduced = Vec::new(); // gradients at the reduced points
            let averaged = match self.averages_dilatation() {
                true => self.add_mean_dilatation(
                    data,
                    e,
                    &points,
                    (&x, &u),
                    thickness,
                    state_old,
                    &mut state,
                    out,
                ),
                false => Vec::new(),
            };
            let mut point_stress = Vec::new();
            let mut point_strain = Vec::new();
            for (q, (stress, strain, vol)) in averaged.iter().enumerate() {
                if self.output_stress {
                    point_stress.extend_from_slice(stress);
                }
                if self.output_strain {
                    point_strain.extend_from_slice(strain);
                }
                for c in 0..6 {
                    sig[c] += vol * stress[c];
                }
                for (a, (_, var)) in avg.iter_mut().zip(&averages) {
                    *a += vol * state[q * ns + first + var];
                }
                volume += vol;
            }
            // the loop above has done all of them with mean dilatation
            for (q, point) in points.iter().enumerate().skip(averaged.len()) {
                let (det, weight) = match &mean {
                    Some((mean, volume)) => {
                        g.copy_from_slice(mean);
                        (1.0, *volume)
                    }
                    None => (gradients(dim, &x, &point.dn, &mut g[..nen]), point.weight),
                };
                let mut vol = det * weight * thickness;
                let mut hoop = Vec::new();
                let mut r = 1.0;
                if axisymmetric {
                    r = radius(&point.n, &x);
                    vol *= TAU * r;
                    hoop.extend(point.n.iter().map(|n| n / r));
                }
                if let Some(m) = &modes {
                    m.add(&point.xi, det * r, &mut g[nen..], &mut hoop);
                }
                if self.hourglass.is_some() && mean.is_none() {
                    reduced.push(g.clone());
                }
                let (stress, strain) = self.form.add_point(
                    &self.name,
                    data,
                    (e, q),
                    dim,
                    &u,
                    &mut g,
                    axisymmetric.then_some(&hoop),
                    vol,
                    state_old,
                    &mut state,
                    nonlocal.as_mut(),
                    out,
                );
                if self.output_stress {
                    point_stress.extend_from_slice(&stress);
                }
                if self.output_strain {
                    point_strain.extend_from_slice(&strain);
                }
                for c in 0..6 {
                    sig[c] += vol * stress[c];
                }
                for (a, (_, var)) in avg.iter_mut().zip(&averages) {
                    *a += vol * state[q * ns + first + var];
                }
                volume += vol;
            }
            if self.composite.is_some() {
                reduced = points.iter().map(|p| p.dn.clone()).collect();
            }
            if let Some(h) = &self.hourglass {
                let mu = self.form.shear_modulus(data, e) * thickness;
                match &mean {
                    Some((g, volume)) => {
                        add_gamma_stabilization(h.coefficient * mu * volume, &x, &u, g, out)
                    }
                    None => h.add(mu, dim, axisymmetric, &x, &u, &reduced, out),
                }
            }
            if nim > 0 {
                let step = condense(nen * dim, na, nt * dim, out);
                let spread = (u[..nen].iter())
                    .flat_map(|v| (0..dim).map(|i| v[i] - u[0][i]))
                    .collect::<Vec<_>>();
                let size = max_abs(&spread).max(max_abs(u[nen..].as_flattened()));
                let d = max_abs(&step);
                let converged = d <= 64.0 * f64::EPSILON * size
                    || (iter > 1 && d >= 0.5 * last && d <= 1e-3 * size);
                if !converged && iter + 1 < MAX_MODE_ITER && step.iter().all(|s| s.abs() <= 1e30) {
                    for (i, s) in step.iter().enumerate() {
                        u[nen + i / dim][i % dim] -= s;
                    }
                    last = d;
                    continue;
                }
                if !converged {
                    out.re.fill(f64::INFINITY); // no solution
                }
            }
            spread_dofs(nen, dim, data.ndof_per_node, out);
            if let Some(n) = &nonlocal {
                n.finish(dim, out);
            }
            if self.output_stress {
                out.field_writes
                    .push((format!("{}_ip_stress", self.name), point_stress));
            }
            if self.output_strain {
                out.field_writes
                    .push((format!("{}_ip_strain", self.name), point_strain));
            }
            let stress = sig.map(|s| s / volume).to_vec();
            out.field_writes.push(("stress".into(), stress));
            for ((name, _), a) in averages.iter().zip(avg) {
                out.field_writes.push((name.to_string(), vec![a / volume]));
            }
            if ns > 0 {
                out.field_writes
                    .push((format!("{}_state", self.name), state));
            }
            return;
        }
    }
}

/// Leave room in the element matrix and residual for further dofs of the nodes, which follow
/// the `dim` displacements.
fn spread_dofs(nen: usize, dim: usize, ndof: usize, out: &mut ElementOutput) {
    if ndof == dim {
        return;
    }
    let (old, new) = (nen * dim, nen * ndof);
    let at = |i: usize| i / dim * ndof + i % dim;
    let (mut ke, mut re) = (vec![0.0; new * new], vec![0.0; new]);
    for i in 0..old {
        re[at(i)] = out.re[i];
        for j in 0..old {
            ke[at(i) * new + at(j)] = out.ke[i * old + j];
        }
    }
    (out.ke, out.re) = (ke, re);
}

/// Geometry of the incompatible modes; see the [module docs](self).
struct Modes {
    /// `grad(xi_m)` at the centre.
    grad: Vec<[f64; 3]>,
    /// Jacobian determinant there, times the radius `r` if axisymmetric.
    det: f64,
    /// Radius at the centre if axisymmetric.
    r: Option<f64>,
}

impl Modes {
    fn new(shape: Shape, x: &[[f64; 3]], points: &[Point], axisymmetric: bool) -> Self {
        let dim = shape.dim();
        let (n, dn) = shape.eval([0.0; 3]);
        let mut g = vec![[0.0; 3]; n.len()];
        let mut det = gradients(dim, x, &dn, &mut g);
        debug_assert_eq!(points.len(), 1 << dim);
        let nodes = shape.node_coords();
        let grad = (0..dim)
            .map(|m| [0, 1, 2].map(|i| nodes.iter().zip(&g).map(|(s, g)| s[m] * g[i]).sum()))
            .collect();
        let r = axisymmetric.then(|| radius(&n, x));
        det *= r.unwrap_or(1.0);
        Self { grad, det, r }
    }
    /// Gradients of the modes at the point `xi`, where the determinant (times
    /// radius) is `det`, and their part in `h_zz`, which is appended to `hoop`.
    fn add(&self, xi: &[f64; 3], det: f64, g: &mut [[f64; 3]], hoop: &mut Vec<f64>) {
        let scale = self.det / det;
        for (m, grad) in self.grad.iter().enumerate() {
            g[m] = grad.map(|v| scale * xi[m] * v);
        }
        if let Some(r) = self.r {
            g[2] = [0.0; 3];
            // dividing by a length makes the amplitude a displacement
            hoop.extend([0.0, 0.0, scale * xi[0] * xi[1] / r]);
        }
    }
}

/// Eliminate the `na` amplitudes that follow the first `nd` of `n` unknowns from
/// `out`. Returns `K_aa^-1 R_a`, the negative Newton step of the amplitudes.
fn condense(nd: usize, na: usize, n: usize, out: &mut ElementOutput) -> Vec<f64> {
    let (ke, re) = (&out.ke, &out.re);
    // [K_aa | K_au | R_a], solved by elimination with pivoting
    let mut m: Vec<Vec<f64>> = (nd..nd + na)
        .map(|i| {
            let row = &ke[i * n..(i + 1) * n];
            [&row[nd..nd + na], &row[..nd], &re[i..i + 1]].concat()
        })
        .collect();
    for s in 0..na {
        let p = (s..na).fold(s, |p, i| if m[i][s].abs() > m[p][s].abs() { i } else { p });
        m.swap(s, p);
        let d = m[s][s];
        m[s].iter_mut().for_each(|v| *v /= d);
        let pivot = m[s].clone();
        for (_, row) in m.iter_mut().enumerate().filter(|(i, _)| *i != s) {
            let f = row[s];
            row.iter_mut().zip(&pivot).for_each(|(v, p)| *v -= f * p);
        }
    }
    let mut k = Vec::with_capacity(nd * nd);
    let mut r = Vec::with_capacity(nd);
    for i in 0..nd {
        let kua = &ke[i * n + nd..i * n + nd + na];
        let minus = |j: usize| kua.iter().zip(&m).map(|(k, m)| k * m[na + j]).sum::<f64>();
        k.extend((0..nd).map(|j| ke[i * n + j] - minus(j)));
        r.push(re[i] - minus(nd));
    }
    (out.ke, out.re) = (k, r);
    m.iter().map(|row| row[na + nd]).collect()
}

/// `exp(t) - 1` from `s = J_mean / J - 1`: the root of `(1 + c)^3 = 1 + s`, without
/// cancellation for small `s`. Newton's method converges from above for every `s > -1`.
const MAX_ROOT_ITER: usize = 60;
fn cbrt_minus_one(s: f64) -> f64 {
    let mut c = s / 3.0;
    for _ in 0..MAX_ROOT_ITER {
        let d = (((c + 3.0) * c + 3.0) * c - s) / (3.0 * (1.0 + c) * (1.0 + c));
        c -= d;
        if d.abs() <= f64::EPSILON * c.abs() {
            break;
        }
    }
    c
}

/// `det(I + h) - 1` without cancellation.
fn det_minus_one(h: &[[f64; 3]; 3]) -> f64 {
    let c = cofactor(h);
    h[0][0] + h[1][1] + h[2][2] + c[0][0] + c[1][1] + c[2][2] + dot(h[0], c[0])
}

/// What the averages need of an integration point.
struct DilatationPoint {
    /// `dN_a/dX`
    g: Vec<[f64; 3]>,
    /// `n_a = N_a / r` if axisymmetric, else empty.
    hoop: Vec<f64>,
    vol: f64,
    h: [[f64; 3]; 3],
    /// Spatial gradients in the plane or space, without the hoop part.
    z: Vec<[f64; 3]>,
    /// Hoop part, `n_a / F_zz`.
    zh: Vec<f64>,
    /// `div u` or `J - 1`.
    dilatation: f64,
}

/// Volume and average dilatation of the undeformed element.
fn mean_dilatation(points: &[DilatationPoint]) -> (f64, f64) {
    let volume: f64 = points.iter().map(|p| p.vol).sum();
    let sum = points.iter().map(|p| p.vol * p.dilatation).sum::<f64>();
    (volume, sum / volume)
}

impl DilatationPoint {
    /// The displacement gradient with the average dilatation `mean`, and the factor of the
    /// deformation gradient.
    fn averaged(&self, mean: f64, finite: bool) -> (f64, [[f64; 3]; 3]) {
        let c = match finite {
            true => cbrt_minus_one((mean - self.dilatation) / (1.0 + self.dilatation)),
            false => (mean - self.dilatation) / 3.0,
        };
        let scale = if finite { 1.0 + c } else { 1.0 };
        let h = mat3(|i, j| {
            let more = if finite { c * self.h[i][j] } else { 0.0 };
            self.h[i][j] + more + c * IDENTITY[i][j]
        });
        (scale, h)
    }

    /// `z_a` with the hoop part.
    fn gradient(&self, a: usize) -> [f64; 3] {
        let z = self.z[a];
        [z[0] + self.zh.get(a).unwrap_or(&0.0), z[1], z[2]]
    }
}

impl Solid {
    /// Gradients, volume and dilatation at the points.
    fn dilatation_points(
        &self,
        points: &[Point],
        (x, u): (&[[f64; 3]], &[[f64; 3]]),
        thickness: f64,
    ) -> Vec<DilatationPoint> {
        let (dim, nen) = (self.shape.dim(), x.len());
        // the kinematics of finite strain are those with a geometric stiffness
        let finite = self.form.kin.terms().geometric;
        (points.iter())
            .map(|p| {
                let mut g = vec![[0.0; 3]; nen];
                let mut vol = gradients(dim, x, &p.dn, &mut g) * p.weight * thickness;
                let mut h = mat3(|i, j| (0..nen).map(|a| u[a][i] * g[a][j]).sum());
                let mut hoop = Vec::new();
                if self.is_axisymmetric() {
                    let r = radius(&p.n, x);
                    vol *= TAU * r;
                    hoop.extend(p.n.iter().map(|n| n / r));
                    h[2][2] = hoop.iter().zip(u).map(|(n, u)| n * u[0]).sum();
                }
                let (mut z, mut zh) = (g.clone(), hoop.clone());
                let mut dilatation = h[0][0] + h[1][1] + h[2][2];
                if finite {
                    dilatation = det_minus_one(&h);
                    let f = mat3(|i, j| h[i][j] + IDENTITY[i][j]);
                    let fit = cofactor(&f).map(|r| r.map(|v| v / (1.0 + dilatation)));
                    z.iter_mut().for_each(|z| *z = mat_vec(&fit, *z));
                    zh.iter_mut().for_each(|n| *n /= f[2][2]);
                }
                DilatationPoint {
                    g,
                    hoop,
                    vol,
                    h,
                    z,
                    zh,
                    dilatation,
                }
            })
            .collect()
    }

    /// Force, stiffness, stress and history of element `e` with the nodes `x`, `u`. Returns
    /// the stress, strain and volume of every integration point.
    #[allow(clippy::too_many_arguments)]
    fn add_mean_dilatation(
        &self,
        data: &GlobalData,
        e: usize,
        points: &[Point],
        (x, u): (&[[f64; 3]], &[[f64; 3]]),
        thickness: f64,
        state_old: &[f64],
        state: &mut Vec<f64>,
        out: &mut ElementOutput,
    ) -> Vec<([f64; 6], [f64; 6], f64)> {
        let (dim, nen) = (self.shape.dim(), x.len());
        let (nd, ns) = (nen * dim, self.form.num_state());
        // the kinematics of finite strain are those with a geometric stiffness
        let finite = self.form.kin.terms().geometric;

        let points = self.dilatation_points(points, (x, u), thickness);

        // averages over the undeformed element, and of the gradients over the deformed one
        let (volume, mean) = mean_dilatation(&points);
        let weight = |p: &DilatationPoint| match finite {
            true => p.vol * (1.0 + p.dilatation) / (volume * (1.0 + mean)),
            false => p.vol / volume,
        };
        let m: Vec<[f64; 3]> = (0..nen)
            .map(|a| [0, 1, 2].map(|i| points.iter().map(|p| weight(p) * p.gradient(a)[i]).sum()))
            .collect();
        // the average would hide an inverted point
        let inverted = finite && !points.iter().all(|p| p.dilatation > -1.0);

        let mut stresses = Vec::with_capacity(points.len());
        let mut pressures = Vec::with_capacity(points.len());
        for (q, pt) in points.iter().enumerate() {
            let (scale, h) = pt.averaged(mean, finite);
            let old = &state_old[q * ns..(q + 1) * ns];
            let (kp, mp) = self.form.evaluate(&self.name, data, (e, q), h, old);
            state.extend_from_slice(&kp.state);
            state.extend_from_slice(&mp.state);
            assert_eq!(state.len(), (q + 1) * ns, "{}: state resized", self.name);

            let (a_map, p_map, w) = (&kp.disp_map, &kp.grad_map, pt.vol * kp.vol);
            let d = match finite {
                true => {
                    let f = mat3(|i, j| h[i][j] + IDENTITY[i][j]);
                    voigt_strain(&mul(&mul(&transpose(a_map), &f), &transpose(p_map)))
                }
                false => voigt_strain(&IDENTITY),
            };
            // stress : D, as D has engineering shear
            let p = w * (0..6).map(|i| mp.stress[i] * d[i]).sum::<f64>();
            let ws = mat3(|i, j| w * mp.stress[VOIGT[i][j]]);
            let y: Vec<[f64; 3]> = (0..nen)
                .map(|a| {
                    let z = pt.gradient(a);
                    [0, 1, 2].map(|i| (m[a][i] - z[i]) / 3.0)
                })
                .collect();
            let g: Vec<[f64; 3]> = (pt.g.iter())
                .map(|g| mat_vec(p_map, *g).map(|v| scale * v))
                .collect();
            let hoop = |a: usize| scale * p_map[2][2] * pt.hoop.get(a).unwrap_or(&0.0);

            // force without the part of y, and strain[i][k] for a unit displacement k
            let f: Vec<[f64; 3]> = (0..nen)
                .map(|a| {
                    let mut f = mat_vec(a_map, mat_vec(&ws, g[a]));
                    f[0] += a_map[2][2] * hoop(a) * ws[2][2];
                    f
                })
                .collect();
            let strain: Vec<[[f64; 3]; 6]> = (0..nen)
                .map(|a| {
                    let mut s = [[0.0; 3]; 6];
                    for k in 0..dim {
                        let mut v = voigt_strain(&mat3(|i, j| a_map[k][i] * g[a][j]));
                        if k == 0 {
                            v[2] += a_map[2][2] * hoop(a);
                        }
                        for i in 0..6 {
                            s[i][k] = v[i] + d[i] * y[a][k];
                        }
                    }
                    s
                })
                .collect();
            for a in 0..nen {
                for i in 0..dim {
                    out.re[dim * a + i] += f[a][i] + p * y[a][i];
                }
            }
            for b in 0..nen {
                let cb: [[f64; 3]; 6] = std::array::from_fn(|i| {
                    [0, 1, 2].map(|k| {
                        let c = &mp.tangent[i];
                        w * (0..6).map(|j| c[j] * strain[b][j][k]).sum::<f64>()
                    })
                });
                let sg = mat_vec(&ws, g[b]);
                for a in 0..nen {
                    for i in 0..dim {
                        for k in 0..dim {
                            let mut v = (0..6).map(|s| strain[a][s][i] * cb[s][k]).sum::<f64>();
                            if finite {
                                v += 2.0 * (y[a][i] * f[b][k] + f[a][i] * y[b][k])
                                    + 2.0 * p * y[a][i] * y[b][k];
                                if i == k {
                                    v += dot(g[a], sg);
                                }
                                if i == 0 && k == 0 {
                                    v += hoop(a) * hoop(b) * ws[2][2];
                                }
                            }
                            out.ke[(dim * a + i) * nd + dim * b + k] += v;
                        }
                    }
                }
            }
            stresses.push((mp.stress, kp.strain, pt.vol));
            pressures.push(p);
        }

        if finite {
            // p d2t = p/3 (mean(z_a z_b^T - T_ab) - m_a m_b^T + T_ab), T_ab = tr(dl_a dl_b)
            let total: f64 = pressures.iter().sum::<f64>() / 3.0;
            for (pt, p) in points.iter().zip(&pressures) {
                let on_mean = total * weight(pt);
                let on_point = p / 3.0 - on_mean;
                for a in 0..nen {
                    for b in 0..nen {
                        let (za, zb) = (pt.gradient(a), pt.gradient(b));
                        for i in 0..dim {
                            for k in 0..dim {
                                let mut t = pt.z[a][k] * pt.z[b][i];
                                if i == 0 && k == 0 && !pt.zh.is_empty() {
                                    t += pt.zh[a] * pt.zh[b];
                                }
                                out.ke[(dim * a + i) * nd + dim * b + k] +=
                                    on_mean * za[i] * zb[k] + on_point * t;
                            }
                        }
                    }
                }
            }
            for a in 0..nen {
                for b in 0..nen {
                    for i in 0..dim {
                        for k in 0..dim {
                            out.ke[(dim * a + i) * nd + dim * b + k] -= total * m[a][i] * m[b][k];
                        }
                    }
                }
            }
        }
        if inverted {
            out.re.fill(f64::INFINITY);
        }
        stresses
    }

    /// WGSL twin of [`Solid::add_mean_dilatation`], the whole element.
    /// The shader for `R` and `K`, or for the product of `K` with a vector.
    fn source(&self, product: bool) -> String {
        let nqp = self.points.len();
        let terms = self.form.kin.terms();
        let size = |used: bool| if used { nqp } else { 1 };
        let axisymmetric = self.is_axisymmetric();
        let thickness = match self.shape.dim() {
            2 if !axisymmetric => "thickness_get(e, 0u)",
            _ => "1.0",
        };
        let hourglass = match self.hourglass {
            Some(_) if self.mean.is_some() => GAMMA_WGSL,
            Some(_) => HOURGLASS_WGSL,
            None => NO_HOURGLASS_WGSL,
        };
        let nen = self.shape.num_nodes();
        let on = self.hourglass.is_some();
        let (mean, mean_wgsl) = match self.mean {
            Some(_) => (true, MEAN_WGSL),
            None => (false, NO_MEAN_WGSL),
        };
        let reduced = self.integration == Integration::Reduced && !mean;
        let nfull = match (&self.mean, &self.hourglass) {
            _ if self.composite.is_some() => self.composite.as_ref().map_or(0, |c| c.full.len()),
            (Some(full), _) => full.len(),
            (_, h) => h.as_ref().map_or(0, |h| h.full.len()),
        };
        let (nim, na) = self.num_modes();
        let nd = nen * self.shape.dim();
        let modes = nim > 0;
        // [K_aa | K_au | R_a]
        let naug = if modes { na + nd + 1 } else { 1 };
        let averages = self.device_averages();
        let (mut add_averages, mut store_averages) = (String::new(), String::new());
        if self.output_stress && !product {
            add_averages += &format!(
                "for (var c = 0u; c < 6u; c++) {{ {}_ip_stress_set(e, 6u*q+c, mp.stress[c]); }}\n",
                self.name
            );
        }
        if self.output_strain && !product {
            add_averages += &format!(
                "for (var c = 0u; c < 6u; c++) {{ {}_ip_strain_set(e, 6u*q+c, kp.strain[c]); }}\n",
                self.name
            );
        }
        for (i, (name, var)) in averages.iter().enumerate() {
            add_averages += &format!("                avg[{i}] += dvol * mp.state[{var}];\n");
            store_averages += &format!("    {name}_set(e, 0u, avg[{i}] / volume);\n");
        }
        if self.averages_dilatation() {
            return self.mean_dilatation_wgsl(thickness, &add_averages, &store_averages, product);
        }
        let mut helpers = format!(
            "const NAVG1: u32 = {}u;\nconst MEAN: bool = {mean};\nconst NEN_MEAN: u32 = {}u;\n\
             const INCOMPATIBLE: bool = {modes};\nconst AXISYMMETRIC: bool = {axisymmetric};\n\
             const TAU: real = {TAU:?};\nconst MAX_MODE_ITER: u32 = {MAX_MODE_ITER}u;\n\
             const NIM: u32 = {nim}u;\nconst NIM1: u32 = {}u;\nconst NA: u32 = {na}u;\nconst NA1: u32 = {}u;\n\
             const NT: u32 = {}u;\nconst ND: u32 = {nd}u;\nconst ND_INC: u32 = {}u;\nconst NAUG: u32 = {naug}u;\n\
             const NQP_INC: u32 = {}u;\nconst NQP_AX: u32 = {}u;\n{XI_WGSL}",
            averages.len().max(1),
            if mean { nen } else { 1 },
            nim.max(1),
            na.max(1),
            nen + nim,
            if modes { nd } else { 1 },
            size(modes),
            size(axisymmetric),
        );
        // shape functions are tabulated only where they are needed
        let composite = self.composite.is_some();
        for (name, prefix, used) in [
            ("solid_shape", self.prefix(reduced), axisymmetric),
            (
                "solid_shape_full",
                self.prefix(false),
                axisymmetric && (on || composite),
            ),
        ] {
            let value = match used {
                true if composite && name == "solid_shape" => "solid_cn[q * NEN + a]".into(),
                true => format!("{prefix}_shape_get(0u, q * NEN + a)"),
                false => "real(0.0)".into(),
            };
            helpers += &format!("fn {name}(q: u32, a: u32) -> real {{ return {value}; }}\n");
        }
        helpers += HOOP_WGSL;
        let mut add_nonlocal = "";
        let mut corner = String::new(); // before `solid_point`, which needs it
        if self.form.law.nonlocal() {
            add_nonlocal = NONLOCAL_WGSL;
            let nc = self.shape.corners().num_nodes();
            corner = format!("const NC: u32 = {nc}u;{CORNER_WGSL}");
            corner = corner.replace("SHAPE", &self.prefix(reduced));
        }
        format!(
            "const NEN: u32 = {nen}u;\nconst NQP: u32 = {nqp}u;\n\
             const NQP_GEO: u32 = {}u;\nconst NQP_DISP: u32 = {}u;\n\
             const USE_HOURGLASS: bool = {on};\nconst HOURGLASS: real = {:?};\n\
             const NFULL: u32 = {}u;\nconst NQP_HG: u32 = {}u;\nconst NEN2_HG: u32 = {}u;\n\
             {corner}{}// ---- element ----\n{helpers}{}",
            size(terms.geometric),
            size(terms.disp_map),
            self.hourglass.as_ref().map_or(0.0, |h| h.coefficient),
            nfull,
            size(on),
            if on { nen * nen } else { 1 },
            self.form_wgsl(),
            [
                if composite {
                    COMPOSITE_WGSL
                } else {
                    DSHAPE_WGSL
                },
                HELPERS_WGSL,
                if product { INCREMENT_WGSL } else { "" },
                if product { PRODUCT_WGSL } else { WGSL },
            ]
            .concat()
            .replace("SOLID_HOURGLASS", hourglass)
            .replace("SOLID_MEAN", mean_wgsl)
            .replace("SOLID_ADD_NONLOCAL", add_nonlocal)
            .replace("SOLID_ADD_AVERAGES", &add_averages)
            .replace("SOLID_STORE_AVERAGES", &store_averages)
            .replace("SHAPE", &self.prefix(reduced))
            .replace("FULL_", &format!("{}_", self.prefix(false)))
            .replace("THICKNESS", thickness),
        )
    }
    fn mean_dilatation_wgsl(
        &self,
        thickness: &str,
        add_averages: &str,
        store_averages: &str,
        product: bool,
    ) -> String {
        // both start with the average of the gradients
        let (average, _) = MEAN_DILATATION_WGSL
            .split_once(MEAN_DILATATION_POINTS)
            .expect("the loop over the points");
        let element = match product {
            true => [INCREMENT_WGSL, average, MEAN_DILATATION_PRODUCT_WGSL].concat(),
            false => MEAN_DILATATION_WGSL.to_string(),
        };
        let axisymmetric = self.is_axisymmetric();
        let table = match axisymmetric {
            true => format!("{}_shape_get(0u, q * NEN + a)", self.prefix(false)),
            false => "real(0.0)".into(),
        };
        let (composite, on) = (&self.composite, self.hourglass.is_some());
        let (nen, nqp) = (self.shape.num_nodes(), self.points.len());
        format!(
            "const NEN: u32 = {}u;\nconst NQP: u32 = {}u;\nconst NAVG1: u32 = {}u;\n\
             const AXISYMMETRIC: bool = {axisymmetric};\nconst TAU: real = {TAU:?};\n\
             const MAX_ROOT_ITER: u32 = {MAX_ROOT_ITER}u;\n\
             const USE_HOURGLASS: bool = {on};\nconst HOURGLASS: real = {:?};\nconst NEN_MEAN: u32 = 1u;\n\
             const NFULL: u32 = {}u;\nconst NQP_HG: u32 = {}u;\nconst NEN2_HG: u32 = {}u;\n\
             {}// ---- element ----\n\
             fn solid_shape(q: u32, a: u32) -> real {{ return {table}; }}\n\
             fn solid_shape_full(q: u32, a: u32) -> real {{ return {table}; }}\n{}",
            nen,
            nqp,
            self.device_averages().len().max(1),
            self.hourglass.as_ref().map_or(0.0, |h| h.coefficient),
            composite.as_ref().map_or(0, |c| c.full.len()),
            if on { nqp } else { 1 },
            if on { nen * nen } else { 1 },
            self.form_wgsl(),
            [
                match composite {
                    Some(_) => COMPOSITE_WGSL,
                    None => DSHAPE_WGSL,
                },
                MEAN_DILATATION_HELPERS_WGSL,
                &element,
            ]
            .concat()
            .replace(
                "SOLID_HOURGLASS",
                match on {
                    true => HOURGLASS_WGSL,
                    false => NO_HOURGLASS_WGSL,
                },
            )
            .replace("FULL_", &format!("{}_", self.prefix(false)))
            .replace("SOLID_ADD_AVERAGES", add_averages)
            .replace("SOLID_STORE_AVERAGES", store_averages)
            .replace("SHAPE", &self.prefix(false))
            .replace("THICKNESS", thickness),
        )
    }
}

/// Accepts the current history: `state_old = state`.
pub(super) struct CommitState {
    pub name: String,
    pub state: String,
    pub state_old: String,
    ncomp: usize,
    nen: usize,
    dim: usize,
    /// The history has no copy on the device.
    on_host: bool,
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
        ([&self.state, &self.state_old].into_iter())
            .map(|name| FieldSpec {
                host_only: self.on_host,
                ..FieldSpec::element(name, self.ncomp)
            })
            .collect()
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
    fn on_device(&self) -> bool {
        !self.on_host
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

/// Short form of [`Solid`] with [`Shape::H8`], the 8-node hexahedron.
pub struct Hex8(Solid);

impl Hex8 {
    /// Small-strain element `h8_<law>`; see [`Solid::new`].
    pub fn new(law: impl ConstitutiveLaw + 'static) -> Self {
        Self(Solid::new(Shape::H8, law))
    }
    /// Element `h8_<kinematics>_<law>`; see [`Solid::with_kinematics`].
    pub fn with_kinematics(
        kin: impl Kinematics + 'static,
        law: impl ConstitutiveLaw + 'static,
    ) -> Result<Self> {
        Ok(Self(Solid::with_kinematics(Shape::H8, kin, law)?))
    }
    /// The same element with reduced integration and the default hourglass
    /// coefficient; `h8r_...` instead of `h8_...`. See the
    /// [module docs](self).
    pub fn reduced(self) -> Self {
        self.reduced_with(Shape::H8.hourglass())
    }
    /// [`Hex8::reduced`] with another hourglass coefficient. Zero turns the
    /// control off, which usually makes `K` singular.
    pub fn reduced_with(self, hourglass: f64) -> Self {
        Self(self.0.reduced_with(hourglass).expect("H8 can be reduced"))
    }
    /// Name of the kernel.
    pub fn name(&self) -> &str {
        self.0.name()
    }
}

/// [`SolidPlugin`] with [`Shape::H8`].
pub struct Hex8Plugin(SolidPlugin);

impl Hex8Plugin {
    /// See [`Hex8::new`].
    pub fn new(law: impl ConstitutiveLaw + 'static) -> Self {
        Hex8::new(law).into()
    }
    /// See [`Hex8::with_kinematics`].
    pub fn with_kinematics(
        kin: impl Kinematics + 'static,
        law: impl ConstitutiveLaw + 'static,
    ) -> Result<Self> {
        Ok(Hex8::with_kinematics(kin, law)?.into())
    }
}

impl From<Hex8> for Solid {
    fn from(e: Hex8) -> Self {
        e.0
    }
}

impl From<Hex8> for Hex8Plugin {
    fn from(e: Hex8) -> Self {
        Self(e.0.into())
    }
}

impl Plugin for Hex8Plugin {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        self.0.kernels()
    }
}

/// Plugin providing `h8_elastic`.
pub struct ElasticityPlugin;

impl Plugin for ElasticityPlugin {
    fn name(&self) -> &str {
        "linear-elasticity"
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![Arc::new(Solid::new(Shape::H8, LinearElastic))]
    }
}
