//! Shape functions, node order and quadrature of the [`Solid`](super::Solid)
//! elements.
//!
//! | | element | nodes | points | order integrated |
//! |---|---|---|---|---|
//! | [`T3`](Shape::T3) | linear triangle | 3 | 1 | 1 |
//! | [`T6`](Shape::T6) | quadratic triangle | 6 | 3 | 2 |
//! | [`T15`](Shape::T15) | quartic triangle | 15 | 12 | 6 |
//! | [`Q4`](Shape::Q4) | bilinear quadrilateral | 4 | 2x2 | 3 |
//! | [`Q8`](Shape::Q8) | serendipity quadrilateral | 8 | 3x3 | 5 |
//! | [`Q9`](Shape::Q9) | biquadratic quadrilateral | 9 | 3x3 | 5 |
//! | [`T4`](Shape::T4) | linear tetrahedron | 4 | 1 | 1 |
//! | [`T10`](Shape::T10) | quadratic tetrahedron | 10 | 4 | 2 |
//! | [`H8`](Shape::H8) | trilinear hexahedron | 8 | 2x2x2 | 3 |
//! | [`H20`](Shape::H20) | serendipity hexahedron | 20 | 3x3x3 | 5 |
//! | [`H27`](Shape::H27) | triquadratic hexahedron | 27 | 3x3x3 | 5 |
//! | [`W6`](Shape::W6) | linear wedge | 6 | 1x2 | 1 |
//! | [`W15`](Shape::W15) | quadratic wedge | 15 | 3x3 | 2 |
//! | [`P5`](Shape::P5) | linear pyramid | 5 | 2x2x1 | 1 |
//! | [`P13`](Shape::P13) | quadratic pyramid | 13 | 3x3x2 | 3 |
//!
//! # Node order
//!
//! That of the corresponding VTK cell, which is also the Abaqus order except
//! for the last seven nodes of the H27:
//!
//! * **T3, T6:** corners counter-clockwise; midside nodes of the edges 1-2, 2-3, 3-1.
//! * **T15:** corners counter-clockwise; three nodes on each of the edges 1-2, 2-3, 3-1, in
//!   this direction; three inside, the first one next to corner 1, and so on. The nodes are
//!   evenly spaced. This is VTK's Lagrange triangle of order 4.
//! * **Q4, Q8, Q9:** corners counter-clockwise; midside nodes of the edges
//!   1-2, 2-3, 3-4, 4-1; centre.
//! * **T4, T10:** corners, 4 on the side that 1-2-3 circle counter-clockwise;
//!   midside nodes of 1-2, 2-3, 3-1, 1-4, 2-4, 3-4.
//! * **H8, H20, H27:** corners `(-,-,-) (+,-,-) (+,+,-) (-,+,-) (-,-,+) (+,-,+)
//!   (+,+,+) (-,+,+)` in natural coordinates; midside nodes of the bottom edges
//!   1-2, 2-3, 3-4, 4-1, of the top edges 5-6, 6-7, 7-8, 8-5 and of the
//!   vertical edges 1-5, 2-6, 3-7, 4-8; then for H27 the centres of the
//!   faces -x, +x, -y, +y, -z, +z and of the element.
//! * **W6, W15:** the triangle 1-2-3, and 4-5-6 above it on the side that 1-2-3 circles
//!   counter-clockwise; midside nodes of 1-2, 2-3, 3-1, of 4-5, 5-6, 6-4 and of 1-4, 2-5, 3-6.
//! * **P5, P13:** the base 1-2-3-4, and the apex 5 on the side that the base circles
//!   counter-clockwise; midside nodes of 1-2, 2-3, 3-4, 4-1 and of 1-5, 2-5, 3-5, 4-5.
//!
//! # Wedges and pyramids
//!
//! They join triangles and quadrilaterals: a W6 fits H8, T4 and P5, and a W15 fits H20, T10 and P13,
//! if the faces have the same nodes. A wedge is a triangle in the first two natural
//! coordinates, `r, s >= 0, r + s <= 1`, times the line `-1 <= t <= 1`.
//!
//! The pyramid has the base `-1 <= r, s <= 1` at `t = 0` and the apex at `t = 1`. Polynomials alone
//! cannot fit the neighbours on all five faces. The shape functions are rational (Bedrosian,
//! IJNME 35, 1992), with `w = 1 - t`:
//!
//! ```text
//! P5     N_a = (w + r_a r) (w + s_a s) / (4 w),   N_5 = t
//! P13    each of these times a linear function
//! ```
//!
//! In `a = r / w`, `b = s / w` and `w` they and their derivatives are polynomials. The
//! points are therefore those of a product rule in these coordinates: Gauss-Legendre in `a`
//! and `b`, Gauss-Jacobi with the weight `w^2` in `w`. The gradients of a P5 do not depend
//! on `w`, so one point in that direction is enough. At the apex itself the derivatives
//! depend on the direction; [`Shape::eval`] gives those along the axis.
//!
//! # Reduced integration
//!
//! | | points | modes without strain | default hourglass coefficient |
//! |---|---|---|---|
//! | Q8 | 2x2 | 1 | none |
//! | Q9 | 2x2 | 3 | 0.1 |
//! | T10 | 1 | 18 | 1 |
//! | H8 | 1, average | 12 | 0.005 |
//! | H20 | 2x2x2 | 6 | none |
//! | H27 | 2x2x2 | 27 | 0.1 |
//!
//! See [`Solid::reduced`](super::Solid::reduced). There is none for T6, whose three points
//! are as few as it can have without modes that produce no strain, and none for T15, wedges and
//! pyramids.
//!
//! Quadrature points of quadrilaterals and hexahedra are numbered with the
//! first natural coordinate running fastest.

use super::common::{cross, dot};
use std::f64::consts::TAU;

/// Element shape and interpolation; see the [module docs](self).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    T3,
    T6,
    /// For [`Solid`](super::Solid), also with nonlocal laws, and [`Flow`](super::Flow).
    T15,
    Q4,
    Q8,
    Q9,
    T4,
    T10,
    /// [`Hex8`](super::Hex8) is a short form for elasticity.
    H8,
    H20,
    H27,
    /// Wedge, a triangle times a line.
    W6,
    W15,
    /// Pyramid on a quadrilateral.
    P5,
    P13,
}

/// Natural coordinates of the corners, midside nodes, faces and centre of a
/// hexahedron. The first 8 are those of [`Hex8`](super::Hex8).
const HEX: [[i8; 3]; 27] = [
    [-1, -1, -1],
    [1, -1, -1],
    [1, 1, -1],
    [-1, 1, -1],
    [-1, -1, 1],
    [1, -1, 1],
    [1, 1, 1],
    [-1, 1, 1],
    [0, -1, -1],
    [1, 0, -1],
    [0, 1, -1],
    [-1, 0, -1],
    [0, -1, 1],
    [1, 0, 1],
    [0, 1, 1],
    [-1, 0, 1],
    [-1, -1, 0],
    [1, -1, 0],
    [1, 1, 0],
    [-1, 1, 0],
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
    [0, 0, 0],
];
const QUAD: [[i8; 3]; 9] = [
    [-1, -1, 0],
    [1, -1, 0],
    [1, 1, 0],
    [-1, 1, 0],
    [0, -1, 0],
    [1, 0, 0],
    [0, 1, 0],
    [-1, 0, 0],
    [0, 0, 0],
];
/// Four times the barycentric coordinates of the nodes of a T15.
const TRI_15: [[u8; 3]; 15] = [
    [4, 0, 0],
    [0, 4, 0],
    [0, 0, 4],
    [3, 1, 0],
    [2, 2, 0],
    [1, 3, 0],
    [0, 3, 1],
    [0, 2, 2],
    [0, 1, 3],
    [1, 0, 3],
    [2, 0, 2],
    [3, 0, 1],
    [2, 1, 1],
    [1, 2, 1],
    [1, 1, 2],
];
/// Two-point Gauss rule: `(sign(x) x^2, weight)`.
const GAUSS_2: [(f64, f64); 2] = [(-1.0 / 3.0, 1.0), (1.0 / 3.0, 1.0)];
const GAUSS_3: [(f64, f64); 3] = [(-0.6, 5.0 / 9.0), (0.0, 8.0 / 9.0), (0.6, 5.0 / 9.0)];
/// The corners each midside node of a T10 lies between. The first three are those of a T6.
const TET_EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]];
const TRI_CORNERS: [[f64; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
/// Derivatives of the barycentric coordinates of a triangle.
const TRI_GRAD: [[f64; 3]; 3] = [[-1.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
/// The corners each midside node of a W15 lies between.
const WEDGE_EDGES: [[usize; 2]; 9] = [
    [0, 1],
    [1, 2],
    [2, 0],
    [3, 4],
    [4, 5],
    [5, 3],
    [0, 3],
    [1, 4],
    [2, 5],
];
/// The same of a P13.
const PYRAMID_EDGES: [[usize; 2]; 8] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [0, 4],
    [1, 4],
    [2, 4],
    [3, 4],
];
const TET_GRAD: [[f64; 3]; 4] = [
    [-1.0, -1.0, -1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

impl Shape {
    pub const ALL: [Shape; 15] = [
        Shape::T3,
        Shape::T6,
        Shape::T15,
        Shape::Q4,
        Shape::Q8,
        Shape::Q9,
        Shape::T4,
        Shape::T10,
        Shape::H8,
        Shape::H20,
        Shape::H27,
        Shape::W6,
        Shape::W15,
        Shape::P5,
        Shape::P13,
    ];

    /// Lower-case name, the start of the kernel names.
    pub fn name(self) -> &'static str {
        match self {
            Shape::T3 => "t3",
            Shape::T6 => "t6",
            Shape::T15 => "t15",
            Shape::Q4 => "q4",
            Shape::Q8 => "q8",
            Shape::Q9 => "q9",
            Shape::T4 => "t4",
            Shape::T10 => "t10",
            Shape::H8 => "h8",
            Shape::H20 => "h20",
            Shape::H27 => "h27",
            Shape::W6 => "w6",
            Shape::W15 => "w15",
            Shape::P5 => "p5",
            Shape::P13 => "p13",
        }
    }
    /// 2 or 3.
    pub fn dim(self) -> usize {
        match self {
            Shape::T3 | Shape::T6 | Shape::T15 | Shape::Q4 | Shape::Q8 | Shape::Q9 => 2,
            _ => 3,
        }
    }
    pub fn num_nodes(self) -> usize {
        match self {
            Shape::T3 => 3,
            Shape::Q4 | Shape::T4 => 4,
            Shape::P5 => 5,
            Shape::T6 | Shape::W6 => 6,
            Shape::Q8 | Shape::H8 => 8,
            Shape::Q9 => 9,
            Shape::T10 => 10,
            Shape::P13 => 13,
            Shape::T15 | Shape::W15 => 15,
            Shape::H20 => 20,
            Shape::H27 => 27,
        }
    }
    /// Whether the edges have nodes between the corners: the quadratic shapes and T15.
    pub fn is_quadratic(self) -> bool {
        self != self.corners()
    }
    /// The linear shape with the same corners, which are its first nodes.
    pub fn corners(self) -> Shape {
        match self {
            Shape::T3 | Shape::T6 | Shape::T15 => Shape::T3,
            Shape::Q4 | Shape::Q8 | Shape::Q9 => Shape::Q4,
            Shape::T4 | Shape::T10 => Shape::T4,
            Shape::H8 | Shape::H20 | Shape::H27 => Shape::H8,
            Shape::W6 | Shape::W15 => Shape::W6,
            Shape::P5 | Shape::P13 => Shape::P5,
        }
    }
    pub(crate) fn is_triangle(self) -> bool {
        matches!(self, Shape::T3 | Shape::T6 | Shape::T15)
    }
    pub(crate) fn is_tetrahedron(self) -> bool {
        matches!(self, Shape::T4 | Shape::T10)
    }
    pub(crate) fn is_wedge(self) -> bool {
        matches!(self, Shape::W6 | Shape::W15)
    }
    pub(crate) fn is_pyramid(self) -> bool {
        matches!(self, Shape::P5 | Shape::P13)
    }
    /// Triangle or tetrahedron.
    pub(crate) fn is_simplex(self) -> bool {
        self.is_triangle() || self.is_tetrahedron()
    }
    /// Derivatives of the barycentric coordinates of a [simplex](Self::is_simplex), one for
    /// each corner.
    fn barycentric(self) -> &'static [[f64; 3]] {
        if self.is_triangle() {
            &TRI_GRAD
        } else {
            &TET_GRAD
        }
    }

    /// Natural coordinates of the nodes: `[-1, 1]` in each direction, or
    /// `r, s, t >= 0, r + s + t <= 1` for triangles and tetrahedra; those of wedges and pyramids
    /// are in the [module docs](self). Unused ones are zero.
    pub fn node_coords(self) -> Vec<[f64; 3]> {
        let n = self.num_nodes();
        if self == Shape::T15 {
            return TRI_15
                .map(|[_, r, s]| [r, s, 0].map(|i| f64::from(i) / 4.0))
                .to_vec();
        }
        if self.is_simplex() {
            let mut nodes = vec![[0.0; 3]];
            nodes.extend(&self.barycentric()[1..]);
            for &[a, b] in &TET_EDGES[..n - nodes.len()] {
                nodes.push([0, 1, 2].map(|i| 0.5 * (nodes[a][i] + nodes[b][i])));
            }
            return nodes;
        }
        if self.is_wedge() || self.is_pyramid() {
            let (mut nodes, edges) = match self.is_wedge() {
                true => {
                    let level = |t| TRI_CORNERS.map(|[r, s]| [r, s, t]);
                    ([level(-1.0), level(1.0)].concat(), &WEDGE_EDGES[..])
                }
                false => {
                    let mut x: Vec<_> = QUAD[..4].iter().map(|x| x.map(f64::from)).collect();
                    x.push([0.0, 0.0, 1.0]);
                    (x, &PYRAMID_EDGES[..])
                }
            };
            for &[a, b] in &edges[..n - nodes.len()] {
                nodes.push([0, 1, 2].map(|i| 0.5 * (nodes[a][i] + nodes[b][i])));
            }
            return nodes;
        }
        let table: &[[i8; 3]] = if self.dim() == 2 { &QUAD } else { &HEX };
        table[..n].iter().map(|x| x.map(f64::from)).collect()
    }

    /// Integration points: natural coordinates and weight. The weights add up
    /// to the volume of the reference element.
    pub fn quadrature(self) -> Vec<([f64; 3], f64)> {
        let line: &[(f64, f64)] = match self {
            Shape::T3 => return vec![([1.0 / 3.0, 1.0 / 3.0, 0.0], 0.5)],
            Shape::T6 => {
                return [[1.0, 1.0], [4.0, 1.0], [1.0, 4.0]]
                    .map(|[r, s]| ([r / 6.0, s / 6.0, 0.0], 1.0 / 6.0))
                    .to_vec();
            }
            Shape::T15 => {
                // 12 points, Dunavant (1985)
                return symmetric_points(
                    &[],
                    &[
                        [0.249_286_745_170_910_42, 0.116_786_275_726_379_37],
                        [0.063_089_014_491_502_23, 0.050_844_906_370_206_82],
                    ],
                    &[[
                        0.310_352_451_033_784_4,
                        0.053_145_049_844_816_95,
                        0.082_851_075_618_373_58,
                    ]],
                );
            }
            Shape::T4 => return vec![([0.25; 3], 1.0 / 6.0)],
            Shape::T10 => {
                let b = (5.0 - 5f64.sqrt()) / 20.0;
                return (0..4)
                    .map(|q| {
                        let x = |i| if i + 1 == q { 1.0 - 3.0 * b } else { b };
                        ([x(0), x(1), x(2)], 1.0 / 24.0)
                    })
                    .collect();
            }
            Shape::W6 => return wedge_rule(&Shape::T3.quadrature(), &GAUSS_2),
            Shape::W15 => return wedge_rule(&Shape::T6.quadrature(), &GAUSS_3),
            Shape::P5 => return pyramid_rule(Shape::Q4, &[(0.75, 1.0 / 3.0)]),
            Shape::P13 => return pyramid_rule(Shape::Q8, &jacobi_2()),
            Shape::Q4 | Shape::H8 => &GAUSS_2,
            _ => &GAUSS_3,
        };
        self.tensor_rule(line)
    }

    /// Integration points for products of shape functions, such as a mass matrix:
    /// [`quadrature`](Self::quadrature), but more points for triangles, tetrahedra, wedges and
    /// pyramids. Exact to order 2 for T3, T4 and W6, 3 for P5, 5 for T6, T10, W15 and
    /// P13, and 8 for T15.
    pub(crate) fn mass_quadrature(self) -> Vec<([f64; 3], f64)> {
        match self {
            Shape::T3 => Shape::T6.quadrature(),
            Shape::T6 => {
                // 7 points, Radon (1948)
                let mut points = vec![([1.0 / 3.0, 1.0 / 3.0, 0.0], 9.0 / 80.0)];
                for root in [15f64.sqrt(), -15f64.sqrt()] {
                    let (a, w) = ((6.0 + root) / 21.0, (155.0 + root) / 2400.0);
                    let b = 1.0 - 2.0 * a;
                    points.extend([[a, a], [a, b], [b, a]].map(|[r, s]| ([r, s, 0.0], w)));
                }
                points
            }
            Shape::T15 => {
                // 16 points, Dunavant (1985)
                symmetric_points(
                    &[0.144_315_607_677_787_17],
                    &[
                        [0.459_292_588_292_723_2, 0.095_091_634_267_284_62],
                        [0.170_569_307_751_760_2, 0.103_217_370_534_718_25],
                        [0.050_547_228_317_030_98, 0.032_458_497_623_198_08],
                    ],
                    &[[
                        0.263_112_829_634_638_1,
                        0.008_394_777_409_957_605,
                        0.027_230_314_174_434_994,
                    ]],
                )
            }
            Shape::T4 => Shape::T10.quadrature(),
            Shape::T10 => {
                // 14 points, Walkington (2000), in barycentric coordinates
                let mut points = Vec::new();
                for (a, w) in [
                    (0.310_885_919_263_300_6, 0.112_687_925_718_015_85),
                    (0.092_735_250_310_891_23, 0.073_493_043_116_361_95),
                ] {
                    points.extend((0..4).map(|q| {
                        let x = |i: usize| if i + 1 == q { 1.0 - 3.0 * a } else { a };
                        ([x(0), x(1), x(2)], w / 6.0)
                    }));
                }
                let (a, w) = (0.045_503_704_125_649_65, 0.042_546_020_777_081_466);
                for i in 0..4 {
                    for j in 0..i {
                        let x = |k: usize| if k + 1 == i + 1 || k == j { a } else { 0.5 - a };
                        points.push(([x(1), x(2), x(3)], w / 6.0));
                    }
                }
                points
            }
            Shape::W6 => wedge_rule(&Shape::T3.mass_quadrature(), &GAUSS_2),
            Shape::W15 => wedge_rule(&Shape::T6.mass_quadrature(), &GAUSS_3),
            Shape::P5 => pyramid_rule(Shape::Q4, &jacobi_2()),
            Shape::P13 => pyramid_rule(Shape::Q8, &JACOBI_3),
            _ => self.quadrature(),
        }
    }

    /// Integration points of the reduced element, `None` for T3, T6, T15, Q4, T4, wedges
    /// and pyramids, and for H8, which averages over the element instead.
    pub fn reduced_quadrature(self) -> Option<Vec<([f64; 3], f64)>> {
        match self {
            Shape::T3 | Shape::T6 | Shape::T15 | Shape::Q4 | Shape::T4 | Shape::H8 => None,
            Shape::W6 | Shape::W15 | Shape::P5 | Shape::P13 => None,
            Shape::T10 => Some(Shape::T4.quadrature()),
            _ => Some(self.tensor_rule(&GAUSS_2)),
        }
    }

    /// Interpolation from the [reduced points](Self::reduced_quadrature) to
    /// `x`: a weight for each of them. Exact for linear functions, except for
    /// T10, which has one point.
    pub(crate) fn reduced_weights(self, x: [f64; 3]) -> Vec<f64> {
        let points = self.reduced_quadrature().unwrap_or_default();
        let dims = if self.is_tetrahedron() { 0 } else { self.dim() };
        // points at +-1/sqrt(3): x / x_q = 3 x x_q
        (points.iter())
            .map(|(p, _)| (0..dims).map(|i| 0.5 * (1.0 + 3.0 * x[i] * p[i])).product())
            .collect()
    }

    /// Default coefficient of the hourglass control with reduced integration.
    pub(crate) fn hourglass(self) -> f64 {
        match self {
            Shape::Q9 | Shape::H27 => 0.1,
            Shape::T10 => 1.0,
            Shape::H8 => 0.005,
            _ => 0.0,
        }
    }

    /// Product rule from `(sign(x) x^2, weight)` on a line.
    fn tensor_rule(self, line: &[(f64, f64)]) -> Vec<([f64; 3], f64)> {
        let x = |i: usize| line[i].0.abs().sqrt().copysign(line[i].0);
        let n = line.len();
        let mut points = Vec::new();
        for k in 0..if self.dim() == 3 { n } else { 1 } {
            for j in 0..n {
                for i in 0..n {
                    let (z, wz) = match self.dim() {
                        3 => (x(k), line[k].1),
                        _ => (0.0, 1.0),
                    };
                    points.push(([x(i), x(j), z], line[i].1 * line[j].1 * wz));
                }
            }
        }
        points
    }

    /// Shape functions and their derivatives in natural coordinates at `x`.
    pub fn eval(self, x: [f64; 3]) -> (Vec<f64>, Vec<[f64; 3]>) {
        let n = self.num_nodes();
        if self == Shape::T15 {
            return quartic_triangle([1.0 - x[0] - x[1], x[0], x[1]]);
        }
        if self.is_simplex() {
            let grad = self.barycentric();
            let corners = grad.len();
            // the third natural coordinate of a triangle is not used
            let x = if corners == 3 { [x[0], x[1], 0.0] } else { x };
            let l = [1.0 - x[0] - x[1] - x[2], x[0], x[1], x[2]];
            if !self.is_quadratic() {
                return (l[..corners].to_vec(), grad.to_vec());
            }
            let mids = TET_EDGES[..n - corners].iter().map(|&[a, b]| {
                let d = [0, 1, 2].map(|i| 4.0 * (grad[a][i] * l[b] + l[a] * grad[b][i]));
                (4.0 * l[a] * l[b], d)
            });
            let corners = (0..corners).map(|a| {
                let d = grad[a].map(|g| (4.0 * l[a] - 1.0) * g);
                (l[a] * (2.0 * l[a] - 1.0), d)
            });
            return corners.chain(mids).unzip();
        }
        if self.is_wedge() || self.is_pyramid() {
            let linear = match self.is_wedge() {
                true => wedge(x),
                false => pyramid(x),
            };
            if !self.is_quadratic() {
                return linear.into_iter().unzip();
            }
            // a linear shape function times a linear function
            return (self.factors().into_iter())
                .map(|(a, [c0, c @ ..])| {
                    let ((n, dn), f) = (linear[a], c0 + dot(c, x));
                    (n * f, [0, 1, 2].map(|i| dn[i] * f + n * c[i]))
                })
                .unzip();
        }
        let dim = self.dim();
        (self.node_coords().iter().take(n))
            .map(|s| {
                // one factor per direction, times (s . x - dim + 1) at serendipity corners
                let mut f = [1.0; 3];
                let mut df = [0.0; 3];
                for i in 0..dim {
                    (f[i], df[i]) = match (self, s[i] != 0.0) {
                        (Shape::Q9 | Shape::H27, true) => {
                            (0.5 * x[i] * (x[i] + s[i]), x[i] + 0.5 * s[i])
                        }
                        (_, true) => (0.5 * (1.0 + s[i] * x[i]), 0.5 * s[i]),
                        (_, false) => (1.0 - x[i] * x[i], -2.0 * x[i]),
                    };
                }
                let p = f[0] * f[1] * f[2];
                let dp = [
                    df[0] * f[1] * f[2],
                    f[0] * df[1] * f[2],
                    f[0] * f[1] * df[2],
                ];
                let is_corner = s[..dim].iter().all(|&v| v != 0.0);
                if matches!(self, Shape::Q8 | Shape::H20) && is_corner {
                    let c = (0..dim).map(|i| s[i] * x[i]).sum::<f64>() - (dim - 1) as f64;
                    return (p * c, [0, 1, 2].map(|i| dp[i] * c + p * s[i]));
                }
                (p, dp)
            })
            .unzip()
    }

    /// The linear elements that a T6 or T10 is made of when it is
    /// [modified](super::Solid::modified), four triangles or twelve tetrahedra. Each corner is
    /// given by its weights on the nodes: a node, or the mean of the six midside nodes of a
    /// T10, which is at its centre. Empty for other shapes.
    fn parts(self) -> Vec<Vec<Vec<f64>>> {
        const TRIANGLES: [&[usize]; 4] = [&[0, 3, 5], &[3, 1, 4], &[5, 4, 2], &[3, 4, 5]];
        // one at each corner; eight around the centre, node 10, on the faces of the octahedron
        const TETRAHEDRA: [&[usize]; 12] = [
            &[0, 4, 6, 7],
            &[4, 1, 5, 8],
            &[6, 5, 2, 9],
            &[7, 8, 9, 3],
            &[7, 4, 6, 10],
            &[5, 4, 8, 10],
            &[6, 5, 9, 10],
            &[8, 7, 9, 10],
            &[6, 4, 5, 10],
            &[8, 4, 7, 10],
            &[9, 5, 8, 10],
            &[7, 6, 9, 10],
        ];
        let parts: &[&[usize]] = match self {
            Shape::T6 => &TRIANGLES,
            Shape::T10 => &TETRAHEDRA,
            _ => &[],
        };
        let n = self.num_nodes();
        let corner = |&c: &usize| -> Vec<f64> {
            let weight = |a| match c == n {
                true => f64::from(a >= 4) / 6.0,
                false => f64::from(a == c),
            };
            (0..n).map(weight).collect()
        };
        (parts.iter())
            .map(|p| p.iter().map(corner).collect())
            .collect()
    }

    /// Integration points of the modified T6 and T10, in all their [parts](Self::parts), with
    /// the piecewise linear shape functions and their derivatives there. One point in each
    /// part, or with `fine` as many as products of two linear functions need. Empty for other
    /// shapes.
    pub fn composite(self, fine: bool) -> Vec<CompositePoint> {
        let (n, nodes) = (self.num_nodes(), self.node_coords());
        let linear = self.corners();
        let points = match fine {
            true => linear.mass_quadrature(),
            false => linear.quadrature(),
        };
        let mut all = Vec::new();
        for part in self.parts() {
            let sum = |weights: &[f64], of: &dyn Fn(usize, usize) -> f64| {
                [0, 1, 2].map(|i| (0..weights.len()).map(|a| weights[a] * of(a, i)).sum())
            };
            let corners: Vec<[f64; 3]> = part.iter().map(|w| sum(w, &|a, i| nodes[a][i])).collect();
            for (xi, weight) in &points {
                let (l, dl) = linear.eval(*xi);
                let mut g = vec![[0.0; 3]; l.len()];
                let det = gradients(self.dim(), &corners, &dl, &mut g);
                let column = |a: usize| part.iter().map(|w| w[a]).collect::<Vec<f64>>();
                all.push(CompositePoint {
                    xi: sum(&l, &|c, i| corners[c][i]),
                    weight: weight * det,
                    n: (0..n)
                        .map(|a| column(a).iter().zip(&l).map(|(w, l)| w * l).sum())
                        .collect(),
                    dn: (0..n).map(|a| sum(&column(a), &|c, i| g[c][i])).collect(),
                });
            }
        }
        all
    }

    /// The linear functions that are one at one integration point of a T6 or T10 and zero at
    /// the others, at `xi`.
    pub(crate) fn linear_at_points(self, xi: [f64; 3]) -> Vec<f64> {
        let linear = self.corners();
        let l = linear.eval(xi).0;
        let weight = |(point, _): ([f64; 3], f64)| {
            // one coordinate is larger, the others are equal
            let at = linear.eval(point).0;
            let main = (0..at.len()).fold(0, |m, a| if at[a] > at[m] { a } else { m });
            let other = at[(main + 1) % at.len()];
            (l[main] - other) / (at[main] - other)
        };
        self.quadrature().into_iter().map(weight).collect()
    }

    /// `integral(N_a) dV` of the modified T6 and T10, see [`nodal_volumes`](Self::nodal_volumes).
    /// All are positive. They are also the lumped mass for a density of one. `None` if one of
    /// the parts is inverted.
    pub fn composite_volumes(self, x: &[[f64; 3]], axisymmetric: bool) -> Option<Vec<f64>> {
        let mut v = vec![0.0; self.num_nodes()];
        let points = self.composite(axisymmetric);
        for p in &points {
            let mut g = vec![[0.0; 3]; v.len()];
            let mut w = p.weight * gradients(self.dim(), x, &p.dn, &mut g);
            if axisymmetric {
                w *= TAU * radius(&p.n, x);
            }
            if !(w > 0.0 && w.is_finite()) {
                return None;
            }
            v.iter_mut().zip(&p.n).for_each(|(v, n)| *v += n * w);
        }
        (!points.is_empty()).then_some(v)
    }

    /// The shape functions of W15 and P13: corner `a` and the coefficients of
    /// `c0 + c1 r + c2 s + c3 t`, by which the linear shape function of `a` is multiplied.
    fn factors(self) -> Vec<(usize, [f64; 4])> {
        let x = self.corners().node_coords();
        if self.is_wedge() {
            // barycentric coordinate of the triangle that is 1 at corner a
            let l = |a: usize| {
                let g = TRI_GRAD[a % 3];
                [if a.is_multiple_of(3) { 1.0 } else { 0.0 }, g[0], g[1], 0.0]
            };
            let corners = (0..6).map(|a| {
                let l = l(a);
                (a, [2.0 * l[0] - 2.0, 2.0 * l[1], 2.0 * l[2], x[a][2]])
            });
            let mids = (WEDGE_EDGES.iter().enumerate()).map(|(k, &[a, b])| match k < 6 {
                true => (a, l(b).map(|c| 4.0 * c)),
                false => (a, [2.0, 0.0, 0.0, -2.0 * x[a][2]]),
            });
            return corners.chain(mids).collect();
        }
        let corners = (0..5).map(|a| match a {
            4 => (a, [-1.0, 0.0, 0.0, 2.0]),
            _ => (a, [-1.0, x[a][0], x[a][1], 0.0]),
        });
        let mids = PYRAMID_EDGES.iter().map(|&[a, b]| {
            if b == 4 {
                return (a, [0.0, 0.0, 0.0, 4.0]);
            }
            let mut c = [2.0, 0.0, 0.0, -2.0];
            let along = if x[a][0] != x[b][0] { 0 } else { 1 };
            c[1 + along] = -2.0 * x[a][along];
            (a, c)
        });
        corners.chain(mids).collect()
    }

    /// `integral(N_a) dV` for each node of an element with nodes at `x`, the
    /// consistent nodal weights of a uniform body force (area in 2-D, or the
    /// volume of the ring if `axisymmetric`). `None` if the element is inverted
    /// or badly distorted at an integration point.
    pub(crate) fn nodal_volumes(self, x: &[[f64; 3]], axisymmetric: bool) -> Option<Vec<f64>> {
        let mut v = vec![0.0; self.num_nodes()];
        // the radius is linear, so N_a times the radius is one order higher
        let points = match axisymmetric {
            true => self.mass_quadrature(),
            false => self.quadrature(),
        };
        for (xi, w) in points {
            let (n, dn) = self.eval(xi);
            let mut g = vec![[0.0; 3]; n.len()];
            let det = gradients(self.dim(), x, &dn, &mut g);
            if det.is_nan() || det <= 0.0 {
                return None;
            }
            let w = match axisymmetric {
                true => w * TAU * radius(&n, x),
                false => w,
            };
            v.iter_mut().zip(&n).for_each(|(v, n)| *v += n * w * det);
        }
        Some(v)
    }

    /// Positive diagonal mass weights obtained by scaling the integrals of
    /// `N_a^2` to the element volume (HRZ lumping), for nodes at `x`. In 2-D the area takes
    /// the place of the volume, or the volume of the whole ring if `axisymmetric`. `None` if
    /// the element is inverted.
    pub fn lumped_mass_weights(self, x: &[[f64; 3]], axisymmetric: bool) -> Option<Vec<f64>> {
        let mut diagonal = vec![0.0; self.num_nodes()];
        let mut volume = 0.0;
        for (xi, w) in self.quadrature() {
            let (n, dn) = self.eval(xi);
            let mut g = vec![[0.0; 3]; n.len()];
            let det = gradients(self.dim(), x, &dn, &mut g);
            if !det.is_finite() || det <= 0.0 {
                return None;
            }
            let dvol = w
                * det
                * if axisymmetric {
                    TAU * radius(&n, x)
                } else {
                    1.0
                };
            if !dvol.is_finite() || dvol <= 0.0 {
                return None;
            }
            volume += dvol;
            diagonal
                .iter_mut()
                .zip(n)
                .for_each(|(m, n)| *m += n * n * dvol);
        }
        let sum = diagonal.iter().sum::<f64>();
        if !(volume > 0.0 && sum > 0.0 && volume.is_finite() && sum.is_finite()) {
            return None;
        }
        diagonal.iter_mut().for_each(|m| *m *= volume / sum);
        Some(diagonal)
    }
}

/// Integration point of a part of a modified element, in the natural coordinates of the element.
#[derive(Clone, Debug)]
pub struct CompositePoint {
    pub xi: [f64; 3],
    pub weight: f64,
    pub n: Vec<f64>,
    pub dn: Vec<[f64; 3]>,
}

/// Shape functions of a T15 and their derivatives, from the barycentric coordinates `l`.
/// That of the node at `i / 4` is `P_i0(l_0) P_i1(l_1) P_i2(l_2)`, where the polynomial `P_i`
/// is zero at `0, 1/4, ..` and one at `i / 4` (Silvester 1969).
fn quartic_triangle(l: [f64; 3]) -> (Vec<f64>, Vec<[f64; 3]>) {
    // [coordinate][i]: value and derivative
    let table = l.map(|l| {
        let mut p = [(1.0, 0.0); 5];
        for i in 1..5 {
            let (v, d) = p[i - 1];
            let (factor, k) = (4.0 * l - (i - 1) as f64, i as f64);
            p[i] = (v * factor / k, (d * factor + 4.0 * v) / k);
        }
        p
    });
    TRI_15
        .map(|node| {
            let p = [0, 1, 2].map(|c| table[c][node[c] as usize]);
            let d = [
                p[0].1 * p[1].0 * p[2].0,
                p[0].0 * p[1].1 * p[2].0,
                p[0].0 * p[1].0 * p[2].1,
            ];
            (p[0].0 * p[1].0 * p[2].0, [d[1] - d[0], d[2] - d[0], 0.0])
        })
        .into_iter()
        .unzip()
}

/// Rule for triangles from its orbits: the weight of the centre, `[a, weight]` of the three
/// points `(a, a, 1 - 2 a)` in barycentric coordinates, and `[a, b, weight]` of the six points
/// `(a, b, 1 - a - b)`. The weights add up to 1, those returned to the area 1/2.
fn symmetric_points(centre: &[f64], three: &[[f64; 2]], six: &[[f64; 3]]) -> Vec<([f64; 3], f64)> {
    let mut points = Vec::new();
    points.extend((centre.iter()).map(|w| ([1.0 / 3.0, 1.0 / 3.0, 0.0], 0.5 * w)));
    for &[a, w] in three {
        let b = 1.0 - 2.0 * a;
        points.extend([[a, a], [a, b], [b, a]].map(|[r, s]| ([r, s, 0.0], 0.5 * w)));
    }
    for &[a, b, w] in six {
        let c = 1.0 - a - b;
        let all = [[a, b], [b, a], [b, c], [c, b], [c, a], [a, c]];
        points.extend(all.map(|[r, s]| ([r, s, 0.0], 0.5 * w)));
    }
    points
}

/// Shape functions of a W6 and their derivatives.
fn wedge([r, s, t]: [f64; 3]) -> Vec<(f64, [f64; 3])> {
    let l = [1.0 - r - s, r, s];
    (0..6)
        .map(|a| {
            let (l, g) = (l[a % 3], TRI_GRAD[a % 3]);
            let sign = if a < 3 { -1.0 } else { 1.0 };
            let h = 0.5 * (1.0 + sign * t);
            (l * h, [g[0] * h, g[1] * h, 0.5 * sign * l])
        })
        .collect()
}

/// Shape functions of a P5 and their derivatives, at the apex those along the axis.
fn pyramid([r, s, t]: [f64; 3]) -> Vec<(f64, [f64; 3])> {
    let w = 1.0 - t;
    let (a, b) = if w > 0.0 { (r / w, s / w) } else { (0.0, 0.0) };
    let base = QUAD[..4].iter().map(|x| {
        let [p, q, _] = x.map(f64::from);
        let (f, g) = (1.0 + p * a, 1.0 + q * b);
        let d = [0.25 * p * g, 0.25 * q * f, -0.25 * (1.0 - p * q * a * b)];
        (0.25 * w * f * g, d)
    });
    base.chain([(t, [0.0, 0.0, 1.0])]).collect()
}

/// Two points for `integral w^2 f(w) dw` from 0 to 1, as `(w, weight)`.
fn jacobi_2() -> [(f64, f64); 2] {
    let d = (2.0f64 / 45.0).sqrt();
    [-d, d].map(|d| (2.0 / 3.0 + d, 1.0 / 6.0 + 1.0 / (72.0 * d)))
}
/// Three points for the same.
const JACOBI_3: [(f64, f64); 3] = [
    (0.294_997_790_111_501_6, 0.029_950_703_008_580_7),
    (0.652_996_233_961_648_1, 0.146_246_269_259_866_02),
    (0.927_005_975_926_850_3, 0.157_136_361_064_886_6),
];

/// Product of a rule on the triangle and one on a line, `(sign(x) x^2, weight)`.
fn wedge_rule(triangle: &[([f64; 3], f64)], line: &[(f64, f64)]) -> Vec<([f64; 3], f64)> {
    (line.iter())
        .flat_map(|&(t, wt)| {
            let t = t.abs().sqrt().copysign(t);
            (triangle.iter()).map(move |&([r, s, _], w)| ([r, s, t], w * wt))
        })
        .collect()
}

/// Product of the rule of a quadrilateral and one with the weight `w^2`, for `w = 1 - t`.
fn pyramid_rule(base: Shape, height: &[(f64, f64)]) -> Vec<([f64; 3], f64)> {
    let base = base.quadrature();
    (height.iter())
        .flat_map(|&(w, ww)| {
            (base.iter()).map(move |&([a, b, _], wb)| ([a * w, b * w, 1.0 - w], wb * ww))
        })
        .collect()
}

/// Radius at a point of an axisymmetric element with shape functions `n`.
pub(crate) fn radius(n: &[f64], x: &[[f64; 3]]) -> f64 {
    n.iter().zip(x).map(|(n, x)| n * x[0]).sum()
}

/// Gradients `dN_a/dx` from the derivatives `dn` in natural coordinates;
/// returns the Jacobian determinant. In 2-D the third direction is unit.
pub(crate) fn gradients(dim: usize, x: &[[f64; 3]], dn: &[[f64; 3]], g: &mut [[f64; 3]]) -> f64 {
    let mut c = [[0.0; 3]; 3]; // columns of J
    if dim == 2 {
        c[2][2] = 1.0;
    }
    for (x, d) in x.iter().zip(dn) {
        for j in 0..dim {
            for i in 0..dim {
                c[j][i] += x[i] * d[j];
            }
        }
    }
    let cof = [cross(c[1], c[2]), cross(c[2], c[0]), cross(c[0], c[1])]; // det(J) J^-T
    let det = dot(c[0], cof[0]);
    for (g, d) in g.iter_mut().zip(dn) {
        *g = [0, 1, 2].map(|i| (0..dim).map(|j| cof[j][i] * d[j]).sum::<f64>() / det);
    }
    det
}

/// Six points on the triangle `r, s >= 0, r + s <= 1`, exact to order 4.
pub(crate) fn triangle_points() -> Vec<([f64; 2], f64)> {
    let mut points = Vec::new();
    for (a, w) in [
        (0.445_948_490_915_964_9, 0.223_381_589_678_011_47),
        (0.091_576_213_509_770_74, 0.109_951_743_655_321_87),
    ] {
        let b = 1.0 - 2.0 * a;
        points.extend([[a, a], [a, b], [b, a]].map(|x| (x, 0.5 * w)));
    }
    points
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_functions_interpolate_the_nodes() {
        for s in Shape::ALL {
            let x = s.node_coords();
            assert_eq!(x.len(), s.num_nodes());
            for (b, &xb) in x.iter().enumerate() {
                for (a, n) in s.eval(xb).0.iter().enumerate() {
                    let delta = if a == b { 1.0 } else { 0.0 };
                    assert!((n - delta).abs() < 1e-14, "{s:?} N{a} at node {b}: {n}");
                }
            }
        }
    }

    #[test]
    fn shape_functions_are_complete_and_differentiated_correctly() {
        for s in Shape::ALL {
            let p = [0.13, 0.27, if s.dim() == 3 { 0.31 } else { 0.0 }];
            let (n, dn) = s.eval(p);
            let nodes = s.node_coords();
            let quadratic = s.is_quadratic();
            // 1, x_i and, for the quadratic ones, x_i x_j are reproduced
            assert!((n.iter().sum::<f64>() - 1.0).abs() < 1e-14);
            for i in 0..s.dim() {
                let v: f64 = n.iter().zip(&nodes).map(|(n, x)| n * x[i]).sum();
                assert!((v - p[i]).abs() < 1e-14, "{s:?}");
                for j in (0..s.dim()).filter(|_| quadratic) {
                    let v: f64 = n.iter().zip(&nodes).map(|(n, x)| n * x[i] * x[j]).sum();
                    assert!((v - p[i] * p[j]).abs() < 1e-14, "{s:?}");
                }
                let h = 1e-5;
                let (mut lo, mut hi) = (p, p);
                lo[i] -= h;
                hi[i] += h;
                let (lo, hi) = (s.eval(lo).0, s.eval(hi).0);
                for a in 0..n.len() {
                    let fd = (hi[a] - lo[a]) / (2.0 * h);
                    // third derivatives of T15 are in the hundreds
                    let tol = if s == Shape::T15 { 1e-7 } else { 1e-9 };
                    assert!((fd - dn[a][i]).abs() < tol, "{s:?} dN{a}/dx{i}");
                }
            }
            assert!(dn.iter().all(|d| d[s.dim()..].iter().all(|&v| v == 0.0)));
        }
    }

    /// Every monomial of order 4, at a point that is no node.
    #[test]
    fn t15_is_complete_to_order_4() {
        let x = [0.13, 0.27];
        let (n, dn) = Shape::T15.eval([x[0], x[1], 0.0]);
        let nodes = Shape::T15.node_coords();
        for i in 0..=4 {
            for j in 0..=4 - i {
                let f = |x: &[f64]| x[0].powi(i) * x[1].powi(j);
                let d = [
                    f64::from(i) * x[0].powi((i - 1).max(0)) * x[1].powi(j),
                    f64::from(j) * x[0].powi(i) * x[1].powi((j - 1).max(0)),
                ];
                let sum = |n: &dyn Fn(usize) -> f64| -> f64 {
                    nodes.iter().enumerate().map(|(a, x)| n(a) * f(x)).sum()
                };
                assert!((sum(&|a| n[a]) - f(&x)).abs() < 1e-14, "{i}{j}");
                for k in 0..2 {
                    assert!((sum(&|a| dn[a][k]) - d[k]).abs() < 1e-13, "{i}{j} d{k}");
                }
            }
        }
    }

    /// Every monomial up to the degree in the module docs, and up to that of `mass_quadrature`.
    #[test]
    fn quadrature_is_exact_to_its_order() {
        let factorial = |n: i32| (1..=n).map(f64::from).product::<f64>();
        for s in Shape::ALL {
            let order = match s {
                Shape::Q4 | Shape::H8 => 3,
                Shape::T3 | Shape::T4 | Shape::W6 | Shape::P5 => 1,
                Shape::T6 | Shape::T10 | Shape::W15 => 2,
                Shape::T15 => 6,
                Shape::P13 => 3,
                _ => 5,
            };
            let mass_order = match s {
                Shape::T3 | Shape::T4 | Shape::W6 => 2,
                Shape::Q4 | Shape::H8 | Shape::P5 => 3,
                _ => 5,
            };
            for (order, points) in [(order, s.quadrature()), (mass_order, s.mass_quadrature())] {
                for i in 0..=order {
                    for j in 0..=order - i {
                        for k in 0..=if s.dim() == 3 { order - i - j } else { 0 } {
                            let q: f64 = (points.iter())
                                .map(|(x, w)| w * x[0].powi(i) * x[1].powi(j) * x[2].powi(k))
                                .sum();
                            let line = |n: i32| {
                                if n % 2 == 0 {
                                    2.0 / f64::from(n + 1)
                                } else {
                                    0.0
                                }
                            };
                            let exact = match (s.is_tetrahedron(), s.dim()) {
                                (true, _) => {
                                    factorial(i) * factorial(j) * factorial(k)
                                        / factorial(i + j + k + 3)
                                }
                                _ if s.is_triangle() => {
                                    factorial(i) * factorial(j) / factorial(i + j + 2)
                                }
                                (_, 2) => line(i) * line(j),
                                _ if s.is_wedge() => {
                                    factorial(i) * factorial(j) / factorial(i + j + 2) * line(k)
                                }
                                _ if s.is_pyramid() => {
                                    line(i) * line(j) * factorial(i + j + 2) * factorial(k)
                                        / factorial(i + j + k + 3)
                                }
                                _ => line(i) * line(j) * line(k),
                            };
                            assert!((q - exact).abs() < 1e-14, "{s:?} {i}{j}{k}: {q} {exact}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn composite_is_piecewise_linear_and_fills_the_element() {
        for (shape, parts) in [(Shape::T6, 4), (Shape::T10, 12)] {
            let (nodes, full) = (shape.node_coords(), shape.quadrature());
            let volume: f64 = full.iter().map(|q| q.1).sum();
            for fine in [false, true] {
                let points = shape.composite(fine);
                assert_eq!(points.len() % parts, 0);
                assert!(points.iter().all(|p| p.weight > 0.0), "orientation");
                let total: f64 = points.iter().map(|p| p.weight).sum();
                assert!((total - volume).abs() < 1e-15);
                for p in &points {
                    assert!((p.n.iter().sum::<f64>() - 1.0).abs() < 1e-14);
                    for i in 0..shape.dim() {
                        let at = |n: &[f64]| -> f64 {
                            n.iter().zip(&nodes).map(|(n, x)| n * x[i]).sum()
                        };
                        assert!((at(&p.n) - p.xi[i]).abs() < 1e-14);
                        for j in 0..shape.dim() {
                            let d: Vec<f64> = p.dn.iter().map(|d| d[j]).collect();
                            assert!((at(&d) - f64::from(i == j)).abs() < 1e-14);
                        }
                    }
                }
                // the weights of the points are those of the full element
                for (q, (_, w)) in full.iter().enumerate() {
                    let l = points
                        .iter()
                        .map(|p| p.weight * shape.linear_at_points(p.xi)[q]);
                    assert!((l.sum::<f64>() - w).abs() < 1e-15);
                }
            }
            for v in shape.composite_volumes(&nodes, false).unwrap() {
                assert!(v > 0.02 * volume, "{shape:?} {v}");
            }
        }
        assert!(Shape::Q8.composite(false).is_empty());
    }

    #[test]
    fn lumped_mass_weights_are_positive_and_conserve_element_mass() {
        for shape in Shape::ALL {
            let x = shape.node_coords();
            let weights = shape.lumped_mass_weights(&x, false).unwrap();
            assert!(weights.iter().all(|w| *w > 0.0), "{shape:?}: {weights:?}");
            let volume: f64 = shape.quadrature().iter().map(|(_, w)| w).sum();
            assert!(
                (weights.iter().sum::<f64>() - volume).abs() < 1e-12,
                "{shape:?}"
            );
        }
        for shape in [Shape::T6, Shape::T15, Shape::Q4, Shape::Q8, Shape::Q9] {
            let x: Vec<_> = shape
                .node_coords()
                .into_iter()
                .map(|mut p| {
                    p[0] += 2.0;
                    p
                })
                .collect();
            let weights = shape.lumped_mass_weights(&x, true).unwrap();
            let volume: f64 = shape.nodal_volumes(&x, true).unwrap().iter().sum();
            assert!(weights.iter().all(|w| *w > 0.0), "{shape:?}: {weights:?}");
            assert!(
                (weights.iter().sum::<f64>() - volume).abs() < 1e-12,
                "{shape:?}"
            );
        }
    }
}
