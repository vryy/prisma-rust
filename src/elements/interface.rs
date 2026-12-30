//! Interface elements without thickness, small displacements: two faces that lie on each other
//! and move apart or slide, with any [`InterfaceLaw`] between them.
//!
//! Between the bricks and the mortar of masonry, with
//! [`MasonryJoint`](crate::materials::MasonryJoint), they make the detailed micro-model. The
//! traction acts on both faces:
//!
//! ```text
//! w(x) = Q (u_top - u_bottom)          jump in the axes [n, s, t] of the interface
//! R    = int  (N_top - N_bottom) Q^T t(w)  dA
//! K    = int  (N_top - N_bottom) Q^T dt/dw Q (N_top - N_bottom)  dA
//! ```
//!
//! # Shapes
//!
//! | | nodes | between | Abaqus node order | VTK cell |
//! |---|---|---|---|---|
//! | [`Line2`](InterfaceShape::Line2) | 4 | T3, Q4 | `COH2D4` | quadrilateral |
//! | [`Line3`](InterfaceShape::Line3) | 6 | Q8, Q9 | – | quadratic-linear quadrilateral |
//! | [`Tri3`](InterfaceShape::Tri3) | 6 | T4 | `COH3D6` | wedge |
//! | [`Quad4`](InterfaceShape::Quad4) | 8 | H8 | `COH3D8` | hexahedron |
//!
//! In 3-D the nodes of the bottom face come first, counter-clockwise seen from the top, then
//! those above them. In 2-D the nodes run around the element: `1 2` on the bottom, `3` above
//! `2`, `4` above `1`, and in a `Line3` then the middle of the bottom and of the top.
//!
//! The normal points from the bottom to the top. In 2-D `s` is the direction from node 1 to 2; in
//! 3-D it is that of the first natural coordinate and `t = n x s`.
//!
//! # Integration
//!
//! At the nodes by default (trapezoidal and Simpson's rule). With the high stiffness of an
//! interface before it cracks, Gauss points make the traction oscillate from node to node where it
//! changes quickly. [`Interface::gauss`] selects them nevertheless; they are exact also on facets in 3-D
//! that are not parallelograms.
//!
//! # Use
//!
//! ```no_run
//! # use prisma::{*, elements::*, materials::*, elements::interface::split};
//! # fn f(coords: &[f64], conn: &[u32], body: &[u32], joint: MasonryJointParameters) -> Result<()> {
//! // body[e]: number of the brick, or that of the mortar, to which the element e belongs
//! let mesh = split(Shape::Q4, coords, conn, body)?;
//! let mut data = GlobalData::new(2, 2, mesh.coords)?;
//! data.add_block("solids", 4, &mesh.conn, &["q4_ps_elastic"])?;
//! let names = ["line2_masonry_joint", "line2_masonry_joint_commit"];
//! let joints = data.add_block("joints", 4, &mesh.faces, &names)?;
//! let mut plugins = PluginManager::new();
//! plugins.add(SolidPlugin::from(Solid::new(Shape::Q4, LinearElastic).plane_stress()?))?;
//! plugins.add(InterfacePlugin::new(InterfaceShape::Line2, MasonryJoint))?;
//! plugins.setup(&mut data)?;
//! joint.apply(&mut data, joints)?;
//! # Ok(()) }
//! ```
//!
//! After each converged step run the stage [`COMMIT_STATE`].
//!
//! # Fields
//!
//! | field | | |
//! |---|---|---|
//! | `thickness` (2-D) | element | shared with the solids |
//! | `interface_jump` | element, 3 | output: mean of `[n, s, t]` |
//! | `interface_traction` | element, 3 | output: the same of the traction |
//! | `interface_damage` | element | output: mean, 0 intact to 1 broken |
//! | `<kernel>_state`, `<kernel>_state_old` | element | history, if the law has any |

use super::common::{cross, dot};
use super::shape::Shape;
use super::solid::CommitState;
use crate::constitutive::COMMIT_STATE;
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::interface::{InterfaceLaw, InterfacePoint, point_wgsl};
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput};
use crate::plugin::Plugin;
use std::collections::HashMap;
use std::sync::Arc;

type V3 = [f64; 3];

/// Shape of the two faces; see the [module docs](self).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InterfaceShape {
    Line2,
    Line3,
    Tri3,
    Quad4,
}

/// Natural coordinates and weight.
type Point = ([f64; 2], f64);
/// A shape function and its derivatives by the natural coordinates.
type Value = (f64, [f64; 2]);

impl InterfaceShape {
    pub const ALL: [InterfaceShape; 4] = [Self::Line2, Self::Line3, Self::Tri3, Self::Quad4];

    /// The start of the kernel names.
    pub fn name(self) -> &'static str {
        match self {
            Self::Line2 => "line2",
            Self::Line3 => "line3",
            Self::Tri3 => "tri3",
            Self::Quad4 => "quad4",
        }
    }
    pub fn dim(self) -> usize {
        match self {
            Self::Line2 | Self::Line3 => 2,
            _ => 3,
        }
    }
    /// Of both faces together.
    pub fn num_nodes(self) -> usize {
        2 * self.face_nodes()
    }
    fn face_nodes(self) -> usize {
        match self {
            Self::Line2 => 2,
            Self::Line3 | Self::Tri3 => 3,
            Self::Quad4 => 4,
        }
    }
    /// The interface between solids of this shape, if there is one.
    pub fn between(solid: Shape) -> Result<Self> {
        match solid {
            Shape::T3 | Shape::Q4 => Ok(Self::Line2),
            Shape::Q8 | Shape::Q9 => Ok(Self::Line3),
            Shape::T4 => Ok(Self::Tri3),
            Shape::H8 => Ok(Self::Quad4),
            _ => Err(Error::Input(format!(
                "there is no interface element between {}, only between t3, q4, q8, q9, t4 and h8",
                solid.name()
            ))),
        }
    }
    /// Element node of each node of the bottom face, and the one above it.
    fn pairs(self) -> &'static [[usize; 2]] {
        match self {
            Self::Line2 => &[[0, 3], [1, 2]],
            Self::Line3 => &[[0, 3], [1, 2], [4, 5]],
            Self::Tri3 => &[[0, 3], [1, 4], [2, 5]],
            Self::Quad4 => &[[0, 4], [1, 5], [2, 6], [3, 7]],
        }
    }
    /// Shape functions of a face and their derivatives.
    fn eval(self, [x, y]: [f64; 2]) -> Vec<Value> {
        match self {
            Self::Line2 => vec![
                (0.5 * (1.0 - x), [-0.5, 0.0]),
                (0.5 * (1.0 + x), [0.5, 0.0]),
            ],
            Self::Line3 => vec![
                (0.5 * x * (x - 1.0), [x - 0.5, 0.0]),
                (0.5 * x * (x + 1.0), [x + 0.5, 0.0]),
                (1.0 - x * x, [-2.0 * x, 0.0]),
            ],
            Self::Tri3 => vec![
                (1.0 - x - y, [-1.0, -1.0]),
                (x, [1.0, 0.0]),
                (y, [0.0, 1.0]),
            ],
            Self::Quad4 => [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]
                .map(|[a, b]: [f64; 2]| {
                    let (p, q) = (1.0 + a * x, 1.0 + b * y);
                    (0.25 * p * q, [0.25 * a * q, 0.25 * b * p])
                })
                .to_vec(),
        }
    }
    fn points(self, gauss: bool) -> Vec<Point> {
        let g = 1.0 / 3f64.sqrt();
        let third = 1.0 / 3.0;
        let line = |r: &[(f64, f64)]| r.iter().map(|&(x, w)| ([x, 0.0], w)).collect();
        let square = |g: f64| {
            [[-g, -g], [g, -g], [g, g], [-g, g]]
                .map(|x| (x, 1.0))
                .to_vec()
        };
        match (self, gauss) {
            (Self::Line2, false) => line(&[(-1.0, 1.0), (1.0, 1.0)]),
            (Self::Line2, true) => line(&[(-g, 1.0), (g, 1.0)]),
            (Self::Line3, false) => line(&[(-1.0, third), (1.0, third), (0.0, 4.0 * third)]),
            (Self::Line3, true) => {
                let g = 0.6f64.sqrt();
                line(&[(-g, 5.0 / 9.0), (0.0, 8.0 / 9.0), (g, 5.0 / 9.0)])
            }
            (Self::Tri3, false) => [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
                .map(|x| (x, 0.5 * third))
                .to_vec(),
            (Self::Tri3, true) => {
                let (a, b) = (0.5 * third, 2.0 * third);
                [[a, a], [b, a], [a, b]].map(|x| (x, a)).to_vec()
            }
            (Self::Quad4, false) => square(1.0),
            (Self::Quad4, true) => square(g),
        }
    }
}

/// The element: kernel `<shape>_<law>`, for example `line2_masonry_joint`, or with
/// [`gauss`](Self::gauss) `line2g_masonry_joint`. See the [module docs](self).
pub struct Interface {
    shape: InterfaceShape,
    law: Box<dyn InterfaceLaw>,
    gauss: bool,
    name: String,
}

impl Interface {
    pub fn new(shape: InterfaceShape, law: impl InterfaceLaw + 'static) -> Self {
        Self {
            name: format!("{}_{}", shape.name(), law.name()),
            shape,
            law: Box::new(law),
            gauss: false,
        }
    }
    /// Gauss points instead of points at the nodes.
    pub fn gauss(mut self) -> Self {
        self.gauss = true;
        self.name = format!("{}g_{}", self.shape.name(), self.law.name());
        self
    }
    /// Integration points per element. The history of a point is stored together.
    pub fn num_points(&self) -> usize {
        self.shape.points(self.gauss).len()
    }
    fn state(&self) -> [String; 2] {
        ["state", "state_old"].map(|s| format!("{}_{s}", self.name))
    }
    fn commit_kernel(&self) -> Option<CommitState> {
        let ncomp = self.law.num_state() * self.num_points();
        let [state, state_old] = self.state();
        (ncomp > 0).then(|| CommitState {
            name: format!("{}_commit", self.name),
            state,
            state_old,
            ncomp,
            nen: self.shape.num_nodes(),
            dim: self.shape.dim(),
        })
    }
}

const WGSL: &str = r#"
fn element_kernel(e: u32) {
    // jump of each pair of nodes, and the surface halfway between the faces
    var jump: array<vec3<real>, NP>;
    var x: array<vec3<real>, NP>;
    for (var a = 0u; a < NP; a++) {
        let below = node_of(e, BOTTOM[a]);
        let above = node_of(e, TOP[a]);
        for (var i = 0u; i < DIM; i++) {
            jump[a][i] = displacement_get(above, i) - displacement_get(below, i);
            x[a][i] = 0.5 * (coords_get(below, i) + coords_get(above, i));
        }
    }
    var mean_jump: array<real, 3>;
    var mean_traction: array<real, 3>;
    var damage = real(0.0);
    var area = real(0.0);
    for (var q = 0u; q < NQ; q++) {
        var a1 = vec3<real>(0.0, 0.0, 0.0);
        var a2 = vec3<real>(0.0, 0.0, 0.0);
        var w = vec3<real>(0.0, 0.0, 0.0);
        for (var a = 0u; a < NP; a++) {
            a1 += DN1[NP * q + a] * x[a];
            a2 += DN2[NP * q + a] * x[a];
            w += SHAPE[NP * q + a] * jump[a];
        }
        if (DIM == 2u) { a2 = vec3<real>(0.0, 0.0, -1.0); }
        var normal = cross(a1, a2);
        let size = sqrt(dot(normal, normal));
        normal = normal / size;
        var axes: array<vec3<real>, 3>;
        axes[0] = normal;
        axes[1] = a1 / sqrt(dot(a1, a1));
        axes[2] = cross(normal, axes[1]);
        var da = size * WEIGHT[q];
        THICKNESS

        var ip: InterfacePoint;
        ip.elem = e;
        ip.qp = q;
        for (var i = 0u; i < DIM; i++) { ip.jump[i] = dot(axes[i], w); }
        LOAD_STATE
        interface_law(&ip);
        STORE_STATE

        area += da;
        damage += da * ip.damage;
        var force = vec3<real>(0.0, 0.0, 0.0);
        for (var i = 0u; i < DIM; i++) {
            mean_jump[i] += da * ip.jump[i];
            mean_traction[i] += da * ip.traction[i];
            force += ip.traction[i] * axes[i];
        }
        var c: array<array<real, 3>, 3>;
        for (var i = 0u; i < DIM; i++) {
            for (var j = 0u; j < DIM; j++) {
                for (var k = 0u; k < DIM; k++) {
                    for (var l = 0u; l < DIM; l++) {
                        c[i][j] += axes[k][i] * ip.tangent[3u * k + l] * axes[l][j];
                    }
                }
            }
        }
        for (var a = 0u; a < NP; a++) {
            let na = da * SHAPE[NP * q + a];
            for (var i = 0u; i < DIM; i++) {
                add_r(e, DIM * TOP[a] + i, na * force[i]);
                add_r(e, DIM * BOTTOM[a] + i, -na * force[i]);
                for (var b = 0u; b < NP; b++) {
                    let nab = na * SHAPE[NP * q + b];
                    for (var j = 0u; j < DIM; j++) {
                        let v = nab * c[i][j];
                        add_k(e, DIM * TOP[a] + i, DIM * TOP[b] + j, v);
                        add_k(e, DIM * TOP[a] + i, DIM * BOTTOM[b] + j, -v);
                        add_k(e, DIM * BOTTOM[a] + i, DIM * TOP[b] + j, -v);
                        add_k(e, DIM * BOTTOM[a] + i, DIM * BOTTOM[b] + j, v);
                    }
                }
            }
        }
    }
    for (var i = 0u; i < 3u; i++) {
        interface_jump_set(e, i, mean_jump[i] / area);
        interface_traction_set(e, i, mean_traction[i] / area);
    }
    interface_damage_set(e, 0u, damage / area);
}
"#;

impl ElementKernel for Interface {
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
        let mut f = vec![
            FieldSpec::node(names::DISPLACEMENT, self.shape.dim()),
            FieldSpec::element("interface_jump", 3),
            FieldSpec::element("interface_traction", 3),
            FieldSpec::element("interface_damage", 1),
        ];
        if self.shape.dim() == 2 {
            f.push(FieldSpec::element("thickness", 1).with_default(1.0));
        }
        if let Some(c) = self.commit_kernel() {
            f.extend(ElementKernel::fields(&c));
        }
        f.extend(self.law.fields());
        f
    }
    fn required_kernels(&self) -> Vec<String> {
        self.commit_kernel().map(|c| c.name).into_iter().collect()
    }
    fn wgsl(&self) -> String {
        let shape = self.shape;
        let points = shape.points(self.gauss);
        let table = |name: &str, kind: &str, v: Vec<String>| {
            let n = v.len();
            let v = v.join(", ");
            format!("var<private> {name}: array<{kind}, {n}> = array<{kind}, {n}>({v});\n")
        };
        let reals = |name: &str, v: Vec<f64>| {
            table(name, "real", v.iter().map(|v| format!("{v:?}")).collect())
        };
        let nodes = |name: &str, i: usize| {
            let v = shape.pairs().iter().map(|p| format!("{}u", p[i]));
            table(name, "u32", v.collect())
        };
        let at_points = |f: &dyn Fn(&Value) -> f64| -> Vec<f64> {
            (points.iter())
                .flat_map(|p| shape.eval(p.0).iter().map(f).collect::<Vec<_>>())
                .collect()
        };
        let [state, state_old] = self.state();
        let each = "for (var i = 0u; i < NUM_STATE; i++)";
        let (load, store) = match self.law.num_state() {
            0 => (String::new(), String::new()),
            _ => (
                format!("{each} {{ ip.state[i] = {state_old}_get(e, NUM_STATE * q + i); }}"),
                format!("{each} {{ {state}_set(e, NUM_STATE * q + i, ip.state[i]); }}"),
            ),
        };
        let thickness = match shape.dim() {
            2 => "da *= thickness_get(e, 0u);",
            _ => "",
        };
        [
            format!(
                "const NP: u32 = {}u;\nconst NQ: u32 = {}u;\n",
                shape.face_nodes(),
                points.len()
            ),
            nodes("BOTTOM", 0),
            nodes("TOP", 1),
            reals("WEIGHT", points.iter().map(|p| p.1).collect()),
            reals("SHAPE", at_points(&|n| n.0)),
            reals("DN1", at_points(&|n| n.1[0])),
            reals("DN2", at_points(&|n| n.1[1])),
            point_wgsl(self.law.num_state()),
            self.law.wgsl(),
            WGSL.replace("LOAD_STATE", &load)
                .replace("STORE_STATE", &store)
                .replace("THICKNESS", thickness),
        ]
        .concat()
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        self.law.cpu().map(|_| self as &dyn CpuElementKernel)
    }
}

fn vector(v: &[f64]) -> V3 {
    std::array::from_fn(|i| v.get(i).copied().unwrap_or(0.0))
}

impl CpuElementKernel for Interface {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        let law = self.law.cpu().expect("checked by cpu()");
        let (shape, dim, ns) = (self.shape, self.shape.dim(), self.law.num_state());
        let nd = shape.num_nodes() * dim;
        let u = data.field(names::DISPLACEMENT).unwrap();
        let nodes = data.element_nodes(e);
        let pairs = shape.pairs();
        let (mut jump, mut x) = (Vec::new(), Vec::new());
        for p in pairs {
            let [below, above] = p.map(|a| nodes[a] as usize);
            let (ub, ut) = (vector(u.entity(below)), vector(u.entity(above)));
            let (xb, xt) = (
                vector(data.coords().entity(below)),
                vector(data.coords().entity(above)),
            );
            jump.push([0, 1, 2].map(|i| ut[i] - ub[i]));
            x.push([0, 1, 2].map(|i| 0.5 * (xb[i] + xt[i])));
        }
        let thickness = match dim {
            2 => data.field("thickness").unwrap().get(e, 0),
            _ => 1.0,
        };
        let [state, state_old] = self.state();
        let old: &[f64] = match ns {
            0 => &[],
            _ => data.field(&state_old).unwrap().entity(e),
        };
        let mut new = Vec::with_capacity(old.len());
        let (mut mean_jump, mut mean_traction) = ([0.0; 3], [0.0; 3]);
        let (mut damage, mut area) = (0.0, 0.0);
        out.re = vec![0.0; nd];
        out.ke = vec![0.0; nd * nd];
        for (q, (xi, weight)) in shape.points(self.gauss).into_iter().enumerate() {
            let n = shape.eval(xi);
            let sum = |f: &dyn Fn(usize) -> V3| -> V3 {
                (0..n.len()).fold([0.0; 3], |s, a| {
                    let v = f(a);
                    [0, 1, 2].map(|i| s[i] + v[i])
                })
            };
            let a1 = sum(&|a| x[a].map(|x| n[a].1[0] * x));
            let a2 = match dim {
                2 => [0.0, 0.0, -1.0],
                _ => sum(&|a| x[a].map(|x| n[a].1[1] * x)),
            };
            let normal = cross(a1, a2);
            let size = dot(normal, normal).sqrt();
            let normal = normal.map(|v| v / size);
            let s = a1.map(|v| v / dot(a1, a1).sqrt());
            let axes = [normal, s, cross(normal, s)];
            let da = size * weight * thickness;
            let w = sum(&|a| jump[a].map(|w| n[a].0 * w));
            let mut ip = InterfacePoint {
                elem: e,
                qp: q,
                state: old[ns * q..ns * (q + 1)].to_vec(),
                ..Default::default()
            };
            (0..dim).for_each(|i| ip.jump[i] = dot(axes[i], w));
            law.evaluate(data, &mut ip);

            area += da;
            damage += da * ip.damage;
            for i in 0..dim {
                mean_jump[i] += da * ip.jump[i];
                mean_traction[i] += da * ip.traction[i];
            }
            let force: V3 =
                std::array::from_fn(|i| (0..dim).map(|k| ip.traction[k] * axes[k][i]).sum());
            let c: [V3; 3] = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    let term = |k: usize, l: usize| axes[k][i] * ip.tangent[k][l] * axes[l][j];
                    (0..dim)
                        .map(|k| (0..dim).map(|l| term(k, l)).sum::<f64>())
                        .sum()
                })
            });
            for (a, pa) in pairs.iter().enumerate() {
                for (na, sa) in [(pa[0], -1.0), (pa[1], 1.0)] {
                    let fa = da * sa * n[a].0;
                    for i in 0..dim {
                        let row = dim * na + i;
                        out.re[row] += fa * force[i];
                        for (b, pb) in pairs.iter().enumerate() {
                            for (nb, sb) in [(pb[0], -1.0), (pb[1], 1.0)] {
                                for j in 0..dim {
                                    out.ke[row * nd + dim * nb + j] += fa * sb * n[b].0 * c[i][j];
                                }
                            }
                        }
                    }
                }
            }
            new.extend(ip.state);
        }
        if ns > 0 {
            out.field_writes.push((state, new));
        }
        for (name, v) in [
            ("interface_jump", mean_jump.map(|v| v / area).to_vec()),
            (
                "interface_traction",
                mean_traction.map(|v| v / area).to_vec(),
            ),
            ("interface_damage", vec![damage / area]),
        ] {
            out.field_writes.push((name.into(), v));
        }
    }
}

/// Plugin providing one [`Interface`] element: its kernel and, if the law has history, the kernel
/// `<name>_commit` for the stage [`COMMIT_STATE`].
pub struct InterfacePlugin(Arc<Interface>);

impl InterfacePlugin {
    /// See [`Interface::new`].
    pub fn new(shape: InterfaceShape, law: impl InterfaceLaw + 'static) -> Self {
        Interface::new(shape, law).into()
    }
}

impl From<Interface> for InterfacePlugin {
    fn from(e: Interface) -> Self {
        Self(Arc::new(e))
    }
}

impl Plugin for InterfacePlugin {
    fn name(&self) -> &str {
        &self.0.name
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        let mut k: Vec<Arc<dyn ElementKernel>> = vec![self.0.clone()];
        if let Some(c) = self.0.commit_kernel() {
            debug_assert_eq!(c.stage(), COMMIT_STATE);
            k.push(Arc::new(c));
        }
        k
    }
}

/// A mesh of solids cut along the borders of its bodies; see [`split`].
#[derive(Clone, Debug, PartialEq)]
pub struct SplitMesh {
    /// Of the old nodes, then of the copies.
    pub coords: Vec<f64>,
    /// Of the solids, in the old order.
    pub conn: Vec<u32>,
    /// The shape of the interface elements, and their connectivity.
    pub shape: InterfaceShape,
    pub faces: Vec<u32>,
    /// For each interface element the bodies below and above it, the lower number first.
    pub bodies: Vec<[u32; 2]>,
    /// The node of the uncut mesh that each node comes from.
    pub origin: Vec<u32>,
}

/// Faces of a solid, seen from outside: counter-clockwise in 3-D; in 2-D the body is on the left.
/// For a `Line3` the node in the middle is the last one.
fn solid_faces(shape: Shape) -> &'static [&'static [usize]] {
    match shape {
        Shape::T3 => &[&[0, 1], &[1, 2], &[2, 0]],
        Shape::Q4 => &[&[0, 1], &[1, 2], &[2, 3], &[3, 0]],
        Shape::Q8 | Shape::Q9 => &[&[0, 1, 4], &[1, 2, 5], &[2, 3, 6], &[3, 0, 7]],
        Shape::T4 => &[&[0, 2, 1], &[0, 1, 3], &[1, 2, 3], &[2, 0, 3]],
        Shape::H8 => &[
            &[0, 3, 2, 1],
            &[4, 5, 6, 7],
            &[0, 1, 5, 4],
            &[1, 2, 6, 5],
            &[2, 3, 7, 6],
            &[3, 0, 4, 7],
        ],
        _ => &[],
    }
}

/// Cut a mesh along the borders between bodies and put interface elements there. `body` has
/// a number for each element. Nodes on a border get one copy for each body at them, so where three
/// or more bodies meet each can move on its own. For T3, Q4, Q8, Q9, T4 and H8.
pub fn split(shape: Shape, coords: &[f64], conn: &[u32], body: &[u32]) -> Result<SplitMesh> {
    let kind = InterfaceShape::between(shape)?;
    let (dim, nen) = (shape.dim(), shape.num_nodes());
    if conn.len() != nen * body.len() || !coords.len().is_multiple_of(dim) {
        return Err(Error::Mesh(format!(
            "split: {} nodes of elements and {} bodies do not fit {}",
            conn.len(),
            body.len(),
            shape.name()
        )));
    }
    let count = coords.len() / dim;
    if let Some(n) = conn.iter().find(|&&n| n as usize >= count) {
        return Err(Error::Mesh(format!("split: node {n} out of range")));
    }
    let mut coords = coords.to_vec();
    let mut origin: Vec<u32> = (0..count as u32).collect();
    // the first body at a node keeps it
    let mut first: Vec<Option<u32>> = vec![None; count];
    let mut copies: HashMap<(u32, u32), u32> = HashMap::new();
    let mut new = Vec::with_capacity(conn.len());
    for (nodes, &b) in conn.chunks(nen).zip(body) {
        for &n in nodes {
            new.push(match *first[n as usize].get_or_insert(b) == b {
                true => n,
                false => *copies.entry((n, b)).or_insert_with(|| {
                    let i = n as usize * dim;
                    coords.extend_from_within(i..i + dim);
                    origin.push(n);
                    origin.len() as u32 - 1
                }),
            });
        }
    }

    // a face of the uncut mesh: the element there with the lower body, and the other one
    let mut open: HashMap<Vec<u32>, (usize, &[usize])> = HashMap::new();
    let (mut faces, mut bodies) = (Vec::new(), Vec::new());
    for e in 0..body.len() {
        for &face in solid_faces(shape) {
            let mut key: Vec<u32> = face.iter().map(|&a| conn[nen * e + a]).collect();
            key.sort_unstable();
            let Some((e1, face1)) = open.remove(&key) else {
                open.insert(key, (e, face));
                continue;
            };
            if body[e1] == body[e] {
                continue;
            }
            let (lower, upper, face) = match body[e1] < body[e] {
                true => (e1, e, face1),
                false => (e, e1, face),
            };
            // nodes on the lower side, seen from the upper one, and those of the upper body
            let mut bottom: Vec<usize> = face.iter().map(|&a| nen * lower + a).collect();
            if dim == 2 {
                bottom.swap(0, 1);
            }
            let above = |i: &usize| {
                let same = (0..nen).find(|&a| conn[nen * upper + a] == conn[*i]);
                new[nen * upper + same.expect("they share the face")]
            };
            let mut nodes = vec![0; kind.num_nodes()];
            for (i, p) in bottom.iter().zip(kind.pairs()) {
                nodes[p[0]] = new[*i];
                nodes[p[1]] = above(i);
            }
            faces.extend(nodes);
            bodies.push([body[lower], body[upper]]);
        }
    }
    Ok(SplitMesh {
        coords,
        conn: new,
        shape: kind,
        faces,
        bodies,
        origin,
    })
}
