//! Surfaces of a mesh, and the mortar integrals between two that do not match.
//!
//! The integrals are taken over each slave facet, in its plane: the master facets are
//! projected onto it along its normal and clipped, so no integration cell contains a
//! kink of either side. The rules are exact for lines, triangles and parallelograms. On
//! other quadrilaterals the shape functions are not polynomials; the error of a uniform
//! pressure is then about 1e-6 for moderate distortion.

use crate::data::GlobalData;
use crate::error::{Error, Result};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::TAU;
use std::ops::Range;

pub(super) type V3 = [f64; 3];
type P2 = [f64; 2];

pub(super) fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    a.map(|v| v / l)
}
/// Position of a node out of those of all nodes, with `z = 0` in 2-D.
pub(super) fn position(dim: usize, x: &[f64], node: u32) -> V3 {
    let x = &x[node as usize * dim..][..dim];
    [x[0], x[1], x.get(2).copied().unwrap_or(0.0)]
}

/// Facets of an element, numbered so that the normal points outwards. Those with 6 and 10
/// nodes are the modified triangle and tetrahedron, which are linear between neighbouring
/// nodes: each side has two or four facets.
fn facets(dim: usize, nodes: usize) -> Option<&'static [&'static [usize]]> {
    match (dim, nodes) {
        (2, 3) => Some(&[&[0, 1], &[1, 2], &[2, 0]]),
        (2, 4) => Some(&[&[0, 1], &[1, 2], &[2, 3], &[3, 0]]),
        (3, 4) => Some(&[&[0, 2, 1], &[0, 1, 3], &[1, 2, 3], &[0, 3, 2]]),
        (3, 8) => Some(&[
            &[0, 3, 2, 1],
            &[4, 5, 6, 7],
            &[0, 1, 5, 4],
            &[1, 2, 6, 5],
            &[2, 3, 7, 6],
            &[3, 0, 4, 7],
        ]),
        (2, 6) => Some(&[&[0, 3], &[3, 1], &[1, 4], &[4, 2], &[2, 5], &[5, 0]]),
        (3, 10) => Some(&[
            &[0, 6, 4],
            &[6, 2, 5],
            &[4, 5, 1],
            &[4, 6, 5],
            &[0, 4, 7],
            &[4, 1, 8],
            &[7, 8, 3],
            &[4, 8, 7],
            &[1, 5, 8],
            &[5, 2, 9],
            &[8, 9, 3],
            &[5, 9, 8],
            &[0, 7, 6],
            &[7, 3, 9],
            &[6, 9, 2],
            &[6, 7, 9],
        ]),
        _ => None,
    }
}

/// Nodes of a face of an element, which Abaqus calls `S1`, `S2`, ...; `None` if there is no such
/// face. In 2-D the faces are the edges.
pub fn face_nodes(dim: usize, nodes: usize, face: usize) -> Option<Vec<usize>> {
    // corners of the faces, and the edges with a node in the middle, in their order
    type Table = &'static [&'static [usize]];
    const TRIANGLE: Table = &[&[0, 1], &[1, 2], &[2, 0]];
    const TETRAHEDRON: Table = &[&[0, 1, 2], &[0, 3, 1], &[1, 3, 2], &[2, 3, 0]];
    let (corners, faces, middles): (usize, Table, Table) = match (dim, nodes) {
        (2, 3) => (3, TRIANGLE, &[]),
        (2, 6) => (3, TRIANGLE, TRIANGLE),
        (2, 4) => (4, &[&[0, 1], &[1, 2], &[2, 3], &[3, 0]], &[]),
        (3, 4) => (4, TETRAHEDRON, &[]),
        (3, 10) => (
            4,
            TETRAHEDRON,
            &[&[0, 1], &[1, 2], &[2, 0], &[0, 3], &[1, 3], &[2, 3]],
        ),
        (3, 8) => (
            8,
            &[
                &[0, 1, 2, 3],
                &[4, 7, 6, 5],
                &[0, 4, 5, 1],
                &[1, 5, 6, 2],
                &[2, 6, 7, 3],
                &[3, 7, 4, 0],
            ],
            &[],
        ),
        _ => return None,
    };
    let mut on = faces.get(face.checked_sub(1)?)?.to_vec();
    for (i, edge) in middles.iter().enumerate() {
        if edge.iter().all(|a| on[..].contains(a)) {
            on.push(corners + i);
        }
    }
    Some(on)
}

/// Whether a kernel of the element is that of a [modified](crate::elements::Solid::modified)
/// T6 or T10.
fn is_modified(data: &GlobalData, e: usize) -> bool {
    let block = data.blocks.iter().find(|b| b.elems.contains(&e));
    block.is_some_and(|b| {
        (b.kernels.iter()).any(|k| k.starts_with("t6m_") || k.starts_with("t10m_"))
    })
}

/// Part of the boundary of a body: lines in 2-D, triangles or quadrilaterals in 3-D.
#[derive(Clone, Debug)]
pub struct Surface {
    /// 2, 3 or 4.
    pub nodes_per_facet: usize,
    /// Nodes of all facets, one after the other. The normal points outwards.
    pub facets: Vec<u32>,
}

impl Surface {
    /// The facets that belong to one of the elements `elems` only and whose nodes all
    /// pass `select`, which gets their coordinates. `elems` is the range that
    /// [`GlobalData::add_block`] returns; it tells apart bodies that touch. T6 and T10 must be
    /// [modified](crate::elements::Solid::modified).
    pub fn boundary(
        data: &GlobalData,
        elems: Range<usize>,
        select: impl Fn(&[f64]) -> bool,
    ) -> Result<Self> {
        let mut found: HashMap<Vec<u32>, (usize, Vec<u32>)> = HashMap::new();
        for e in elems {
            let nodes = data.element_nodes(e);
            let quadratic = matches!((data.dim, nodes.len()), (2, 6) | (3, 10));
            let table = facets(data.dim, nodes.len())
                .filter(|_| !quadratic || is_modified(data, e))
                .ok_or_else(|| {
                    Error::Mesh(format!(
                        "contact needs T3, Q4, T4, H8 or modified T6 or T10 elements, element {e} \
                         has {} nodes{}",
                        nodes.len(),
                        if quadratic {
                            " and is not modified"
                        } else {
                            ""
                        }
                    ))
                })?;
            for f in table {
                let f: Vec<u32> = f.iter().map(|&a| nodes[a]).collect();
                let mut key = f.clone();
                key.sort_unstable();
                found.entry(key).or_insert((0, f)).0 += 1;
            }
        }
        let selected = |n: &u32| select(data.coords().entity(*n as usize));
        let mut list: Vec<Vec<u32>> = (found.into_values())
            .filter(|(count, f)| *count == 1 && f.iter().all(selected))
            .map(|(_, f)| f)
            .collect();
        list.sort_unstable(); // the order of a hash map changes from run to run
        let nodes_per_facet = list.first().map_or(data.dim, Vec::len);
        if list.is_empty() {
            return Err(Error::Mesh("the contact surface has no facets".into()));
        }
        if list.iter().any(|f| f.len() != nodes_per_facet) {
            return Err(Error::Mesh(
                "a contact surface must have facets of one kind".into(),
            ));
        }
        Ok(Self {
            nodes_per_facet,
            facets: list.concat(),
        })
    }

    /// The facets of some faces, `(element, face)`. Faces are numbered as in Abaqus, from 1 on,
    /// see [`face_nodes`].
    pub fn from_faces(data: &GlobalData, faces: &[(usize, usize)]) -> Result<Self> {
        let mut list: Vec<Vec<u32>> = Vec::new();
        for &(e, face) in faces {
            let nodes = data.element_nodes(e);
            let (Some(table), Some(on)) = (
                facets(data.dim, nodes.len()),
                face_nodes(data.dim, nodes.len(), face),
            ) else {
                return Err(Error::Mesh(format!(
                    "contact: element {e} with {} nodes has no face {face}; T3, Q4, T4, H8 and \
                     modified T6 and T10 elements are supported",
                    nodes.len()
                )));
            };
            if matches!((data.dim, nodes.len()), (2, 6) | (3, 10)) && !is_modified(data, e) {
                return Err(Error::Mesh(format!(
                    "contact needs modified T6 and T10 elements, element {e} is not"
                )));
            }
            let on_face = table.iter().filter(|f| f.iter().all(|a| on.contains(a)));
            list.extend(on_face.map(|f| f.iter().map(|&a| nodes[a]).collect()));
        }
        list.sort_unstable();
        list.dedup();
        let nodes_per_facet = list.first().map_or(data.dim, Vec::len);
        if list.is_empty() {
            return Err(Error::Mesh("the contact surface has no facets".into()));
        }
        if list.iter().any(|f| f.len() != nodes_per_facet) {
            return Err(Error::Mesh(
                "a contact surface must have facets of one kind".into(),
            ));
        }
        Ok(Self {
            nodes_per_facet,
            facets: list.concat(),
        })
    }

    /// The reverse of [`from_faces`](Self::from_faces): the faces of `elems` that the surface
    /// consists of.
    pub fn faces(&self, data: &GlobalData, elems: Range<usize>) -> Vec<(usize, usize)> {
        let mut known: HashMap<u32, Vec<&[u32]>> = HashMap::new();
        for f in self.facets.chunks(self.nodes_per_facet) {
            known.entry(f[0]).or_default().push(f);
        }
        let mut faces = Vec::new();
        for e in elems {
            let nodes = data.element_nodes(e);
            let Some(table) = facets(data.dim, nodes.len()) else {
                continue;
            };
            for face in 1.. {
                let Some(on) = face_nodes(data.dim, nodes.len(), face) else {
                    break;
                };
                let mut on_face = table.iter().filter(|f| f.iter().all(|a| on.contains(a)));
                if on_face.all(|f| {
                    let f: Vec<u32> = f.iter().map(|&a| nodes[a]).collect();
                    known.get(&f[0]).is_some_and(|k| k.contains(&&f[..]))
                }) {
                    faces.push((e, face));
                }
            }
        }
        faces
    }

    pub fn num_facets(&self) -> usize {
        self.facets.len() / self.nodes_per_facet
    }

    /// Nodes in ascending order, each with its share of the area (length in 2-D): the
    /// integral of its shape function. A uniform pressure times this is the nodal load.
    pub fn nodal_areas(&self, data: &GlobalData) -> Vec<(u32, f64)> {
        let mut areas = BTreeMap::new();
        for f in self.facets.chunks(self.nodes_per_facet) {
            let x = Facet::new(data.dim, &data.coords().data, f).x;
            let shares = match x.len() {
                // the Jacobian determinant is bilinear, and `turn / 4` at the corners
                4 => {
                    let j = [0, 1, 2, 3].map(|a| turn(x[a], x[(a + 1) % 4], x[(a + 3) % 4]));
                    [0, 1, 2, 3].map(|a| {
                        (4.0 * j[a] + 2.0 * (j[(a + 1) % 4] + j[(a + 3) % 4]) + j[(a + 2) % 4])
                            / 36.0
                    })
                }
                n => [cells(&x).iter().map(|c| c.1).sum::<f64>() / n as f64; 4],
            };
            for (&a, v) in f.iter().zip(shares) {
                *areas.entry(a).or_insert(0.0) += v;
            }
        }
        areas.into_iter().collect()
    }
}

/// Up to four values, one for each node of a facet.
type Nodal = [f64; 4];

/// A facet projected onto a plane.
struct Facet {
    normal: V3,
    centre: V3,
    /// In 2-D the second one is the `z` axis.
    axes: [V3; 2],
    /// Nodes in the plane; the second coordinate is zero in 2-D.
    x: Vec<P2>,
}

impl Facet {
    /// In its own plane, or the mean plane of a warped quadrilateral.
    fn new(dim: usize, coords: &[f64], nodes: &[u32]) -> Self {
        let x: Vec<V3> = nodes.iter().map(|&n| position(dim, coords, n)).collect();
        let normal = unit(area_vector(&x));
        let centre = mean(&x);
        let first = match x.len() {
            2 => sub(x[1], x[0]),
            _ => {
                let d = sub(x[1], x[0]);
                let out = dot(d, normal);
                [0, 1, 2].map(|i| d[i] - out * normal[i])
            }
        };
        let first = unit(first);
        let mut facet = Self {
            normal,
            centre,
            axes: [first, cross(normal, first)],
            x: Vec::new(),
        };
        facet.x = facet.project(&x);
        facet
    }
    fn project(&self, x: &[V3]) -> Vec<P2> {
        let flat = x.len() == 2;
        (x.iter())
            .map(|&x| {
                let d = sub(x, self.centre);
                [
                    dot(d, self.axes[0]),
                    if flat { 0.0 } else { dot(d, self.axes[1]) },
                ]
            })
            .collect()
    }
    fn shape(&self, p: P2) -> Nodal {
        shape(&self.x, p)
    }
    /// Length of the circle through a point of a facet whose x is the radius.
    fn ring(&self, p: P2) -> f64 {
        TAU * (self.centre[0] + p[0] * self.axes[0][0])
    }
}

fn mean(x: &[V3]) -> V3 {
    [0, 1, 2].map(|i| x.iter().map(|x| x[i]).sum::<f64>() / x.len() as f64)
}

/// Normal times area, or times length in 2-D.
fn area_vector(x: &[V3]) -> V3 {
    match x.len() {
        2 => [x[1][1] - x[0][1], x[0][0] - x[1][0], 0.0],
        3 => cross(sub(x[1], x[0]), sub(x[2], x[0])).map(|v| 0.5 * v),
        _ => cross(sub(x[2], x[0]), sub(x[3], x[1])).map(|v| 0.5 * v),
    }
}

/// Shape functions of the facet with these nodes at a point of the plane.
fn shape(x: &[P2], p: P2) -> Nodal {
    match x.len() {
        2 => {
            let s = (p[0] - x[0][0]) / (x[1][0] - x[0][0]);
            [1.0 - s, s, 0.0, 0.0]
        }
        3 => {
            let area = turn(x[0], x[1], x[2]);
            let (b, c) = (turn(x[0], p, x[2]) / area, turn(x[0], x[1], p) / area);
            [1.0 - b - c, b, c, 0.0]
        }
        _ => {
            // natural coordinates by Newton's method, exact at once for parallelograms
            let (mut r, mut s) = (0.0, 0.0);
            let mut n = [0.25; 4];
            for _ in 0..12 {
                let (a, b, c, d) = (1.0 - r, 1.0 + r, 1.0 - s, 1.0 + s);
                n = [a * c, b * c, b * d, a * d].map(|v| 0.25 * v);
                let dr = [-c, c, d, -d].map(|v| 0.25 * v);
                let ds = [-a, -b, b, a].map(|v| 0.25 * v);
                let sum = |w: &Nodal, i: usize| (0..4).map(|k| w[k] * x[k][i]).sum::<f64>();
                let miss = [p[0] - sum(&n, 0), p[1] - sum(&n, 1)];
                let j = [[sum(&dr, 0), sum(&ds, 0)], [sum(&dr, 1), sum(&ds, 1)]];
                let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
                let step = [
                    (j[1][1] * miss[0] - j[0][1] * miss[1]) / det,
                    (j[0][0] * miss[1] - j[1][0] * miss[0]) / det,
                ];
                if step[0].abs() + step[1].abs() < 1e-14 {
                    break;
                }
                r += step[0];
                s += step[1];
            }
            n
        }
    }
}

/// Twice the area of a triangle, positive if counter-clockwise.
fn turn(a: P2, b: P2, c: P2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// The common part of two convex polygons, both counter-clockwise, or of two lines,
/// the first of them ascending (Sutherland and Hodgman).
fn clip(slave: &[P2], master: &[P2]) -> Vec<P2> {
    if slave.len() == 2 {
        let (a, b) = (master[0][0], master[1][0]);
        let (low, high) = (slave[0][0].max(a.min(b)), slave[1][0].min(a.max(b)));
        return match low < high {
            true => vec![[low, 0.0], [high, 0.0]],
            false => Vec::new(),
        };
    }
    let mut out = master.to_vec();
    for i in 0..slave.len() {
        let (a, b) = (slave[i], slave[(i + 1) % slave.len()]);
        let poly = std::mem::take(&mut out);
        for (k, &p) in poly.iter().enumerate() {
            let q = poly[(k + 1) % poly.len()];
            let (dp, dq) = (turn(a, b, p), turn(a, b, q));
            if dp >= 0.0 {
                out.push(p);
            }
            if (dp > 0.0 && dq < 0.0) || (dp < 0.0 && dq > 0.0) {
                let s = dp / (dp - dq);
                out.push([p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1])]);
            }
        }
    }
    out
}

/// Integration points of a line or a convex polygon, with weights that add up to its
/// size. Exact for polynomials of degree 3 on a line, 5 on a polygon.
fn cells(x: &[P2]) -> Vec<(P2, f64)> {
    if x.len() == 2 {
        let (mid, half) = (0.5 * (x[0][0] + x[1][0]), 0.5 * (x[1][0] - x[0][0]));
        let d = half / 3f64.sqrt();
        return vec![([mid - d, 0.0], half), ([mid + d, 0.0], half)];
    }
    let root = 15f64.sqrt();
    let rule = [
        (1.0 / 3.0, 0.225),
        ((6.0 - root) / 21.0, (155.0 - root) / 1200.0),
        ((6.0 + root) / 21.0, (155.0 + root) / 1200.0),
    ];
    let mut points = Vec::with_capacity(7 * x.len().saturating_sub(2));
    for i in 1..x.len().saturating_sub(1) {
        let t = [x[0], x[i], x[i + 1]];
        let area = 0.5 * turn(t[0], t[1], t[2]);
        for (r, &(b, w)) in rule.iter().enumerate() {
            for apex in 0..if r == 0 { 1 } else { 3 } {
                let l = |k: usize| if k == apex { 1.0 - 2.0 * b } else { b };
                let p = [0, 1].map(|c| (0..3).map(|k| l(k) * t[k][c]).sum());
                points.push((p, w * area));
            }
        }
    }
    points
}

/// One slave node of a contact interface.
#[derive(Clone, Debug)]
pub struct SlaveNode {
    pub node: u32,
    /// Outwards.
    pub normal: [f64; 3],
    /// `D`: the integral of the multiplier's shape function times that of the node,
    /// which is the area that belongs to the node. All other entries of its row are
    /// zero, because the shape functions of the multipliers are dual.
    pub area: f64,
    /// Row of `M`: the same with the master nodes. Adds up to `area`.
    pub master: Vec<(u32, f64)>,
}

/// Least part of its area with which a node takes part, about a strip of a fifth of a
/// facet.
const LEAST_COVER: f64 = 0.02;

/// Mean normal at each node of a surface, weighted with the area of the facets. Not of
/// unit length.
pub(super) fn normals(dim: usize, coords: &[f64], surface: &Surface) -> HashMap<u32, V3> {
    let mut normals: HashMap<u32, V3> = HashMap::new();
    for f in surface.facets.chunks(surface.nodes_per_facet) {
        let x: Vec<V3> = f.iter().map(|&n| position(dim, coords, n)).collect();
        let a = area_vector(&x);
        for &n in f {
            let sum = normals.entry(n).or_insert([0.0; 3]);
            (0..3).for_each(|i| sum[i] += a[i]);
        }
    }
    normals
}

/// `v` turned like the direction `a`, which becomes `b`, on the shortest way. In 3-D this
/// leaves out a rotation about `b`.
pub(super) fn turned(v: V3, a: V3, b: V3) -> V3 {
    let (a, b) = (unit(a), unit(b));
    let (axis, cosine) = (cross(a, b), dot(a, b));
    if cosine < -0.99 {
        return v; // no unique way
    }
    let once = cross(axis, v);
    let twice = cross(axis, once);
    [0, 1, 2].map(|i| v[i] + once[i] + twice[i] / (1.0 + cosine))
}

/// Slave nodes that have a part of the master surface within `reach` of their facets, for
/// nodes at `coords`.
///
/// The normal is the mean over the facets at the node, weighted with their area,
/// without the components `fixed` holds. Nodes that cannot move along it are left out.
///
/// With `axisymmetric` x is the radius, and areas are those of the whole ring.
pub(super) fn interface(
    dim: usize,
    coords: &[f64],
    slave: &Surface,
    master: &Surface,
    fixed: &[bool],
    reach: f64,
    axisymmetric: bool,
) -> Result<Vec<SlaveNode>> {
    let sorted = |s: &Surface| {
        let mut n = s.facets.clone();
        n.sort_unstable();
        n.dedup();
        n
    };
    let (slaves, masters) = (sorted(slave), sorted(master));
    if let Some(n) = slaves.iter().find(|n| masters.binary_search(n).is_ok()) {
        return Err(Error::Mesh(format!(
            "node {n} is on both contact surfaces; the bodies must not share nodes"
        )));
    }
    let normals = normals(dim, coords, slave);

    let mut whole: HashMap<u32, f64> = HashMap::new(); // area of each node if all is covered
    for f in slave.facets.chunks(slave.nodes_per_facet) {
        let facet = Facet::new(dim, coords, f);
        for (p, w) in cells(&facet.x) {
            let w = if axisymmetric { w * facet.ring(p) } else { w };
            let n = facet.shape(p);
            (f.iter().zip(n)).for_each(|(&a, n)| *whole.entry(a).or_insert(0.0) += w * n);
        }
    }

    // master facets with their boxes
    struct Target<'a> {
        nodes: &'a [u32],
        x: Vec<V3>,
        normal: V3,
        low: V3,
        high: V3,
    }
    let bounds = |x: &[V3]| {
        let fold = |f: fn(f64, f64) -> f64, i: usize| x.iter().map(|x| x[i]).reduce(f).unwrap();
        (
            [0, 1, 2].map(|i| fold(f64::min, i)),
            [0, 1, 2].map(|i| fold(f64::max, i)),
        )
    };
    let targets: Vec<Target> = (master.facets.chunks(master.nodes_per_facet))
        .map(|nodes| {
            let x: Vec<V3> = nodes.iter().map(|&n| position(dim, coords, n)).collect();
            let (low, high) = bounds(&x);
            let normal = unit(area_vector(&x));
            Target {
                nodes,
                x,
                normal,
                low,
                high,
            }
        })
        .collect();

    type Rows = (Nodal, Vec<(u32, Nodal)>);
    let integrate = |nodes: &[u32]| -> Rows {
        let facet = Facet::new(dim, coords, nodes);
        let k = nodes.len();
        let x: Vec<V3> = nodes.iter().map(|&n| position(dim, coords, n)).collect();
        let (low, high) = bounds(&x);
        let near = |t: &&Target| {
            (0..3).all(|i| t.low[i] <= high[i] + reach && t.high[i] >= low[i] - reach)
                && dot(t.normal, facet.normal) < -0.1
        };
        let mut area = [0.0; 4]; // integral of N_a
        let mut mass = [[0.0; 4]; 4]; // of N_a N_b
        let mut mixed: Vec<(u32, Nodal)> = Vec::new(); // of N_a times that of a master node
        for t in targets.iter().filter(near) {
            // seen from the slave the master runs clockwise
            let (mut nodes, mut x) = (t.nodes.to_vec(), t.x.clone());
            nodes.reverse();
            x.reverse();
            let flat = facet.project(&x);
            let common = clip(&facet.x, &flat);
            if common.len() < k.min(3) {
                continue;
            }
            // distance at the middle of the common part
            let mid =
                [0, 1].map(|c| common.iter().map(|p| p[c]).sum::<f64>() / common.len() as f64);
            let n = shape(&flat, mid);
            let height = |b: usize| dot(sub(x[b], facet.centre), facet.normal);
            let distance: f64 = (0..x.len()).map(|b| n[b] * height(b)).sum();
            if distance.abs() > reach {
                continue;
            }
            let mut rows = vec![[0.0; 4]; x.len()];
            for (p, w) in cells(&common) {
                let w = if axisymmetric { w * facet.ring(p) } else { w };
                let (ns, nm) = (facet.shape(p), shape(&flat, p));
                for a in 0..k {
                    area[a] += w * ns[a];
                    (0..k).for_each(|b| mass[a][b] += w * ns[a] * ns[b]);
                    (rows.iter_mut().zip(nm)).for_each(|(r, nm)| r[a] += w * ns[a] * nm);
                }
            }
            mixed.extend(nodes.into_iter().zip(rows));
        }
        // A facet that is hardly covered has no well-defined dual shape functions.
        let size: f64 = (cells(&facet.x).iter())
            .map(|&(p, w)| if axisymmetric { w * facet.ring(p) } else { w })
            .sum();
        if area.iter().sum::<f64>() < 1e-3 * size {
            return ([0.0; 4], Vec::new());
        }
        // Dual shape functions psi_a = area_a (mass^-1)_ac N_c. Mass and areas are those
        // of the covered part, so that a partly covered facet passes the patch test.
        let inverse = invert(mass, k);
        for (_, row) in &mut mixed {
            let r = *row;
            *row =
                [0, 1, 2, 3].map(|a| area[a] * (0..k).map(|c| inverse[a][c] * r[c]).sum::<f64>());
        }
        (area, mixed)
    };
    let list: Vec<&[u32]> = slave.facets.chunks(slave.nodes_per_facet).collect();
    let parts: Vec<Rows> = list.par_iter().map(|f| integrate(f)).collect();

    let mut rows: BTreeMap<u32, (f64, BTreeMap<u32, f64>)> = BTreeMap::new();
    for (nodes, (area, mixed)) in list.iter().zip(parts) {
        for (a, &n) in nodes.iter().enumerate().filter(|(a, _)| area[*a] > 0.0) {
            let row = rows.entry(n).or_default();
            row.0 += area[a];
            for (m, v) in &mixed {
                *row.1.entry(*m).or_insert(0.0) += v[a];
            }
        }
    }
    let mut out = Vec::with_capacity(rows.len());
    for (node, (area, master)) in rows {
        // The condition of a node beyond the edge of the master extrapolates from the
        // covered strip. For a narrow one that amplifies every error, so leave it out.
        if area < LEAST_COVER * whole[&node] {
            continue;
        }
        let full = unit(normals[&node]);
        let mut normal = full;
        for c in (0..dim).filter(|&c| fixed[node as usize * dim + c]) {
            normal[c] = 0.0;
        }
        if dot(normal, normal) > 0.25 {
            out.push(SlaveNode {
                node,
                normal: unit(normal),
                area,
                master: master.into_iter().filter(|m| m.1 != 0.0).collect(),
            });
        }
    }
    Ok(out)
}

/// Inverse of the leading `n * n` block, symmetric positive definite (Gauss-Jordan).
fn invert(mut a: [[f64; 4]; 4], n: usize) -> [[f64; 4]; 4] {
    let mut inv = [[0.0; 4]; 4];
    (0..n).for_each(|i| inv[i][i] = 1.0);
    for p in 0..n {
        let d = 1.0 / a[p][p];
        (a[p], inv[p]) = (a[p].map(|v| v * d), inv[p].map(|v| v * d));
        for r in (0..n).filter(|&r| r != p) {
            let f = a[r][p];
            for c in 0..n {
                a[r][c] -= f * a[p][c];
                inv[r][c] -= f * inv[p][c];
            }
        }
    }
    inv
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elements::Shape;
    use crate::mesh_gen;

    #[test]
    fn clipped_polygons_have_the_right_area() {
        let square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let area = |p: &[P2]| cells(p).iter().map(|c| c.1).sum::<f64>();
        // turned by 45 degrees around the centre: a regular octagon is left
        let h = 0.5 * 2f64.sqrt();
        let turned = [
            [0.5, 0.5 - h],
            [0.5 + h, 0.5],
            [0.5, 0.5 + h],
            [0.5 - h, 0.5],
        ];
        let octagon = clip(&square, &turned);
        assert_eq!(octagon.len(), 8);
        assert!((area(&octagon) - (2.0 * 2f64.sqrt() - 2.0)).abs() < 1e-14);
        // inside, around and beside
        let small = square.map(|p| [0.2 + 0.5 * p[0], 0.3 + 0.5 * p[1]]);
        assert!((area(&clip(&square, &small)) - 0.25).abs() < 1e-14);
        assert!((area(&clip(&small, &square)) - 0.25).abs() < 1e-14);
        let away = square.map(|p| [p[0] + 2.0, p[1]]);
        assert!(area(&clip(&square, &away)).abs() < 1e-14);
    }

    #[test]
    fn polygon_rule_is_exact_to_degree_five() {
        let triangle = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let factorial = |n: i32| (1..=n).map(f64::from).product::<f64>();
        for i in 0..=5 {
            for j in 0..=5 - i {
                let q: f64 = (cells(&triangle).iter())
                    .map(|(p, w)| w * p[0].powi(i) * p[1].powi(j))
                    .sum();
                let exact = factorial(i) * factorial(j) / factorial(i + j + 2);
                assert!((q - exact).abs() < 1e-15, "{i} {j}");
            }
        }
    }

    /// Two boxes, the upper one on part of the lower one and with another mesh.
    fn boxes(shape: Shape, n: [usize; 2], width: f64) -> (GlobalData, Surface, Surface) {
        let d = shape.dim();
        let (mut x, conn) = mesh_gen::box_mesh(shape, [n[0]; 3], [1.0; 3]);
        let (upper, other) = mesh_gen::box_mesh(shape, [n[1]; 3], [width; 3]);
        let first = (x.len() / d) as u32;
        for p in upper.chunks(d) {
            let mut p = p.to_vec();
            // not parallel to the mesh below
            if d == 3 && p[0] > 1e-9 && p[0] < width - 1e-9 {
                p[0] += 0.3 * width / n[1] as f64 * (5.0 * p[1]).sin();
            }
            p[0] += 0.07;
            p[d - 1] += 1.0;
            x.extend(p);
        }
        let mut data = GlobalData::new(d, d, x).unwrap();
        let nen = shape.num_nodes();
        let a = data.add_block("lower", nen, &conn, &[]).unwrap();
        let other: Vec<u32> = other.iter().map(|n| n + first).collect();
        let b = data.add_block("upper", nen, &other, &[]).unwrap();
        let at = |x: &[f64]| (x[x.len() - 1] - 1.0).abs() < 1e-9;
        let lower = Surface::boundary(&data, a, at).unwrap();
        let upper = Surface::boundary(&data, b, at).unwrap();
        (data, lower, upper)
    }

    /// `M` transfers constant and linear functions exactly, also where the master
    /// covers only a part of a slave facet.
    #[test]
    fn mortar_operator_is_linearly_exact() {
        for shape in [Shape::Q4, Shape::H8, Shape::T4] {
            for (n, width) in [([3, 4], 0.61), ([4, 3], 0.9)] {
                let (data, lower, upper) = boxes(shape, n, width);
                let free = vec![false; data.num_dofs()];
                let d = shape.dim();
                for (slave, master) in [(&lower, &upper), (&upper, &lower)] {
                    let rows = interface(
                        data.dim,
                        &data.coords().data,
                        slave,
                        master,
                        &free,
                        0.1,
                        false,
                    )
                    .unwrap();
                    let area: f64 = rows.iter().map(|r| r.area).sum();
                    let exact = width.powi(d as i32 - 1);
                    // nodes with a sliver of their area are left out
                    assert!(
                        (area / exact - 1.0).abs() < 0.01,
                        "{shape:?} {area} {exact}"
                    );
                    for r in &rows {
                        assert!(r.area > 0.0);
                        let x = position(data.dim, &data.coords().data, r.node);
                        for f in [|_: V3| 1.0, |x: V3| x[0], |x: V3| x[1], |x: V3| x[2]] {
                            let m: f64 = (r.master.iter())
                                .map(|&(n, m)| m * f(position(data.dim, &data.coords().data, n)))
                                .sum();
                            assert!((m / r.area - f(x)).abs() < 1e-9, "{shape:?} {r:?}");
                        }
                        let up = if std::ptr::eq(slave, &lower) {
                            1.0
                        } else {
                            -1.0
                        };
                        assert!((r.normal[d - 1] - up).abs() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn surfaces_point_outwards_and_have_the_right_area() {
        for shape in [Shape::Q4, Shape::T4, Shape::H8, Shape::T6, Shape::T10] {
            let (x, conn) = mesh_gen::box_mesh(shape, [2, 3, 2], [1.0, 2.0, 3.0]);
            let d = shape.dim();
            let mut data = GlobalData::new(d, d, x).unwrap();
            let e = (data.add_block(
                "b",
                shape.num_nodes(),
                &conn,
                &[&format!("{}m_elastic", shape.name())],
            ))
            .unwrap();
            let s = Surface::boundary(&data, e, |_| true).unwrap();
            let total: f64 = s.nodal_areas(&data).iter().map(|a| a.1).sum();
            assert!((total - if d == 2 { 6.0 } else { 22.0 }).abs() < 1e-12);
            let middle = [0.5, 1.0, if d == 2 { 0.0 } else { 1.5 }];
            for f in s.facets.chunks(s.nodes_per_facet) {
                let f = Facet::new(data.dim, &data.coords().data, f);
                assert!(dot(f.normal, sub(f.centre, middle)) > 0.0, "{shape:?}");
            }
        }
    }

    #[test]
    fn quadratic_elements_and_shared_nodes_are_errors() {
        let (x, conn) = mesh_gen::box_mesh(Shape::Q8, [2, 2, 0], [1.0; 3]);
        let mut data = GlobalData::new(2, 2, x).unwrap();
        let e = data.add_block("b", 8, &conn, &[]).unwrap();
        assert!(Surface::boundary(&data, e, |_| true).is_err());
        let (x, conn) = mesh_gen::box_mesh(Shape::T6, [2, 2, 0], [1.0; 3]);
        let mut data = GlobalData::new(2, 2, x).unwrap();
        let e = data.add_block("b", 6, &conn, &["t6_elastic"]).unwrap();
        assert!(Surface::boundary(&data, e, |_| true).is_err());

        let (data, lower, _) = boxes(Shape::Q4, [2, 2], 0.5);
        let free = vec![false; data.num_dofs()];
        assert!(
            interface(
                data.dim,
                &data.coords().data,
                &lower,
                &lower,
                &free,
                0.1,
                false
            )
            .is_err()
        );
        assert!(Surface::boundary(&data, 0..4, |_| false).is_err());
    }
}
