//! Contact of a thin shell with itself, for the folds of
//! [`KirchhoffLove`](crate::elements::KirchhoffLove) shells on NURBS.
//!
//! The regions that touch are not known beforehand. In every iteration each of a grid of
//! points on the surface looks for the closest points of other parts of it. If their distance
//! `d` is less than the thickness `t`, the faces overlap, and an energy
//!
//! ```text
//! 1/2 k (t - d)²     per area
//! ```
//!
//! pushes them apart (a penalty). `d` is the distance to the *closest* point of the smooth
//! surface, so there is no friction, and forces and stiffness are its exact derivatives:
//! `K` stays symmetric, and Newton's method keeps its convergence.
//!
//! * **Which side?** The two surfaces are pushed along the line between them, on whichever side
//!   they are. A step must therefore not carry one through the other: below half of the thickness
//!   the evaluation fails, and the arc-length method halves the step.
//! * **Neighbours** on the shell are close to each other without contact. Points whose distance
//!   in the undeformed shell is less than three times the thickness do not touch. That is
//!   more than the `π t / 2` of a fold that is pressed flat.
//! * **Symmetry:** [`mirrored`](ShellSelfContact::mirrored) adds the images of the shell
//!   at its planes of symmetry, so that a fold can touch its own image.
//! * **Plates:** [`plate`](ShellSelfContact::plate) adds a rigid plane, such as the one that
//!   crushes the shell, which moves with one of its nodes.
//! * The faces are `t / 2` from the middle surface of the undeformed thickness.
//!
//! Give it to [`LoadPath::interaction`](crate::statics::LoadPath::interaction).

use crate::error::{Error, Result};
use crate::nurbs::{NurbsMesh, ShapeAt};
use crate::statics::{Interaction, Reaction};
use rayon::prelude::*;
use std::collections::HashMap;

type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn distance(a: V3, b: V3) -> f64 {
    let d = sub(a, b);
    dot(d, d).sqrt()
}

/// Points in each direction of an element, and those from which the search starts.
const POINTS: usize = 4;
/// Most surfaces that can touch the same point.
const LAYERS: usize = 4;

/// A point of the undeformed surface.
struct Sample {
    /// Parameters of the surface.
    at: [f64; 2],
    element: usize,
    nodes: Vec<usize>,
    /// Shape functions.
    shape: Vec<f64>,
    area: f64,
    position: V3,
}

/// Rigid plane normal to a coordinate axis.
struct Plate {
    /// Dof of a node in the plane, in the direction of the normal.
    dof: usize,
    /// Side of the shell, 1 or -1.
    side: f64,
}

/// A point that touches another part of the shell.
struct Touch {
    sample: usize,
    /// Element and image that it touches.
    element: usize,
    image: usize,
    distance: f64,
    /// Contribution to `R` and `K`, for the nodes of both elements, first those of the sample.
    r: Vec<f64>,
    k: Vec<f64>,
}

/// See the [module docs](self).
pub struct ShellSelfContact {
    mesh: NurbsMesh,
    thickness: f64,
    stiffness: f64,
    /// Factors on the coordinates; the first is the shell itself.
    images: Vec<V3>,
    samples: Vec<Sample>,
    plates: Vec<Plate>,
    /// Longest distance between a point of the surface and the closest sample, with some reserve.
    spacing: f64,
    contacts: usize,
    overlap: f64,
    force: f64,
    energy: f64,
}

impl ShellSelfContact {
    /// For a shell on `mesh`, undeformed, whose control points are the first nodes of the model
    /// with three dofs each. `stiffness` is `k`, a pressure per overlap. About `0.01 E /
    /// thickness` lets the faces overlap by `100 p / E` of the thickness under a pressure `p`.
    pub fn new(mesh: &NurbsMesh, thickness: f64, stiffness: f64) -> Result<Self> {
        if !(thickness > 0.0 && stiffness > 0.0) {
            return Err(Error::Input(
                "contact needs a thickness and a stiffness above zero".into(),
            ));
        }
        let [nu, nv] = mesh.n;
        let mut samples = Vec::with_capacity(nu * nv * POINTS * POINTS);
        let mut spacing: f64 = 0.0;
        for (j, i) in (0..nv * POINTS).flat_map(|j| (0..nu * POINTS).map(move |i| (j, i))) {
            let size = mesh.n.map(|n| 1.0 / (n * POINTS) as f64);
            let at = [(i as f64 + 0.5) * size[0], (j as f64 + 0.5) * size[1]];
            let s = mesh.shape_at(at);
            let [x, xu, xv] = [0, 1, 2].map(|d| s.sum(&mesh.coords, d));
            let n = cross(xu, xv);
            let cell = [dot(xu, xu).sqrt() * size[0], dot(xv, xv).sqrt() * size[1]];
            spacing = spacing.max(cell[0].hypot(cell[1]));
            samples.push(Sample {
                at,
                element: s.element,
                shape: s.values.iter().map(|v| v[0]).collect(),
                nodes: s.nodes,
                area: dot(n, n).sqrt() * size[0] * size[1],
                position: x,
            });
        }
        Ok(Self {
            mesh: mesh.clone(),
            thickness,
            stiffness,
            images: vec![[1.0; 3]],
            samples,
            plates: Vec::new(),
            spacing,
            contacts: 0,
            overlap: 0.0,
            force: 0.0,
            energy: 0.0,
        })
    }
    /// The model is one side of a plane of symmetry through the origin with the normal `axis`.
    pub fn mirrored(mut self, axis: usize) -> Self {
        for i in 0..self.images.len() {
            let mut image = self.images[i];
            image[axis] = -image[axis];
            self.images.push(image);
        }
        self
    }
    /// A rigid plate, normal to an axis, that holds the control point with this `dof`, whose
    /// direction is the normal. The shell is on its positive or negative side. As for
    /// neighbours, points closer than three times the thickness in the undeformed shell do not
    /// touch it.
    pub fn plate(mut self, dof: usize, positive: bool) -> Self {
        let side = if positive { 1.0 } else { -1.0 };
        self.plates.push(Plate { dof, side });
        self
    }
    /// Points that look for contact.
    pub fn points(&self) -> usize {
        self.samples.len()
    }
    /// Points in contact at the last evaluation.
    pub fn contacts(&self) -> usize {
        self.contacts
    }
    /// Largest overlap of the faces, or of a face and a plate, at the last evaluation.
    pub fn overlap(&self) -> f64 {
        self.overlap
    }
    /// Sum of the contact forces at the last evaluation, without their directions, of all points
    /// of the model. Both faces count half.
    pub fn force(&self) -> f64 {
        self.force
    }
    /// Of the overlap at the last evaluation.
    pub fn energy(&self) -> f64 {
        self.energy
    }

    /// Everything that touches sample `s`. `x` are the present control points, `grid` the
    /// samples of all images in cells of the size `reach`.
    fn touches(
        &self,
        s: usize,
        x: &[f64],
        present: &[V3],
        grid: &HashMap<[i32; 3], Vec<(u32, u32)>>,
        reach: f64,
    ) -> Result<Vec<Touch>> {
        let (sample, here) = (&self.samples[s], present[s]);
        let (t, apart) = (self.thickness, 3.0 * self.thickness);
        let mut near: Vec<(f64, usize, usize)> = Vec::new();
        let c = cell(here, reach);
        for (i, j, k) in
            (-1..2).flat_map(|i| (-1..2).flat_map(move |j| (-1..2).map(move |k| (i, j, k))))
        {
            let Some(all) = grid.get(&[c[0] + i, c[1] + j, c[2] + k]) else {
                continue;
            };
            for &(m, image) in all {
                let (m, image) = (m as usize, image as usize);
                let f = self.images[image];
                let d = distance(here, mul(f, present[m]));
                if d < reach && distance(sample.position, mul(f, self.samples[m].position)) > apart
                {
                    near.push((d, m, image));
                }
            }
        }
        near.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        let mut found: Vec<([f64; 2], usize)> = Vec::new();
        let mut touches = Vec::new();
        // a start belongs to a point that was found if it is at most this far away
        let step = self.mesh.n.map(|n| 1.5 / n as f64);
        let known = |found: &[([f64; 2], usize)], at: [f64; 2], image: usize, part: f64| {
            (found.iter())
                .any(|&(p, i)| i == image && (0..2).all(|c| (p[c] - at[c]).abs() < part * step[c]))
        };
        for (_, m, image) in near {
            if touches.len() == LAYERS {
                break;
            }
            let start = self.samples[m].at;
            if known(&found, start, image, 1.0) {
                continue;
            }
            let f = self.images[image];
            let Some((at, surface)) = self.closest(x, here, start, f) else {
                continue;
            };
            if known(&found, at, image, 0.1) {
                continue;
            }
            found.push((at, image));
            let undeformed = mul(f, surface.sum(&self.mesh.coords, 0));
            let d = distance(here, mul(f, surface.sum(x, 0)));
            if d >= t || distance(sample.position, undeformed) <= apart {
                continue;
            }
            if d < 0.5 * t {
                return Err(Error::Solver(
                    "the faces of the shell overlap by more than half of its thickness".into(),
                ));
            }
            touches.push(self.derivatives(s, x, here, surface, image)?);
        }
        Ok(touches)
    }

    /// Parameters of the local minimum of the distance from `p` to the image `f` of the
    /// surface, if there is one near `start` and within the surface.
    fn closest(&self, x: &[f64], p: V3, start: [f64; 2], f: V3) -> Option<([f64; 2], ShapeAt)> {
        let mut at = start;
        let p = mul(f, p); // instead of the image of the surface
        for _ in 0..30 {
            let s = self.mesh.shape_at(at);
            let [y, a, b, aa, ab, bb] = std::array::from_fn(|d| s.sum(x, d));
            let r = sub(p, y);
            let g = [dot(r, a), dot(r, b)];
            // half the Hessian of the squared distance; far away only its positive part
            let m = [dot(a, a), dot(a, b), dot(b, b)];
            let full = [m[0] - dot(r, aa), m[1] - dot(r, ab), m[2] - dot(r, bb)];
            let definite =
                |h: [f64; 3]| h[0] > 0.0 && h[0] * h[2] - h[1] * h[1] > 1e-6 * m[0] * m[2];
            let h = if definite(full) { full } else { m };
            let det = h[0] * h[2] - h[1] * h[1];
            let mut step = [
                (h[2] * g[0] - h[1] * g[1]) / det,
                (h[0] * g[1] - h[1] * g[0]) / det,
            ];
            // at most an element, to stay with this minimum
            let longest = (0..2).fold(0.0, |l: f64, c| {
                l.max(step[c].abs() * self.mesh.n[c] as f64)
            });
            if !longest.is_finite() {
                return None;
            }
            if longest < 1e-11 {
                return definite(full).then_some((at, s));
            }
            if longest > 1.0 {
                step = step.map(|s| s / longest);
            }
            for c in 0..2 {
                // beyond the edge there is another image, or nothing
                if at[c] == 0.0 && step[c] < 0.0 || at[c] == 1.0 && step[c] > 0.0 {
                    return None;
                }
                at[c] = (at[c] + step[c]).clamp(0.0, 1.0);
            }
        }
        None
    }

    /// Energy of one point, differentiated by the control points of both elements. The closest
    /// point moves with them, which is why `K` has a term of its parameters.
    fn derivatives(
        &self,
        s: usize,
        x: &[f64],
        here: V3,
        at: ShapeAt,
        image: usize,
    ) -> Result<Touch> {
        let (sample, f) = (&self.samples[s], self.images[image]);
        let surface: [V3; 6] = std::array::from_fn(|d| mul(f, at.sum(x, d)));
        let r = sub(here, surface[0]);
        let d = dot(r, r).sqrt();
        let n = r.map(|r| r / d);
        // derivative of the unit vector n by r
        let p = |a: V3, b: V3| (dot(a, b) - dot(a, n) * dot(b, n)) / d;
        // d(r) for each dof is a multiple of a unit vector
        let count = sample.nodes.len();
        let nd = 3 * (count + at.nodes.len());
        let mut first = vec![0.0; nd];
        let mut mixed = vec![[0.0; 2]; nd];
        let unit = |c: usize, v: f64| {
            let mut e = [0.0; 3];
            e[c] = v;
            e
        };
        let column = |i: usize| {
            let (a, c) = (i / 3, i % 3);
            match a < count {
                true => unit(c, sample.shape[a]),
                false => unit(c, -at.values[a - count][0] * f[c]),
            }
        };
        let columns: Vec<V3> = (0..nd).map(column).collect();
        for i in 0..nd {
            let (a, c) = (i / 3, i % 3);
            first[i] = dot(columns[i], n);
            for k in 0..2 {
                mixed[i][k] = -p(columns[i], surface[1 + k]);
                if a >= count {
                    mixed[i][k] -= at.values[a - count][1 + k] * f[c] * n[c];
                }
            }
        }
        let (su, sv) = (surface[1], surface[2]);
        let h = [
            p(su, su) - dot(n, surface[3]),
            p(su, sv) - dot(n, surface[4]),
            p(sv, sv) - dot(n, surface[5]),
        ];
        let det = h[0] * h[2] - h[1] * h[1];
        let inverse = [h[2] / det, -h[1] / det, h[0] / det];
        // half, because the other face has points as well
        let k = 0.5 * self.stiffness * sample.area;
        let pressure = k * (self.thickness - d);
        let mut stiffness = vec![0.0; nd * nd];
        for i in 0..nd {
            let m = mixed[i];
            let m = [
                inverse[0] * m[0] + inverse[1] * m[1],
                inverse[1] * m[0] + inverse[2] * m[1],
            ];
            for j in 0..nd {
                let second = p(columns[i], columns[j]) - m[0] * mixed[j][0] - m[1] * mixed[j][1];
                stiffness[i * nd + j] = k * first[i] * first[j] - pressure * second;
            }
        }
        Ok(Touch {
            sample: s,
            element: at.element,
            image,
            distance: d,
            r: first.iter().map(|v| -pressure * v).collect(),
            k: stiffness,
        })
    }
}

fn mul(a: V3, b: V3) -> V3 {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn cell(x: V3, size: f64) -> [i32; 3] {
    x.map(|x| (x / size).floor() as i32)
}

impl Interaction for ShellSelfContact {
    fn evaluate(&mut self, displacement: &[f64]) -> Result<Reaction> {
        let x: Vec<f64> = (self.mesh.coords.iter().zip(displacement))
            .map(|(x, u)| x + u)
            .collect();
        if !x.iter().all(|x| x.is_finite()) {
            return Err(Error::Solver("the displacement is not finite".into()));
        }
        let present: Vec<V3> = (self.samples.par_iter())
            .map(|s| {
                let mut p = [0.0; 3];
                for (&a, n) in s.nodes.iter().zip(&s.shape) {
                    (0..3).for_each(|c| p[c] += n * x[3 * a + c]);
                }
                p
            })
            .collect();
        // half of the diagonal of a cell, and the surface is stretched a little
        let reach = self.thickness + 0.75 * self.spacing;
        let mut grid: HashMap<[i32; 3], Vec<(u32, u32)>> = HashMap::new();
        for (image, &f) in self.images.iter().enumerate() {
            for (m, &p) in present.iter().enumerate() {
                let entry = grid.entry(cell(mul(f, p), reach)).or_default();
                entry.push((m as u32, image as u32));
            }
        }
        let touches: Vec<Vec<Touch>> = (0..self.samples.len())
            .into_par_iter()
            .map(|s| self.touches(s, &x, &present, &grid, reach))
            .collect::<Result<_>>()?;

        let mut reaction = Reaction {
            r: vec![0.0; displacement.len()],
            k: Vec::new(),
        };
        (self.contacts, self.overlap, self.force, self.energy) = (0, 0.0, 0.0, 0.0);
        // points of one element that touch the same other one have the same dofs
        let mut blocks: std::collections::BTreeMap<(usize, usize, usize), Vec<f64>> =
            Default::default();
        let p = self.mesh.nodes_per_element();
        let dofs = |a: usize, b: usize| -> Vec<usize> {
            [a, b]
                .iter()
                .flat_map(|e| &self.mesh.conn[e * p..(e + 1) * p])
                .flat_map(|&a| (0..3).map(move |c| 3 * a as usize + c))
                .collect()
        };
        for t in touches.into_iter().flatten() {
            let sample = &self.samples[t.sample];
            let overlap = self.thickness - t.distance;
            self.contacts += 1;
            self.overlap = self.overlap.max(overlap);
            let force = 0.5 * self.stiffness * sample.area * overlap;
            self.force += force;
            self.energy += 0.5 * force * overlap;
            for (d, r) in dofs(sample.element, t.element).into_iter().zip(&t.r) {
                reaction.r[d] += r;
            }
            match blocks.entry((sample.element, t.element, t.image)) {
                std::collections::btree_map::Entry::Vacant(e) => drop(e.insert(t.k)),
                std::collections::btree_map::Entry::Occupied(mut e) => {
                    (e.get_mut().iter_mut().zip(&t.k)).for_each(|(a, b)| *a += b);
                }
            }
        }
        for plate in &self.plates {
            let c = plate.dof % 3;
            for (s, p) in self.samples.iter().zip(&present) {
                let undeformed = plate.side * (s.position[c] - self.mesh.coords[plate.dof]);
                let distance = plate.side * (p[c] - x[plate.dof]);
                let overlap = 0.5 * self.thickness - distance;
                if overlap <= 0.0 || undeformed <= 3.0 * self.thickness {
                    continue;
                }
                let k = self.stiffness * s.area;
                self.contacts += 1;
                self.overlap = self.overlap.max(overlap);
                self.force += k * overlap;
                self.energy += 0.5 * k * overlap * overlap;
                // derivative of the coordinate relative to the plate
                let nodes = s.nodes.iter().map(|&a| 3 * a + c);
                let all: Vec<(usize, f64)> = (nodes.zip(s.shape.iter().copied()))
                    .chain([(plate.dof, -1.0)])
                    .collect();
                for &(i, ni) in &all {
                    reaction.r[i] -= plate.side * k * overlap * ni;
                    let row = all.iter().map(|&(j, nj)| (i as u32, j as u32, k * ni * nj));
                    reaction.k.extend(row);
                }
            }
        }
        for ((a, b, _), k) in blocks {
            let dofs = dofs(a, b);
            for (i, row) in dofs.iter().zip(k.chunks(dofs.len())) {
                let entries = dofs
                    .iter()
                    .zip(row)
                    .map(|(j, v)| (*i as u32, *j as u32, *v));
                reaction.k.extend(entries);
            }
        }
        Ok(reaction)
    }
}
