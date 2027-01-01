//! Simple structured mesh generator (for examples and tests).

use crate::elements::Shape;

/// Box `[0,lx]x[0,ly]x[0,lz]` meshed with `nx*ny*nz` Hex8 elements.
/// Returns `(coords, connectivity)`; node `(i,j,k)` has id `i + (nx+1)(j + (ny+1)k)`.
pub fn box_hex8(
    nx: usize,
    ny: usize,
    nz: usize,
    lx: f64,
    ly: f64,
    lz: f64,
) -> (Vec<f64>, Vec<u32>) {
    let id = |i: usize, j: usize, k: usize| (i + (nx + 1) * (j + (ny + 1) * k)) as u32;
    let mut coords = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1) * 3);
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..=nx {
                coords.extend([
                    lx * i as f64 / nx as f64,
                    ly * j as f64 / ny as f64,
                    lz * k as f64 / nz as f64,
                ]);
            }
        }
    }
    let mut conn = Vec::with_capacity(nx * ny * nz * 8);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                conn.extend([
                    id(i, j, k),
                    id(i + 1, j, k),
                    id(i + 1, j + 1, k),
                    id(i, j + 1, k),
                    id(i, j, k + 1),
                    id(i + 1, j, k + 1),
                    id(i + 1, j + 1, k + 1),
                    id(i, j + 1, k + 1),
                ]);
            }
        }
    }
    (coords, conn)
}

/// Box `[0,lx]x[0,ly]x[0,lz]` meshed with elements of any [`Shape`]:
/// `n[0]*n[1]*n[2]` cells of one quadrilateral or hexahedron, two triangles or wedges, or
/// six tetrahedra or pyramids each. The triangles of the wedges are in planes of constant z,
/// and the pyramids meet in the centre of the cell. The diagonals of triangles and wedges alternate. For 2-D
/// shapes the third entries are ignored, and `coords` has two components per node. Returns `(coords, connectivity)`.
pub fn box_mesh(shape: Shape, n: [usize; 3], l: [f64; 3]) -> (Vec<f64>, Vec<u32>) {
    if shape == Shape::T3 {
        let (coords, quads) = box_mesh(Shape::Q4, n, l);
        return (coords, triangles(&quads));
    }
    if matches!(shape, Shape::T6 | Shape::T15) {
        // the nodes of Q9, of half the size for T15: all lie on a regular lattice, those of a
        // diagonal too
        let order = if shape == Shape::T6 { 2 } else { 4 };
        let coords = box_mesh(Shape::Q9, n.map(|n| n * order / 2), l).0;
        let (row, fine) = (n[0] as u32 + 1, (order * n[0]) as u32 + 1);
        let places = (shape.node_coords())
            .into_iter()
            .map(|[r, s, _]| [1.0 - r - s, r, s].map(|l| (l * order as f64).round() as u32))
            .collect::<Vec<_>>();
        let conn = (box_mesh(Shape::T3, n, l).1.chunks(3))
            .flat_map(|t| {
                let corners = [t[0], t[1], t[2]].map(|p| [p % row, p / row]);
                let at = |w: &[u32; 3], i: usize| (0..3).map(|a| w[a] * corners[a][i]).sum::<u32>();
                (places.iter())
                    .map(|w| at(w, 0) + fine * at(w, 1))
                    .collect::<Vec<_>>()
            })
            .collect();
        return (coords, conn);
    }
    if shape.is_wedge() || shape.is_pyramid() {
        return convert(shape, box_mesh(Shape::H8, n, l), midpoint);
    }
    let dim = shape.dim();
    let n = if dim == 2 { [n[0], n[1], 0] } else { n };
    let size = n.map(|n| 2 * n + 1); // lattice with midside nodes
    let mut conn = Vec::new();
    let mut cell = |lattice: &dyn Fn([f64; 3]) -> [f64; 3], origin: [usize; 3]| {
        for x in shape.node_coords() {
            let p = lattice(x);
            let i = [0, 1, 2].map(|c| 2 * origin[c] + p[c] as usize);
            conn.push(i[0] + size[0] * (i[1] + size[1] * i[2]));
        }
    };
    // a tetrahedron walks from corner (0,0,0) to (1,1,1) along the axes in this
    // order; the odd permutations swap two corners to keep the volume positive
    let tets = [
        [0, 1, 2],
        [1, 2, 0],
        [2, 0, 1],
        [0, 2, 1],
        [2, 1, 0],
        [1, 0, 2],
    ];
    for k in 0..n[2].max(1) {
        for j in 0..n[1] {
            for i in 0..n[0] {
                if !matches!(shape, Shape::T4 | Shape::T10) {
                    let up = |c: usize, x: f64| if c < dim { x + 1.0 } else { 0.0 };
                    cell(&|x| [up(0, x[0]), up(1, x[1]), up(2, x[2])], [i, j, k]);
                    continue;
                }
                for (t, axes) in tets.iter().enumerate() {
                    let mut corners = [[0.0; 3]; 4];
                    for s in 0..3 {
                        corners[s + 1] = corners[s];
                        corners[s + 1][axes[s]] = 2.0;
                    }
                    if t >= 3 {
                        corners.swap(1, 2);
                    }
                    let at = |x: [f64; 3]| {
                        [0, 1, 2].map(|c| (0..3).map(|s| x[s] * corners[s + 1][c]).sum::<f64>())
                    };
                    cell(&at, [i, j, k]);
                }
            }
        }
    }
    // drop the lattice points that are no node
    let mut id = vec![u32::MAX; size.iter().product()];
    conn.iter().for_each(|&p| id[p] = 0);
    let mut coords = Vec::new();
    for (p, id) in id.iter_mut().enumerate().filter(|(_, id)| **id == 0) {
        *id = (coords.len() / dim) as u32;
        let i = [p % size[0], p / size[0] % size[1], p / (size[0] * size[1])];
        coords.extend((0..dim).map(|c| l[c] * i[c] as f64 / (2 * n[c]) as f64));
    }
    (coords, conn.iter().map(|&p| id[p]).collect())
}

/// Ring between two circles around the origin, meshed with
/// `n_around * n_radial` Q4 elements. Every element is `growth` times as long in
/// the radial direction as its inner neighbour. Returns `(coords, connectivity)`;
/// node `i + n_around * j` is at the angle `2 pi i / n_around` and on the inner
/// circle for `j = 0`.
pub fn ring_q4(
    n_around: usize,
    n_radial: usize,
    [inner, outer]: [f64; 2],
    growth: f64,
) -> (Vec<f64>, Vec<u32>) {
    let lengths: Vec<f64> = (0..n_radial).map(|j| growth.powi(j as i32)).collect();
    let total: f64 = lengths.iter().sum();
    let mut coords = Vec::with_capacity(2 * n_around * (n_radial + 1));
    for j in 0..=n_radial {
        let r = inner + (outer - inner) * lengths[..j].iter().sum::<f64>() / total;
        for i in 0..n_around {
            let (s, c) = (std::f64::consts::TAU * i as f64 / n_around as f64).sin_cos();
            coords.extend([r * c, r * s]);
        }
    }
    let id = |i: usize, j: usize| (i % n_around + n_around * j) as u32;
    let mut conn = Vec::with_capacity(4 * n_around * n_radial);
    for j in 0..n_radial {
        for i in 0..n_around {
            conn.extend([id(i, j), id(i, j + 1), id(i + 1, j + 1), id(i + 1, j)]);
        }
    }
    (coords, conn)
}

/// Surface of `n[0] x n[1]` quadrilaterals for shells: `map` gives the point for
/// parameters from 0 to 1. The normal is that of `dx/du x dx/dv`; node `(i, j)` has
/// number `i + j (n[0] + 1)`.
pub fn surface_q4(n: [usize; 2], map: impl Fn(f64, f64) -> [f64; 3]) -> (Vec<f64>, Vec<u32>) {
    let mut coords = Vec::with_capacity(3 * (n[0] + 1) * (n[1] + 1));
    for j in 0..=n[1] {
        for i in 0..=n[0] {
            coords.extend(map(i as f64 / n[0] as f64, j as f64 / n[1] as f64));
        }
    }
    let mut conn = Vec::with_capacity(4 * n[0] * n[1]);
    let row = n[0] as u32 + 1;
    for j in 0..n[1] as u32 {
        for i in 0..n[0] as u32 {
            let a = i + j * row;
            conn.extend([a, a + 1, a + 1 + row, a + row]);
        }
    }
    (coords, conn)
}

/// Shell between two spheres around the origin, meshed with `6 n^2 n_radial` H8
/// elements: the six faces of a cube, each with `n * n` cells, projected onto spheres.
/// Every element is `growth` times as long in the radial direction as its inner
/// neighbour. Returns `(coords, connectivity)`; the first `6 n^2 + 2` nodes are on the
/// inner sphere, as many of the last ones on the outer.
pub fn shell_h8(
    n: usize,
    n_radial: usize,
    [inner, outer]: [f64; 2],
    growth: f64,
) -> (Vec<f64>, Vec<u32>) {
    // nodes on the surface of a cube with the edge n
    let mut directions: Vec<[f64; 3]> = Vec::new();
    let mut ids = std::collections::HashMap::new();
    let mut quads: Vec<[u32; 4]> = Vec::new();
    for axis in 0..3 {
        for side in [0, n] {
            let mut id = |i: usize, j: usize| {
                let mut p = [side; 3];
                (p[(axis + 1) % 3], p[(axis + 2) % 3]) = (i, j);
                *ids.entry(p).or_insert_with(|| {
                    // equal angles make the cells similar in size
                    let angle =
                        |k: usize| (2.0 * k as f64 / n as f64 - 1.0) * std::f64::consts::FRAC_PI_4;
                    let d = p.map(|k| angle(k).tan());
                    let r = d.iter().map(|d| d * d).sum::<f64>().sqrt();
                    directions.push(d.map(|d| d / r));
                    directions.len() as u32 - 1
                })
            };
            for i in 0..n {
                for j in 0..n {
                    let mut q = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
                    if side == 0 {
                        q.reverse(); // counter-clockwise from outside
                    }
                    quads.push(q);
                }
            }
        }
    }
    let lengths: Vec<f64> = (0..n_radial).map(|j| growth.powi(j as i32)).collect();
    let total: f64 = lengths.iter().sum();
    let mut coords = Vec::with_capacity(3 * directions.len() * (n_radial + 1));
    for j in 0..=n_radial {
        let r = inner + (outer - inner) * lengths[..j].iter().sum::<f64>() / total;
        coords.extend(directions.iter().flatten().map(|d| d * r));
    }
    let layer = directions.len() as u32;
    let mut conn = Vec::with_capacity(8 * quads.len() * n_radial);
    for j in 0..n_radial as u32 {
        for q in &quads {
            conn.extend(q.map(|n| n + j * layer));
            conn.extend(q.map(|n| n + (j + 1) * layer));
        }
    }
    (coords, conn)
}

/// Mesh of a rectangle around a cylinder at the origin with Q4 elements, for flow in
/// the direction x.
#[derive(Clone, Copy, Debug)]
pub struct CylinderInBox {
    pub radius: f64,
    /// Half the edge of the square around the cylinder in which the mesh is made of
    /// rings; outside it is a grid of rectangles.
    pub half: f64,
    pub x: [f64; 2],
    pub y: [f64; 2],
    /// Elements around the cylinder, a multiple of 4.
    pub n_around: usize,
    /// Rings between the cylinder and the square. The first is a third as thick as its
    /// elements are wide.
    pub n_radial: usize,
    /// How much longer each cell outside the square is than its inner neighbour, at
    /// most: downstream, and in the other directions.
    pub growth: [f64; 2],
}

impl CylinderInBox {
    /// Returns `(coords, connectivity)`. The first `n_around` nodes are on the
    /// cylinder.
    pub fn q4(&self) -> (Vec<f64>, Vec<u32>) {
        let n = self.n_around / 4;
        assert!(n > 0 && self.n_around.is_multiple_of(4) && self.n_radial > 0);
        let (r, half) = (self.radius, self.half);
        let cell = 2.0 * half / n as f64;
        assert!(r < half, "the cylinder must be inside the square");
        // positions outside the square, from its edge to the distance `end`
        let outside = |end: f64, growth: f64| {
            assert!(end >= half, "the square must be inside the rectangle");
            let mut at = vec![0.0];
            let mut step = cell;
            while at[at.len() - 1] < (end - half) * (1.0 - 1e-9) {
                at.push(at[at.len() - 1] + step);
                step *= growth;
            }
            let last = at[at.len() - 1].max(f64::MIN_POSITIVE);
            let place = |v: &f64| half + v * (end - half) / last;
            at[1..].iter().map(place).collect::<Vec<f64>>()
        };
        let axis = |[low, high]: [f64; 2], [after, before]: [f64; 2]| {
            let mut v: Vec<f64> = outside(-low, before).iter().rev().map(|v| -v).collect();
            let start = v.len();
            v.extend((0..=n).map(|i| -half + cell * i as f64));
            v.extend(outside(high, after));
            (v, start)
        };
        let (xs, i0) = axis(self.x, self.growth);
        let (ys, j0) = axis(self.y, [self.growth[1]; 2]);

        // distance from the cylinder as a part of that to the square
        let first = std::f64::consts::TAU * r / self.n_around as f64 / 3.0 / (half - r);
        let sum = |g: f64, j: usize| (0..j).map(|k| g.powi(k as i32)).sum::<f64>();
        let (mut low, mut high) = (0.01, 100.0);
        for _ in 0..80 {
            let mid = f64::sqrt(low * high);
            if first * sum(mid, self.n_radial) < 1.0 {
                low = mid;
            } else {
                high = mid;
            }
        }
        let mut coords = Vec::new();
        let around = self.n_around;
        for j in 0..self.n_radial {
            let t = sum(low, j) / sum(low, self.n_radial);
            for i in 0..around {
                // from the lower right corner of the square, counter-clockwise
                let angle = std::f64::consts::TAU * (i as f64 / around as f64 - 0.125);
                let (side, k) = (i / n, (i % n) as f64);
                let along = -half + cell * k;
                let edge = match side {
                    0 => [half, along],
                    1 => [-along, half],
                    2 => [-half, -along],
                    _ => [along, -half],
                };
                let (sin, cos) = angle.sin_cos();
                coords.push((1.0 - t) * r * cos + t * edge[0]);
                coords.push((1.0 - t) * r * sin + t * edge[1]);
            }
        }
        // grid, without the inside of the square
        let mut id = vec![u32::MAX; xs.len() * ys.len()];
        let inside = |i: usize, start: usize| i > start && i < start + n;
        for (j, y) in ys.iter().enumerate() {
            for (i, x) in xs.iter().enumerate() {
                if !(inside(i, i0) && inside(j, j0)) {
                    id[i + xs.len() * j] = (coords.len() / 2) as u32;
                    coords.extend([x, y]);
                }
            }
        }
        let grid = |i: usize, j: usize| id[i + xs.len() * j];
        let ring = |i: usize, j: usize| {
            let i = i % around;
            if j < self.n_radial {
                return (i + around * j) as u32;
            }
            let k = i % n;
            match i / n {
                0 => grid(i0 + n, j0 + k),
                1 => grid(i0 + n - k, j0 + n),
                2 => grid(i0, j0 + n - k),
                _ => grid(i0 + k, j0),
            }
        };
        let mut conn = Vec::new();
        for j in 0..self.n_radial {
            for i in 0..around {
                conn.extend([
                    ring(i, j),
                    ring(i, j + 1),
                    ring(i + 1, j + 1),
                    ring(i + 1, j),
                ]);
            }
        }
        let hole = |i: usize, start: usize| (start..start + n).contains(&i);
        for j in 0..ys.len() - 1 {
            for i in (0..xs.len() - 1).filter(|i| !(hole(*i, i0) && hole(j, j0))) {
                conn.extend([
                    grid(i, j),
                    grid(i + 1, j),
                    grid(i + 1, j + 1),
                    grid(i, j + 1),
                ]);
            }
        }
        (coords, conn)
    }

    /// Any shape; for those in 3-D in `layers` from `z = 0` to `depth`. The nodes on
    /// the cylinder are on the circle, also those between the corners.
    pub fn mesh(&self, shape: Shape, layers: usize, depth: f64) -> (Vec<f64>, Vec<u32>) {
        let (x, conn) = self.q4();
        let corners = match shape.dim() {
            2 => (x, conn),
            _ => extrude_q4(&x, &conn, layers, depth),
        };
        let on_body = |x: &&[f64]| (x[0].hypot(x[1]) - self.radius).abs() < 1e-9 * self.radius;
        convert(shape, corners, |corners| {
            let mut x = midpoint(corners);
            if corners.iter().all(on_body) {
                let factor = self.radius / x[0].hypot(x[1]);
                x[0] *= factor;
                x[1] *= factor;
            }
            x
        })
    }
}

/// H8 elements from a mesh of Q4 elements, in `n` layers from `z = 0` to `depth`.
pub fn extrude_q4(coords: &[f64], conn: &[u32], n: usize, depth: f64) -> (Vec<f64>, Vec<u32>) {
    let layer = (coords.len() / 2) as u32;
    let mut x = Vec::with_capacity(3 * layer as usize * (n + 1));
    for k in 0..=n {
        let z = depth * k as f64 / n as f64;
        x.extend(coords.chunks(2).flat_map(|c| [c[0], c[1], z]));
    }
    let mut c = Vec::with_capacity(2 * conn.len() * n);
    for k in 0..n as u32 {
        for q in conn.chunks(4) {
            c.extend(q.iter().map(|n| n + k * layer));
            c.extend(q.iter().map(|n| n + (k + 1) * layer));
        }
    }
    (x, c)
}

/// Other elements from a mesh of Q4 or H8 elements: the shapes of the same dimension,
/// with six tetrahedra, six pyramids or two wedges for each H8 and two triangles for each Q4.
///
/// `place` gives the position of an additional node from those of the corners that it
/// lies between; [`midpoint`] is their mean, and [`on_circles`] suits meshes of rings
/// and shells. For T15 it is called again for the nodes between those of a T6.
///
/// The triangles of the wedges are on the lower and upper faces of the H8, the nodes 1 to 4 and
/// 5 to 8. For tetrahedra and wedges the numbers of the nodes must ascend in the same order on the
/// lower and upper faces of all H8, as they do in layered meshes.
pub fn convert(
    shape: Shape,
    mesh: (Vec<f64>, Vec<u32>),
    place: impl Fn(&[&[f64]]) -> Vec<f64>,
) -> (Vec<f64>, Vec<u32>) {
    match shape {
        Shape::T15 => quartic(add_nodes(Shape::T6, mesh, &place), &place),
        _ => add_nodes(shape, mesh, &place),
    }
}

/// [`convert`] for shapes with at most one node between two corners.
fn add_nodes(
    shape: Shape,
    (mut coords, conn): (Vec<f64>, Vec<u32>),
    place: &dyn Fn(&[&[f64]]) -> Vec<f64>,
) -> (Vec<f64>, Vec<u32>) {
    let dim = shape.dim();
    let (corners, conn) = match shape {
        Shape::T3 | Shape::T6 => (Shape::T3, triangles(&conn)),
        Shape::T4 | Shape::T10 => (Shape::T4, tetrahedra(&coords, &conn)),
        Shape::H8 | Shape::H20 | Shape::H27 => (Shape::H8, conn),
        Shape::W6 | Shape::W15 => (Shape::W6, wedges(&conn)),
        Shape::P5 | Shape::P13 => (Shape::P5, pyramids(&mut coords, &conn, &place)),
        _ => (Shape::Q4, conn),
    };
    if shape == corners {
        return (coords, conn);
    }
    // corners around each additional node: those whose shape functions are not zero
    let parents: Vec<Vec<usize>> = (shape.node_coords()[corners.num_nodes()..].iter())
        .map(|x| {
            let n = corners.eval(*x).0;
            (0..n.len()).filter(|&a| n[a] > 1e-9).collect()
        })
        .collect();
    let mut ids = std::collections::HashMap::new();
    let mut out = Vec::with_capacity(conn.len() / corners.num_nodes() * shape.num_nodes());
    for e in conn.chunks(corners.num_nodes()) {
        out.extend_from_slice(e);
        for p in &parents {
            let mut key: Vec<u32> = p.iter().map(|&a| e[a]).collect();
            key.sort_unstable();
            let next = (coords.len() / dim) as u32;
            let id = *ids.entry(key.clone()).or_insert(next);
            if id == next {
                let at = |n: &u32| &coords[*n as usize * dim..(*n as usize + 1) * dim];
                let x = place(&key.iter().map(at).collect::<Vec<_>>());
                coords.extend(x);
            }
            out.push(id);
        }
    }
    (coords, out)
}

/// T15 from a mesh of T6: each additional node is halfway between two nodes of the T6.
fn quartic(
    (mut coords, conn): (Vec<f64>, Vec<u32>),
    place: &dyn Fn(&[&[f64]]) -> Vec<f64>,
) -> (Vec<f64>, Vec<u32>) {
    let mut ids = std::collections::HashMap::new();
    let mut out = Vec::with_capacity(conn.len() / 6 * 15);
    for e in conn.chunks(6) {
        let mut between = |a: usize, b: usize| {
            let key = [e[a].min(e[b]), e[a].max(e[b])];
            *ids.entry(key).or_insert_with(|| {
                let [a, b] = key.map(|n| &coords[2 * n as usize..2 * n as usize + 2]);
                let x = place(&[a, b]);
                coords.extend(x);
                (coords.len() / 2 - 1) as u32
            })
        };
        let edges = [[0, 3, 1], [1, 4, 2], [2, 5, 0]];
        let edges = edges.map(|[a, mid, b]| [between(a, mid), e[mid], between(mid, b)]);
        let inside = [between(3, 5), between(3, 4), between(4, 5)];
        out.extend_from_slice(&e[..3]);
        out.extend(edges.into_iter().flatten().chain(inside));
    }
    (coords, out)
}

/// Two triangles for each Q4, also of [`surface_q4`], with the same nodes. The diagonals
/// join every other node, so in a regular mesh
/// they alternate and no direction is preferred: a symmetric mesh stays symmetric if its
/// number of cells is even. Where the nodes cannot alternate, as around a ring with an
/// odd number of cells, the diagonal is that of the first node.
pub fn triangles(conn: &[u32]) -> Vec<u32> {
    let count = conn.iter().max().map_or(0, |n| *n as usize + 1);
    let mut neighbours = vec![Vec::new(); count];
    for q in conn.chunks(4) {
        for a in 0..4 {
            let (n, m) = (q[a], q[(a + 1) % 4]);
            neighbours[n as usize].push(m);
            neighbours[m as usize].push(n);
        }
    }
    let mut chosen: Vec<Option<bool>> = vec![None; count];
    for first in 0..count {
        if chosen[first].is_some() {
            continue;
        }
        chosen[first] = Some(true);
        let mut queue = std::collections::VecDeque::from([first]);
        while let Some(n) = queue.pop_front() {
            for &m in &neighbours[n] {
                if chosen[m as usize].is_none() {
                    chosen[m as usize] = chosen[n].map(|c| !c);
                    queue.push_back(m as usize);
                }
            }
        }
    }
    let mut out = Vec::with_capacity(conn.len() / 4 * 6);
    for q in conn.chunks(4) {
        let on = |a: usize| chosen[q[a] as usize] == Some(true);
        out.extend(match on(1) && on(3) && !on(0) {
            true => [q[0], q[1], q[3], q[1], q[2], q[3]],
            false => [q[0], q[1], q[2], q[0], q[2], q[3]],
        });
    }
    out
}

/// Two wedges for each H8, with the [`triangles`] of its lower face.
fn wedges(conn: &[u32]) -> Vec<u32> {
    let lower: Vec<u32> = conn.chunks(8).flat_map(|e| &e[..4]).copied().collect();
    let mut out = Vec::with_capacity(conn.len() / 8 * 12);
    for (e, two) in conn.chunks(8).zip(triangles(&lower).chunks(6)) {
        for t in two.chunks(3) {
            let above = |n: &u32| e[4 + e[..4].iter().position(|m| m == n).expect("a node of e")];
            out.extend(t);
            out.extend(t.iter().map(above));
        }
    }
    out
}

/// Six pyramids for each H8, one on each face, with a new node in the middle.
fn pyramids(
    coords: &mut Vec<f64>,
    conn: &[u32],
    place: impl Fn(&[&[f64]]) -> Vec<f64>,
) -> Vec<u32> {
    // counter-clockwise seen from inside
    const BASES: [[usize; 4]; 6] = [
        [0, 1, 2, 3],
        [4, 7, 6, 5],
        [0, 4, 5, 1],
        [1, 5, 6, 2],
        [2, 6, 7, 3],
        [3, 7, 4, 0],
    ];
    let mut out = Vec::with_capacity(conn.len() / 8 * 30);
    for e in conn.chunks(8) {
        let at = |n: &u32| &coords[*n as usize * 3..(*n as usize + 1) * 3];
        let centre = place(&e.iter().map(at).collect::<Vec<_>>());
        let apex = (coords.len() / 3) as u32;
        coords.extend(centre);
        for base in BASES {
            out.extend(base.map(|a| e[a]));
            out.push(apex);
        }
    }
    out
}

/// Six tetrahedra for each H8. Every quadrilateral is divided by the diagonal at its
/// node with the lowest number, so neighbours fit.
fn tetrahedra(coords: &[f64], conn: &[u32]) -> Vec<u32> {
    let x = |n: u32| {
        let n = 3 * n as usize;
        [coords[n], coords[n + 1], coords[n + 2]]
    };
    let mut out = Vec::with_capacity(conn.len() * 3);
    for e in conn.chunks(8) {
        let first = (0..4).min_by_key(|&a| e[a]).expect("four corners");
        let c = |k: usize| (first + k) % 4;
        for mut t in [[c(0), c(1), c(2)], [c(0), c(2), c(3)]] {
            t.sort_by_key(|&a| e[a]);
            let [a, b, c] = t;
            let ([a0, b0, c0], [a1, b1, c1]) = (t.map(|k| e[k]), [a, b, c].map(|k| e[k + 4]));
            for mut tet in [[a0, b0, c0, c1], [a0, b0, b1, c1], [a0, a1, b1, c1]] {
                let p = tet.map(x);
                let d = |k: usize| [0, 1, 2].map(|i| p[k][i] - p[0][i]);
                let (u, v, w) = (d(1), d(2), d(3));
                let volume = u[0] * (v[1] * w[2] - v[2] * w[1])
                    + u[1] * (v[2] * w[0] - v[0] * w[2])
                    + u[2] * (v[0] * w[1] - v[1] * w[0]);
                if volume < 0.0 {
                    tet.swap(2, 3);
                }
                out.extend(tet);
            }
        }
    }
    out
}

/// Mean of some positions, for [`convert`].
pub fn midpoint(x: &[&[f64]]) -> Vec<f64> {
    let n = x.len() as f64;
    (0..x[0].len())
        .map(|i| x.iter().map(|x| x[i]).sum::<f64>() / n)
        .collect()
}

/// Mean direction from the origin with the mean distance, for [`convert`]. Curved
/// boundaries then stay curved.
pub fn on_circles(x: &[&[f64]]) -> Vec<f64> {
    let length = |x: &[f64]| x.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mean = midpoint(x);
    let distance = x.iter().map(|x| length(x)).sum::<f64>() / x.len() as f64;
    let factor = distance / length(&mean);
    mean.iter().map(|x| x * factor).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::GlobalData;
    use crate::elements::Shape;

    #[test]
    fn shell_mesh_is_closed_and_has_the_right_volume() {
        let (n, layers) = (6, 3);
        let (x, conn) = shell_h8(n, layers, [1.0, 2.0], 1.2);
        let surface = 6 * n * n + 2;
        assert_eq!(x.len(), 3 * surface * (layers + 1));
        assert_eq!(conn.len(), 8 * 6 * n * n * layers);
        let mut data = GlobalData::new(3, 5, x).unwrap();
        data.add_block("shell", 8, &conn, &[]).unwrap();
        // the volume of every element is positive
        let volumes: Vec<f64> = (0..data.num_elements())
            .map(|e| {
                let nodes = data.element_nodes(e).iter();
                let x: Vec<[f64; 3]> = nodes
                    .map(|&n| data.coords().entity(n as usize).try_into().unwrap())
                    .collect();
                let v = Shape::H8.nodal_volumes(&x, false).unwrap();
                v.iter().sum()
            })
            .collect();
        assert!(volumes.iter().all(|v| *v > 0.0));
        let exact = 4.0 / 3.0 * std::f64::consts::PI * 7.0;
        let error = volumes.iter().sum::<f64>() / exact - 1.0;
        assert!(error < 0.0 && error > -0.05, "{error}");
    }

    /// Volume of a mesh; fails if an element is inverted.
    fn volume(shape: Shape, (x, conn): (Vec<f64>, Vec<u32>)) -> f64 {
        let at = |n: &u32| {
            let x = x.chunks(shape.dim()).nth(*n as usize).unwrap();
            [0, 1, 2].map(|i| x.get(i).copied().unwrap_or(0.0))
        };
        (conn.chunks(shape.num_nodes()))
            .map(|e| {
                let x: Vec<[f64; 3]> = e.iter().map(at).collect();
                let v = shape.nodal_volumes(&x, false).expect("inverted element");
                v.iter().sum::<f64>()
            })
            .sum()
    }

    /// Faces that belong to one element only must be on the boundary.
    fn is_conforming(shape: Shape, (x, conn): &(Vec<f64>, Vec<u32>), on: &dyn Fn(&[f64]) -> bool) {
        let faces: &[&[usize]] = match shape {
            Shape::T3 | Shape::T6 | Shape::T15 => &[&[0, 1], &[1, 2], &[2, 0]],
            Shape::Q4 | Shape::Q8 | Shape::Q9 => &[&[0, 1], &[1, 2], &[2, 3], &[3, 0]],
            Shape::T4 | Shape::T10 => &[&[0, 1, 2], &[0, 1, 3], &[1, 2, 3], &[0, 2, 3]],
            Shape::W6 | Shape::W15 => &[
                &[0, 1, 2],
                &[3, 4, 5],
                &[0, 1, 4, 3],
                &[1, 2, 5, 4],
                &[2, 0, 3, 5],
            ],
            Shape::P5 | Shape::P13 => &[
                &[0, 1, 2, 3],
                &[0, 1, 4],
                &[1, 2, 4],
                &[2, 3, 4],
                &[3, 0, 4],
            ],
            _ => &[
                &[0, 1, 2, 3],
                &[4, 5, 6, 7],
                &[0, 1, 5, 4],
                &[1, 2, 6, 5],
                &[2, 3, 7, 6],
                &[3, 0, 4, 7],
            ],
        };
        let mut count = std::collections::HashMap::new();
        for e in conn.chunks(shape.num_nodes()) {
            for f in faces {
                let mut f: Vec<u32> = f.iter().map(|&a| e[a]).collect();
                f.sort_unstable();
                *count.entry(f).or_insert(0) += 1;
            }
        }
        for (f, n) in count {
            let dim = shape.dim();
            let outer = (f.iter()).all(|&n| on(&x[n as usize * dim..(n as usize + 1) * dim]));
            assert!(
                n == 2 || (n == 1 && outer),
                "{shape:?}: {n} elements at face {f:?}"
            );
        }
    }

    #[test]
    fn cylinder_in_a_box_is_conforming_for_every_shape() {
        let c = CylinderInBox {
            radius: 0.5,
            half: 1.0,
            x: [-2.0, 6.0],
            y: [-2.0, 2.1],
            n_around: 24,
            n_radial: 4,
            growth: [1.1, 1.3],
        };
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        let circle = |x: &[f64]| near(x[0].hypot(x[1]), 0.5);
        for shape in Shape::ALL {
            let mesh = c.mesh(shape, 3, 1.5);
            is_conforming(shape, &mesh, &|x| {
                circle(x)
                    || near(x[0], -2.0)
                    || near(x[0], 6.0)
                    || near(x[1], -2.0)
                    || near(x[1], 2.1)
                    || x.get(2).is_some_and(|z| near(*z, 0.0) || near(*z, 1.5))
            });
            let depth = if shape.dim() == 2 { 1.0 } else { 1.5 };
            let hole = 8.0 * 4.1 - volume(shape, mesh) / depth;
            let error = hole / (0.25 * std::f64::consts::PI) - 1.0;
            let limit = if shape.is_quadratic() { 1e-3 } else { 0.02 };
            assert!(error.abs() < limit, "{shape:?} {error}");
        }
    }

    #[test]
    fn sphere_mesh_is_conforming_for_every_shape() {
        let exact = 4.0 / 3.0 * std::f64::consts::PI * 7.0;
        for shape in Shape::ALL.into_iter().filter(|s| s.dim() == 3) {
            let mesh = convert(shape, shell_h8(4, 3, [1.0, 2.0], 1.2), on_circles);
            is_conforming(shape, &mesh, &|x| {
                let r = x.iter().map(|x| x * x).sum::<f64>().sqrt();
                (r - 1.0).abs() < 1e-9 || (r - 2.0).abs() < 1e-9
            });
            let error = volume(shape, mesh) / exact - 1.0;
            let limit = if shape.is_quadratic() { 3e-3 } else { 0.12 };
            assert!(error.abs() < limit, "{shape:?} {error}");
        }
    }
}
