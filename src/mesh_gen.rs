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
/// `n[0]*n[1]*n[2]` cells of one quadrilateral or hexahedron, or six
/// tetrahedra each. For 2-D shapes the third entries are ignored, and `coords`
/// has two components per node. Returns `(coords, connectivity)`.
pub fn box_mesh(shape: Shape, n: [usize; 3], l: [f64; 3]) -> (Vec<f64>, Vec<u32>) {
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
}
