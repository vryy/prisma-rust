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
