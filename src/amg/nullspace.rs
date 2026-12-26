//! Near-nullspace vectors (rigid body modes) for smoothed aggregation.

/// Near-nullspace: `k` vectors of length `n`, stored row-major (`data[dof * k + j]`).
#[derive(Clone, Debug)]
pub struct NearNullspace {
    pub k: usize,
    pub data: Vec<f64>,
}

impl NearNullspace {
    /// Constant vector per component (`bs` components, node-major dofs).
    /// The right choice for scalar problems (bs = 1) and the minimum for vector ones.
    pub fn constant(n: usize, bs: usize) -> Self {
        let mut data = vec![0.0; n * bs];
        for d in 0..n {
            data[d * bs + d % bs] = 1.0;
        }
        NearNullspace { k: bs, data }
    }

    /// Centre of the nodes and the factor that scales coordinates to at most 1.
    fn coordinate_scale(coords: &[f64], dim: usize) -> (Vec<f64>, f64) {
        let nn = coords.len() / dim;
        let mut c = vec![0.0; dim];
        for p in coords.chunks(dim) {
            for i in 0..dim {
                c[i] += p[i] / nn as f64;
            }
        }
        let mut scale: f64 = 0.0;
        for p in coords.chunks(dim) {
            for i in 0..dim {
                scale = scale.max((p[i] - c[i]).abs());
            }
        }
        let s = if scale > 0.0 { 1.0 / scale } else { 1.0 };
        (c, s)
    }

    /// Rigid body modes of a `dim`-D solid with `dim` dofs per node, node-major
    /// numbering (`node * dim + comp`), from the flat `coords` field (Node × dim).
    /// 2-D: 3 modes (2 translations, 1 rotation); 3-D: 6 modes.
    /// Coordinates are centred and scaled for a well-conditioned local QR.
    pub fn rigid_body_modes(coords: &[f64], dim: usize) -> Self {
        assert!(dim == 2 || dim == 3, "rigid body modes need dim 2 or 3");
        let nn = coords.len() / dim;
        let (c, s) = Self::coordinate_scale(coords, dim);
        let k = if dim == 2 { 3 } else { 6 };
        let mut data = vec![0.0; nn * dim * k];
        for (node, p) in coords.chunks(dim).enumerate() {
            let x = (p[0] - c[0]) * s;
            let y = (p[1] - c[1]) * s;
            let row = |comp: usize| (node * dim + comp) * k;
            if dim == 2 {
                data[row(0)] = 1.0;
                data[row(1) + 1] = 1.0;
                data[row(0) + 2] = -y;
                data[row(1) + 2] = x;
            } else {
                let z = (p[2] - c[2]) * s;
                for i in 0..3 {
                    data[row(i) + i] = 1.0;
                }
                // rotation about z: (-y, x, 0)
                data[row(0) + 3] = -y;
                data[row(1) + 3] = x;
                // about x: (0, -z, y)
                data[row(1) + 4] = -z;
                data[row(2) + 4] = y;
                // about y: (z, 0, -x)
                data[row(0) + 5] = z;
                data[row(2) + 5] = -x;
            }
        }
        NearNullspace { k, data }
    }

    /// Rigid body modes of a shell in 3-D with six dofs per node: displacement, then
    /// rotation vector. The displacements are those of [`Self::rigid_body_modes`].
    pub fn shell_rigid_body_modes(coords: &[f64]) -> Self {
        let solid = Self::rigid_body_modes(coords, 3);
        let nn = coords.len() / 3;
        let s = Self::coordinate_scale(coords, 3).1;
        let mut data = vec![0.0; nn * 36];
        for (node, rows) in data.chunks_mut(36).enumerate() {
            rows[..18].copy_from_slice(&solid.data[node * 18..(node + 1) * 18]);
            // modes 3, 4 and 5 turn about z, x and y
            for (mode, axis) in [(3, 2), (4, 0), (5, 1)] {
                rows[(3 + axis) * 6 + mode] = s;
            }
        }
        NearNullspace { k: 6, data }
    }

    /// Keep only the rows of `free` (reduced dof → full dof), for systems from
    /// which Dirichlet dofs were removed.
    pub fn restrict(&self, free: &[usize]) -> Self {
        let k = self.k;
        let mut data = Vec::with_capacity(free.len() * k);
        for &f in free {
            data.extend_from_slice(&self.data[f * k..(f + 1) * k]);
        }
        NearNullspace { k, data }
    }

    pub fn ndofs(&self) -> usize {
        self.data.len() / self.k
    }
}
