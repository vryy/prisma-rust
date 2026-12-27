//! 3x3 matrix helpers for the host kinematics and materials, `[row][column]`.

pub(crate) type Mat3 = [[f64; 3]; 3];

pub(crate) fn mat3(f: impl Fn(usize, usize) -> f64) -> Mat3 {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| f(i, j)))
}

pub(crate) fn transpose(a: &Mat3) -> Mat3 {
    mat3(|i, j| a[j][i])
}

pub(crate) fn mul(a: &Mat3, b: &Mat3) -> Mat3 {
    mat3(|i, j| (0..3).map(|k| a[i][k] * b[k][j]).sum())
}

/// Transposed inverse times the determinant.
pub(crate) fn cofactor(m: &Mat3) -> Mat3 {
    mat3(|i, j| {
        let (a, b, c, d) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        m[a][c] * m[b][d] - m[a][d] * m[b][c]
    })
}

pub(crate) fn det(m: &Mat3) -> f64 {
    let c = cofactor(m);
    (0..3).map(|j| m[0][j] * c[0][j]).sum()
}

/// Voigt strain (engineering shear) of the symmetric part of `m`.
pub(crate) fn voigt_strain(m: &Mat3) -> [f64; 6] {
    [
        m[0][0],
        m[1][1],
        m[2][2],
        m[0][1] + m[1][0],
        m[1][2] + m[2][1],
        m[0][2] + m[2][0],
    ]
}

/// Eigenvalues of a symmetric matrix and the eigenvectors `v[i]`, by the cyclic
/// Jacobi method.
pub(crate) fn eigen_symmetric(m: &Mat3) -> ([f64; 3], Mat3) {
    let mut a = *m;
    let mut v = mat3(|i, j| f64::from(i == j));
    let size = a.as_flattened().iter().fold(0.0f64, |s, x| s.max(x.abs()));
    for _ in 0..12 {
        let mut done = true;
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let g = a[p][q];
            if g.abs() <= 0.01 * f64::EPSILON * size {
                continue;
            }
            done = false;
            let y = 0.5 * (a[q][q] - a[p][p]) / g;
            let t = y.signum() / (y.abs() + (y * y + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            let r = 3 - p - q;
            let (arp, arq) = (a[r][p], a[r][q]);
            a[p][p] -= t * g;
            a[q][q] += t * g;
            (a[p][q], a[q][p]) = (0.0, 0.0);
            a[r][p] = c * arp - s * arq;
            a[p][r] = a[r][p];
            a[r][q] = s * arp + c * arq;
            a[q][r] = a[r][q];
            let (vp, vq) = (v[p], v[q]);
            v[p] = [0, 1, 2].map(|i| c * vp[i] - s * vq[i]);
            v[q] = [0, 1, 2].map(|i| s * vp[i] + c * vq[i]);
        }
        if done {
            break;
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}
