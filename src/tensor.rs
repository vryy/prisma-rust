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
