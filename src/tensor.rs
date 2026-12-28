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

/// [`eigen_symmetric`] with the largest eigenvalue first.
pub(crate) fn eigen_descending(m: &Mat3) -> ([f64; 3], Mat3) {
    let (e, v) = eigen_symmetric(m);
    let mut order = [0, 1, 2];
    order.sort_by(|&i, &j| e[j].total_cmp(&e[i]));
    (order.map(|i| e[i]), order.map(|i| v[i]))
}

/// WGSL version of [`eigen_symmetric`] and [`eigen_descending`], in which matrices are
/// `[column][row]`.
pub(crate) const EIGEN_WGSL: &str = r#"
// Eigenvalues of the symmetric matrix *a on its diagonal, eigenvectors in the
// columns of the result: cyclic Jacobi method.
fn eigen_symmetric(a: ptr<function, mat3x3<real>>) -> mat3x3<real> {
    var v = mat3x3<real>(vec3<real>(1.0, 0.0, 0.0), vec3<real>(0.0, 1.0, 0.0), vec3<real>(0.0, 0.0, 1.0));
    var size = real(0.0);
    for (var i = 0u; i < 3u; i++) { for (var j = 0u; j < 3u; j++) { size = max(size, abs((*a)[i][j])); } }
    let small = 0.01 * REAL_EPSILON * size;
    for (var sweep = 0u; sweep < 12u; sweep++) {
        var done = true;
        for (var k = 0u; k < 3u; k++) {
            let p = select(0u, 1u, k == 2u);
            let q = select(2u, 1u, k == 0u);
            let g = (*a)[p][q];
            if (!(abs(g) > small)) { continue; }
            done = false;
            let y = 0.5 * ((*a)[q][q] - (*a)[p][p]) / g;
            let t = select(real(-1.0), real(1.0), y >= 0.0) / (abs(y) + sqrt(y * y + 1.0));
            let c = 1.0 / sqrt(t * t + 1.0);
            let s = t * c;
            let r = 3u - p - q;
            let arp = (*a)[r][p];
            let arq = (*a)[r][q];
            (*a)[p][p] -= t * g;
            (*a)[q][q] += t * g;
            (*a)[p][q] = 0.0;
            (*a)[q][p] = 0.0;
            (*a)[r][p] = c * arp - s * arq;
            (*a)[p][r] = (*a)[r][p];
            (*a)[r][q] = s * arp + c * arq;
            (*a)[q][r] = (*a)[r][q];
            let vp = v[p];
            let vq = v[q];
            v[p] = c * vp - s * vq;
            v[q] = s * vp + c * vq;
        }
        if (done) { break; }
    }
    return v;
}
// The same with the largest eigenvalue first
fn eigen_descending(a: ptr<function, mat3x3<real>>) -> mat3x3<real> {
    var v = eigen_symmetric(a);
    for (var i = 0u; i < 3u; i++) {
        let p = select(0u, 1u, i == 1u);
        if ((*a)[p][p] < (*a)[p + 1u][p + 1u]) {
            let x = (*a)[p][p]; (*a)[p][p] = (*a)[p + 1u][p + 1u]; (*a)[p + 1u][p + 1u] = x;
            let w = v[p]; v[p] = v[p + 1u]; v[p + 1u] = w;
        }
    }
    return v;
}
"#;
