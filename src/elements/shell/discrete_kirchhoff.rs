//! Four-node discrete Kirchhoff quadrilateral shell.
//!
//! The bending field is the DKQ plate interpolation: rotations are interpolated
//! from the corner values and the Kirchhoff shear constraint is imposed on each
//! edge. The membrane field is bilinear. This first implementation is a linear,
//! isotropic, flat-facet element with six global degrees of freedom per node.

use crate::data::{GlobalData, names};
use crate::elements::common::{cross, dot};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kernel::{CpuElementKernel, ElementKernel, ElementOutput};
use crate::plugin::Plugin;
use std::sync::Arc;

const CORNERS: [[f64; 2]; 4] = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]];
const GAUSS: f64 = 0.5773502691896258;
const OP_Q: usize = 97;
const OP_CENTER: usize = 4 * OP_Q;
const OP_BASIS: usize = OP_CENTER + 72;
const OP_SIZE: usize = OP_BASIS + 9;

/// Linear isotropic Q4 discrete Kirchhoff shell (DKQ), with six dofs per node.
///
/// Curved meshes are represented by flat facets. Use [`super::Shell`] for
/// moderately thick or curved shells and [`super::KirchhoffLove`] for smooth
/// NURBS surfaces and finite strain.
#[derive(Clone)]
pub struct DiscreteKirchhoff {
    name: String,
    nen: usize,
}

impl Default for DiscreteKirchhoff {
    fn default() -> Self {
        Self::new()
    }
}

impl DiscreteKirchhoff {
    /// Create the small-strain, isotropic DKQ shell kernel `dkq4_elastic`.
    pub fn new() -> Self {
        Self {
            name: "dkq4_elastic".into(),
            nen: 4,
        }
    }

    /// Use the three-node discrete Kirchhoff triangle (DKT) interpolation.
    pub fn triangle(mut self) -> Self {
        self.name = "dkt3_elastic".into();
        self.nen = 3;
        self
    }

    fn operator_field(&self) -> String {
        format!("{}_operator", self.name)
    }

    fn operators(&self, data: &GlobalData, e: usize) -> Vec<f64> {
        let nodes = data.element_nodes(e);
        let x: Vec<[f64; 3]> = nodes
            .iter()
            .map(|&node| {
                let c = data.coords().entity(node as usize);
                [c[0], c[1], c[2]]
            })
            .collect();
        let e1 = unit(sub(x[1], x[0]));
        let normal = unit(cross(sub(x[1], x[0]), sub(x[self.nen - 1], x[0])));
        let e2 = cross(normal, e1);
        let basis = [e1, e2, normal];
        let xy: Vec<[f64; 2]> = x.iter().map(|p| [dot(*p, e1), dot(*p, e2)]).collect();
        let xy: [[f64; 2]; 4] = if self.nen == 4 {
            xy.try_into().unwrap()
        } else {
            [xy[0], xy[1], xy[2], [0., 0.]]
        };
        let points: Vec<(f64, f64)> = if self.nen == 4 {
            [-GAUSS, GAUSS]
                .into_iter()
                .flat_map(|r| [-GAUSS, GAUSS].into_iter().map(move |s| (r, s)))
                .collect()
        } else {
            vec![(2. / 3., 1. / 6.), (1. / 6., 2. / 3.), (1. / 6., 1. / 6.)]
        };
        let mut out = vec![0.; OP_SIZE];
        for (q, (r, s)) in points.iter().copied().enumerate() {
            let (bm, bb, bd, det) = if self.nen == 4 {
                b_matrices(&xy, r, s)
            } else {
                dkt_matrices(&xy[..3].try_into().unwrap(), r, s)
            };
            let off = q * OP_Q;
            out[off..off + 36].copy_from_slice(&bm.into_iter().flatten().collect::<Vec<_>>());
            out[off + 36..off + 72].copy_from_slice(&bb.into_iter().flatten().collect::<Vec<_>>());
            out[off + 72..off + 96].copy_from_slice(&bd);
            out[off + 96] = det;
        }
        let (bm, bb, _, _) = if self.nen == 4 {
            b_matrices(&xy, 0., 0.)
        } else {
            dkt_matrices(&xy[..3].try_into().unwrap(), 1. / 3., 1. / 3.)
        };
        out[OP_CENTER..OP_CENTER + 36]
            .copy_from_slice(&bm.into_iter().flatten().collect::<Vec<_>>());
        out[OP_CENTER + 36..OP_BASIS]
            .copy_from_slice(&bb.into_iter().flatten().collect::<Vec<_>>());
        for i in 0..3 {
            out[OP_BASIS + 3 * i..OP_BASIS + 3 * i + 3].copy_from_slice(&basis[i]);
        }
        out
    }

    /// Add Q4 or T3 elements, matching this element's interpolation. `data` must
    /// have six dofs per node. Curved elements are treated as flat facets.
    pub fn add_block(
        &self,
        data: &mut GlobalData,
        name: &str,
        conn: &[u32],
    ) -> Result<std::ops::Range<usize>> {
        if data.ndof_per_node != 6 {
            return Err(Error::Mesh("DKQ shells need six dofs per node".into()));
        }
        if data.dim != 3 {
            return Err(Error::Mesh(
                "DKQ shells need three-dimensional coordinates".into(),
            ));
        }
        if !conn.len().is_multiple_of(self.nen) {
            return Err(Error::Mesh(format!(
                "{} shells need {}-node elements",
                self.name, self.nen
            )));
        }
        for nodes in conn.chunks_exact(self.nen) {
            if let Some(&node) = nodes.iter().find(|&&n| n as usize >= data.num_nodes()) {
                return Err(Error::Mesh(format!("DKQ node {node} is out of range")));
            }
            let p: Vec<[f64; 3]> = (0..self.nen)
                .map(|a| {
                    let c = data.coords().entity(nodes[a] as usize);
                    [c[0], c[1], c[2]]
                })
                .collect();
            let normal = cross(sub(p[1], p[0]), sub(p[self.nen - 1], p[0]));
            let area2 = dot(normal, normal).sqrt();
            if !area2.is_finite() || area2 <= f64::EPSILON {
                return Err(Error::Mesh(
                    "DKQ shell has a degenerate quadrilateral".into(),
                ));
            }
        }
        data.add_block(name, self.nen, conn, &[&self.name])
    }
}

impl ElementKernel for DiscreteKirchhoff {
    fn name(&self) -> &str {
        &self.name
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some(self.nen)
    }
    fn dim(&self) -> Option<usize> {
        Some(3)
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            FieldSpec::node(names::DISPLACEMENT, 6),
            FieldSpec::element("youngs_modulus", 1),
            FieldSpec::element("poisson_ratio", 1),
            FieldSpec::element("thickness", 1).with_default(1.0),
            FieldSpec::element("drilling_stiffness", 1).with_default(1e-3),
            FieldSpec::element("stress_top", 6),
            FieldSpec::element("stress_bottom", 6),
            FieldSpec::element(self.operator_field(), OP_SIZE),
        ]
    }
    fn wgsl(&self) -> String {
        wgsl(self.nen, &self.operator_field())
    }
    fn init_fields(&self, data: &mut GlobalData) -> Result<()> {
        let elems: Vec<usize> = data
            .blocks
            .iter()
            .filter(|b| b.nodes_per_element == self.nen && b.kernels.contains(&self.name))
            .flat_map(|b| b.elems.clone())
            .collect();
        let ops: Vec<_> = elems.iter().map(|&e| self.operators(data, e)).collect();
        let field_name = self.operator_field();
        let field = data.field_mut(&field_name)?;
        for (&e, op) in elems.iter().zip(ops) {
            field.entity_mut(e).copy_from_slice(&op);
        }
        Ok(())
    }
    fn cpu(&self) -> Option<&dyn CpuElementKernel> {
        Some(self)
    }
}

fn wgsl(nen: usize, operator: &str) -> String {
    let nq = if nen == 4 { 4 } else { 3 };
    format!(
        r#"
const NEN: u32 = {nen}u;
const ND: u32 = {nd}u;
const NQ: u32 = {nq}u;
const OP_Q: u32 = 97u;
const OP_CENTER: u32 = 388u;
const OP_BASIS: u32 = 460u;
var<private> ke: array<array<real, ND>, ND>;
fn element_kernel(e: u32) {{
    var op: array<real, 469>;
    for (var i = 0u; i < 469u; i++) {{ op[i] = {operator}_get(e, i); }}
    var basis: array<array<real, 3>, 3>;
    for (var a = 0u; a < 3u; a++) {{ for (var i = 0u; i < 3u; i++) {{ basis[a][i] = op[OP_BASIS + 3u * a + i]; }} }}
    let young = youngs_modulus_get(e, 0u);
    let nu = poisson_ratio_get(e, 0u);
    let h = thickness_get(e, 0u);
    let g = young / (2.0 * (1.0 + nu));
    let dm = young * h / (1.0 - nu * nu);
    let db = young * h * h * h / (12.0 * (1.0 - nu * nu));
    let drill = drilling_stiffness_get(e, 0u) * g * h;
    var ul: array<real, ND>;
    for (var i = 0u; i < ND; i++) {{ ul[i] = 0.0; }}
    for (var a = 0u; a < NEN; a++) {{
        let node = node_of(e, a);
        for (var c = 0u; c < 3u; c++) {{
            for (var d = 0u; d < 3u; d++) {{
                ul[6u * a + c] += basis[c][d] * displacement_get(node, d);
                ul[6u * a + c + 3u] += basis[c][d] * displacement_get(node, d + 3u);
            }}
        }}
    }}
    for (var i = 0u; i < ND; i++) {{ for (var j = 0u; j < ND; j++) {{ ke[i][j] = 0.0; }} }}
    for (var q = 0u; q < NQ; q++) {{
        let off = q * OP_Q;
        let det = op[off + 96u] * select(1.0 / 6.0, 1.0, NEN == 4u);
        for (var i = 0u; i < ND; i++) {{
            for (var j = 0u; j < ND; j++) {{
                var v = drill * op[off + 72u + i] * op[off + 72u + j];
                let ai = i / 6u; let ci = i % 6u;
                let aj = j / 6u; let cj = j % 6u;
                if (ci < 2u && cj < 2u) {{
                    for (var k = 0u; k < 3u; k++) {{ for (var l = 0u; l < 3u; l++) {{
                        var d = real(0.0);
                        if (k == l && k < 2u) {{ d = dm; }}
                        if k == 0u && l == 1u {{ d = nu * dm; }}
                        if k == 1u && l == 0u {{ d = nu * dm; }}
                        if k == 2u && l == 2u {{ d = g * h; }}
                        v += op[off + 3u * ai + ci + 12u * k] * d * op[off + 3u * aj + cj + 12u * l];
                    }} }}
                }}
                if ci >= 2u && ci < 5u && cj >= 2u && cj < 5u {{
                    for (var k = 0u; k < 3u; k++) {{ for (var l = 0u; l < 3u; l++) {{
                        var d = real(0.0);
                        if k == l && k < 2u {{ d = db; }}
                        if k == 0u && l == 1u {{ d = nu * db; }}
                        if k == 1u && l == 0u {{ d = nu * db; }}
                        if k == 2u && l == 2u {{ d = g * h * h * h / 12.0; }}
                        v += op[off + 36u + 3u * ai + ci - 2u + 12u * k] * d * op[off + 36u + 3u * aj + cj - 2u + 12u * l];
                    }} }}
                }}
                ke[i][j] += det * v;
            }}
        }}
    }}
    for (var i = 0u; i < ND; i++) {{
        let ai = i / 6u; let ci = i % 6u;
        var r = real(0.0);
        for (var j = 0u; j < ND; j++) {{
            let aj = j / 6u; let cj = j % 6u;
            var kij = real(0.0);
            for (var a = 0u; a < 3u; a++) {{ for (var b = 0u; b < 3u; b++) {{
                kij += basis[a][ci % 3u] * ke[6u * ai + select(a, a + 3u, ci >= 3u)][6u * aj + select(b, b + 3u, cj >= 3u)] * basis[b][cj % 3u];
            }} }}
            r += kij * displacement_get(node_of(e, aj), cj);
        }}
        add_r(e, i, r);
        for (var j = 0u; j < ND; j++) {{
            let aj = j / 6u; let cj = j % 6u;
            var v = real(0.0);
            for (var a = 0u; a < 3u; a++) {{ for (var b = 0u; b < 3u; b++) {{
                v += basis[a][ci % 3u] * ke[6u * ai + select(a, a + 3u, ci >= 3u)][6u * aj + select(b, b + 3u, cj >= 3u)] * basis[b][cj % 3u];
            }} }}
            add_k(e, i, j, v);
        }}
    }}
    var eps: array<real, 3>; var curv: array<real, 3>;
    for (var i = 0u; i < 3u; i++) {{
        eps[i] = 0.0; curv[i] = 0.0;
        for (var j = 0u; j < 3u * NEN; j++) {{
            eps[i] += op[OP_CENTER + 12u * i + j] * ul[6u * (j / 3u) + j % 3u];
            curv[i] += op[OP_CENTER + 36u + 12u * i + j] * ul[6u * (j / 3u) + j % 3u + 3u];
        }}
    }}
    for (var face = 0u; face < 2u; face++) {{
        let sign = select(real(-1.0), real(1.0), face == 0u);
        let ex = eps[0] + sign * h * curv[0] / 2.0;
        let ey = eps[1] + sign * h * curv[1] / 2.0;
        let exy = eps[2] + sign * h * curv[2] / 2.0;
        let sx = young / (1.0 - nu * nu) * (ex + nu * ey);
        let sy = young / (1.0 - nu * nu) * (ey + nu * ex);
        let sxy = g * exy;
        for (var v = 0u; v < 6u; v++) {{
            var p = 0u; var q = 0u;
            if v == 1u {{ p = 1u; q = 1u; }}
            if v == 2u {{ p = 2u; q = 2u; }}
            if v == 3u {{ p = 0u; q = 1u; }}
            if v == 4u {{ p = 1u; q = 2u; }}
            if v == 5u {{ p = 0u; q = 2u; }}
            var sig = real(0.0);
            for (var a = 0u; a < 3u; a++) {{ for (var b = 0u; b < 3u; b++) {{
                var sl = real(0.0);
                if a == 0u && b == 0u {{ sl = sx; }}
                if a == 1u && b == 1u {{ sl = sy; }}
                if (a == 0u && b == 1u || a == 1u && b == 0u) {{ sl = sxy; }}
                sig += basis[a][p] * sl * basis[b][q];
            }} }}
            if face == 0u {{ stress_top_set(e, v, sig); }} else {{ stress_bottom_set(e, v, sig); }}
        }}
    }}
}}
"#,
        nen = nen,
        nd = 6 * nen,
        nq = nq,
        operator = operator
    )
}

impl CpuElementKernel for DiscreteKirchhoff {
    fn compute(&self, data: &GlobalData, e: usize, out: &mut ElementOutput) {
        if self.nen == 3 {
            compute_triangle(data, e, out);
            return;
        }
        let nodes = data.element_nodes(e);
        let x: [[f64; 3]; 4] = std::array::from_fn(|a| {
            let c = data.coords().entity(nodes[a] as usize);
            [c[0], c[1], c[2]]
        });
        let e1 = unit(sub(x[1], x[0]));
        let normal = unit(cross(sub(x[1], x[0]), sub(x[3], x[0])));
        let e2 = cross(normal, e1);
        let basis = [e1, e2, normal];
        let xy: [[f64; 2]; 4] = std::array::from_fn(|a| [dot(x[a], e1), dot(x[a], e2)]);
        let mut u = [[0.; 6]; 4];
        let field = data.field(names::DISPLACEMENT).unwrap();
        for a in 0..4 {
            let v = field.entity(nodes[a] as usize);
            for i in 0..3 {
                u[a][i] = dot([v[0], v[1], v[2]], basis[i]);
                u[a][i + 3] = dot([v[3], v[4], v[5]], basis[i]);
            }
        }
        let (young, nu, h) = (
            data.field("youngs_modulus").unwrap().get(e, 0),
            data.field("poisson_ratio").unwrap().get(e, 0),
            data.field("thickness").unwrap().get(e, 0),
        );
        let dmem = young * h / (1. - nu * nu);
        let dbend = young * h.powi(3) / (12. * (1. - nu * nu));
        let g = young / (2. * (1. + nu));
        let mut ke = [[0.; 24]; 24];
        for r in [-GAUSS, GAUSS] {
            for s in [-GAUSS, GAUSS] {
                let (bm, bb, bd, det) = b_matrices(&xy, r, s);
                let dm = [
                    [dmem, nu * dmem, 0.],
                    [nu * dmem, dmem, 0.],
                    [0., 0., g * h],
                ];
                let db = [
                    [dbend, nu * dbend, 0.],
                    [nu * dbend, dbend, 0.],
                    [0., 0., g * h.powi(3) / 12.],
                ];
                for a in 0..4 {
                    for ca in 0..6 {
                        for b in 0..4 {
                            for cb in 0..6 {
                                let (ia, ib) = (6 * a + ca, 6 * b + cb);
                                let mut v = 0.;
                                if ca < 2 && cb < 2 {
                                    for i in 0..3 {
                                        for j in 0..3 {
                                            v += bm[i][3 * a + ca] * dm[i][j] * bm[j][3 * b + cb];
                                        }
                                    }
                                }
                                if (2..5).contains(&ca) && (2..5).contains(&cb) {
                                    for i in 0..3 {
                                        for j in 0..3 {
                                            v += bb[i][3 * a + ca - 2]
                                                * db[i][j]
                                                * bb[j][3 * b + cb - 2];
                                        }
                                    }
                                }
                                ke[ia][ib] += det * v;
                            }
                        }
                    }
                }
                let drill = data.field("drilling_stiffness").unwrap().get(e, 0) * g * h;
                for i in 0..24 {
                    for j in 0..24 {
                        ke[i][j] += det * drill * bd[i] * bd[j];
                    }
                }
            }
        }
        let mut local_r = [0.; 24];
        for i in 0..24 {
            for j in 0..24 {
                local_r[i] += ke[i][j] * u[j / 6][j % 6];
            }
        }
        let mut transform = [[0.; 24]; 24];
        for a in 0..4 {
            for i in 0..3 {
                for j in 0..3 {
                    transform[6 * a + i][6 * a + j] = basis[i][j];
                    transform[6 * a + i + 3][6 * a + j + 3] = basis[i][j];
                }
            }
        }
        let mut global_ke = [[0.; 24]; 24];
        let mut global_r = vec![0.; 24];
        for i in 0..24 {
            for j in 0..24 {
                global_r[i] += transform[j][i] * local_r[j];
            }
        }
        for i in 0..24 {
            for j in 0..24 {
                for a in 0..24 {
                    for b in 0..24 {
                        global_ke[i][j] += transform[a][i] * ke[a][b] * transform[b][j];
                    }
                }
            }
        }
        out.ke = global_ke.into_iter().flatten().collect();
        out.re = global_r;
        let (bm, bb, _, _) = b_matrices(&xy, 0., 0.);
        let mut strain = [0.; 3];
        let mut curvature = [0.; 3];
        for i in 0..3 {
            strain[i] = (0..12).map(|j| bm[i][j] * u[j / 3][j % 3]).sum();
            curvature[i] = (0..12).map(|j| bb[i][j] * u[j / 3][(j % 3) + 2]).sum();
        }
        let top = face_stress(
            &basis,
            [
                strain[0] + h * curvature[0] / 2.,
                strain[1] + h * curvature[1] / 2.,
                strain[2] + h * curvature[2] / 2.,
            ],
            young,
            nu,
        );
        let bottom = face_stress(
            &basis,
            [
                strain[0] - h * curvature[0] / 2.,
                strain[1] - h * curvature[1] / 2.,
                strain[2] - h * curvature[2] / 2.,
            ],
            young,
            nu,
        );
        out.field_writes.extend([
            ("stress_top".into(), top.to_vec()),
            ("stress_bottom".into(), bottom.to_vec()),
        ]);
    }
}

fn compute_triangle(data: &GlobalData, e: usize, out: &mut ElementOutput) {
    let nodes = data.element_nodes(e);
    let x: [[f64; 3]; 3] = std::array::from_fn(|a| {
        let c = data.coords().entity(nodes[a] as usize);
        [c[0], c[1], c[2]]
    });
    let e1 = unit(sub(x[1], x[0]));
    let normal = unit(cross(sub(x[1], x[0]), sub(x[2], x[0])));
    let e2 = cross(normal, e1);
    let basis = [e1, e2, normal];
    let xy: [[f64; 2]; 3] = std::array::from_fn(|a| [dot(x[a], e1), dot(x[a], e2)]);
    let mut u = [[0.; 6]; 3];
    let displacement = data.field(names::DISPLACEMENT).unwrap();
    for a in 0..3 {
        let v = displacement.entity(nodes[a] as usize);
        for i in 0..3 {
            u[a][i] = dot([v[0], v[1], v[2]], basis[i]);
            u[a][i + 3] = dot([v[3], v[4], v[5]], basis[i]);
        }
    }
    let (young, nu, h) = (
        data.field("youngs_modulus").unwrap().get(e, 0),
        data.field("poisson_ratio").unwrap().get(e, 0),
        data.field("thickness").unwrap().get(e, 0),
    );
    let dmem = young * h / (1. - nu * nu);
    let dbend = young * h.powi(3) / (12. * (1. - nu * nu));
    let shear = young / (2. * (1. + nu));
    let dm = [
        [dmem, nu * dmem, 0.],
        [nu * dmem, dmem, 0.],
        [0., 0., shear * h],
    ];
    let db = [
        [dbend, nu * dbend, 0.],
        [nu * dbend, dbend, 0.],
        [0., 0., shear * h.powi(3) / 12.],
    ];
    let drill = data.field("drilling_stiffness").unwrap().get(e, 0) * shear * h;
    let mut ke = [[0.; 24]; 24];
    let points = [(2. / 3., 1. / 6.), (1. / 6., 2. / 3.), (1. / 6., 1. / 6.)];
    for (r, s) in points {
        let (bm, bb, bd, det) = dkt_matrices(&xy, r, s);
        let weight = det / 6.;
        for a in 0..3 {
            for ca in 0..6 {
                for b in 0..3 {
                    for cb in 0..6 {
                        let (ia, ib) = (6 * a + ca, 6 * b + cb);
                        let mut v = 0.;
                        if ca < 2 && cb < 2 {
                            for i in 0..3 {
                                for j in 0..3 {
                                    v += bm[i][3 * a + ca] * dm[i][j] * bm[j][3 * b + cb];
                                }
                            }
                        }
                        if (2..5).contains(&ca) && (2..5).contains(&cb) {
                            for i in 0..3 {
                                for j in 0..3 {
                                    v += bb[i][3 * a + ca - 2] * db[i][j] * bb[j][3 * b + cb - 2];
                                }
                            }
                        }
                        ke[ia][ib] += weight * v;
                    }
                }
            }
        }
        for i in 0..18 {
            for j in 0..18 {
                ke[i][j] += weight * drill * bd[i] * bd[j];
            }
        }
    }
    let mut local_r = [0.; 24];
    for i in 0..18 {
        for j in 0..18 {
            local_r[i] += ke[i][j] * u[j / 6][j % 6];
        }
    }
    let mut transform = [[0.; 24]; 24];
    for a in 0..3 {
        for i in 0..3 {
            for j in 0..3 {
                transform[6 * a + i][6 * a + j] = basis[i][j];
                transform[6 * a + i + 3][6 * a + j + 3] = basis[i][j];
            }
        }
    }
    let mut global_ke = [[0.; 18]; 18];
    let mut global_r = vec![0.; 18];
    for i in 0..18 {
        for j in 0..18 {
            global_r[i] += transform[j][i] * local_r[j];
            for a in 0..18 {
                for b in 0..18 {
                    global_ke[i][j] += transform[a][i] * ke[a][b] * transform[b][j];
                }
            }
        }
    }
    out.ke = global_ke.into_iter().flatten().collect();
    out.re = global_r;
    let (bm, bb, _, _) = dkt_matrices(&xy, 1. / 3., 1. / 3.);
    let strain: [f64; 3] =
        std::array::from_fn(|i| (0..9).map(|j| bm[i][j] * u[j / 3][j % 3]).sum());
    let curvature: [f64; 3] =
        std::array::from_fn(|i| (0..9).map(|j| bb[i][j] * u[j / 3][j % 3 + 2]).sum());
    let top = face_stress(
        &basis,
        [
            strain[0] + h * curvature[0] / 2.,
            strain[1] + h * curvature[1] / 2.,
            strain[2] + h * curvature[2] / 2.,
        ],
        young,
        nu,
    );
    let bottom = face_stress(
        &basis,
        [
            strain[0] - h * curvature[0] / 2.,
            strain[1] - h * curvature[1] / 2.,
            strain[2] - h * curvature[2] / 2.,
        ],
        young,
        nu,
    );
    out.field_writes.extend([
        ("stress_top".into(), top.to_vec()),
        ("stress_bottom".into(), bottom.to_vec()),
    ]);
}

fn b_matrices(
    x: &[[f64; 2]; 4],
    r: f64,
    s: f64,
) -> ([[f64; 12]; 3], [[f64; 12]; 3], [f64; 24], f64) {
    let n = std::array::from_fn::<_, 4, _>(|a| {
        (1. + CORNERS[a][0] * r) * (1. + CORNERS[a][1] * s) / 4.
    });
    let dr = CORNERS.map(|c| c[0] * (1. + c[1] * s) / 4.);
    let ds = CORNERS.map(|c| c[1] * (1. + c[0] * r) / 4.);
    let (mut xr, mut xs, mut yr, mut ys) = (0., 0., 0., 0.);
    for a in 0..4 {
        xr += dr[a] * x[a][0];
        xs += ds[a] * x[a][0];
        yr += dr[a] * x[a][1];
        ys += ds[a] * x[a][1];
    }
    let det = xr * ys - xs * yr;
    let inv = [[ys / det, -xs / det], [-yr / det, xr / det]];
    let mut bm = [[0.; 12]; 3];
    for a in 0..4 {
        let dx = inv[0][0] * dr[a] + inv[1][0] * ds[a];
        let dy = inv[0][1] * dr[a] + inv[1][1] * ds[a];
        bm[0][3 * a] = dx;
        bm[1][3 * a + 1] = dy;
        bm[2][3 * a] = dy;
        bm[2][3 * a + 1] = dx;
    }
    let mut bd = [0.; 24];
    for a in 0..4 {
        let dx = inv[0][0] * dr[a] + inv[1][0] * ds[a];
        let dy = inv[0][1] * dr[a] + inv[1][1] * ds[a];
        bd[6 * a] = 0.5 * dy;
        bd[6 * a + 1] = -0.5 * dx;
        bd[6 * a + 5] = n[a];
    }
    // DKQ edge interpolation of the two rotations, with analytic derivatives.
    let (_, dtheta_r, dtheta_s) = dkq_rotations(x, r, s);
    let mut bb = [[0.; 12]; 3];
    for j in 0..12 {
        let dx_x = inv[0][0] * dtheta_r[0][j] + inv[1][0] * dtheta_s[0][j];
        let dy_x = inv[0][1] * dtheta_r[0][j] + inv[1][1] * dtheta_s[0][j];
        let dx_y = inv[0][0] * dtheta_r[1][j] + inv[1][0] * dtheta_s[1][j];
        let dy_y = inv[0][1] * dtheta_r[1][j] + inv[1][1] * dtheta_s[1][j];
        bb[0][j] = -dx_y;
        bb[1][j] = dy_x;
        bb[2][j] = dx_x - dy_y;
    }
    (bm, bb, bd, det.abs())
}

/// Constant membrane and DKT bending matrices for a straight three-node triangle.
fn dkt_matrices(
    x: &[[f64; 2]; 3],
    r: f64,
    s: f64,
) -> ([[f64; 12]; 3], [[f64; 12]; 3], [f64; 24], f64) {
    let xr = x[1][0] - x[0][0];
    let xs = x[2][0] - x[0][0];
    let yr = x[1][1] - x[0][1];
    let ys = x[2][1] - x[0][1];
    let det = xr * ys - xs * yr;
    let inv = [[ys / det, -xs / det], [-yr / det, xr / det]];
    let dzr = [-1., 1., 0.];
    let dzs = [-1., 0., 1.];
    let mut bm = [[0.; 12]; 3];
    for a in 0..3 {
        let dx = inv[0][0] * dzr[a] + inv[1][0] * dzs[a];
        let dy = inv[0][1] * dzr[a] + inv[1][1] * dzs[a];
        bm[0][3 * a] = dx;
        bm[1][3 * a + 1] = dy;
        bm[2][3 * a] = dy;
        bm[2][3 * a + 1] = dx;
    }

    // At an edge I-J, zero shear gives θ₃ = 3/2 ((wJ-wI)/L - n·(θI+θJ)/2).
    let value = |r: f64, s: f64| -> [[f64; 9]; 2] {
        let z = [1. - r - s, r, s];
        let mut theta = [[0.; 9]; 2];
        for i in 0..3 {
            theta[0][3 * i + 1] += z[i];
            theta[1][3 * i + 2] += z[i];
        }
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let edge = [x[j][0] - x[i][0], x[j][1] - x[i][1]];
            let length = edge[0].hypot(edge[1]);
            let normal = [edge[1] / length, -edge[0] / length];
            let nij = 4. * z[i] * z[j];
            for c in 0..2 {
                theta[c][3 * i] -= 1.5 * nij * normal[c] / length;
                theta[c][3 * j] += 1.5 * nij * normal[c] / length;
                theta[c][3 * i + 1] -= 0.75 * nij * normal[c] * normal[0];
                theta[c][3 * i + 2] -= 0.75 * nij * normal[c] * normal[1];
                theta[c][3 * j + 1] -= 0.75 * nij * normal[c] * normal[0];
                theta[c][3 * j + 2] -= 0.75 * nij * normal[c] * normal[1];
            }
        }
        theta
    };
    let h = 1e-6;
    let rp = value(r + h, s);
    let rm = value(r - h, s);
    let sp = value(r, s + h);
    let sm = value(r, s - h);
    let z = [1. - r - s, r, s];
    let mut bb = [[0.; 12]; 3];
    for j in 0..9 {
        let tr = [
            (rp[0][j] - rm[0][j]) / (2. * h),
            (rp[1][j] - rm[1][j]) / (2. * h),
        ];
        let ts = [
            (sp[0][j] - sm[0][j]) / (2. * h),
            (sp[1][j] - sm[1][j]) / (2. * h),
        ];
        let dx_x = inv[0][0] * tr[0] + inv[1][0] * ts[0];
        let dy_x = inv[0][1] * tr[0] + inv[1][1] * ts[0];
        let dx_y = inv[0][0] * tr[1] + inv[1][0] * ts[1];
        let dy_y = inv[0][1] * tr[1] + inv[1][1] * ts[1];
        bb[0][j] = -dx_y;
        bb[1][j] = dy_x;
        bb[2][j] = dx_x - dy_y;
    }
    let mut bd = [0.; 24];
    for a in 0..3 {
        let dx = inv[0][0] * dzr[a] + inv[1][0] * dzs[a];
        let dy = inv[0][1] * dzr[a] + inv[1][1] * dzs[a];
        bd[6 * a] = 0.5 * dy;
        bd[6 * a + 1] = -0.5 * dx;
        bd[6 * a + 5] = z[a];
    }
    (bm, bb, bd, det.abs())
}

fn dkq_rotations(
    x: &[[f64; 2]; 4],
    r: f64,
    s: f64,
) -> ([[f64; 12]; 2], [[f64; 12]; 2], [[f64; 12]; 2]) {
    let value = |r: f64, s: f64| -> [[f64; 12]; 2] {
        let n = std::array::from_fn::<_, 4, _>(|i| {
            (1. + CORNERS[i][0] * r) * (1. + CORNERS[i][1] * s) / 4.
        });
        let mut t = [[0.; 12]; 2];
        for i in 0..4 {
            let prev = (i + 3) % 4;
            let next = (i + 1) % 4;
            let (nij, _mij) = edge_shape(i, r, s);
            let (nki, _mki) = edge_shape(prev, r, s);
            let (lij, ej) = edge_normal(x[i], x[next]);
            let (lki, ek) = edge_normal(x[prev], x[i]);
            // Kirchhoff edge constraints eliminate each edge's cubic coefficients.
            t[0][3 * i] = 1.5 * (nki * ek[0] / lki - nij * ej[0] / lij);
            t[1][3 * i] = 1.5 * (nki * ek[1] / lki - nij * ej[1] / lij);
            t[0][3 * i + 1] = n[i] - 0.75 * (nki * ek[0] * ek[0] + nij * ej[0] * ej[0]);
            t[0][3 * i + 2] = -0.75 * (nki * ek[0] * ek[1] + nij * ej[0] * ej[1]);
            t[1][3 * i + 1] = -0.75 * (nki * ek[0] * ek[1] + nij * ej[0] * ej[1]);
            t[1][3 * i + 2] = n[i] - 0.75 * (nki * ek[1] * ek[1] + nij * ej[1] * ej[1]);
        }
        t
    };
    let h = 1e-6;
    let a = value(r, s);
    let rp = value(r + h, s);
    let rm = value(r - h, s);
    let sp = value(r, s + h);
    let sm = value(r, s - h);
    let mut dr = [[0.; 12]; 2];
    let mut ds = [[0.; 12]; 2];
    for i in 0..2 {
        for j in 0..12 {
            dr[i][j] = (rp[i][j] - rm[i][j]) / (2. * h);
            ds[i][j] = (sp[i][j] - sm[i][j]) / (2. * h);
        }
    }
    (a, dr, ds)
}

fn edge_shape(edge: usize, r: f64, s: f64) -> (f64, f64) {
    match edge {
        0 => (
            (1. - r * r) * (1. - s) / 2.,
            r * (1. - r * r) * (1. - s) / 2.,
        ),
        1 => (
            (1. - s * s) * (1. + r) / 2.,
            s * (1. - s * s) * (1. + r) / 2.,
        ),
        2 => (
            (1. - r * r) * (1. + s) / 2.,
            -r * (1. - r * r) * (1. + s) / 2.,
        ),
        _ => (
            (1. - s * s) * (1. - r) / 2.,
            -s * (1. - s * s) * (1. - r) / 2.,
        ),
    }
}
fn edge_normal(a: [f64; 2], b: [f64; 2]) -> (f64, [f64; 2]) {
    let d = [b[0] - a[0], b[1] - a[1]];
    let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
    (l, [d[1] / l, -d[0] / l])
}
fn face_stress(basis: &[[f64; 3]; 3], e: [f64; 3], young: f64, nu: f64) -> [f64; 6] {
    let c = young / (1. - nu * nu);
    let local = [
        [
            c * (e[0] + nu * e[1]),
            (young / (2. * (1. + nu))) * e[2],
            0.,
        ],
        [
            (young / (2. * (1. + nu))) * e[2],
            c * (e[1] + nu * e[0]),
            0.,
        ],
        [0., 0., 0.],
    ];
    let mut tensor = [[0.; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for a in 0..3 {
                for b in 0..3 {
                    tensor[i][j] += basis[a][i] * local[a][b] * basis[b][j];
                }
            }
        }
    }
    [
        tensor[0][0],
        tensor[1][1],
        tensor[2][2],
        tensor[0][1],
        tensor[1][2],
        tensor[0][2],
    ]
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = dot(a, a).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Plugin for [`DiscreteKirchhoff`].
pub struct DiscreteKirchhoffPlugin(Arc<DiscreteKirchhoff>);
impl Default for DiscreteKirchhoffPlugin {
    fn default() -> Self {
        Self::new()
    }
}
impl DiscreteKirchhoffPlugin {
    pub fn new() -> Self {
        Self(Arc::new(DiscreteKirchhoff::new()))
    }
}
impl From<DiscreteKirchhoff> for DiscreteKirchhoffPlugin {
    fn from(element: DiscreteKirchhoff) -> Self {
        Self(Arc::new(element))
    }
}
impl Plugin for DiscreteKirchhoffPlugin {
    fn name(&self) -> &str {
        &self.0.name
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![self.0.clone()]
    }
}
