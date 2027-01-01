//! Round bars for the plasticity examples: `--shape`, the strain measure and the mesh.
//!
//! 2-D elements are axisymmetric and mesh a quarter of the section along the axis.
//! 3-D elements mesh the upper half of a quarter of the bar. The axis of the bar is
//! the last coordinate. Linear 3-D elements have flat sides, so their section is a
//! little too small (1.1 % with six cells along the radius).

use crate::lagrangian::Strain;
use prisma::elements::{Integration, Shape, Solid, StressState};
use prisma::materials::{FlowStress, MetalPlasticity};
use prisma::model::ElementType;
use prisma::*;
use std::collections::HashMap;

/// Integration rule, by the end of the name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Full,
    Reduced,
    Incompatible,
    /// Composite of linear elements, [`Solid::modified`].
    Modified,
    /// `--bbar` or `--fbar`, not a name of its own.
    MeanDilatation,
}

/// Element and strain measure chosen on the command line.
#[derive(Clone, Copy, Debug)]
pub struct Element {
    shape: Shape,
    rule: Rule,
    pub strain: Strain,
}

impl Element {
    const ALL: [(&'static str, Shape, Rule); 25] = [
        ("t3", Shape::T3, Rule::Full),
        ("t6", Shape::T6, Rule::Full),
        ("t6m", Shape::T6, Rule::Modified),
        ("t15", Shape::T15, Rule::Full),
        ("q4", Shape::Q4, Rule::Full),
        ("q4i", Shape::Q4, Rule::Incompatible),
        ("q8", Shape::Q8, Rule::Full),
        ("q8r", Shape::Q8, Rule::Reduced),
        ("q9", Shape::Q9, Rule::Full),
        ("q9r", Shape::Q9, Rule::Reduced),
        ("h8", Shape::H8, Rule::Full),
        ("h8r", Shape::H8, Rule::Reduced),
        ("h8i", Shape::H8, Rule::Incompatible),
        ("h20", Shape::H20, Rule::Full),
        ("h20r", Shape::H20, Rule::Reduced),
        ("h27", Shape::H27, Rule::Full),
        ("h27r", Shape::H27, Rule::Reduced),
        ("t4", Shape::T4, Rule::Full),
        ("t10", Shape::T10, Rule::Full),
        ("t10r", Shape::T10, Rule::Reduced),
        ("t10m", Shape::T10, Rule::Modified),
        ("w6", Shape::W6, Rule::Full),
        ("w15", Shape::W15, Rule::Full),
        ("p5", Shape::P5, Rule::Full),
        ("p13", Shape::P13, Rule::Full),
    ];

    /// The values of `--shape`, `q8r` if it is not given, and
    /// `--updated-lagrangian` (default), `--total-lagrangian` or `--small-strain`. With
    /// `--fbar` or `--bbar` the shape is `q4` (default) or `h8`.
    pub fn from_args() -> Result<Self> {
        let strain = Strain::from_args(&[Strain::Updated, Strain::Total, Strain::Small])?;
        let mean = strain.mean_dilatation()?;
        let mut args = std::env::args().skip_while(|a| a != "--shape");
        let value = match args.next() {
            None => if mean { "q4" } else { "q8r" }.to_string(),
            Some(_) => args.next().unwrap_or_default().to_lowercase(),
        };
        let Some(&(_, shape, rule)) = Self::ALL.iter().find(|e| e.0 == value) else {
            let names = Self::ALL.map(|e| e.0).join(", ");
            return Err(Error::Input(format!(
                "--shape needs one of {names}; got '{value}'"
            )));
        };
        let rule = match (mean, shape, rule) {
            (false, ..) => rule,
            (true, Shape::Q4 | Shape::H8, Rule::Full) => Rule::MeanDilatation,
            _ => return Strain::no_mean_dilatation(&value, "q4 or h8"),
        };
        Ok(Self {
            shape,
            rule,
            strain,
        })
    }
    /// What to expect from an element that is not suited to plastic flow.
    pub fn note(self) -> Option<&'static str> {
        match (self.shape, self.rule) {
            (Shape::T3 | Shape::Q4 | Shape::H8 | Shape::T4 | Shape::W6 | Shape::P5, Rule::Full)
            | (Shape::T10, Rule::Reduced) => {
                Some("this element is too stiff in plastic flow; the force will be too large")
            }
            (_, Rule::Incompatible) => Some(
                "incompatible modes can fail where the strain concentrates, \
                 also with small increments",
            ),
            _ => None,
        }
    }
    /// The element for a [`Model`].
    #[allow(dead_code)] // not every example needs it
    pub fn element_type(self) -> ElementType {
        let integration = match self.rule {
            Rule::Full if self.shape == Shape::H8 => return ElementType::Hex8,
            Rule::Reduced if self.shape == Shape::H8 => return ElementType::Hex8Reduced,
            Rule::Full => Integration::Full,
            Rule::Reduced => Integration::Reduced,
            Rule::Incompatible => Integration::Incompatible,
            Rule::Modified => Integration::Modified,
            Rule::MeanDilatation => Integration::MeanDilatation,
        };
        let e = ElementType::solid(self.shape).with_integration(integration);
        match self.dim() {
            2 => e.with_stress_state(StressState::Axisymmetric),
            _ => e,
        }
    }
    pub fn dim(self) -> usize {
        self.shape.dim()
    }
    pub fn num_nodes(self) -> usize {
        self.shape.num_nodes()
    }
    /// The mesh is one of this many equal parts around the axis.
    pub fn sectors(self) -> f64 {
        if self.dim() == 2 { 1.0 } else { 4.0 }
    }
    /// Default for the cells along the radius. Linear elements get twice as many,
    /// and quartic ones half as many, so that the nodes are about as dense.
    pub fn default_cells(self) -> usize {
        let n: usize = if self.dim() == 2 { 5 } else { 3 };
        match self.shape {
            Shape::T15 => n.div_ceil(2),
            s if s.is_quadratic() => n,
            _ => 2 * n,
        }
    }

    /// The element with metal plasticity.
    pub fn build(self, flow: impl FlowStress + 'static) -> Result<Solid> {
        self.build_with(match self.strain.is_small() {
            true => MetalPlasticity::small_strain(flow),
            false => MetalPlasticity::finite_strain(flow),
        })
    }
    /// The element with any material, which must be written for small strain or for the
    /// updated Lagrangian formulation to match.
    pub fn build_with(self, law: impl ConstitutiveLaw + 'static) -> Result<Solid> {
        let e = self.strain.solid(self.shape, law)?;
        let e = match self.rule {
            Rule::Full => e,
            Rule::Reduced => e.reduced()?,
            Rule::Incompatible => e.incompatible()?,
            Rule::Modified => e.modified()?,
            Rule::MeanDilatation => e.mean_dilatation()?,
        };
        if self.dim() == 2 {
            e.axisymmetric()
        } else {
            Ok(e)
        }
    }

    /// Bar with `n` cells along the radius and `rows` along the axis. `height`
    /// is the position of a row and `radius` the radius at a position.
    pub fn mesh(
        self,
        n: usize,
        rows: usize,
        height: impl Fn(f64) -> f64,
        radius: impl Fn(f64) -> f64,
    ) -> (Vec<f64>, Vec<u32>) {
        // radius 1, one unit of length for each row
        let (mut coords, conn) = if self.dim() == 2 {
            mesh_gen::box_mesh(self.shape, [n, rows, 1], [1.0, rows as f64, 1.0])
        } else {
            let (x, conn) = quarter_disc(n);
            let corners = mesh_gen::extrude_q4(&x, &conn, rows, rows as f64);
            mesh_gen::convert(self.shape, corners, |corners| {
                let mut x = mesh_gen::midpoint(corners);
                // nodes between corners on the surface are on it, too
                if (corners.iter()).all(|c| (c[0].hypot(c[1]) - 1.0).abs() < 1e-9) {
                    let r = x[0].hypot(x[1]);
                    x[0] /= r;
                    x[1] /= r;
                }
                x
            })
        };
        let up = self.dim() - 1;
        for x in coords.chunks_mut(self.dim()) {
            // nodes between corners keep their place in the row
            let row = (x[up] + 1e-9).floor();
            let (z, part) = (height(row), (x[up] - row).max(0.0));
            let z = if part > 0.0 {
                z + part * (height(row + 1.0) - z)
            } else {
                z
            };
            x[..up].iter_mut().for_each(|x| *x *= radius(z));
            x[up] = z;
        }
        (coords, conn)
    }

    /// Dofs that are zero because of the symmetry around the axis.
    pub fn symmetry(self, data: &GlobalData) -> Vec<usize> {
        let up = self.dim() - 1;
        (0..data.num_nodes())
            .flat_map(|i| (0..up).map(move |c| (i, c)))
            .filter(|&(i, c)| data.coords().get(i, c).abs() < 1e-9)
            .map(|(i, c)| data.dof(i, c))
            .collect()
    }
}

/// Quarter of the unit circle in Q4 elements, `n` along the radius: a square around
/// the axis with two blocks around it.
fn quarter_disc(n: usize) -> (Vec<f64>, Vec<u32>) {
    let inner = n.div_ceil(2);
    let outer = n - inner;
    let (side, corner) = if outer == 0 {
        (1.0, std::f64::consts::FRAC_1_SQRT_2) // a single element up to the surface
    } else {
        (0.5, 0.42)
    };
    let m = inner as f64;
    // the square, with a slightly rounded outline
    let square = |i: usize, j: usize| {
        let (s, t) = (i as f64 / m, j as f64 / m);
        let line = |s: f64, t: f64| s * (side + (corner - side) * t);
        [line(s, t), line(t, s)]
    };
    // from the side x = const of the square to the surface
    let block = |k: usize, j: usize| {
        let (a, w) = (square(inner, j), k as f64 / outer.max(1) as f64);
        let angle = std::f64::consts::FRAC_PI_4 * j as f64 / m;
        let b = [angle.cos(), angle.sin()];
        [a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1])]
    };
    let mut ids = HashMap::new();
    let mut coords = Vec::new();
    let mut node = |x: [f64; 2]| {
        let key = x.map(|x| (x * 1e9).round() as i64);
        *ids.entry(key).or_insert_with(|| {
            coords.extend(x);
            coords.len() as u32 / 2 - 1
        })
    };
    let mut conn = Vec::new();
    let around = [(0, 0), (1, 0), (1, 1), (0, 1)];
    for j in 0..inner {
        for i in 0..inner {
            conn.extend(around.map(|(a, b)| node(square(i + a, j + b))));
        }
    }
    for j in 0..inner {
        for k in 0..outer {
            conn.extend(around.map(|(a, b)| node(block(k + a, j + b))));
            // mirrored at the diagonal, so in the opposite order
            let mirrored = around.map(|(a, b)| block(k + b, j + a));
            conn.extend(mirrored.map(|[x, y]| node([y, x])));
        }
    }
    (coords, conn)
}
