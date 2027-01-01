//! Shell elements, one module for each theory.
//!
//! | | | dofs per node | for |
//! |---|---|---|---|
//! | [`reissner_mindlin`] | [`Shell`], four nodes | 6, with rotations | thin and moderately thick shells, folds, any mesh |
//! | [`kirchhoff_love`] | [`KirchhoffLove`], NURBS of degree 2 to 4 | 3 | thin, smooth shells |
//! | [`discrete_kirchhoff`] | [`DiscreteKirchhoff`], flat Q4 or T3 | 6 | thin, faceted shells |
//!
//! Both take the laws of the solids, in plane stress, for small and for finite strain.

use crate::data::GlobalData;
use crate::error::Result;
use crate::field::FieldSpec;

pub mod discrete_kirchhoff;
pub mod kirchhoff_love;
pub mod reissner_mindlin;
mod rotation;
mod section;

pub use discrete_kirchhoff::{DiscreteKirchhoff, DiscreteKirchhoffPlugin};
pub use kirchhoff_love::{KirchhoffLove, KirchhoffLovePlugin};
pub use reissner_mindlin::{Shell, ShellPlugin};

/// Write the element field `von_mises`: the von Mises stress at the centre of the element, the
/// larger value of the two faces. It comes from `stress_top` and `stress_bottom`, which must be
/// in `data` (download them from the GPU first). If a GPU assembler goes on with `data`, register
/// the field before you build it.
///
/// With finite strain the shell must be one in the updated Lagrangian formulation. In the total
/// one the faces have the second Piola-Kirchhoff stress, and its von Mises value means nothing.
pub fn add_von_mises(data: &mut GlobalData) -> Result<()> {
    let face = |name: &str| -> Result<Vec<f64>> {
        let mises = |s: &[f64]| {
            let d = (s[0] - s[1]).powi(2) + (s[1] - s[2]).powi(2) + (s[2] - s[0]).powi(2);
            (0.5 * d + 3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])).sqrt()
        };
        Ok(data.field(name)?.data.chunks(6).map(mises).collect())
    };
    let (top, bottom) = (face("stress_top")?, face("stress_bottom")?);
    if !data.fields.contains("von_mises") {
        data.register_field(FieldSpec::element("von_mises", 1))?;
    }
    data.field_mut("von_mises")?.data = top.iter().zip(&bottom).map(|(a, b)| a.max(*b)).collect();
    Ok(())
}
