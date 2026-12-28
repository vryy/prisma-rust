//! Shell elements, one module for each theory.
//!
//! | | | dofs per node | for |
//! |---|---|---|---|
//! | [`reissner_mindlin`] | [`Shell`], four nodes | 6, with rotations | thin and moderately thick shells, folds, any mesh; large rotation and other materials |
//! | [`kirchhoff_love`] | [`KirchhoffLove`], NURBS of degree 2 to 4 | 3 | thin, smooth shells |

pub mod kirchhoff_love;
pub mod reissner_mindlin;
mod rotation;

pub use kirchhoff_love::{KirchhoffLove, KirchhoffLovePlugin};
pub use reissner_mindlin::{Shell, ShellPlugin};
