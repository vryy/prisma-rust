//! Time integration: [`solid`] for the motion of solids, with inertia, and [`consolidation`] for
//! saturated soil whose water is squeezed out. The Navier-Stokes equations are in
//! [`flow`](crate::flow).

pub mod consolidation;
pub mod solid;

pub use consolidation::{
    Consolidation, ConsolidationOptions, ConsolidationStats, ConsolidationStep, Until,
};
pub use solid::{
    Dynamics, DynamicsMethod, DynamicsOptions, DynamicsState, DynamicsStats, DynamicsStepStats,
    LoadHistory, Newmark,
};
