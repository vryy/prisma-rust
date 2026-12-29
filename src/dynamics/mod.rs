//! Motion over time, with inertia: [`solid`] for solids. The Navier-Stokes equations are in
//! [`flow`](crate::flow).

pub mod solid;

pub use solid::{
    Dynamics, DynamicsMethod, DynamicsOptions, DynamicsState, DynamicsStats, DynamicsStepStats,
    LoadHistory, Newmark,
};
