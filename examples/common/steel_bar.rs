//! The round steel bar of the example `necking`: dimensions and material of Simo and
//! co-workers.

use prisma::materials::IsotropicHardening;
use prisma::*;
use std::f64::consts::PI;
use std::ops::Range;

/// mm; the radius in the middle is `NECK * RADIUS`.
pub const HALF_LENGTH: f64 = 26.667;
pub const RADIUS: f64 = 6.413;
pub const NECK: f64 = 0.982;
/// MPa
pub const YOUNG: f64 = 206_900.0;
pub const POISSON: f64 = 0.29;
pub const S0: f64 = 450.0;
pub const S1: f64 = 715.0;
pub const H: f64 = 129.24;
pub const D: f64 = 16.93;
/// Points of the hardening curve, up to where only the linear part is left.
pub const POINTS: usize = 60;
pub const SATURATED: f64 = 1.0;

/// CalculiX: elongation (mm), force (kN) and radius of the neck over `RADIUS`.
pub const CALCULIX: [[f64; 3]; 10] = [
    [1.4, 66.760, 0.9684],
    [2.8, 72.906, 0.9550],
    [4.2, 76.133, 0.9404],
    [5.6, 77.376, 0.9191],
    [7.0, 75.213, 0.8694],
    [8.4, 69.177, 0.7983],
    [9.8, 60.787, 0.7113],
    [11.2, 50.142, 0.6084],
    [12.6, 36.977, 0.4880],
    [14.0, 22.803, 0.3508],
];

pub fn yield_stress(p: f64) -> f64 {
    S0 + H * p + (S1 - S0) * (1.0 - (-D * p).exp())
}

/// Position of a row of nodes in half the bar, `t` from 0 to 1. The last row of elements is
/// about seven times as high as the first.
pub fn height(t: f64) -> f64 {
    HALF_LENGTH * t * (0.25 + 0.75 * t)
}

/// Radius of the undeformed bar at the distance `z` from the middle.
pub fn initial_radius(z: f64) -> f64 {
    RADIUS * (NECK + (1.0 - NECK) * z / HALF_LENGTH)
}

/// Force (kN) for an elongation of the bar in small strain, if every cross-section
/// is under uniform tension: the elongation for a given force follows from the
/// stress `F / A` along the bar, and the force by bisection.
pub fn small_strain_force(elongation: f64) -> f64 {
    let bisect = |mut lo: f64, mut hi: f64, below: &dyn Fn(f64) -> bool| {
        for _ in 0..60 {
            let x = 0.5 * (lo + hi);
            if below(x) {
                lo = x;
            } else {
                hi = x;
            }
        }
        lo
    };
    let strain = |sigma: f64| {
        let plastic = match sigma > S0 {
            true => bisect(0.0, 10.0, &|p| yield_stress(p) < sigma),
            false => 0.0,
        };
        sigma / YOUNG + plastic
    };
    let elongation_at = |force: f64| {
        let n = 100;
        let z = (0..n).map(|i| HALF_LENGTH * (i as f64 + 0.5) / n as f64);
        let stress = z.map(|z| force / (PI * initial_radius(z).powi(2)));
        2.0 * HALF_LENGTH / n as f64 * stress.map(strain).sum::<f64>()
    };
    let largest = 2.0 * S1 * PI * RADIUS * RADIUS;
    bisect(0.0, largest, &|force| elongation_at(force) < elongation) / 1000.0
}

/// The hardening curve as a table of yield stress and plastic strain.
pub fn curve() -> Vec<(f64, f64)> {
    (0..POINTS)
        .map(|i| SATURATED * (i as f64 / (POINTS - 1) as f64).powi(2))
        .map(|p| (yield_stress(p), p))
        .collect()
}

/// Set the elastic constants and the hardening curve.
pub fn set_steel(
    table: &IsotropicHardening,
    data: &mut GlobalData,
    elems: Range<usize>,
) -> Result<()> {
    data.field_mut("youngs_modulus")?.fill(YOUNG);
    data.field_mut("poisson_ratio")?.fill(POISSON);
    table.set_curve(data, elems, &curve())?;
    data.field_mut("hardening_modulus")?.fill(H); // beyond the table
    Ok(())
}
