//! A loading path in the p-q plane from a file, and what the law of the soil makes of it at a
//! point.

use prisma::{Error, Result};
use std::path::Path;

/// Increments of a segment if the file does not say how many.
const STEPS: usize = 20;

/// How a segment is driven.
#[derive(Clone, Copy, Debug)]
pub enum Drive {
    /// To this mean total pressure `p` and this `q`, on a straight line.
    Stress { p: f64, q: f64 },
    /// By an axial strain, relative, while the total stress keeps the ratio `dp / dq`.
    Strain { strain: f64, dp_dq: f64 },
}

#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub drive: Drive,
    pub steps: usize,
    pub days: f64,
}

/// The stress at the start, `p` and `q`, and the segments.
#[derive(Clone, Debug)]
pub struct StressPath {
    pub start: [f64; 2],
    pub segments: Vec<Segment>,
}

/// Radial and axial pressure.
pub fn side_axial([p, q]: [f64; 2]) -> [f64; 2] {
    [p - q / 3.0, p + 2.0 * q / 3.0]
}

impl StressPath {
    pub fn read(file: &str) -> Result<Self> {
        let text = std::fs::read_to_string(Path::new(file))
            .map_err(|e| Error::Input(format!("{file}: {e}")))?;
        Self::parse(&text).map_err(|(line, e)| Error::Input(format!("{file}, line {line}: {e}")))
    }
    fn parse(text: &str) -> std::result::Result<Self, (usize, String)> {
        let mut start = None;
        let mut segments = Vec::new();
        let mut last = 0;
        for (i, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or_default().trim();
            if line.is_empty() {
                continue;
            }
            last = i + 1;
            let bad = |e: &str| Err((i + 1, e.to_string()));
            let mut words: Vec<&str> = line.split(',').map(str::trim).collect();
            let strain = words[0].eq_ignore_ascii_case("strain");
            if strain {
                words.remove(0);
            }
            let values: Option<Vec<f64>> = (words.iter())
                .map(|w| w.parse().ok().filter(|v: &f64| !v.is_nan()))
                .collect();
            let Some(values) = values else {
                return bad(
                    "needs numbers: p, q, steps, days or strain, percent, dq/dp, steps, days",
                );
            };
            if !(2..=4).contains(&values.len()) {
                return bad("needs two to four numbers");
            }
            let (a, b) = (values[0], values[1]);
            if !a.is_finite() || !(strain || b.is_finite()) {
                return bad("needs finite numbers; only dq/dp may be inf");
            }
            if start.is_none() {
                if strain || values.len() > 2 {
                    return bad("the first line is the stress at the start, p, q");
                }
                if side_axial([a, b]).iter().any(|&s| s <= 0.0) {
                    return bad("the stress at the start needs a pressure in all directions");
                }
                start = Some([a, b]);
                continue;
            }
            let steps = values.get(2).copied().unwrap_or(STEPS as f64);
            if !(steps >= 1.0 && steps.fract() == 0.0 && steps <= 1e6) {
                return bad("the number of steps has to be a positive whole number");
            }
            let days = values.get(3).copied().unwrap_or(1.0);
            if !(days >= 0.0 && days.is_finite()) {
                return bad("the days have to be a number from 0");
            }
            if strain && (a == 0.0 || b == 0.0) {
                return bad("the strain and dq/dp cannot be 0");
            }
            segments.push(Segment {
                drive: match strain {
                    true => Drive::Strain {
                        strain: a / 100.0,
                        dp_dq: 1.0 / b,
                    },
                    false => Drive::Stress { p: a, q: b },
                },
                steps: steps as usize,
                days,
            });
        }
        match start {
            Some(start) if !segments.is_empty() => Ok(Self { start, segments }),
            _ => Err((last, "needs the stress at the start and a segment".into())),
        }
    }
}

/// Constants of a law, for triaxial states.
#[derive(Clone, Copy, Debug)]
pub enum Law {
    /// `M`, `lambda* - kappa*`, `kappa*`, `G / K`
    CamClay {
        m: f64,
        hardening: f64,
        kappa: f64,
        ratio: f64,
    },
    /// Moduli, and `[M, k, N]` of failure in compression and in extension: `|q| = M p + k`, with
    /// the plastic volume growing by `N` per shear strain.
    MohrCoulomb {
        bulk: f64,
        shear: f64,
        lines: [[f64; 3]; 2],
    },
}

/// State of a point.
#[derive(Clone, Copy, Debug)]
pub struct State {
    /// Mean effective pressure, `q`, and the mean total pressure.
    pub p: f64,
    pub q: f64,
    pub total: f64,
    /// Preconsolidation pressure of Cam Clay.
    pub pc: f64,
    /// Axial strain and volume lost since the start.
    pub strain: f64,
    pub volume: f64,
}

/// The equations of the law, integrated in very small steps (midpoint rule).
pub struct Reference {
    law: Law,
    /// Volume of water that a pressure of 1 takes away, infinite for full drainage.
    storage: f64,
    /// `None` once the soil has failed: no solution goes further along the path.
    pub state: Option<State>,
}

impl Reference {
    pub fn new(law: Law, storage: f64, [p, q]: [f64; 2], pc: f64) -> Self {
        let state = State {
            p,
            q,
            total: p,
            pc,
            strain: 0.0,
            volume: 0.0,
        };
        Self {
            law,
            storage,
            state: Some(state),
        }
    }
    /// Change of the state for `[dP, dq]` or `[d strain, dP / dq]`.
    fn change(&self, x: &State, stress: bool, [a, b]: [f64; 2]) -> Option<State> {
        // moduli, gradients of the yield function and the potential by p and q, hardening
        let (bulk, shear, f, g, h, dpc, outside) = match self.law {
            Law::CamClay {
                m,
                hardening,
                kappa,
                ratio,
            } => {
                let f = [2.0 * x.p - x.pc, 2.0 * x.q / (m * m)];
                let dpc = x.pc / hardening * f[0];
                let value = (x.q / m).powi(2) + x.p * (x.p - x.pc);
                let outside = value >= -1e-12 * x.pc * x.pc;
                let bulk = x.p / kappa;
                (bulk, ratio * bulk, f, f, x.p * dpc, dpc, outside)
            }
            Law::MohrCoulomb { bulk, shear, lines } => {
                let sign = if x.q >= 0.0 { 1.0 } else { -1.0 };
                let [m, k, n] = lines[usize::from(x.q < 0.0)];
                let value = sign * x.q - m * x.p - k;
                let outside = value >= -1e-9 * (x.p.abs() + k);
                (bulk, shear, [-m, sign], [-n, sign], 0.0, 0.0, outside)
            }
        };
        // d p = s dP - k1 flow g_p: the soil takes `s` of the total pressure
        let (s, k1) = match self.storage.is_infinite() {
            true => (1.0, 0.0),
            false => {
                let w = bulk * self.storage;
                (w / (1.0 + w), bulk / (1.0 + w))
            }
        };
        // denominator of the flow, whose sign tells failure under a prescribed stress
        let resist = h + k1 * f[0] * g[0];
        let size = k1 * f[0] * f[0] + h.abs();
        let (d_total, dq, flow) = if stress {
            let push = s * f[0] * a + f[1] * b;
            let flow = match outside && push > 0.0 {
                true if resist <= 1e-9 * size || resist <= 0.0 => return None,
                true => push / resist,
                false => 0.0,
            };
            (a, b, flow)
        } else {
            let stiffness = 3.0 * shear / (1.0 + shear * s * b / bulk);
            let along = f[0] * s * b + f[1];
            let bend = g[0] * s / 3.0 + g[1];
            // The elastic step decides whether the soil yields. If the flow then has to run
            // backwards, the stress jumps at this strain.
            let push = stiffness * along * a;
            let resist = resist + stiffness * bend * along;
            let flow = match outside && push > 0.0 {
                true if resist <= 0.0 => return None,
                true => push / resist,
                false => 0.0,
            };
            let dq = stiffness * (a - flow * bend);
            (b * dq, dq, flow)
        };
        let dp = s * d_total - k1 * flow * g[0];
        let volume = dp / bulk + flow * g[0];
        Some(State {
            p: dp,
            q: dq,
            total: d_total,
            pc: dpc * flow,
            strain: dq / (3.0 * shear) + flow * g[1] + volume / 3.0,
            volume,
        })
    }
    /// Go on by a change of the total stress, `[P, q]`, or by an axial strain with `dP / dq`.
    pub fn advance(&mut self, stress: bool, [a, b]: [f64; 2], parts: usize) {
        let n = parts as f64;
        let step = [a / n, if stress { b / n } else { b }];
        for _ in 0..parts {
            let Some(x) = self.state else { return };
            let add = |x: &State, d: &State, h: f64| State {
                p: x.p + h * d.p,
                q: x.q + h * d.q,
                total: x.total + h * d.total,
                pc: x.pc + h * d.pc,
                strain: x.strain + h * d.strain,
                volume: x.volume + h * d.volume,
            };
            self.state = (self.change(&x, stress, step))
                .and_then(|d| self.change(&add(&x, &d, 0.5), stress, step))
                .map(|d| add(&x, &d, 1.0))
                .filter(|x| x.p > 0.0 || matches!(self.law, Law::MohrCoulomb { .. }))
                .filter(|x| x.strain.abs() < 10.0);
        }
    }
}
