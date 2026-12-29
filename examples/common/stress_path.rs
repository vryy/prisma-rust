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
    /// The same for CASM, with `n`, `ln r` and the coefficient of the general flow rule, 0 for that of Rowe.
    Casm {
        m: f64,
        hardening: f64,
        kappa: f64,
        ratio: f64,
        n: f64,
        ln_r: f64,
        flow: f64,
    },
    /// Moduli, and `[M, k, N]` of failure in compression and in extension: `|q| = M p + k`, with
    /// the plastic volume growing by `N` per shear strain.
    MohrCoulomb {
        bulk: f64,
        shear: f64,
        lines: [[f64; 3]; 2],
    },
    HardeningSoil(Hardening),
}

/// Constants of hardening soil; see `materials::hardening_soil` for the equations.
#[derive(Clone, Copy, Debug)]
pub struct Hardening {
    /// `a = c cot(phi)`, by which pressures are shifted, and `pref + a`.
    pub shift: f64,
    pub pref: f64,
    /// `qf` over the smallest pressure, and the sine of the critical state friction angle.
    pub slope: f64,
    pub sin_cv: f64,
    pub power: f64,
    pub rf: f64,
    pub ei: f64,
    pub eur: f64,
    pub nu: f64,
    /// Shape and hardening modulus of the cap.
    pub alpha: f64,
    pub cap: f64,
}

impl Hardening {
    /// Plastic shear strain that puts the smallest pressure `l` and `q` on the cone.
    pub fn gamma(&self, l: f64, q: f64) -> f64 {
        let ratio = q / (self.slope * l);
        let scale = (l / self.pref).powf(self.power);
        2.0 * q / scale * (1.0 / (self.ei * (1.0 - self.rf * ratio)) - 1.0 / self.eur)
    }
    /// Size of the cap through the mean pressure `x` and `q`.
    pub fn size(&self, x: f64, q: f64) -> f64 {
        (q / self.alpha).hypot(x)
    }
    /// `q` on the cone, and its derivatives by `gamma` and by the smallest pressure.
    fn cone(&self, gamma: f64, l: f64) -> (f64, [f64; 2]) {
        // q / qf = r solves gamma = 2 q (l / pref)^-m (1 / (Ei (1 - Rf r)) - 1 / Eur)
        let y = 0.5 * gamma * self.ei / (self.slope * l) * (l / self.pref).powf(self.power);
        let e = self.ei / self.eur;
        let b = 1.0 - e + self.rf * y;
        let root = (b * b + 4.0 * self.rf * e * y).sqrt();
        let r = 2.0 * y / (b + root);
        if r >= 1.0 {
            return (self.slope * l, [0.0, self.slope]); // failure
        }
        let by_y = (1.0 - self.rf * r) / root;
        let y_by_gamma = 0.5 * self.ei / (self.slope * l) * (l / self.pref).powf(self.power);
        (
            self.slope * l * r,
            [
                self.slope * l * by_y * y_by_gamma,
                self.slope * (r + (self.power - 1.0) * by_y * y),
            ],
        )
    }
}

/// State of a point.
#[derive(Clone, Copy, Debug)]
pub struct State {
    /// Mean effective pressure, `q`, and the mean total pressure.
    pub p: f64,
    pub q: f64,
    pub total: f64,
    /// Size of the yield surface of Cam Clay and CASM, or of the cap of hardening soil, and the plastic
    /// shear strain of its cone.
    pub size: f64,
    pub gamma: f64,
    /// Axial strain and volume lost since the start.
    pub strain: f64,
    pub volume: f64,
}

/// What drives a point, for a small step or for all steps together.
#[derive(Clone, Copy, Debug)]
pub enum Control {
    /// Change of the mean total pressure and of `q`.
    Stress([f64; 2]),
    /// Change of the axial strain, with the ratio `dp / dq` of the total stress.
    Strain(f64, f64),
    /// Change of the vertical pressure without strain sideways, drained.
    Confined(f64),
}

impl Control {
    fn over(self, n: f64) -> Self {
        match self {
            Self::Stress(d) => Self::Stress(d.map(|d| d / n)),
            Self::Strain(d, ratio) => Self::Strain(d / n, ratio),
            Self::Confined(d) => Self::Confined(d / n),
        }
    }
}

/// A yield surface at a state.
#[derive(Clone, Copy)]
struct Surface {
    /// Whether the state is on it.
    reached: bool,
    /// Gradients of the yield function and of the potential by `p` and `q`.
    f: [f64; 2],
    g: [f64; 2],
    /// Fall of the yield function by hardening, and growth of `size` and `gamma`, per flow.
    h: f64,
    size: f64,
    gamma: f64,
}

const NO_SURFACE: Surface = Surface {
    reached: false,
    f: [0.0; 2],
    g: [0.0; 2],
    h: 1.0,
    size: 0.0,
    gamma: 0.0,
};

/// Change of `p` and `q` for a flow with this gradient of the potential.
type Relax = Box<dyn Fn([f64; 2]) -> [f64; 2]>;

/// The equations of the law, integrated in very small steps (midpoint rule).
pub struct Reference {
    law: Law,
    /// Volume of water that a pressure of 1 takes away, infinite for full drainage.
    storage: f64,
    /// `None` once the soil has failed: no solution goes further along the path.
    pub state: Option<State>,
}

impl Reference {
    /// `size` and `gamma` are those of [`State`].
    pub fn new(law: Law, storage: f64, [p, q]: [f64; 2], [size, gamma]: [f64; 2]) -> Self {
        let state = State {
            p,
            q,
            total: p,
            size,
            gamma,
            strain: 0.0,
            volume: 0.0,
        };
        Self {
            law,
            storage,
            state: Some(state),
        }
    }
    /// Bulk and shear modulus.
    fn moduli(&self, x: &State) -> [f64; 2] {
        match self.law {
            Law::CamClay { kappa, ratio, .. } | Law::Casm { kappa, ratio, .. } => {
                [x.p / kappa, ratio * x.p / kappa]
            }
            Law::MohrCoulomb { bulk, shear, .. } => [bulk, shear],
            Law::HardeningSoil(s) => {
                let least = (x.p - x.q / 3.0).min(x.p + 2.0 * x.q / 3.0) + s.shift;
                let young = s.eur * (least / s.pref).max(0.01).powf(s.power);
                [
                    young / (3.0 * (1.0 - 2.0 * s.nu)),
                    0.5 * young / (1.0 + s.nu),
                ]
            }
        }
    }
    /// `sign` is 1 in compression and -1 in extension, and 0 for CASM without shear.
    fn surfaces(&self, x: &State, sign: f64) -> [Surface; 2] {
        match self.law {
            Law::CamClay { m, hardening, .. } => {
                let f = [2.0 * x.p - x.size, 2.0 * x.q / (m * m)];
                let size = x.size / hardening * f[0];
                let value = (x.q / m).powi(2) + x.p * (x.p - x.size);
                let surface = Surface {
                    reached: value >= -1e-12 * x.size * x.size,
                    f,
                    g: f,
                    h: x.p * size,
                    size,
                    gamma: 0.0,
                };
                [surface, NO_SURFACE]
            }
            Law::Casm {
                m,
                hardening,
                n,
                ln_r,
                flow,
                ..
            } => {
                let z = x.q.abs() / (m * x.p);
                let steep = n * z.powf(n - 1.0);
                // plastic volume and shear strain
                let (volume, shear) = if flow > 0.0 {
                    (m * (1.0 - z.powf(n)), flow * z.powf(n - 1.0))
                } else if m * z < 3.0 {
                    (9.0 * m * (1.0 - z), 9.0 + 3.0 * m - 2.0 * m * m * z)
                } else {
                    (-3.0, 1.0)
                };
                let surface = Surface {
                    reached: z.powf(n) + (x.p / x.size).ln() / ln_r >= -1e-12,
                    f: [(1.0 / ln_r - steep * z) / x.p, sign * steep / (m * x.p)],
                    g: [volume, sign * shear],
                    h: volume / (hardening * ln_r),
                    size: x.size / hardening * volume,
                    gamma: 0.0,
                };
                [surface, NO_SURFACE]
            }
            Law::MohrCoulomb { lines, .. } => {
                let [m, k, n] = lines[usize::from(sign < 0.0)];
                let surface = Surface {
                    reached: sign * x.q - m * x.p - k >= -1e-9 * (x.p.abs() + k),
                    f: [-m, sign],
                    g: [-n, sign],
                    h: 0.0,
                    size: 0.0,
                    gamma: 0.0,
                };
                [surface, NO_SURFACE]
            }
            Law::HardeningSoil(s) => {
                // smallest pressure: that of the side in compression, the axial one in extension
                let by_q = if sign > 0.0 { -1.0 / 3.0 } else { 2.0 / 3.0 };
                let least = x.p + by_q * x.q + s.shift;
                let (q, [by_gamma, by_least]) = s.cone(x.gamma, least);
                // the dilatancy of Rowe for the mobilised friction, no contraction
                let ratio = sign * x.q / least;
                let sin = ratio / (2.0 + ratio);
                let dilatancy = ((sin - s.sin_cv) / (1.0 - sin * s.sin_cv)).max(0.0);
                let cone = Surface {
                    reached: sign * x.q - q >= -1e-9 * least,
                    f: [-by_least, sign - by_least * by_q],
                    g: [-dilatancy, 0.5 * sign - dilatancy / 6.0],
                    h: by_gamma,
                    size: 0.0,
                    gamma: 1.0,
                };
                let mean = x.p + s.shift;
                let f = [2.0 * mean, 2.0 * x.q / (s.alpha * s.alpha)];
                let size = s.cap * (x.size / s.pref).powf(s.power) * f[0];
                let value = (x.q / s.alpha).powi(2) + mean * mean - x.size * x.size;
                let cap = Surface {
                    reached: value >= -1e-12 * x.size * x.size,
                    f,
                    g: f,
                    h: 2.0 * x.size * size,
                    size,
                    gamma: 0.0,
                };
                [cone, cap]
            }
        }
    }
    /// Change of the state in a small step.
    fn change(&self, x: &State, control: Control) -> Option<State> {
        let [bulk, shear] = self.moduli(x);
        // d p = s dP - k1 (plastic volume): the soil takes `s` of the total pressure
        let (s, k1) = match self.storage.is_infinite() {
            true => (1.0, 0.0),
            false => {
                let w = bulk * self.storage;
                (w / (1.0 + w), bulk / (1.0 + w))
            }
        };
        // d p and d q without flow, and for a flow with the gradient g of the potential
        let axial = bulk + 4.0 / 3.0 * shear;
        let (elastic, relax): ([f64; 2], Relax) = match control {
            Control::Stress([a, b]) => ([s * a, b], Box::new(move |g| [-k1 * g[0], 0.0])),
            Control::Strain(a, b) => {
                let stiffness = 3.0 * shear / (1.0 + shear * s * b / bulk);
                let q = move |g: [f64; 2]| -stiffness * (g[0] * s / 3.0 + g[1]);
                (
                    [s * b * stiffness * a, stiffness * a],
                    Box::new(move |g| [s * b * q(g) - k1 * g[0], q(g)]),
                )
            }
            Control::Confined(a) => (
                [bulk * a / axial, 2.0 * shear * a / axial],
                Box::new(move |g| {
                    let c = (bulk * g[0] + 2.0 * shear * g[1]) / axial; // volume
                    [bulk * (c - g[0]), shear * (2.0 * c - 3.0 * g[1])]
                }),
            ),
        };
        let sign = match x.q.abs() > 1e-9 * x.p.abs() {
            true => x.q.signum(),
            // at the tip of its yield surface CASM shears only if it is driven to
            false if elastic[1] == 0.0 && matches!(self.law, Law::Casm { .. }) => 0.0,
            false => elastic[1].signum(),
        };
        let y = self.surfaces(x, sign);
        let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
        let push = y.map(|y| dot(y.f, elastic));
        // rise of the yield function i for the flow j, negative
        let soft: [[f64; 2]; 2] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let own = if i == j { y[i].h } else { 0.0 };
                own - dot(y[i].f, relax(y[j].g))
            })
        });
        // Which surfaces yield: the others must not be left, and no flow runs backwards. The
        // elastic step comes first. A determinant that is not positive is failure.
        let fits = |flow: [f64; 2]| {
            (0..2).all(|i| {
                let left = push[i] - soft[i][0] * flow[0] - soft[i][1] * flow[1];
                let size = push[i].abs() + (soft[i][0] * flow[0]).abs();
                flow[i] >= 0.0 && (flow[i] > 0.0 || !y[i].reached || left <= 1e-12 * size)
            })
        };
        let alone = |i: usize| {
            let size = (dot(y[i].f, relax(y[i].g))).abs() + y[i].h.abs();
            let mut flow = [0.0; 2];
            flow[i] = push[i] / soft[i][i];
            (y[i].reached && soft[i][i] > 1e-9 * size).then_some(flow)
        };
        let both = || {
            let det = soft[0][0] * soft[1][1] - soft[0][1] * soft[1][0];
            let size = (soft[0][0] * soft[1][1]).abs() + (soft[0][1] * soft[1][0]).abs();
            (y[0].reached && y[1].reached && det > 1e-9 * size).then(|| {
                [
                    (push[0] * soft[1][1] - push[1] * soft[0][1]) / det,
                    (push[1] * soft[0][0] - push[0] * soft[1][0]) / det,
                ]
            })
        };
        let flow = [Some([0.0; 2]), alone(0), alone(1), both()]
            .into_iter()
            .flatten()
            .find(|&f| fits(f))?;

        let sum = |v: &dyn Fn(usize) -> f64| (0..2).map(|i| flow[i] * v(i)).sum::<f64>();
        let relaxed = y.map(|y| relax(y.g));
        let dp = elastic[0] + sum(&|i| relaxed[i][0]);
        let dq = elastic[1] + sum(&|i| relaxed[i][1]);
        let volume = dp / bulk + sum(&|i| y[i].g[0]);
        Some(State {
            p: dp,
            q: dq,
            total: match control {
                Control::Stress([a, _]) => a,
                Control::Strain(_, b) => b * dq,
                Control::Confined(_) => dp,
            },
            size: sum(&|i| y[i].size),
            gamma: sum(&|i| y[i].gamma),
            strain: dq / (3.0 * shear) + sum(&|i| y[i].g[1]) + volume / 3.0,
            volume,
        })
    }
    /// Go on in `parts` steps.
    pub fn advance(&mut self, control: Control, parts: usize) {
        let step = control.over(parts as f64);
        for _ in 0..parts {
            let Some(x) = self.state else { return };
            let add = |x: &State, d: &State, h: f64| State {
                p: x.p + h * d.p,
                q: x.q + h * d.q,
                total: x.total + h * d.total,
                size: x.size + h * d.size,
                gamma: x.gamma + h * d.gamma,
                strain: x.strain + h * d.strain,
                volume: x.volume + h * d.volume,
            };
            self.state = (self.change(&x, step))
                .and_then(|d| self.change(&add(&x, &d, 0.5), step))
                .map(|d| add(&x, &d, 1.0))
                .filter(|x| {
                    x.p > 0.0 || !matches!(self.law, Law::CamClay { .. } | Law::Casm { .. })
                })
                .filter(|x| x.p.is_finite() && x.strain.abs() < 10.0);
        }
    }
}
