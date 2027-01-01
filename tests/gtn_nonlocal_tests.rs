//! The gradient-enhanced (nonlocal) version of the model of Gurson, Tvergaard and Needleman.
#![allow(clippy::needless_range_loop)]

use prisma::elements::implicit_gradient;
use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::*;
use prisma::newton::Criterion;
use prisma::statics::{Statics, StaticsOptions, StaticsStats, solve_ilu_gmres};
use prisma::*;

const E: f64 = 200e3; // MPa
const NU: f64 = 0.3;
const CURVE: [(f64, f64); 4] = [(250.0, 0.0), (300.0, 0.01), (380.0, 0.1), (420.0, 0.4)];
const HARDENING: IsotropicHardening = IsotropicHardening::table(CURVE.len());

/// Growth, nucleation at small strain and coalescence.
const VOIDS: GtnParameters = GtnParameters {
    q1: 1.6,
    q2: 0.9,
    q3: 2.4,
    initial_porosity: 0.01,
    nucleated_porosity: 0.04,
    nucleation_strain: 0.02,
    nucleation_deviation: 0.01,
    coalescence: Some((0.04, 0.2)),
    residual_strength: 0.02,
};
const POROUS: GtnParameters = GtnParameters {
    q1: 1.5,
    q2: 1.0,
    q3: 2.25,
    initial_porosity: 0.05,
    nucleated_porosity: 0.0,
    coalescence: None,
    ..VOIDS
};

/// Deterministic pseudo-random numbers in [-1, 1].
fn rnd(i: usize) -> f64 {
    let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x % 2_000_001) as f64 / 1_000_000.0 - 1.0
}
fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}
#[track_caller]
fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    // `max` skips NaN
    assert!(a.iter().chain(b).all(|v| v.is_finite()), "not finite");
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    max_abs(&d) / max_abs(b)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Strain {
    Small,
    Updated,
    Total,
}
const STRAINS: [Strain; 3] = [Strain::Small, Strain::Updated, Strain::Total];
type Variant = fn(Solid) -> Solid;
const REDUCED: Variant = |e| e.reduced().unwrap();

struct Setup {
    shape: Shape,
    variant: Variant,
    n: [usize; 3],
    size: [f64; 3],
    distort: f64,
    voids: GtnParameters,
    strain: Strain,
    /// Internal length, `None` for the local model.
    length: Option<f64>,
}

impl Setup {
    fn new(shape: Shape, variant: Variant, n: [usize; 3], strain: Strain) -> Self {
        Self {
            shape,
            variant,
            n,
            size: [1.0; 3],
            distort: 0.0,
            voids: VOIDS,
            strain,
            length: Some(0.4),
        }
    }
    fn build(&self) -> (GlobalData, PluginManager, String) {
        let law = match self.strain {
            Strain::Small => Gtn::small_strain(HARDENING),
            _ => Gtn::finite_strain(HARDENING),
        };
        let law = if self.length.is_some() {
            law.nonlocal()
        } else {
            law
        };
        let element = (self.variant)(match self.strain {
            Strain::Small => Solid::new(self.shape, law),
            Strain::Updated => Solid::with_kinematics(self.shape, UpdatedLagrangian, law).unwrap(),
            Strain::Total => {
                Solid::with_kinematics(self.shape, TotalLagrangian, PullBack(law)).unwrap()
            }
        });
        let name = ElementKernel::name(&element).to_string();
        let (mut coords, conn) = mesh_gen::box_mesh(self.shape, self.n, self.size);
        for (i, x) in coords.iter_mut().enumerate() {
            *x += self.distort * rnd(i);
            if name.contains("_ax_") && i % 2 == 0 {
                *x += 0.5; // radius
            }
        }
        let dim = self.shape.dim();
        let ndof = dim + usize::from(self.length.is_some());
        let mut data = GlobalData::new(dim, ndof, coords).unwrap();
        let commit = format!("{name}_commit");
        let nen = self.shape.num_nodes();
        let elems = (data.add_block("solid", nen, &conn, &[&name, &commit])).unwrap();
        let mut plugins = PluginManager::new();
        plugins.add(SolidPlugin::from(element)).unwrap();
        plugins.setup(&mut data).unwrap();
        data.field_mut("youngs_modulus").unwrap().fill(E);
        data.field_mut("poisson_ratio").unwrap().fill(NU);
        (HARDENING.set_curve(&mut data, elems.clone(), &CURVE)).unwrap();
        self.voids.apply(&mut data, elems.clone()).unwrap();
        if let Some(l) = self.length {
            implicit_gradient::set_length(&mut data, elems, l).unwrap();
            implicit_gradient::set_value(&mut data, self.voids.initial_nonlocal_value()).unwrap();
        }
        (data, plugins, name)
    }
}

/// Random displacement, and porosities around `phi`.
fn disturb(data: &mut GlobalData, scale: f64, phi: f64, seed: usize) {
    let (n, dim) = (data.ndof_per_node, data.dim);
    let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
    for (i, v) in u.iter_mut().enumerate() {
        match i % n == dim {
            true => *v = phi * (1.0 + 0.3 * rnd(i + seed)),
            false => *v += scale * rnd(i + seed),
        }
    }
}
fn commit(data: &mut GlobalData, plugins: &PluginManager) {
    cpu::run_stage(data, plugins, COMMIT_STATE).unwrap();
}
fn values<'a>(data: &'a GlobalData, field: &str) -> &'a [f64] {
    &data.field(field).unwrap().data
}

const VARIANTS: [(&str, Shape, Variant); 13] = [
    ("q4", Shape::Q4, |e| e),
    ("q8r", Shape::Q8, REDUCED),
    ("q8r_ax", Shape::Q8, |e| {
        e.reduced().unwrap().axisymmetric().unwrap()
    }),
    // with hourglass control
    ("q9r_ax", Shape::Q9, |e| {
        e.reduced().unwrap().axisymmetric().unwrap()
    }),
    ("q8r_ps", Shape::Q8, |e| {
        e.reduced().unwrap().plane_stress().unwrap()
    }),
    ("t3", Shape::T3, |e| e),
    ("t6", Shape::T6, |e| e),
    ("t15", Shape::T15, |e| e),
    ("t10", Shape::T10, |e| e),
    ("w15", Shape::W15, |e| e),
    ("p13", Shape::P13, |e| e),
    ("h8", Shape::H8, |e| e),
    ("h20r", Shape::H20, REDUCED),
];

/// `K` against central differences of `R`, relative to the largest entry of each of the four
/// blocks: forces and porosity by displacements and porosity.
fn tangent_error(data: &GlobalData, plugins: &PluginManager) -> f64 {
    let n1 = data.ndof_per_node;
    let block =
        |i: usize, j: usize| 2 * usize::from(i % n1 == data.dim) + usize::from(j % n1 == data.dim);
    let k = cpu::assemble(&mut data.clone(), plugins).unwrap().0;
    let (mut error, mut largest) = ([0.0f64; 4], [0.0f64; 4]);
    for j in 0..data.num_dofs() {
        let h = 1e-7;
        let r = |s: f64| {
            let mut d = data.clone();
            d.field_mut(names::DISPLACEMENT).unwrap().data[j] += s * h;
            cpu::assemble(&mut d, plugins).unwrap().1
        };
        let (rp, rm) = (r(1.0), r(-1.0));
        for i in 0..data.num_dofs() {
            let kij = k.pattern.find(i, j).map_or(0.0, |s| k.values[s]);
            assert!(rp[i].is_finite() && rm[i].is_finite() && kij.is_finite());
            let b = block(i, j);
            error[b] = error[b].max(((rp[i] - rm[i]) / (2.0 * h) - kij).abs());
            largest[b] = largest[b].max(kij.abs());
        }
    }
    assert!(largest.iter().all(|&l| l > 0.0), "{largest:?}");
    (0..4).map(|b| error[b] / largest[b]).fold(0.0, f64::max)
}

/// Every kind of element, in small and finite strain, from a state with plastic strain. All four
/// blocks of `K`.
#[test]
fn tangent_is_consistent() {
    for strain in STRAINS {
        for (prefix, shape, variant) in VARIANTS {
            let mut setup = Setup::new(shape, variant, [2, 1, 1], strain);
            setup.distort = 0.04;
            let (mut data, plugins, name) = setup.build();
            assert!(name.starts_with(prefix) && name.ends_with("gtn_nonlocal"));
            // before and during coalescence
            for (seed, phi) in [(1, 0.02), (500, 0.08)] {
                let scale = if prefix == "q8r_ps" { 0.002 } else { 0.01 };
                disturb(&mut data, scale, phi, seed);
                let e = tangent_error(&data, &plugins);
                eprintln!("{name}, porosity {phi}: {e:.1e}");
                assert!(e < 1e-5, "{name}, porosity {phi}: {e:e}");
                cpu::assemble(&mut data, &plugins).unwrap();
                commit(&mut data, &plugins);
            }
            assert!(values(&data, "equivalent_plastic_strain")[0] > 1e-4);
        }
    }
}

#[test]
fn gpu_matches_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping the GPU: {e}"),
    };
    for precision in [Precision::F32, Precision::F64] {
        if precision == Precision::F64 && !ctx.supports_f64() {
            eprintln!("no f64 on this device");
            continue;
        }
        let tol = if precision == Precision::F64 {
            1e-9
        } else {
            2e-3
        };
        for strain in STRAINS {
            for (_, shape, variant) in VARIANTS {
                let mut setup = Setup::new(shape, variant, [2, 1, 1], strain);
                setup.distort = 0.04;
                let (mut data, plugins, name) = setup.build();
                let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, precision).unwrap();
                for (seed, phi) in [(1, 0.02), (500, 0.08)] {
                    let scale = if name.contains("_ps_") { 0.002 } else { 0.01 };
                    disturb(&mut data, scale, phi, seed);
                    asm.upload_field(&data, names::DISPLACEMENT).unwrap();
                    asm.assemble();
                    let (k, r) = cpu::assemble(&mut data, &plugins).unwrap();
                    let ek = rel_err(&asm.download_stiffness().unwrap().values, &k.values);
                    let er = rel_err(&asm.download_residual().unwrap(), &r);
                    let mut device = data.clone();
                    let mut ef = 0.0f64;
                    for field in ["stress", "porosity", "void_strain"] {
                        asm.download_field(&mut device, field).unwrap();
                        ef = ef.max(rel_err(values(&device, field), values(&data, field)));
                    }
                    eprintln!("{name} {precision:?}: K {ek:.1e}, R {er:.1e}, fields {ef:.1e}");
                    assert!(ek < tol && er < tol && ef < tol, "{name} {precision:?}");
                    commit(&mut data, &plugins);
                    asm.run_stage(COMMIT_STATE);
                }
            }
        }
    }
}

fn solve(
    data: &mut GlobalData,
    plugins: &PluginManager,
    mut bc: Vec<(usize, f64)>,
) -> Result<StaticsStats> {
    if implicit_gradient::is_nonlocal(data) {
        bc.extend(implicit_gradient::idle_dofs(data));
    }
    let options = StaticsOptions {
        tol: 1e-9,
        criterion: Criterion::Residual,
        ..Default::default()
    };
    Statics::new(data, plugins, &bc)
        .linear_solver(&mut solve_ilu_gmres)
        .solve(&options)
}
/// Pull along x to the elongation `end`, each increment from the motion of the last one, halved
/// if that fails. `held` says which transverse displacements are zero. Returns elongation and
/// force after each increment.
fn pull(
    data: &mut GlobalData,
    plugins: &PluginManager,
    length: f64,
    held: &dyn Fn([f64; 3], usize) -> bool,
    steps: usize,
    end: f64,
) -> Vec<[f64; 2]> {
    let full = end / steps as f64;
    let (mut done, mut size) = (0.0, full);
    let mut last = (full, vec![0.0; data.num_dofs()]);
    let mut curve = vec![[0.0; 2]];
    while done < end * (1.0 - 1e-9) {
        size = f64::min(size, end - done);
        let start = values(data, names::DISPLACEMENT).to_vec();
        let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
        (u.iter_mut().zip(&last.1)).for_each(|(u, d)| *u += d * size / last.0);
        let (mut bc, mut loaded) = (Vec::new(), Vec::new());
        for n in 0..data.num_nodes() {
            let x = [0, 1, 2].map(|c| {
                if c < data.dim {
                    data.coords().get(n, c)
                } else {
                    0.0
                }
            });
            if x[0] == 0.0 {
                bc.push((data.dof(n, 0), 0.0));
            } else if (x[0] - length).abs() < 1e-9 {
                bc.push((data.dof(n, 0), done + size));
                loaded.push(data.dof(n, 0));
            }
            bc.extend(
                (1..data.dim)
                    .filter(|&c| held(x, c))
                    .map(|c| (data.dof(n, c), 0.0)),
            );
        }
        if let Err(e) = solve(data, plugins, bc) {
            data.field_mut(names::DISPLACEMENT).unwrap().data = start;
            size *= 0.5;
            assert!(size > 1e-3 * full, "at {done} of {end}: {e}");
            continue;
        }
        done += size;
        let u = values(data, names::DISPLACEMENT);
        last = (size, u.iter().zip(&start).map(|(u, s)| u - s).collect());
        let r = cpu::assemble(data, plugins).unwrap().1;
        curve.push([done, loaded.iter().map(|&d| r[d]).sum()]);
        commit(data, plugins);
        size = f64::min(2.0 * size, full);
    }
    curve
}

/// Where everything is uniform the porosity is its own average: the local model.
#[test]
fn uniform_strain_gives_the_local_model() {
    for (strain, voids) in STRAINS.into_iter().flat_map(|s| [(s, POROUS), (s, VOIDS)]) {
        let run = |length: Option<f64>| {
            let mut setup = Setup::new(Shape::Q8, REDUCED, [2, 2, 1], strain);
            setup.length = length;
            setup.voids = voids;
            let (mut data, plugins, _) = setup.build();
            let curve = pull(&mut data, &plugins, 1.0, &|x, _| x[1] == 0.0, 10, 0.02);
            if length.is_some() {
                let kappa = values(&data, "void_strain").iter();
                let local: Vec<f64> = kappa.map(|k| 1.0 - (-k).exp()).collect();
                let e = rel_err(&local, values(&data, "porosity"));
                assert!(e < 1e-8, "{e:e}");
            }
            assert!(values(&data, "porosity")[0] > 1.01 * voids.initial_porosity);
            let mut result = values(&data, "stress").to_vec();
            result.push(curve.last().unwrap()[1]);
            result
        };
        let e = rel_err(&run(Some(0.4)), &run(None));
        assert!(e < 1e-7, "{strain:?}: {e:e}");
    }
}

/// Finite strain up to a stretch of 30 %. Uniform tension gives the local model. Between rigid
/// plates, where the strain is not uniform, both Lagrangian formulations give the same, and `K`
/// is still the derivative of `R`.
#[test]
fn large_strain() {
    let run = |strain: Strain, length: Option<f64>, rigid: bool| {
        let mut setup = Setup::new(Shape::Q8, REDUCED, [2, 2, 1], strain);
        setup.length = length;
        setup.voids = POROUS;
        let (mut data, plugins, _) = setup.build();
        let held = |x: [f64; 3], _| match rigid {
            true => x[0] == 0.0 || x[0] == 1.0,
            false => x[1] == 0.0,
        };
        let curve = pull(&mut data, &plugins, 1.0, &held, 60, 0.3);
        let mut result = values(&data, "porosity").to_vec();
        result.extend(values(&data, "equivalent_plastic_strain"));
        // in units of the yield stress
        result.push(curve.last().unwrap()[1] / 250.0);
        (result, data, plugins)
    };
    let mut plates = Vec::new();
    for strain in [Strain::Updated, Strain::Total] {
        let (uniform, local) = (run(strain, Some(0.4), false).0, run(strain, None, false).0);
        let e = rel_err(&uniform, &local);
        assert!(e < 1e-7, "{strain:?}, uniform: {e:e}");

        let (result, mut data, plugins) = run(strain, Some(0.4), true);
        let p = max_abs(values(&data, "equivalent_plastic_strain"));
        assert!(p > 0.25, "{p}");
        // further load, as the committed state is where loading and unloading meet
        let u = &mut data.field_mut(names::DISPLACEMENT).unwrap().data;
        u.iter_mut().for_each(|u| *u *= 1.01);
        let k = tangent_error(&data, &plugins);
        eprintln!("{strain:?}: uniform {e:.1e}, K {k:.1e}, largest plastic strain {p:.2}");
        assert!(k < 1e-5, "{strain:?}: {k:e}");
        plates.push(result);
    }
    let e = rel_err(&plates[0], &plates[1]);
    eprintln!("updated and total Lagrangian differ by {e:.1e}");
    assert!(e < 1e-7, "{e:e}");
}

/// The gradient equation itself, against its exact solution: a source that jumps from `a` to `b`
/// in the middle of a bar whose ends are at the distance `c` from it. Elastic, so the source is the
/// porosity at the start.
#[test]
fn averaging_follows_the_differential_equation() {
    let (a, b, c, l) = (0.01, 0.05, 1.0, 0.25);
    let error = |n: usize| {
        let mut setup = Setup::new(Shape::Q8, REDUCED, [2 * n, 1, 1], Strain::Small);
        setup.size = [2.0 * c, 0.2, 0.2];
        setup.length = Some(l);
        let (mut data, plugins, _) = setup.build();
        for e in 0..2 * n {
            let x = data.coords().get(data.element_nodes(e)[0] as usize, 0);
            let voids = GtnParameters {
                initial_porosity: if x < c - 1e-9 { a } else { b },
                ..VOIDS
            };
            voids.apply(&mut data, e..e + 1).unwrap();
        }
        let bc = (0..data.num_nodes())
            .flat_map(|n| [(data.dof(n, 0), 0.0), (data.dof(n, 1), 0.0)])
            .collect();
        solve(&mut data, &plugins, bc).unwrap();
        implicit_gradient::interpolate(&mut data).unwrap();
        let exact = |x: f64| {
            let [a, b] = [a, b].map(|f: f64| -(1.0 - f).ln());
            let (mean, half) = (0.5 * (a + b), 0.5 * (b - a));
            let d = (x - c).abs();
            mean + half * (x - c).signum() * (1.0 - ((c - d) / l).cosh() / (c / l).cosh())
        };
        (0..data.num_nodes())
            // the interpolation is linear, so only the corners are as accurate as that
            .map(|i| {
                (
                    data.coords().get(i, 0),
                    values(&data, names::DISPLACEMENT)[3 * i + 2],
                )
            })
            .map(|(x, v)| (v - exact(x)).abs() / (b - a))
            .fold(0.0, f64::max)
    };
    let (coarse, fine) = (error(16), error(32));
    eprintln!("error {coarse:.1e} and {fine:.1e}");
    assert!(coarse < 1e-2 && fine < 0.3 * coarse, "{coarse:e} {fine:e}");
}

/// A bar in plane strain that cannot contract, weakest at one end, until it has lost most of its
/// strength. With the gradient, force and energy do not depend on the mesh; without it all of
/// the strain ends up in one element, and the energy falls with its size.
#[test]
fn fracture_does_not_depend_on_the_mesh() {
    let run = |length: Option<f64>, n: usize| {
        let mut setup = Setup::new(Shape::Q8, REDUCED, [n, 1, 1], Strain::Small);
        setup.size = [1.0, 0.25, 1.0];
        setup.length = length;
        let (mut data, plugins, _) = setup.build();
        // no corners, at which Newton's method can stall
        let linear = [0.0, 1.0, 2.0, 5.0].map(|p| (250.0 + 200.0 * p, p));
        HARDENING.set_curve(&mut data, 0..n, &linear).unwrap();
        for e in 0..n {
            let x = (e as f64 + 0.5) / n as f64;
            let voids = GtnParameters {
                initial_porosity: 0.02 - 0.005 * x,
                nucleated_porosity: 0.0,
                ..POROUS
            };
            voids.apply(&mut data, e..e + 1).unwrap();
        }
        let curve = pull(&mut data, &plugins, 1.0, &|_, _| true, 100, 0.06);
        let largest = curve.iter().fold(0.0f64, |m, c| m.max(c[1]));
        let work: f64 = (curve.windows(2))
            .map(|w| 0.5 * (w[1][0] - w[0][0]) * (w[0][1] + w[1][1]))
            .sum();
        let last = curve.last().unwrap()[1];
        eprintln!(
            "{length:?}, {n} elements: work {work:.4}, force {last:.3} of {largest:.3}, {} increments",
            curve.len()
        );
        [work, last]
    };
    let change = |length: Option<f64>, n: usize| rel_err(&run(length, n), &run(length, 2 * n));
    let (coarse, fine) = (change(Some(0.2), 8), change(Some(0.2), 16));
    assert!(coarse < 1e-2 && fine < 0.35 * coarse, "{coarse:e} {fine:e}");
    // Without the gradient the path after the peak is not unique, and round-off decides which one
    // is found: the change is between 0.4 and 10, depending on the platform.
    let local = change(None, 8);
    assert!(local > 0.1, "{local:e}");
}

/// What it does not do is an error, not a wrong result.
#[test]
fn unsupported_combinations_are_refused() {
    let law = Gtn::small_strain(HARDENING).nonlocal();
    let solid = |shape| Solid::new(shape, law);
    assert!(solid(Shape::H8).reduced().is_err());
    assert!(solid(Shape::H8).incompatible().is_err());
    assert!(solid(Shape::Q4).mean_dilatation().is_err());
    assert!(elements::Shell::finite_strain(Gtn::finite_strain(HARDENING).nonlocal()).is_err());

    // no dof for the porosity
    let (coords, conn) = mesh_gen::box_mesh(Shape::Q4, [1, 1, 1], [1.0; 3]);
    let mut data = GlobalData::new(2, 2, coords).unwrap();
    let names = ["q4_gtn_nonlocal", "q4_gtn_nonlocal_commit"];
    data.add_block("solid", 4, &conn, &names).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(solid(Shape::Q4))).unwrap();
    assert!(plugins.setup(&mut data).is_err());

    let (mut data, ..) = Setup::new(Shape::Q4, |e| e, [1, 1, 1], Strain::Small).build();
    for l in [0.0, -1.0, f64::NAN] {
        assert!(implicit_gradient::set_length(&mut data, 0..1, l).is_err());
    }
}
