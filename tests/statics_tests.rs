//! `statics`: Newton's method with line search for the equilibrium of solids.

use prisma::elements::Hex8Plugin;
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{LinearElastic, NeoHookean};
use prisma::statics::{LineSearch, Statics, StaticsOptions, StaticsStats};
use prisma::*;

const LEN: f64 = 10.0;
const YOUNG: f64 = 1200.0;

struct Beam {
    data: GlobalData,
    plugins: PluginManager,
    /// Dofs at x = 0 and nodes at x = LEN.
    clamp: Vec<(usize, f64)>,
    tip: Vec<usize>,
}

/// Cantilever 10 x 1 x 1 of 20 x 2 x 2 elements.
fn beam(plugin: Hex8Plugin) -> Beam {
    let (coords, conn) = mesh_gen::box_hex8(20, 2, 2, LEN, 1.0, 1.0);
    let mut data = GlobalData::new(3, 3, coords).unwrap();
    let name = plugin.name().to_string();
    data.add_block("beam", 8, &conn, &[&name]).unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(plugin).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(YOUNG);
    data.field_mut("poisson_ratio").unwrap().fill(0.3);
    let at = |x: f64| -> Vec<usize> {
        (0..data.num_nodes())
            .filter(|&n| (data.coords().get(n, 0) - x).abs() < 1e-9)
            .collect()
    };
    let clamp = at(0.0)
        .into_iter()
        .flat_map(|n| [0, 1, 2].map(|c| (3 * n + c, 0.0)));
    Beam {
        clamp: clamp.collect(),
        tip: at(LEN),
        data,
        plugins,
    }
}
fn finite_strain() -> Beam {
    beam(Hex8Plugin::with_kinematics(TotalLagrangian, NeoHookean::Material).unwrap())
}

impl Beam {
    /// Dead load at the tip, as `P L^2 / (E I)`.
    fn load(&mut self, k: f64) {
        let p = k * YOUNG / 12.0 / (LEN * LEN) / self.tip.len() as f64;
        let f = self.data.field_mut(names::EXTERNAL_FORCE).unwrap();
        self.tip.iter().for_each(|&n| f.set(n, 2, -p));
    }
    fn solve(&mut self, line_search: LineSearch) -> Result<StaticsStats> {
        let opts = StaticsOptions {
            line_search,
            ..Default::default()
        };
        Statics::new(&mut self.data, &self.plugins, &self.clamp).solve(&opts)
    }
    fn u(&self) -> &[f64] {
        &self.data.field(names::DISPLACEMENT).unwrap().data
    }
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(x.abs()))
}
fn difference(a: &[f64], b: &[f64]) -> f64 {
    let d: Vec<f64> = a.iter().zip(b).map(|(a, b)| a - b).collect();
    max_abs(&d) / max_abs(b)
}

/// The tip goes down by 0.8 L. Full Newton steps need many load increments for
/// this; with line search one is enough, and gives the same state.
#[test]
fn large_bending_in_one_increment() {
    let mut reference = finite_strain();
    for i in 1..=40 {
        reference.load(0.25 * i as f64);
        let stats = reference.solve(LineSearch::Never).unwrap();
        assert!(!stats.line_search && stats.newton.backtracks == 0);
    }
    assert!(max_abs(reference.u()) > 7.5);

    let mut full_steps = finite_strain();
    full_steps.load(10.0);
    assert!(full_steps.solve(LineSearch::Never).is_err());
    assert_eq!(max_abs(full_steps.u()), 0.0, "the start is restored");

    for line_search in [LineSearch::Always, LineSearch::WhenNeeded] {
        let mut b = finite_strain();
        b.load(10.0);
        let stats = b.solve(line_search).unwrap();
        eprintln!("{line_search:?}: {} iterations", stats.newton.iterations);
        assert!(stats.line_search && stats.newton.backtracks > 0);
        assert_eq!(stats.discarded > 0, line_search == LineSearch::WhenNeeded);
        assert!(stats.newton.iterations <= 30);
        let e = difference(b.u(), reference.u());
        assert!(e < 1e-7, "{line_search:?}: {e:e}");
    }
}

#[test]
fn large_bending_on_the_gpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    let mut host = finite_strain();
    host.load(10.0);
    host.solve(LineSearch::WhenNeeded).unwrap();
    for (precision, tol, max_error) in [(Precision::F32, 1e-4, 1e-3), (Precision::F64, 1e-8, 1e-7)]
    {
        if precision == Precision::F64 && !ctx.supports_f64() {
            continue;
        }
        let mut b = finite_strain();
        let asm = GpuAssembler::with_precision(&ctx, &b.data, &b.plugins, precision).unwrap();
        b.load(10.0);
        let opts = StaticsOptions {
            tol,
            ..Default::default()
        };
        let mut solves = 0;
        let mut linear = |k: &CsrMatrix, _: &GlobalData, rhs: &[f64], du: &mut [f64]| {
            solves += 1;
            Ok(solver::pcg(k, rhs, du, 1e-10, 5000)?.iterations)
        };
        let stats = Statics::new(&mut b.data, &b.plugins, &b.clamp)
            .gpu(Some(&asm))
            .linear_solver(&mut linear)
            .solve(&opts)
            .unwrap();
        assert!(stats.line_search && solves >= stats.newton.iterations);
        let e = difference(b.u(), host.u());
        eprintln!(
            "{precision:?}: {} iterations, {e:.1e}",
            stats.newton.iterations
        );
        assert!(e < max_error, "{precision:?}: {e:e}");
    }
}

/// Full steps are kept where they work, so nothing changes for easy problems.
#[test]
fn linear_problem_needs_no_line_search() {
    let mut b = beam(Hex8Plugin::new(LinearElastic));
    b.load(0.1);
    let (mut k, r) = cpu::assemble(&mut b.data, &b.plugins).unwrap();
    let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
    solver::apply_dirichlet(&mut k, &mut rhs, &b.clamp);
    let mut exact = vec![0.0; rhs.len()];
    solver::pcg(&k, &rhs, &mut exact, 1e-12, 5000).unwrap();
    for line_search in [LineSearch::WhenNeeded, LineSearch::Always] {
        b.data.field_mut(names::DISPLACEMENT).unwrap().fill(0.0);
        let stats = b.solve(line_search).unwrap();
        assert_eq!((stats.newton.iterations, stats.discarded), (2, 0));
        assert_eq!(stats.newton.steps, [1.0, 1.0]);
        assert!(difference(b.u(), &exact) < 1e-8);
    }
}

/// Prescribed displacements: stretched by 10 %, in one increment and in five.
#[test]
fn prescribed_displacement() {
    let run = |increments: usize| {
        let mut b = finite_strain();
        for i in 1..=increments {
            let pull = 0.1 * LEN * i as f64 / increments as f64;
            let mut bc = b.clamp.clone();
            bc.extend(b.tip.iter().map(|&n| (3 * n, pull)));
            let stats = Statics::new(&mut b.data, &b.plugins, &bc)
                .solve(&StaticsOptions::default())
                .unwrap();
            let n = &stats.newton;
            assert_eq!(n.steps.len(), n.iterations);
            assert_eq!(n.residuals.len(), n.iterations + 1);
            for &(d, v) in &bc {
                assert_eq!(b.u()[d], v);
            }
        }
        b.u().to_vec()
    };
    assert!(difference(&run(1), &run(5)) < 1e-7);
}
