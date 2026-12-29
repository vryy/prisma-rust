use prisma::dynamics::DynamicsStepStats;
use prisma::model::Increments;
use prisma::{
    Dynamics, DynamicsMethod, DynamicsOptions, DynamicsStats, Result, StepProcedure, cpu, io,
    names, newton::NewtonOptions,
};

const DECK: &str = include_str!("../examples/decks/dynamics.inp");

#[test]
fn model_build_lumps_solid_mass_and_dynamics_advances_both_methods() {
    let model = io::abaqus::parse(DECK).unwrap();
    let step = model.step.as_ref().unwrap();
    assert_eq!(step.procedure, StepProcedure::DynamicImplicit);
    let increments = step.increments;
    let analysis = model.build().unwrap();
    let mass_x: f64 = analysis.mass.iter().step_by(3).sum();
    assert!((mass_x - 7850.0).abs() < 1e-9);
    for method in [DynamicsMethod::Implicit, DynamicsMethod::Explicit] {
        let analysis = io::abaqus::parse(DECK).unwrap().build().unwrap();
        let prisma::Analysis {
            mut data,
            plugins,
            prescribed,
            mass,
            ..
        } = analysis;
        let options = DynamicsOptions {
            method,
            increments,
            newton: NewtonOptions {
                tol: 1e-9,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut samples = Vec::new();
        let stats = Dynamics::new(&mut data, &plugins, &mass, &prescribed)
            .unwrap()
            .solve_with_step_stats(&options, |step, displacement, velocity| {
                samples.push((step, displacement.to_vec(), velocity.to_vec()));
                Ok(())
            })
            .unwrap();
        assert_eq!(stats.final_time, increments.period);
        assert!(stats.steps > 0);
        assert_eq!(samples.len(), stats.steps);
        assert_eq!(samples.last().unwrap().0.time, stats.final_time);
        assert!(samples.iter().enumerate().all(|(i, (step, u, v))| {
            step.step == i + 1
                && step.time.is_finite()
                && step.increment > 0.0
                && (method != DynamicsMethod::Explicit
                    || (step.newton_iterations == 0
                        && step.shortened == 0
                        && step.linear_iterations == 0))
                && u.iter().all(|x| x.is_finite())
                && v.iter().all(|x| x.is_finite())
        }));
        assert!(
            data.field(names::DISPLACEMENT)
                .unwrap()
                .data
                .iter()
                .all(|v| v.is_finite())
        );
        assert!(
            data.field("velocity")
                .unwrap()
                .data
                .iter()
                .any(|v| v.abs() > 0.0)
        );
        cpu::run_stage(&mut data, &plugins, prisma::Stage::PostProcess).unwrap();
    }
}

#[test]
fn dynamics_requires_density() {
    let mut model = io::abaqus::parse(DECK).unwrap();
    model.materials.get_mut("STEEL").unwrap().density = None;
    let prisma::Analysis {
        mut data,
        plugins,
        prescribed,
        mass,
        ..
    } = model.build().unwrap();
    let error = Dynamics::new(&mut data, &plugins, &mass, &prescribed)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("positive mass"));
}

#[test]
fn failed_implicit_attempts_cut_back_to_minimum_and_restore_state() {
    let model = io::abaqus::parse(DECK).unwrap();
    let increments = model.step.as_ref().unwrap().increments;
    let prisma::Analysis {
        mut data,
        plugins,
        prescribed,
        mass,
        ..
    } = model.build().unwrap();
    let displacement = data.field(names::DISPLACEMENT).unwrap().data.clone();
    let force = data.field(names::EXTERNAL_FORCE).unwrap().data.clone();
    let options = DynamicsOptions {
        method: DynamicsMethod::Implicit,
        increments,
        newton: NewtonOptions {
            max_iter: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = Dynamics::new(&mut data, &plugins, &mass, &prescribed)
        .unwrap()
        .solve(&options);
    let error = result.err().unwrap().to_string();
    assert!(error.contains("dt 1.000000e-6"), "{error}");
    assert_eq!(data.field(names::DISPLACEMENT).unwrap().data, displacement);
    assert_eq!(data.field(names::EXTERNAL_FORCE).unwrap().data, force);
}

#[test]
fn deck_writer_keeps_the_dynamic_procedure() {
    let explicit = DECK
        .replace("*DYNAMIC\n", "*DYNAMIC, EXPLICIT\n")
        .replace("0.0001, 0.001, 0.000001, 0.0002", ", 0.001");
    let limited = explicit.replace(", 0.001", ", 0.001, , 1e-5");
    for deck in [DECK, &explicit, &limited] {
        let model = io::abaqus::parse(deck).unwrap();
        let again = io::abaqus::parse(&io::abaqus::to_text(&model).unwrap()).unwrap();
        assert_eq!(again.step, model.step);
    }
}

/// Johnson-Cook gets the size of each step, not that of the first.
#[test]
fn rate_dependent_material_sees_the_step_size() {
    let deck = DECK.replace(
        "*DENSITY",
        "*PLASTIC, HARDENING=JOHNSON COOK\n1e3, 1e3, 0.5, 0., 0., 0.\n\
         *RATE DEPENDENT, TYPE=JOHNSON COOK\n0.1, 1.\n*DENSITY",
    );
    for method in [DynamicsMethod::Implicit, DynamicsMethod::Explicit] {
        let model = io::abaqus::parse(&deck).unwrap();
        let increments = model.step.as_ref().unwrap().increments;
        let mut analysis = model.build().unwrap();
        let options = DynamicsOptions {
            method,
            increments,
            newton: NewtonOptions {
                tol: 1e-7,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut last = 0.0;
        Dynamics::new(
            &mut analysis.data,
            &analysis.plugins,
            &analysis.mass,
            &analysis.prescribed,
        )
        .unwrap()
        .solve_with_step_stats(&options, |step, _, _| {
            last = step.increment;
            Ok(())
        })
        .unwrap();
        assert_ne!(last, increments.initial);
        assert_eq!(analysis.data.field("time_increment").unwrap().data, [last]);
    }
}

struct Run {
    stats: DynamicsStats,
    /// Each step with its displacement and velocity.
    steps: Vec<(DynamicsStepStats, Vec<f64>, Vec<f64>)>,
    acceleration: Vec<f64>,
}

/// Runs a deck with a relative tolerance of 1e-8, as the program does.
fn run(deck: &str, method: DynamicsMethod, increments: Increments) -> Result<Run> {
    let mut a = io::abaqus::parse(deck)?.build()?;
    let options = DynamicsOptions {
        method,
        increments,
        newton: NewtonOptions {
            tol: 1e-8,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut steps = Vec::new();
    let stats = Dynamics::new(&mut a.data, &a.plugins, &a.mass, &a.prescribed)?
        .solve_with_step_stats(&options, |s, u, v| {
            steps.push((s, u.to_vec(), v.to_vec()));
            Ok(())
        })?;
    Ok(Run {
        stats,
        steps,
        acceleration: a.data.field("acceleration")?.data.clone(),
    })
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn equal_steps(period: f64, n: usize) -> Increments {
    let dt = period / n as f64;
    Increments {
        initial: dt,
        period,
        min: 1e-3 * dt,
        max: dt,
    }
}

/// The unit cube, whose four free nodes move along x only: one degree of freedom with
/// `k = (lambda + 2 mu) A / L` and half of the mass.
fn oscillator() -> (String, f64, f64) {
    let deck = DECK
        .replace(
            "FIXED, ENCASTRE\n",
            "FIXED, ENCASTRE\n2, 2, 3\n3, 2, 3\n6, 2, 3\n7, 2, 3\n",
        )
        .replace("7, 2, 100.", "2, 1, 25.\n3, 1, 25.\n6, 1, 25.\n7, 1, 25.");
    let stiffness = 210e9 * 0.7 / (1.3 * 0.4);
    (deck, stiffness, (stiffness / (0.5 * 7850.0)).sqrt())
}

/// A load that grows as `F t / T`: `u = F / (k T) (t - sin(w t) / w)`.
#[test]
fn oscillator_follows_the_exact_solution() {
    let (deck, stiffness, omega) = oscillator();
    let period = 3.3 * std::f64::consts::TAU / omega;
    let rate = 100.0 / (stiffness * period);
    let error = |method, n| {
        let run = run(&deck, method, equal_steps(period, n)).unwrap();
        assert_eq!(run.stats.steps, n);
        let mut errors = (0.0f64, 0.0f64);
        for (step, u, v) in &run.steps {
            let t = step.time;
            let exact = rate * (t - (omega * t).sin() / omega);
            errors.0 = errors.0.max((u[3] - exact).abs() / (rate * period));
            let exact = rate * (1.0 - (omega * t).cos());
            errors.1 = errors.1.max((v[3] - exact).abs() / rate);
        }
        errors
    };
    for method in [DynamicsMethod::Implicit, DynamicsMethod::Explicit] {
        let (coarse, fine) = (error(method, 200), error(method, 400));
        println!("{method:?}: {coarse:?} {fine:?}");
        assert!(fine.0 < 5e-4 && fine.1 < 5e-3, "{method:?} {fine:?}");
        // second order in the step
        for ratio in [coarse.0 / fine.0, coarse.1 / fine.1] {
            assert!((3.5..4.5).contains(&ratio), "{method:?} {ratio}");
        }
    }
}

/// Ten times 0.1 is less than 1, and the rest is no step.
#[test]
fn round_off_in_the_time_makes_no_step() {
    for n in [3, 7, 10, 49] {
        for period in [1.0, 1e-3] {
            let run = run(DECK, DynamicsMethod::Implicit, equal_steps(period, n)).unwrap();
            assert_eq!((run.stats.steps, run.stats.rejected_steps), (n, 0));
            assert_eq!(run.stats.final_time, period);
            assert!(run.stats.smallest_step > 0.99 * period / n as f64);
        }
    }
    // the rest of 0.05 is shared by the last two steps
    let mut increments = equal_steps(1.0, 10);
    increments.period = 1.05;
    let run = run(DECK, DynamicsMethod::Implicit, increments).unwrap();
    assert_eq!(run.stats.steps, 11);
    assert!((run.stats.smallest_step - 0.075).abs() < 1e-9);
}

/// The tolerance is relative, so the units and the size of the load do not matter.
#[test]
fn implicit_steps_do_not_depend_on_the_size_of_the_load() {
    let increments = equal_steps(1e-3, 10);
    let result = |load: f64| {
        let deck = DECK.replace("7, 2, 100.", &format!("7, 2, {load:e}"));
        let run = run(&deck, DynamicsMethod::Implicit, increments).unwrap();
        assert_eq!((run.stats.steps, run.stats.rejected_steps), (10, 0));
        let u: Vec<f64> = run.steps[9].1.iter().map(|u| u / load).collect();
        (u, run.stats.newton_iterations)
    };
    let (reference, iterations) = result(1.0);
    for load in [1e-6, 1e3, 1e6, 1e9] {
        let (u, n) = result(load);
        assert_eq!(n, iterations, "load {load}");
        let error: Vec<f64> = u.iter().zip(&reference).map(|(a, b)| a - b).collect();
        assert!(largest(&error) < 1e-7 * largest(&reference), "load {load}");
    }
}

/// A support that moves steadily has a constant velocity and no acceleration.
#[test]
fn prescribed_motion_has_the_right_velocity() {
    let deck = DECK
        .replace(
            "FIXED, ENCASTRE\n",
            "FIXED, ENCASTRE\n2, 1, 1, 1e-6\n3, 1, 1, 1e-6\n6, 1, 1, 1e-6\n7, 1, 1, 1e-6\n",
        )
        .replace("*CLOAD\n7, 2, 100.\n", "");
    for method in [DynamicsMethod::Implicit, DynamicsMethod::Explicit] {
        let run = run(&deck, method, equal_steps(1e-3, 20)).unwrap();
        assert!(run.stats.steps >= 20);
        for (step, u, v) in &run.steps {
            for node in [1, 2, 5, 6] {
                assert!((u[3 * node] - 1e-3 * step.time).abs() < 1e-18);
                assert!((v[3 * node] - 1e-3).abs() < 1e-15, "{method:?}");
            }
        }
        assert_eq!(run.acceleration[3], 0.0);
    }
}

#[test]
fn loads_that_abaqus_applies_at_once_give_a_warning() {
    let warned = |deck: &str| {
        let warnings = io::abaqus::parse(deck).unwrap().build().unwrap().warnings;
        warnings.iter().any(|w| w.contains("AMPLITUDE=RAMP"))
    };
    assert!(warned(DECK));
    assert!(!warned(&DECK.replace("*DYNAMIC\n", "*STATIC\n")));
    assert!(!warned(&DECK.replace("*CLOAD\n7, 2, 100.\n", "")));
}

#[test]
fn dynamics_rejects_equations_between_degrees_of_freedom() {
    let mut model = io::abaqus::parse(DECK).unwrap();
    model.ties = vec![((5, 0), (6, 0))];
    let error = model.build().err().unwrap().to_string();
    assert!(error.contains("*EQUATION"), "{error}");
}
