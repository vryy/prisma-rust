use prisma::dynamics::DynamicsStepStats;
use prisma::model::Increments;
use prisma::{
    Dynamics, DynamicsMethod, DynamicsOptions, DynamicsStats, LoadHistory, Newmark, Result,
    StepProcedure, cpu, io, names, newton::NewtonOptions,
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
    run_from(deck, method, increments, Newmark::default(), |_| ())
}

/// As [`run`], from the state that `start` sets.
fn run_from(
    deck: &str,
    method: DynamicsMethod,
    increments: Increments,
    newmark: Newmark,
    start: impl FnOnce(&mut prisma::GlobalData),
) -> Result<Run> {
    let mut a = io::abaqus::parse(deck)?.build()?;
    Dynamics::register_fields(&mut a.data)?;
    start(&mut a.data);
    let options = DynamicsOptions {
        method,
        increments,
        newmark,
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
    assert!(!warned(&with_amplitude("RAMP")));
    assert!(!warned(&with_amplitude("STEP")));
}

fn with_amplitude(value: &str) -> String {
    let step = DECK.lines().find(|l| l.starts_with("*STEP")).unwrap();
    DECK.replace(step, &format!("{step}, AMPLITUDE={value}"))
}

#[test]
fn amplitude_of_the_step_is_kept_and_checked() {
    let parse = |deck: &str| io::abaqus::parse(deck).unwrap();
    for (value, history) in [("RAMP", LoadHistory::Ramp), ("STEP", LoadHistory::Step)] {
        let model = parse(&with_amplitude(value));
        assert_eq!(model.step.as_ref().unwrap().load_history, Some(history));
        let again = parse(&io::abaqus::to_text(&model).unwrap());
        assert_eq!(again.step, model.step);
    }
    assert_eq!(parse(DECK).step.unwrap().load_history, None);
    assert!(io::abaqus::parse(&with_amplitude("A")).is_err());

    let error = |deck: &str| parse(deck).build().err().unwrap().to_string();
    let at_once = with_amplitude("STEP");
    assert!(error(&at_once.replace("*DYNAMIC\n", "*STATIC\n")).contains("only for *DYNAMIC"));
    let mut moved = parse(&at_once);
    moved.constraints.push((6, 0, 1e-3));
    let e = moved.build().err().unwrap().to_string();
    assert!(e.contains("cannot act at once"), "{e}");
}

#[test]
fn dynamics_rejects_equations_between_degrees_of_freedom() {
    let mut model = io::abaqus::parse(DECK).unwrap();
    model.ties = vec![((5, 0), (6, 0))];
    let error = model.build().err().unwrap().to_string();
    assert!(error.contains("*EQUATION"), "{error}");
}

/// Every step is that of Newmark's formulas for one degree of freedom.
#[test]
fn newmark_parameters_give_the_steps_of_the_formulas() {
    let (deck, stiffness, omega) = oscillator();
    let period = 3.0 * std::f64::consts::TAU / omega;
    let n = 60;
    let dt = period / n as f64;
    let last = |newmark: Newmark| {
        let Newmark { beta, gamma } = newmark;
        let start = |data: &mut prisma::GlobalData| {
            for node in [1, 2, 5, 6] {
                data.field_mut("velocity").unwrap().data[3 * node] = 1e-3;
            }
        };
        let increments = equal_steps(period, n);
        let run = run_from(&deck, DynamicsMethod::Implicit, increments, newmark, start).unwrap();
        let mass = stiffness / (omega * omega);
        let (mut u, mut v, mut a) = (0.0, 1e-3, 0.0);
        for (i, (_, fe_u, fe_v)) in run.steps.iter().enumerate() {
            let load = 100.0 * (i + 1) as f64 / n as f64;
            let predictor = u + dt * v + dt * dt * (0.5 - beta) * a;
            let next = (load - stiffness * predictor) / (mass + beta * dt * dt * stiffness);
            u = predictor + beta * dt * dt * next;
            v += dt * ((1.0 - gamma) * a + gamma * next);
            a = next;
            assert!((fe_u[3] - u).abs() < 1e-7 * 1e-3 / omega, "{newmark:?}");
            assert!((fe_v[3] - v).abs() < 1e-7 * 1e-3, "{newmark:?}");
        }
        v
    };
    let average = last(Newmark::default());
    let linear = last(Newmark {
        beta: 1.0 / 6.0,
        gamma: 0.5,
    });
    let damped = last(Newmark::damped(0.8));
    // three full swings: only damping takes from the velocity at the start
    assert!(average > 0.98e-3 && linear > 0.98e-3, "{average} {linear}");
    assert!(damped < 0.5e-3, "{damped}");
}

#[test]
fn newmark_parameters_are_checked() {
    let check = |beta, gamma| Newmark { beta, gamma }.check();
    assert_eq!(Newmark::default(), Newmark::damped(0.5));
    assert_eq!(Newmark::default().beta, 0.25);
    assert!(Newmark::default().is_unconditionally_stable());
    assert!(Newmark::damped(0.9).is_unconditionally_stable());
    let linear = Newmark {
        beta: 1.0 / 6.0,
        gamma: 0.5,
    };
    assert!(linear.check().is_ok() && !linear.is_unconditionally_stable());
    for (beta, gamma, message) in [
        (0.0, 0.5, "explicit"),
        (f64::NAN, 0.5, "beta"),
        (0.25, 0.4, "oscillations grow"),
        (0.25, f64::NAN, "gamma"),
    ] {
        let error = check(beta, gamma).err().unwrap().to_string();
        assert!(error.contains(message), "{error}");
    }
    // also by the solver
    let newmark = Newmark {
        beta: 0.25,
        gamma: 0.4,
    };
    let steps = equal_steps(1e-3, 10);
    assert!(run_from(DECK, DynamicsMethod::Implicit, steps, newmark, |_| ()).is_err());
}

/// Released from a stretched state without load, it swings as `u cos(w t)`: the acceleration
/// at the start has to come from the stretch.
#[test]
fn initial_acceleration_is_in_equilibrium() {
    let (deck, _, omega) = oscillator();
    let deck = deck.replace("1, 25.", "1, 0.");
    let period = 2.2 * std::f64::consts::TAU / omega;
    for method in [DynamicsMethod::Implicit, DynamicsMethod::Explicit] {
        let start = |data: &mut prisma::GlobalData| {
            for node in [1, 2, 5, 6] {
                data.field_mut(names::DISPLACEMENT).unwrap().data[3 * node] = 1e-4;
            }
        };
        let steps = equal_steps(period, 400);
        let run = run_from(&deck, method, steps, Newmark::default(), start).unwrap();
        for (step, u, _) in &run.steps {
            let exact = 1e-4 * (omega * step.time).cos();
            assert!(
                (u[3] - exact).abs() < 2e-3 * 1e-4,
                "{method:?} {}",
                step.time
            );
        }
    }
}

/// On this slender mesh the round-off of f32 in the internal force is above the tolerance.
/// It must not make the solver cut the steps.
#[test]
fn round_off_in_f32_rejects_no_steps() {
    use prisma::elements::{Shape, Solid, SolidPlugin};
    use prisma::gpu::{GpuAssembler, GpuContext, Precision};
    let ctx = match GpuContext::new() {
        Ok(ctx) => ctx,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    let (coords, conn) = prisma::mesh_gen::box_mesh(Shape::Q4, [40, 4, 0], [10.0, 1.0, 0.0]);
    let mut data = prisma::GlobalData::new(2, 2, coords).unwrap();
    let solid = Solid::new(Shape::Q4, prisma::materials::LinearElastic);
    let name = prisma::ElementKernel::name(&solid).to_string();
    data.add_block("beam", 4, &conn, &[&name]).unwrap();
    let mut plugins = prisma::PluginManager::new();
    plugins.add(SolidPlugin::from(solid)).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(210e9);
    data.field_mut("poisson_ratio").unwrap().fill(0.3);
    data.field_mut("thickness").unwrap().fill(1.0);
    Dynamics::register_fields(&mut data).unwrap();

    let mut mass = vec![0.0; data.num_dofs()];
    for e in 0..data.num_elements() {
        let nodes: Vec<usize> = (data.element_nodes(e).iter())
            .map(|&n| n as usize)
            .collect();
        let x: Vec<[f64; 3]> = (nodes.iter())
            .map(|&n| [data.coords().get(n, 0), data.coords().get(n, 1), 0.0])
            .collect();
        let weights = Shape::Q4.lumped_mass_weights(&x, false).unwrap();
        for (n, w) in nodes.into_iter().zip(weights) {
            mass[2 * n] += 7850.0 * w;
            mass[2 * n + 1] += 7850.0 * w;
        }
    }
    assert!((mass.iter().sum::<f64>() - 2.0 * 7850.0 * 10.0).abs() < 1e-6);
    let force: Vec<f64> = (mass.iter().enumerate())
        .map(|(i, m)| if i % 2 == 1 { -9.81 * m } else { 0.0 })
        .collect();
    data.field_mut(names::EXTERNAL_FORCE).unwrap().data = force;
    let clamp: Vec<(usize, f64)> = (0..data.num_nodes())
        .filter(|&n| data.coords().get(n, 0) < 1e-9)
        .flat_map(|n| [(2 * n, 0.0), (2 * n + 1, 0.0)])
        .collect();

    let solve = |gpu: Option<&GpuAssembler>, tol: f64| {
        let mut data = data.clone();
        let options = DynamicsOptions {
            increments: equal_steps(0.2284, 200),
            newton: NewtonOptions {
                tol,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut dynamics = Dynamics::new(&mut data, &plugins, &mass, &clamp).unwrap();
        if let Some(gpu) = gpu {
            dynamics = dynamics.gpu(gpu);
        }
        let stats = dynamics.solve(&options).unwrap();
        assert_eq!((stats.steps, stats.rejected_steps), (200, 0));
        data.field(names::DISPLACEMENT).unwrap().data.clone()
    };
    let cpu = solve(None, 1e-8);
    let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, Precision::F32).unwrap();
    let gpu = solve(Some(&asm), 1e-4);
    let error: Vec<f64> = cpu.iter().zip(&gpu).map(|(a, b)| a - b).collect();
    assert!(
        largest(&error) < 5e-3 * largest(&cpu),
        "{:e}",
        largest(&error) / largest(&cpu)
    );
}

/// The stress that a monitor gets belongs to the displacement of the same step.
#[test]
fn results_of_each_step_are_up_to_date() {
    use prisma::gpu::{GpuAssembler, GpuContext, Precision};
    let ctx = match GpuContext::new() {
        Ok(ctx) => ctx,
        Err(e) => return eprintln!("skipping GPU test: {e}"),
    };
    let mut model = io::abaqus::parse(DECK).unwrap().build().unwrap();
    Dynamics::register_fields(&mut model.data).unwrap();
    let asm =
        GpuAssembler::with_precision(&ctx, &model.data, &model.plugins, Precision::F32).unwrap();
    for method in [DynamicsMethod::Implicit, DynamicsMethod::Explicit] {
        for gpu in [None, Some(&asm)] {
            let mut data = model.data.clone();
            let mut dynamics =
                Dynamics::new(&mut data, &model.plugins, &model.mass, &model.prescribed).unwrap();
            if let Some(gpu) = gpu {
                dynamics = dynamics.gpu(gpu);
            }
            let options = DynamicsOptions {
                method,
                increments: equal_steps(1e-3, 10),
                newton: NewtonOptions {
                    tol: 1e-4,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut last = 0.0;
            dynamics
                .solve_with_state(&options, |state| {
                    let time = state.stats.time;
                    assert!(state.results(&["no such field"]).is_err());
                    let data = state.results(&["stress", "von_mises"])?;
                    assert_eq!(data.field("time")?.data, [time]);
                    let load: f64 = data.field(names::EXTERNAL_FORCE)?.data.iter().sum();
                    assert!((load - 100.0 * time / 1e-3).abs() < 1e-9);
                    // the same from scratch
                    let mut check = data.clone();
                    cpu::assemble(&mut check, &model.plugins)?;
                    cpu::run_stage(&mut check, &model.plugins, prisma::Stage::PostProcess)?;
                    for name in ["stress", "von_mises"] {
                        let (a, b) = (&data.field(name)?.data, &check.field(name)?.data);
                        let error: Vec<f64> = a.iter().zip(b).map(|(a, b)| a - b).collect();
                        assert!(largest(&error) <= 1e-4 * largest(b), "{method:?} {name}");
                        last = largest(a);
                    }
                    Ok(())
                })
                .unwrap();
            assert!(last > 0.0);
        }
    }
}

/// A load that acts at once: `u = F / k (1 - cos(w t))`, and `a = F / m` at the start.
#[test]
fn sudden_load_swings_to_twice_the_static_displacement() {
    let (deck, stiffness, omega) = oscillator();
    let period = 2.2 * std::f64::consts::TAU / omega;
    for method in [DynamicsMethod::Implicit, DynamicsMethod::Explicit] {
        let mut a = io::abaqus::parse(&deck).unwrap().build().unwrap();
        let options = DynamicsOptions {
            method,
            increments: equal_steps(period, 400),
            load: LoadHistory::Step,
            newton: NewtonOptions {
                tol: 1e-8,
                ..Default::default()
            },
            ..Default::default()
        };
        let u = 100.0 / stiffness;
        let mut most = 0.0f64;
        Dynamics::new(&mut a.data, &a.plugins, &a.mass, &a.prescribed)
            .unwrap()
            .solve_with_state(&options, |state| {
                let data = state.data();
                let load: f64 = data.field(names::EXTERNAL_FORCE)?.data.iter().sum();
                assert!((load - 100.0).abs() < 1e-12);
                let fe = data.field(names::DISPLACEMENT)?.data[3];
                let exact = u * (1.0 - (omega * state.stats.time).cos());
                assert!((fe - exact).abs() < 2e-3 * u, "{method:?} {fe} {exact}");
                most = most.max(fe);
                Ok(())
            })
            .unwrap();
        assert!((most / u - 2.0).abs() < 1e-3, "{method:?} {most}");
    }
}
