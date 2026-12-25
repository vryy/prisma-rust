use prisma::{
    Dynamics, DynamicsMethod, DynamicsOptions, StepProcedure, cpu, io, names, newton::NewtonOptions,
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
            .solve_with(&options, |time, displacement, velocity| {
                samples.push((time, displacement.to_vec(), velocity.to_vec()));
                Ok(())
            })
            .unwrap();
        assert_eq!(stats.final_time, increments.period);
        assert!(stats.steps > 0);
        assert_eq!(samples.len(), stats.steps);
        assert_eq!(samples.last().unwrap().0, stats.final_time);
        assert!(samples.iter().all(|(time, u, v)| {
            time.is_finite() && u.iter().all(|x| x.is_finite()) && v.iter().all(|x| x.is_finite())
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
