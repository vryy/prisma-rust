//! What the quartic triangle T15 is for, compared with T6 on meshes with the same nodes:
//! convergence up to near incompressibility, and collapse of a circular footing. The general
//! tests of the elements are in `solid_tests.rs` and `stress_state_tests.rs`.

use prisma::elements::{Shape, Solid, SolidPlugin};
use prisma::ldl::SparseLdl;
use prisma::materials::{LinearElastic, MohrCoulomb, MohrCoulombParameters};
use prisma::mesh_gen::box_mesh;
use prisma::newton::Criterion;
use prisma::statics::{Statics, StaticsOptions};
use prisma::*;
use std::f64::consts::PI;

/// Model of one block; `young` and `poisson` everywhere.
fn setup(
    element: Solid,
    (coords, conn): (Vec<f64>, Vec<u32>),
    [young, poisson]: [f64; 2],
) -> (GlobalData, PluginManager) {
    let mut data = GlobalData::new(2, 2, coords).unwrap();
    let mut kernels = vec![element.name().to_string()];
    kernels.extend(element.required_kernels());
    let names: Vec<&str> = kernels.iter().map(|s| s.as_str()).collect();
    data.add_block("b", element.shape().num_nodes(), &conn, &names)
        .unwrap();
    let mut plugins = PluginManager::new();
    plugins.add(SolidPlugin::from(element)).unwrap();
    plugins.setup(&mut data).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(young);
    data.field_mut("poisson_ratio").unwrap().fill(poisson);
    (data, plugins)
}

/// Direct solution, as the matrices here are symmetric and nearly singular.
fn direct(k: &CsrMatrix, _: &GlobalData, rhs: &[f64], x: &mut [f64]) -> Result<usize> {
    let mut k = k.clone();
    assert!(k.symmetrize() < 1e-9);
    SparseLdl::new(&k, 2)?.solve_refined(&k, rhs, x)?;
    Ok(0)
}

/// L2 errors of the displacement and its gradient on the unit square in plane strain with
/// `n` cells per side, for the exact solution `u = grad(exp(2 x) cos(2 y))`. It has no change
/// of volume and no body force, whatever Poisson's ratio is. Prescribed on the boundary.
fn errors(shape: Shape, n: usize, poisson: f64) -> [f64; 2] {
    let exact = |x: f64, y: f64| {
        let (e, (s, c)) = ((2.0 * x).exp(), (2.0 * y).sin_cos());
        let gradient = [[4.0 * e * c, -4.0 * e * s], [-4.0 * e * s, -4.0 * e * c]];
        ([2.0 * e * c, -2.0 * e * s], gradient)
    };
    let element = Solid::new(shape, LinearElastic);
    let mesh = box_mesh(shape, [n; 3], [1.0; 3]);
    let (mut data, plugins) = setup(element, mesh, [1.0, poisson]);
    let on_boundary = |x: &f64| *x < 1e-9 || *x > 1.0 - 1e-9;
    let bc: Vec<_> = (data.coords().data.chunks(2).enumerate())
        .filter(|(_, x)| x.iter().any(on_boundary))
        .flat_map(|(i, x)| {
            let u = exact(x[0], x[1]).0;
            [(2 * i, u[0]), (2 * i + 1, u[1])]
        })
        .collect();
    Statics::new(&mut data, &plugins, &bc)
        .linear_solver(&mut direct)
        .solve(&StaticsOptions::default())
        .unwrap();

    let (mut error, mut scale) = ([0.0; 2], [0.0; 2]);
    let u = &data.field(names::DISPLACEMENT).unwrap().data;
    for e in 0..data.num_elements() {
        let nodes: Vec<usize> = data.element_nodes(e).iter().map(|n| *n as usize).collect();
        let at = |v: &[f64], f: &[f64], i: usize| -> f64 {
            nodes.iter().zip(f).map(|(n, f)| v[2 * n + i] * f).sum()
        };
        let x = &data.coords().data;
        for (xi, w) in Shape::T15.quadrature() {
            let (f, df) = shape.eval(xi);
            let d = [0, 1].map(|k| df.iter().map(|d| d[k]).collect::<Vec<f64>>());
            let j = [0, 1].map(|i| [0, 1].map(|k| at(x, &d[k], i)));
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            let inverse = [[j[1][1], -j[0][1]], [-j[1][0], j[0][0]]].map(|r| r.map(|v| v / det));
            let (ue, he) = exact(at(x, &f, 0), at(x, &f, 1));
            for i in 0..2 {
                error[0] += w * det * (at(u, &f, i) - ue[i]).powi(2);
                scale[0] += w * det * ue[i].powi(2);
                for k in 0..2 {
                    let h: f64 = (0..2).map(|l| at(u, &d[l], i) * inverse[l][k]).sum();
                    error[1] += w * det * (h - he[i][k]).powi(2);
                    scale[1] += w * det * he[i][k].powi(2);
                }
            }
        }
    }
    [0, 1].map(|i| (error[i] / scale[i]).sqrt())
}

#[test]
fn convergence_up_to_near_incompressibility() {
    for (shape, meshes, order) in [(Shape::T6, [8, 16], 2.0), (Shape::T15, [4, 8], 4.0)] {
        let mut gradients = Vec::new();
        for poisson in [0.3, 0.4999, 0.499999] {
            let [coarse, fine] = meshes.map(|n| errors(shape, n, poisson));
            let orders = [0, 1].map(|i| (coarse[i] / fine[i]).log2());
            println!(
                "{shape:?} nu = {poisson}: {:.2e} {:.2e}, order {orders:.2?}",
                fine[0], fine[1]
            );
            gradients.push(fine[1]);
            assert!(orders[1] > order - 0.3, "{shape:?} {poisson}: {orders:?}");
        }
        // no locking: the same accuracy whatever Poisson's ratio is
        assert!(gradients[2] < 2.0 * gradients[0], "{shape:?} {gradients:?}");
    }
}

/// Mean pressure over `cu` at collapse of a smooth, rigid, circular footing of radius 1 on
/// undrained clay (Tresca), with `n` cells below the radius.
fn circular_footing(shape: Shape, n: usize) -> (f64, usize) {
    let (cu, settlement, steps) = (1.0, 0.05, 12);
    let element = Solid::new(shape, MohrCoulomb).axisymmetric().unwrap();
    // uniform to 2 radii, then wider cells to 6; T15 with half the cells has the same nodes
    let far = if shape == Shape::T15 { 4 } else { 8 };
    let place = |x: f64| match (x - 2.0 * n as f64) / far as f64 {
        t if t > 0.0 => 2.0 + 4.0 * (0.4 * t + 0.6 * t * t),
        _ => x / n as f64,
    };
    let cells = 2 * n + far;
    let (mut coords, conn) = box_mesh(shape, [cells; 3], [cells as f64; 3]);
    for x in coords.chunks_mut(2) {
        (x[0], x[1]) = (place(x[0]), -place(cells as f64 - x[1]));
    }
    let (mut data, plugins) = setup(element, (coords, conn), [1000.0, 0.49]);
    let clay = MohrCoulombParameters {
        cohesion: cu,
        friction_angle: 0.0,
        dilation_angle: 0.0,
    };
    let elements = 0..data.num_elements();
    clay.apply(&mut data, elements).unwrap();

    let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
    let (mut fixed, mut footing) = (Vec::new(), Vec::new());
    for (i, x) in data.coords().data.chunks(2).enumerate() {
        let base = near(x[1], -6.0);
        if near(x[0], 0.0) || near(x[0], 6.0) || base {
            fixed.push((2 * i, 0.0));
        }
        if base {
            fixed.push((2 * i + 1, 0.0));
        }
        if near(x[1], 0.0) && x[0] < 1.0 + 1e-9 {
            footing.push(2 * i + 1);
        }
    }
    let options = StaticsOptions {
        tol: 1e-7,
        max_iter: 30,
        criterion: Criterion::Residual,
        ..Default::default()
    };
    // an increment that does not converge is halved
    let (mut pressure, mut done, mut increment) = (0.0, 0.0, settlement / f64::from(steps));
    while done < settlement * (1.0 - 1e-9) {
        let start = data.field(names::DISPLACEMENT).unwrap().data.clone();
        let target = settlement.min(done + increment);
        let mut bc = fixed.clone();
        bc.extend(footing.iter().map(|&d| (d, -target)));
        let result = Statics::new(&mut data, &plugins, &bc)
            .linear_solver(&mut direct)
            .solve(&options);
        if let Err(e) = result {
            assert!(increment > 1e-3 * settlement, "{shape:?} {n}: {e}");
            data.field_mut(names::DISPLACEMENT).unwrap().data = start;
            increment *= 0.5;
            continue;
        }
        done = target;
        let r = cpu::assemble(&mut data, &plugins).unwrap().1;
        cpu::run_stage(&mut data, &plugins, COMMIT_STATE).unwrap();
        pressure = -footing.iter().map(|&d| r[d]).sum::<f64>() / PI / cu;
    }
    (pressure, data.num_dofs())
}

/// The exact solution is 5.69 cu (Cox, Eason and Hopkins 1961). Both shapes are above it and
/// approach it with the mesh, T15 from nearer on the same nodes. Neither locks.
#[test]
fn circular_footing_on_clay() {
    let error = |shape, n| {
        let time = std::time::Instant::now();
        let (q, dofs) = circular_footing(shape, n);
        println!(
            "{shape:?}, {n} cells, {dofs} dofs: {q:.3} cu, {:.4} of exact, {:.1} s",
            q / 5.69,
            time.elapsed().as_secs_f64()
        );
        (q / 5.69 - 1.0, dofs)
    };
    let finest = match std::env::var("FINE") {
        Ok(_) => 8, // takes minutes
        Err(_) => 4,
    };
    let mut last = [f64::INFINITY; 2];
    for n in [2, 4, 8].into_iter().filter(|n| *n <= finest) {
        let ((t6, a), (t15, b)) = (error(Shape::T6, 2 * n), error(Shape::T15, n));
        assert_eq!(a, b, "the nodes should be the same");
        assert!(0.0 < t15 && t15 < 0.8 * t6, "{t15} {t6}");
        assert!(t6 < 0.6 * last[0] && t15 < 0.6 * last[1], "{last:?}");
        last = [t6, t15];
    }
    assert!(last[1] < 0.035, "{last:?}");
}

#[test]
fn elements_without_t15_say_so() {
    use prisma::elements::{CahnHilliard, PoreWater};
    assert!(PoreWater::new(Shape::T15).is_err());
    assert!(CahnHilliard::new(Shape::T15).is_err());
}
