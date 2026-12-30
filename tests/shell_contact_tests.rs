//! Contact of a thin shell with itself.

use prisma::arc_length::ArcLengthOptions;
use prisma::contact::shell::ShellSelfContact;
use prisma::elements::{KirchhoffLove, KirchhoffLovePlugin};
use prisma::materials::StVenantKirchhoff;
use prisma::nurbs::{NurbsMesh, Patch};
use prisma::sparsity::CsrMatrix;
use prisma::statics::{Interaction, LoadPath};
use prisma::*;
use std::f64::consts::PI;

const T: f64 = 0.1;

/// Flat strip in the plane z = 0, along x.
fn strip(length: f64, width: f64, n: [usize; 2]) -> NurbsMesh {
    let corner = |i: usize, j: usize| [i as f64 * length, j as f64 * width, 0.0, 1.0];
    Patch::new([1, 1], corner).refine(3, n).unwrap()
}

/// Displacement that folds the strip around its middle line, with this distance of the legs.
fn fold(mesh: &NurbsMesh, length: f64, gap: f64) -> Vec<f64> {
    let (radius, half) = (0.5 * gap, 0.25 * PI * gap);
    let place = |x: f64| {
        let s = x - 0.5 * length;
        if s.abs() <= half {
            let a = s / radius;
            [radius * a.cos(), radius * a.sin()]
        } else {
            [half - s.abs(), radius * s.signum()]
        }
    };
    let coords = &mesh.coords;
    let moved = coords.chunks(3).flat_map(|x| {
        let [a, z] = place(x[0]);
        [a - x[0], 0.0, z]
    });
    moved.collect()
}

/// Pseudo-random numbers from -1 to 1.
fn noise(n: usize) -> Vec<f64> {
    let mut seed = 1u64;
    let next = |_| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as f64 / (1u64 << 30) as f64 - 1.0
    };
    (0..n).map(next).collect()
}

/// Forces are the derivative of the energy and `K` that of the forces, also for uneven
/// surfaces and with images.
#[test]
fn derivatives() {
    let mesh = strip(2.0, 0.6, [20, 6]);
    for (images, plate) in [(false, false), (true, false), (false, true)] {
        let contact = ShellSelfContact::new(&mesh, T, 100.0).unwrap();
        // with images: legs that lean on the plane z = 0 from one side
        let mut contact = if images { contact.mirrored(2) } else { contact };
        let mut u = match images {
            false => fold(&mesh, 2.0, 0.8 * T),
            true => {
                let mut u = vec![0.0; mesh.coords.len()];
                for (u, x) in u.chunks_mut(3).zip(mesh.coords.chunks(3)) {
                    u[2] = 0.5 - 0.46 * (0.5 * PI * x[0]).sin();
                }
                u
            }
        };
        if images {
            // the undeformed strip must be away from the plane, or it is its own neighbour
            let mut raised = mesh.clone();
            raised.coords.chunks_mut(3).for_each(|x| x[2] += 0.5);
            u.chunks_mut(3).for_each(|u| u[2] -= 0.5);
            contact = ShellSelfContact::new(&raised, T, 100.0)
                .unwrap()
                .mirrored(2);
        }
        if plate {
            // the end of one leg holds a plate, on which that of the other stands
            contact.evaluate(&u).unwrap();
            let without = contact.contacts();
            contact = contact.plate(3 * mesh.node(0, 0), true);
            contact.evaluate(&u).unwrap();
            assert!(contact.contacts() > without);
        }
        for (u, r) in u.iter_mut().zip(noise(mesh.coords.len())) {
            *u += 0.02 * T * r;
        }
        let at = contact.evaluate(&u).unwrap();
        assert!(contact.contacts() > 50, "{}", contact.contacts());
        let direction = noise(2 * u.len())[u.len()..].to_vec();
        let h = 1e-7;
        let mut moved = |h: f64| {
            let u: Vec<f64> = u.iter().zip(&direction).map(|(u, d)| u + h * d).collect();
            let r = contact.evaluate(&u).unwrap().r;
            (contact.energy(), r)
        };
        let ((e0, r0), (e1, r1)) = (moved(-h), moved(h));
        let work: f64 = at.r.iter().zip(&direction).map(|(r, d)| r * d).sum();
        assert!(((e1 - e0) / (2.0 * h) - work).abs() < 1e-5 * work.abs());
        let mut kd = vec![0.0; u.len()];
        for &(i, j, v) in &at.k {
            kd[i as usize] += v * direction[j as usize];
        }
        let size = kd.iter().map(|k| k * k).sum::<f64>().sqrt();
        let error = (0..u.len())
            .map(|i| ((r1[i] - r0[i]) / (2.0 * h) - kd[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            error < 1e-3 * size,
            "images {images}, plate {plate}: {error} of {size}"
        );
    }
}

/// Parallel legs push each other apart with the pressure of the overlap, and the forces are
/// in balance.
#[test]
fn pressure_of_a_flat_fold() {
    let (length, width) = (2.0, 0.6);
    let mesh = strip(length, width, [40, 6]);
    let mut contact = ShellSelfContact::new(&mesh, T, 100.0).unwrap();
    // no contact without overlap
    contact.evaluate(&fold(&mesh, length, 1.2 * T)).unwrap();
    assert_eq!(contact.contacts(), 0);
    let gap = 0.8 * T;
    let r = contact.evaluate(&fold(&mesh, length, gap)).unwrap().r;
    let upper: f64 = (r.chunks(3).zip(mesh.coords.chunks(3)))
        .filter(|(_, x)| x[0] > 0.5 * length)
        .map(|(r, _)| -r[2])
        .sum();
    // from where the distance in the undeformed strip is three times the thickness, up to a
    // point of the grid
    let area = width * (0.5 * length - 1.5 * T);
    let exact = 100.0 * (T - gap) * area;
    assert!((upper / exact - 1.0).abs() < 0.03, "{upper} for {exact}");
    for c in 0..3 {
        let sum: f64 = r.iter().skip(c).step_by(3).sum();
        assert!(sum.abs() < 1e-9 * exact, "{c}: {sum}");
    }
    // more than half of the thickness is an error, not a contact on the wrong side
    assert!(contact.evaluate(&fold(&mesh, length, 0.4 * T)).is_err());
}

/// A flat shell and one that is only bent do not touch themselves.
#[test]
fn neighbours_do_not_touch() {
    let mesh = strip(2.0, 0.6, [20, 6]);
    let mut contact = ShellSelfContact::new(&mesh, T, 100.0).unwrap();
    contact.evaluate(&vec![0.0; mesh.coords.len()]).unwrap();
    assert_eq!(contact.contacts(), 0);
}

/// New entries of a matrix, twice in the same place.
#[test]
fn entries_beyond_the_pattern() {
    let pattern = sparsity::CsrPattern {
        nrows: 3,
        row_ptr: vec![0, 1, 2, 3],
        col_idx: vec![0, 1, 2],
    };
    let mut k = CsrMatrix {
        pattern,
        values: vec![1.0, 2.0, 3.0],
    };
    k.add_entries(&[(0, 2, 5.0), (2, 0, 5.0), (0, 2, 1.0), (1, 1, 1.0)]);
    assert_eq!(k.pattern.nnz(), 5);
    assert_eq!([k.get(0, 0), k.get(0, 2), k.get(2, 0)], [1.0, 6.0, 5.0]);
    assert_eq!([k.get(1, 1), k.get(2, 2), k.get(0, 1)], [3.0, 3.0, 0.0]);
}

/// A strip above a plane of symmetry, clamped at both ends, is pushed down in the middle until
/// it lies on its own image. The contact and the ends carry the load together.
#[test]
fn beam_on_its_image() {
    let (length, width, height) = (2.0, 0.2, 0.16);
    let mut mesh = strip(length, width, [16, 1]);
    mesh.coords.chunks_mut(3).for_each(|x| x[2] = height);
    let shell = KirchhoffLove::finite_strain(3, StVenantKirchhoff::Material).unwrap();
    let mut plugins = PluginManager::new();
    plugins
        .add(KirchhoffLovePlugin::from(shell.clone()))
        .unwrap();
    let mut data = GlobalData::new(3, 3, mesh.coords.clone()).unwrap();
    let elems = shell.add_block(&mut data, "strip", &mesh).unwrap();
    plugins.setup(&mut data).unwrap();
    shell.init_block(&mut data, elems, &mesh).unwrap();
    data.field_mut("youngs_modulus").unwrap().fill(1e4);
    data.field_mut("poisson_ratio").unwrap().fill(0.0);
    data.field_mut("thickness").unwrap().fill(T);
    let [nu, nv] = mesh.size();
    let load = 3.0;
    let mut bc = Vec::new();
    for j in 0..nv {
        for i in [0, 1, nu - 2, nu - 1] {
            bc.extend((0..3).map(|c| (3 * mesh.node(i, j) + c, 0.0)));
        }
        for i in 6..nu - 6 {
            let down = 3 * mesh.node(i, j) + 2;
            data.field_mut(names::EXTERNAL_FORCE).unwrap().data[down] =
                -load / (nv * (nu - 12)) as f64;
        }
    }
    let run = |data: &mut GlobalData, contact: Option<&mut ShellSelfContact>| {
        let mut path = LoadPath::new(data, &plugins, &bc).unwrap();
        if let Some(contact) = contact {
            path = path.interaction(contact);
        }
        let opts = ArcLengthOptions {
            first_load: 0.02,
            max_step: 2.0,
            tol: 1e-7,
            ..Default::default()
        };
        while path.load() < 1.0 {
            path.step(&opts).unwrap();
        }
        let held: f64 = bc
            .iter()
            .filter(|b| b.0 % 3 == 2)
            .map(|b| path.reactions()[b.0])
            .sum();
        let total = path.load() * load;
        let lowest = (0..=40).fold(f64::MAX, |m: f64, i| {
            let u = &path.data().field(names::DISPLACEMENT).unwrap().data;
            let [_, _, z]: [f64; 3] = mesh.eval(u, i as f64 / 40.0, 0.5);
            m.min(height + z)
        });
        (held, total, lowest)
    };
    let (held, total, lowest) = run(&mut data.clone(), None);
    assert!(
        lowest < 0.0 && (held / total - 1.0).abs() < 1e-5,
        "{lowest} {held} {total}"
    );
    // the overlap of the faces of strip and image is that of the pressure
    let mut contact = ShellSelfContact::new(&mesh, T, 1e4).unwrap().mirrored(2);
    let (held, total, lowest) = run(&mut data, Some(&mut contact));
    assert!(contact.contacts() > 0);
    assert!(lowest > 0.4 * T && lowest < 0.5 * T, "{lowest}");
    // twice, because the image pushes with the points of both faces
    let pushed = 2.0 * contact.force();
    assert!(
        ((held + pushed) / total - 1.0).abs() < 0.02,
        "{held} + {pushed}, {total}"
    );
}
