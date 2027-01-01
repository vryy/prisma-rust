//! Pore water pressure: consolidation, undrained and drained soil.
#![allow(clippy::needless_range_loop)]

use prisma::elements::pore_water::{begin_step, idle_dofs, interpolate_pressure, pressure_dof};
use prisma::elements::{
    PoreWater, PoreWaterParameters, PoreWaterPlugin, Shape, Solid, SolidPlugin,
};
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::{
    HardeningSoil, HardeningSoilParameters, LinearElastic, MohrCoulomb, MohrCoulombParameters,
};
use prisma::newton::Criterion;
use prisma::statics::{Statics, StaticsOptions, solve_ilu_gmres};
use prisma::*;
use std::f64::consts::PI;

/// kN, m, s
const E: f64 = 10e3;
const NU: f64 = 0.25;
const EOED: f64 = E * (1.0 - NU) / ((1.0 + NU) * (1.0 - 2.0 * NU));
const WATER: PoreWaterParameters = PoreWaterParameters {
    permeability: [1e-8; 3],
    unit_weight: 9.81,
    storage: 0.0,
    gravity: [0.0; 3],
};
const CV: f64 = WATER.permeability[0] / WATER.unit_weight * EOED;
const OPTIONS: StaticsOptions = StaticsOptions {
    tol: 1e-9,
    residual_tol: 0.0,
    max_iter: 20,
    max_iter_line_search: 40,
    line_search: statics::LineSearch::WhenNeeded,
    criterion: Criterion::Residual,
};
const QUADRATIC: [Shape; 8] = [
    Shape::T6,
    Shape::Q8,
    Shape::Q9,
    Shape::T10,
    Shape::H20,
    Shape::H27,
    Shape::W15,
    Shape::P13,
];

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
    assert!(a.iter().chain(b).all(|v| v.is_finite()), "not finite");
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    max_abs(&d) / max_abs(b)
}
#[track_caller]
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * b.abs(), "{a:e} != {b:e}");
}

struct Soil {
    data: GlobalData,
    plugins: PluginManager,
}

impl Soil {
    /// Box of size `size` with `n` cells, made of a solid element and its water.
    fn new(element: Solid, n: [usize; 3], size: [f64; 3], distort: f64) -> Self {
        let shape = element.shape();
        let (mut coords, conn) = mesh_gen::box_mesh(shape, n, size);
        (coords.iter_mut().enumerate()).for_each(|(i, x)| *x += distort * rnd(i));
        Self::from_mesh(element, coords, &conn)
    }
    fn from_mesh(element: Solid, coords: Vec<f64>, conn: &[u32]) -> Self {
        let (shape, dim) = (element.shape(), element.shape().dim());
        let name = ElementKernel::name(&element).to_string();
        let mut water = PoreWater::new(shape).unwrap();
        if name.contains("_ax_") {
            water = water.axisymmetric().unwrap();
        }
        let mut data = GlobalData::new(dim, dim + 1, coords).unwrap();
        let mut kernels = vec![name.clone(), water.name().to_string()];
        kernels.extend(element.required_kernels());
        let kernels: Vec<&str> = kernels.iter().map(|k| k.as_str()).collect();
        (data.add_block("soil", shape.num_nodes(), conn, &kernels)).unwrap();
        let mut plugins = PluginManager::new();
        plugins.add(SolidPlugin::from(element)).unwrap();
        plugins.add(PoreWaterPlugin::from(water)).unwrap();
        plugins.setup(&mut data).unwrap();
        for (name, v) in [("youngs_modulus", E), ("poisson_ratio", NU)] {
            if let Ok(f) = data.field_mut(name) {
                f.fill(v);
            }
        }
        let mut s = Self { data, plugins };
        s.water(WATER);
        s
    }
    fn water(&mut self, w: PoreWaterParameters) {
        let elems = 0..self.data.num_elements();
        w.apply(&mut self.data, elems).unwrap();
    }
    fn dim(&self) -> usize {
        self.data.dim
    }
    fn u(&self) -> &[f64] {
        &self.data.field(names::DISPLACEMENT).unwrap().data
    }
    fn pressure(&self, node: usize) -> f64 {
        self.u()[pressure_dof(&self.data, node)]
    }
    /// Nodes with coordinate `c` equal to `at`.
    fn nodes(&self, c: usize, at: f64) -> Vec<usize> {
        let x = self.data.coords();
        (0..self.data.num_nodes())
            .filter(|&i| (x.get(i, c) - at).abs() < 1e-9)
            .collect()
    }
    fn fix(&self, c: usize, at: f64, bc: &mut Vec<(usize, f64)>) {
        bc.extend(
            self.nodes(c, at)
                .iter()
                .map(|&i| (self.data.dof(i, c), 0.0)),
        );
    }
    fn drain(&self, c: usize, at: f64, bc: &mut Vec<(usize, f64)>) {
        let nodes = self.nodes(c, at);
        bc.extend(nodes.iter().map(|&i| (pressure_dof(&self.data, i), 0.0)));
    }
    /// Nodal forces of a pressure 1 on the whole surface: minus those of a uniform pore pressure.
    fn surface_forces(&mut self) -> Vec<f64> {
        let saved = self.u().to_vec();
        let dim = self.dim();
        let u = &mut self.data.field_mut(names::DISPLACEMENT).unwrap().data;
        (u.iter_mut().enumerate()).for_each(|(i, u)| *u = f64::from(i % (dim + 1) == dim));
        let mut f = cpu::assemble(&mut self.data, &self.plugins).unwrap().1;
        f.iter_mut()
            .skip(dim)
            .step_by(dim + 1)
            .for_each(|f| *f = 0.0);
        self.data.field_mut(names::DISPLACEMENT).unwrap().data = saved;
        f
    }
    /// One time step; returns the residual.
    fn step(&mut self, dt: f64, bc: &[(usize, f64)]) -> Vec<f64> {
        begin_step(&mut self.data, None, dt).unwrap();
        let mut bc = bc.to_vec();
        bc.extend(idle_dofs(&self.data));
        Statics::new(&mut self.data, &self.plugins, &bc)
            .linear_solver(&mut solve_ilu_gmres)
            .solve(&OPTIONS)
            .unwrap();
        let r = cpu::assemble(&mut self.data, &self.plugins).unwrap().1;
        cpu::run_stage(&mut self.data, &self.plugins, COMMIT_STATE).unwrap();
        r
    }
}

fn variants(law: impl Fn(Shape) -> Solid) -> Vec<Solid> {
    let mut v: Vec<Solid> = QUADRATIC.iter().map(|&s| law(s)).collect();
    // the first, wedges and pyramids have no reduced integration
    v.extend((QUADRATIC[1..6].iter()).map(|&s| law(s).reduced().unwrap()));
    v.push(law(Shape::T6).axisymmetric().unwrap());
    v.push(law(Shape::Q8).axisymmetric().unwrap());
    v.push(law(Shape::Q9).reduced().unwrap().axisymmetric().unwrap());
    v
}
fn elastic(shape: Shape) -> Solid {
    Solid::new(shape, LinearElastic)
}

/// A distorted element or two in a random state within a step.
fn random_state(element: Solid) -> Soil {
    let n = if element.shape().dim() == 2 {
        [2, 1, 1]
    } else {
        [1, 1, 1]
    };
    let ax = ElementKernel::name(&element).contains("_ax_");
    let (mut coords, conn) = mesh_gen::box_mesh(element.shape(), n, [1.0; 3]);
    for (i, x) in coords.iter_mut().enumerate() {
        *x += 0.02 * rnd(i) + if ax && i % 2 == 0 { 0.5 } else { 0.0 };
    }
    let mut s = Soil::from_mesh(element, coords, &conn);
    s.water(PoreWaterParameters {
        permeability: [1.0, 3.0, 2.0],
        unit_weight: 10.0,
        storage: 0.01,
        gravity: [0.1, -0.9, 0.3],
    });
    let dim = s.dim();
    let state = |scale: f64, seed: usize| {
        move |i: usize| rnd(i + seed) * if i % (dim + 1) == dim { 20.0 } else { scale }
    };
    let n = s.data.num_dofs();
    s.data.field_mut("pore_water_old").unwrap().data = (0..n).map(state(1e-3, 7)).collect();
    s.data.field_mut(names::DISPLACEMENT).unwrap().data = (0..n).map(state(2e-3, 99)).collect();
    s.data.field_mut("time_step").unwrap().fill(0.7);
    if s.data.fields.contains("thickness") {
        s.data.field_mut("thickness").unwrap().fill(1.7);
    }
    s
}

#[test]
fn stiffness_is_the_derivative_of_the_residual() {
    for element in variants(elastic) {
        let name = ElementKernel::name(&element).to_string();
        let mut s = random_state(element);
        let (k, _) = cpu::assemble(&mut s.data, &s.plugins).unwrap();
        let n = s.data.num_dofs();
        assert!(k.clone().symmetrize() < 1e-13, "{name}: K is not symmetric");
        for j in 0..n {
            let h = if j % (s.dim() + 1) == s.dim() {
                1.0
            } else {
                1e-4
            };
            let mut at = |d: f64| {
                s.data.field_mut(names::DISPLACEMENT).unwrap().data[j] += d;
                cpu::assemble(&mut s.data, &s.plugins).unwrap().1
            };
            let (hi, lo) = (at(h), at(-2.0 * h));
            at(h);
            // rows of forces and of volumes separately: they differ in size
            for rows in 0..2 {
                let pick = |i: &usize| (i % (s.dim() + 1) == s.dim()) == (rows == 1);
                let fd: Vec<f64> = (0..n)
                    .filter(pick)
                    .map(|i| (hi[i] - lo[i]) / (2.0 * h))
                    .collect();
                let kj: Vec<f64> = (0..n).filter(pick).map(|i| k.get(i, j)).collect();
                if max_abs(&kj) > 0.0 {
                    let e = rel_err(&fd, &kj);
                    assert!(e < 1e-7, "{name}, column {j}, rows {rows}: {e:e}");
                }
            }
        }
    }
}

#[test]
fn solid_is_the_same_with_a_dof_for_the_pressure() {
    let mut elements = variants(elastic);
    for s in [Shape::Q4, Shape::H8] {
        elements.push(elastic(s));
        elements.push(elastic(s).incompatible().unwrap());
    }
    elements.push(elastic(Shape::H8).reduced().unwrap());
    let ctx = GpuContext::new().ok();
    for element in elements {
        let shape = element.shape();
        let (dim, name) = (shape.dim(), ElementKernel::name(&element).to_string());
        let run = |ndof: usize, gpu: bool| {
            let (mut coords, conn) = mesh_gen::box_mesh(shape, [2, 1, 1], [1.0; 3]);
            for (i, x) in coords.iter_mut().enumerate() {
                *x += 0.02 * rnd(i) + 0.1;
            }
            let mut data = GlobalData::new(dim, ndof, coords).unwrap();
            (data.add_block("a", shape.num_nodes(), &conn, &[&name])).unwrap();
            let mut plugins = PluginManager::new();
            plugins.add(SolidPlugin::from(element.clone())).unwrap();
            plugins.setup(&mut data).unwrap();
            data.field_mut("youngs_modulus").unwrap().fill(E);
            let nodes = data.num_nodes();
            let u = data.field_mut(names::DISPLACEMENT).unwrap();
            for i in 0..nodes {
                (0..dim).for_each(|c| u.set(i, c, 1e-3 * rnd(i * dim + c)));
            }
            let (k, r) = match (&ctx, gpu) {
                (Some(ctx), true) if ctx.supports_f64() => {
                    let asm =
                        GpuAssembler::with_precision(ctx, &data, &plugins, Precision::F64).unwrap();
                    asm.assemble();
                    (
                        asm.download_stiffness().unwrap(),
                        asm.download_residual().unwrap(),
                    )
                }
                _ => cpu::assemble(&mut data, &plugins).unwrap(),
            };
            let dofs: Vec<usize> = (0..nodes)
                .flat_map(|i| (0..dim).map(move |c| i * ndof + c))
                .collect();
            let rest = (0..data.num_dofs()).filter(|d| d % ndof >= dim);
            assert!(rest.into_iter().all(|d| r[d] == 0.0 && k.get(d, d) == 0.0));
            let mut v: Vec<f64> = dofs.iter().map(|&d| r[d]).collect();
            for &i in &dofs {
                v.extend(dofs.iter().map(|&j| k.get(i, j)));
            }
            v
        };
        for gpu in [false, true] {
            let e = rel_err(&run(dim + 1, gpu), &run(dim, gpu));
            assert!(e < 1e-14, "{name}, GPU {gpu}: {e:e}");
        }
    }
}

#[test]
fn gpu_matches_cpu() {
    let Ok(ctx) = GpuContext::new() else {
        println!("skipping GPU test: no adapter");
        return;
    };
    for precision in [Precision::F32, Precision::F64] {
        if precision == Precision::F64 && !ctx.supports_f64() {
            continue;
        }
        let tol = if precision == Precision::F32 {
            2e-5
        } else {
            1e-12
        };
        for element in variants(elastic) {
            let name = ElementKernel::name(&element).to_string();
            let mut s = random_state(element);
            let asm = GpuAssembler::with_precision(&ctx, &s.data, &s.plugins, precision).unwrap();
            asm.assemble();
            let (kg, rg) = (
                asm.download_stiffness().unwrap(),
                asm.download_residual().unwrap(),
            );
            let mut results = s.data.clone();
            let (k, r) = cpu::assemble(&mut s.data, &s.plugins).unwrap();
            for wet in [false, true] {
                let pick = |i: &usize| (i % (s.dim() + 1) == s.dim()) == wet;
                let part = |r: &[f64]| (0..r.len()).filter(pick).map(|i| r[i]).collect::<Vec<_>>();
                let e = rel_err(&part(&rg), &part(&r));
                assert!(e < 10.0 * tol, "{name}, {precision:?}: R {e:e}");
                let block = |k: &CsrMatrix| {
                    let rows = (0..k.nrows()).filter(pick);
                    rows.flat_map(|i| (0..k.nrows()).map(move |j| (i, j)))
                        .map(|(i, j)| k.get(i, j))
                        .collect::<Vec<_>>()
                };
                let e = rel_err(&block(&kg), &block(&k));
                assert!(e < tol, "{name}, {precision:?}: K {e:e}");
            }
            for field in ["pore_pressure", "water_velocity", "stress"] {
                asm.download_field(&mut results, field).unwrap();
                let [a, b] = [&results, &s.data].map(|d| &d.field(field).unwrap().data);
                assert!(rel_err(a, b) < 10.0 * tol, "{name}, {precision:?}: {field}");
            }
        }
    }
}

/// Terzaghi: excess pressure at depth `z` relative to that at the start, layer drained at the top.
fn terzaghi(z: f64, tv: f64) -> f64 {
    (0..200)
        .map(|m| PI * (m as f64 + 0.5))
        .map(|m| 2.0 / m * (m * z).sin() * (-m * m * tv).exp())
        .sum()
}
fn degree(tv: f64) -> f64 {
    let m = (0..200).map(|m| PI * (m as f64 + 0.5));
    1.0 - m.map(|m| 2.0 / (m * m) * (-m * m * tv).exp()).sum::<f64>()
}

/// A column of soil, 1 high, loaded at the top, where the water leaves. No strain sideways.
fn column(element: Solid, n: usize) -> (Soil, Vec<(usize, f64)>) {
    let dim = element.shape().dim();
    let up = dim - 1;
    let cells = if dim == 2 { [1, n, 1] } else { [1, 1, n] };
    let mut size = [0.2; 3];
    size[up] = 1.0;
    let mut s = Soil::new(element, cells, size, 0.0);
    let mut bc = Vec::new();
    for c in 0..up {
        s.fix(c, 0.0, &mut bc);
        s.fix(c, 0.2, &mut bc);
    }
    s.fix(up, 0.0, &mut bc);
    s.drain(up, 1.0, &mut bc);
    let f = s.surface_forces();
    let top = s.nodes(up, 1.0);
    for i in top {
        let d = s.data.dof(i, up);
        s.data.field_mut(names::EXTERNAL_FORCE).unwrap().data[d] = 100.0 * f[d];
    }
    (s, bc)
}

#[test]
fn consolidation_of_a_column_follows_terzaghi() {
    let reduced = |s: Shape| elastic(s).reduced().unwrap();
    for element in [
        reduced(Shape::Q8),
        elastic(Shape::T6),
        elastic(Shape::T10),
        elastic(Shape::W15),
        elastic(Shape::P13),
        reduced(Shape::H20),
        elastic(Shape::Q9),
    ] {
        let name = ElementKernel::name(&element).to_string();
        let up = element.shape().dim() - 1;
        let (mut s, bc) = column(element, 10);
        let (base, top) = (s.nodes(up, 0.0)[0], s.nodes(up, 1.0)[0]);
        let mut tv = 0.0;
        for k in 0..160 {
            let dt = 0.002 * 1.02f64.powi(k);
            s.step(dt / CV, &bc);
            tv += dt;
            if tv > 0.03 {
                let p = s.pressure(base) / 100.0;
                assert!(
                    (p - terzaghi(1.0, tv)).abs() < 0.007,
                    "{name}: p {p} at {tv}"
                );
                let u = -s.u()[s.data.dof(top, up)] * EOED / 100.0;
                assert!((u - degree(tv)).abs() < 0.007, "{name}: U {u} at {tv}");
            }
        }
        assert!(tv > 2.0);
    }
}

/// First order in time against the exact solution, once the mesh is fine enough.
#[test]
fn time_integration_is_of_first_order() {
    let errors: Vec<f64> = [10, 20, 40]
        .iter()
        .map(|&n| {
            let (mut s, bc) = column(elastic(Shape::Q8).reduced().unwrap(), 20);
            (0..n).for_each(|_| {
                s.step(0.3 / n as f64 / CV, &bc);
            });
            let base = s.nodes(1, 0.0)[0];
            s.pressure(base) / 100.0 - terzaghi(1.0, 0.3)
        })
        .collect();
    for e in errors.windows(2) {
        assert!((e[0] / e[1] - 2.0).abs() < 0.15, "{errors:?}");
    }
}

/// With compressible water the skeleton carries part of the load from the start.
#[test]
fn storage_shares_the_load() {
    let (mut s, mut bc) = column(elastic(Shape::Q8).reduced().unwrap(), 4);
    bc.retain(|b| b.0 % 3 != 2); // no drainage
    // S = n / Kw = 1 / (4 Eoed)
    let water = WATER.compressible(1.6 * EOED, 0.4).unwrap();
    close(water.storage, 0.25 / EOED, 1e-14);
    s.water(water);
    s.step(0.0, &bc);
    for i in s.nodes(1, 0.0) {
        if !idle_dofs(&s.data)
            .iter()
            .any(|d| d.0 == pressure_dof(&s.data, i))
        {
            close(s.pressure(i), 100.0 / 1.25, 1e-8);
        }
    }
}

/// Bessel functions of the first kind by their integrals.
fn bessel(order: f64, x: f64) -> f64 {
    let n = 400;
    let f = |i: usize| {
        let t = PI * (i as f64 + 0.5) / n as f64;
        (order * t - x * t.sin()).cos()
    };
    (0..n).map(f).sum::<f64>() / n as f64
}

/// A cylinder in plane strain under pressure from the side, where the water leaves (de Leeuw
/// 1965). Its outside consolidates first and squeezes the core, whose pressure therefore first
/// rises (Mandel and Cryer): only the coupled theory gives that. From the Laplace transform, with
/// the roots of D(a) = J0(a) - m J1(a) / a, m = 2 G / Eoed.
#[test]
fn pressure_rises_in_the_core_of_a_cylinder() {
    let m = E / (1.0 + NU) / EOED;
    let (j0, j1) = (|x| bessel(0.0, x), |x| bessel(1.0, x));
    let d = |a: f64| j0(a) - m * j1(a) / a;
    let mut roots = Vec::new();
    let mut a = 0.1;
    while roots.len() < 25 {
        if d(a) * d(a + 0.1) < 0.0 {
            let (mut lo, mut hi) = (a, a + 0.1);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if d(lo) * d(mid) <= 0.0 {
                    hi = mid
                } else {
                    lo = mid
                }
            }
            roots.push(0.5 * (lo + hi));
        }
        a += 0.1;
    }
    let exact = |r: f64, t: f64| -> f64 {
        let term = |&a: &f64| {
            let slope = -j1(a) - m * (j0(a) / a - 2.0 * j1(a) / (a * a));
            -2.0 * (j0(a * r) - j0(a)) * (-a * a * t).exp() / (a * slope)
        };
        roots.iter().map(term).sum()
    };

    let element = elastic(Shape::Q8)
        .reduced()
        .unwrap()
        .axisymmetric()
        .unwrap();
    let mut s = Soil::new(element, [20, 1, 1], [1.0, 0.1, 1.0], 0.0);
    let mut bc = Vec::new();
    s.fix(0, 0.0, &mut bc);
    s.fix(1, 0.0, &mut bc);
    s.fix(1, 0.1, &mut bc);
    s.drain(0, 1.0, &mut bc);
    let f = s.surface_forces();
    for i in s.nodes(0, 1.0) {
        let d = s.data.dof(i, 0);
        s.data.field_mut(names::EXTERNAL_FORCE).unwrap().data[d] = 100.0 * f[d];
    }
    let (x, axis) = (s.data.coords().clone(), s.nodes(0, 0.0)[0]);
    let half = s
        .nodes(0, 0.5)
        .into_iter()
        .find(|&i| x.get(i, 1) == 0.0)
        .unwrap();
    let (mut t, mut peak) = (0.0, 0.0f64);
    for k in 0..190 {
        let dt = 5e-4 * 1.02f64.powi(k);
        s.step(dt / CV, &bc);
        t += dt;
        peak = peak.max(s.pressure(axis) / 100.0);
        if t > 0.01 {
            for (i, r) in [(axis, 0.0), (half, 0.5)] {
                let (p, e) = (s.pressure(i) / 100.0, exact(r, t));
                assert!((p - e).abs() < 0.007, "p({r}) = {p}, not {e}, at {t}");
            }
        }
    }
    assert!(peak > 1.05 && t > 0.7, "{peak} {t}");
}

/// Water that cannot leave keeps the volume, so the mean effective stress stays, and
/// Mohr-Coulomb soil without dilation has the strength c cos(phi) + p0 sin(phi) however it is
/// loaded. Stops at failure: beyond it every point yields and K is singular, as without water.
#[test]
fn undrained_strength_in_plane_strain() {
    for shape in [Shape::Q8, Shape::Q9] {
        let mut s = Soil::new(
            Solid::new(shape, MohrCoulomb).reduced().unwrap(),
            [1, 1, 1],
            [1.0; 3],
            0.0,
        );
        let soil = MohrCoulombParameters {
            cohesion: 10.0,
            friction_angle: 30.0,
            dilation_angle: 0.0,
        };
        soil.apply(&mut s.data, 0..1).unwrap();
        let mut bc = Vec::new();
        s.fix(0, 0.0, &mut bc);
        s.fix(1, 0.0, &mut bc);
        let top = s.nodes(1, 1.0);
        let force = |s: &mut Soil, dt: f64, steps: usize| {
            let mut r = Vec::new();
            s.data.field_mut(names::DISPLACEMENT).unwrap().fill(0.0);
            let state = format!(
                "{}_mohr_coulomb_state_old",
                if shape == Shape::Q8 { "q8r" } else { "q9r" }
            );
            s.data.field_mut(&state).unwrap().fill(0.0);
            for k in 1..=steps {
                let mut bc = bc.clone();
                bc.extend(top.iter().map(|&i| (s.data.dof(i, 1), -0.001 * k as f64)));
                if dt > 0.0 {
                    s.drain(0, 1.0, &mut bc);
                }
                r = s.step(dt, &bc);
            }
            -top.iter().map(|&i| r[s.data.dof(i, 1)]).sum::<f64>()
        };
        let cos = 30f64.to_radians().cos();
        close(force(&mut s, 0.0, 3), 2.0 * 10.0 * cos, 1e-7);
        let p = s.data.field("pore_pressure").unwrap().data[0];
        close(p, 10.0 * cos, 1e-7); // half the load, the change of the mean stress
        // drained, in very long steps: 2 c cos / (1 - sin)
        close(force(&mut s, 1e15, 4), 2.0 * 10.0 * cos / 0.5, 1e-6);
    }
}

/// Normally consolidated hardening soil contracts under shear, so undrained loading raises the
/// pressure by more than the total mean stress.
#[test]
fn hardening_soil_builds_up_pressure() {
    let element = Solid::new(Shape::Q8, HardeningSoil).reduced().unwrap();
    let mut s = Soil::new(element.clone(), [1, 1, 1], [1.0; 3], 0.0);
    let soil = HardeningSoilParameters::new(1.0, 30.0, 0.0, 10e3);
    soil.apply(&mut s.data, 0..1).unwrap();
    (soil.set_initial_stress(&mut s.data, &element, 0..1, 1.0, |_| {
        [-50.0, -100.0, -50.0, 0.0, 0.0, 0.0]
    }))
    .unwrap();
    let mut bc = Vec::new();
    s.fix(0, 0.0, &mut bc);
    s.fix(1, 0.0, &mut bc);
    let mut load = cpu::assemble(&mut s.data, &s.plugins).unwrap().1;
    bc.iter().for_each(|b| load[b.0] = 0.0);
    s.data.field_mut(names::EXTERNAL_FORCE).unwrap().data = load;
    let top = s.nodes(1, 1.0);
    let mut r = Vec::new();
    for k in 1..=20 {
        let mut bc = bc.clone();
        bc.extend(top.iter().map(|&i| (s.data.dof(i, 1), -5e-4 * k as f64)));
        r = s.step(0.0, &bc);
    }
    // the load on the top edge changes by this, that at the sides not at all
    let total = -top.iter().map(|&i| r[s.data.dof(i, 1)]).sum::<f64>();
    let p = s.data.field("pore_pressure").unwrap().data[0];
    assert!(p > 0.55 * total && total > 10.0, "p = {p}, load {total}");
}

/// Uniform upward flow in straight and sheared elements, with the pressure prescribed on the
/// boundary.
#[test]
fn steady_flow() {
    for (shape, shear) in QUADRATIC.iter().flat_map(|&s| [(s, 0.0), (s, 0.2)]) {
        let mut s = Soil::new(elastic(shape), [3, 2, 2], [1.0; 3], 0.0);
        let (dim, up) = (s.dim(), s.dim() - 1);
        let x = s.data.coords().data.clone();
        let sheared = &mut s.data.field_mut(names::COORDS).unwrap().data;
        (x.chunks(dim).enumerate()).for_each(|(i, x)| sheared[dim * i] += shear * x[up]);
        let permeability = [2e-3; 3];
        s.water(PoreWaterParameters {
            permeability,
            ..WATER
        });
        let mut bc = Vec::new();
        for (i, x) in x.chunks(dim).enumerate() {
            (0..dim).for_each(|c| bc.push((s.data.dof(i, c), 0.0)));
            let side = x[..up].iter().any(|&x| x < 1e-9 || x > 1.0 - 1e-9);
            if x[up] < 1e-9 || x[up] > 1.0 - 1e-9 || (side && shear > 0.0) {
                bc.push((pressure_dof(&s.data, i), 9.81 * (1.0 - x[up])));
            }
        }
        let r = s.step(10.0, &bc);
        interpolate_pressure(&mut s.data).unwrap();
        for i in 0..s.data.num_nodes() {
            let p = 9.81 * (1.0 - s.data.coords().get(i, up));
            assert!((s.pressure(i) - p).abs() < 1e-7, "{shape:?}");
        }
        for v in s.data.field("water_velocity").unwrap().data.chunks(3) {
            let exact = |c: usize| if c == up { 2e-3 } else { 0.0 };
            assert!((0..3).all(|c| (v[c] - exact(c)).abs() < 1e-10), "{v:?}");
        }
        if shear == 0.0 {
            // the volume that enters at the base in 10 s
            let base = s.nodes(up, 0.0);
            let volume = -base
                .iter()
                .map(|&i| r[pressure_dof(&s.data, i)])
                .sum::<f64>();
            close(volume, 10.0 * 2e-3, 1e-7);
        }

        // under gravity the same pressure is hydrostatic
        let mut gravity = [0.0; 3];
        gravity[up] = -1.0;
        s.water(PoreWaterParameters {
            permeability,
            gravity,
            ..WATER
        });
        s.step(10.0, &bc);
        let v = &s.data.field("water_velocity").unwrap().data;
        assert!(max_abs(v) < 1e-10, "{shape:?}: {}", max_abs(v));
    }
}

/// The water that leaves is the volume the soil loses.
#[test]
fn water_leaves_as_the_soil_settles() {
    let (mut s, bc) = column(elastic(Shape::Q8).reduced().unwrap(), 6);
    let top = s.nodes(1, 1.0);
    let mut out = 0.0;
    for _ in 0..5 {
        let r = s.step(0.02 / CV, &bc);
        out += top
            .iter()
            .map(|&i| r[pressure_dof(&s.data, i)])
            .sum::<f64>();
    }
    close(out, -0.2 * s.u()[s.data.dof(top[0], 1)], 1e-7);
}

/// The answer does not depend on the units, although the equations are scaled by them.
#[test]
fn units_do_not_matter() {
    let run = |force: f64| {
        let (mut s, bc) = column(elastic(Shape::Q8).reduced().unwrap(), 6);
        s.data.field_mut("youngs_modulus").unwrap().fill(E * force);
        s.water(PoreWaterParameters {
            unit_weight: 9.81 * force,
            ..WATER
        });
        let f = &mut s.data.field_mut(names::EXTERNAL_FORCE).unwrap().data;
        f.iter_mut().for_each(|f| *f *= force);
        (0..4).for_each(|_| {
            s.step(0.02 / CV, &bc);
        });
        let mut u = s.u().to_vec();
        u.iter_mut()
            .skip(2)
            .step_by(3)
            .for_each(|p| *p /= 1e6 * force);
        u
    };
    let reference = run(1.0);
    for force in [1e-3, 1e3, 1e6] {
        assert!(rel_err(&run(force), &reference) < 1e-7, "{force}");
    }
}

/// A linear problem is solved by one step; without a tolerance for the forces a second one
/// has to confirm it. Water out of balance counts too.
#[test]
fn small_forces_out_of_balance_end_the_iteration() {
    let run = |residual_tol: f64| {
        let (mut s, bc) = column(elastic(Shape::Q8).reduced().unwrap(), 6);
        begin_step(&mut s.data, None, 0.02 / CV).unwrap();
        let mut bc = bc.clone();
        bc.extend(idle_dofs(&s.data));
        let options = StaticsOptions {
            residual_tol,
            ..OPTIONS
        };
        let stats = Statics::new(&mut s.data, &s.plugins, &bc)
            .linear_solver(&mut solve_ilu_gmres)
            .solve(&options)
            .unwrap();
        (stats.newton.iterations, s.u().to_vec())
    };
    let ((one, a), (two, b)) = (run(1e-5), run(0.0));
    assert_eq!((one, two), (1, 2));
    assert!(rel_err(&a, &b) < 1e-7);
}

#[test]
fn wrong_use_is_an_error() {
    for shape in [Shape::Q4, Shape::T4, Shape::H8, Shape::W6, Shape::P5] {
        let e = PoreWater::new(shape).err().unwrap().to_string();
        assert!(e.contains("quadratic"), "{e}");
    }
    assert!(PoreWater::new(Shape::H20).unwrap().axisymmetric().is_err());
    // no dof for the pressure
    let (coords, conn) = mesh_gen::box_mesh(Shape::Q8, [1, 1, 1], [1.0; 3]);
    let mut data = GlobalData::new(2, 2, coords).unwrap();
    data.add_block("a", 8, &conn, &["q8_pore_water"]).unwrap();
    let mut plugins = PluginManager::new();
    plugins
        .add(PoreWaterPlugin::new(Shape::Q8).unwrap())
        .unwrap();
    assert!(plugins.setup(&mut data).is_err());

    let mut s = Soil::new(elastic(Shape::Q8), [1, 1, 1], [1.0; 3], 0.0);
    for bad in [
        PoreWaterParameters {
            unit_weight: 0.0,
            ..WATER
        },
        PoreWaterParameters {
            permeability: [-1.0; 3],
            ..WATER
        },
        PoreWaterParameters {
            storage: f64::NAN,
            ..WATER
        },
    ] {
        assert!(bad.apply(&mut s.data, 0..1).is_err());
    }
    assert!(begin_step(&mut s.data, None, -1.0).is_err());
    for (bulk_modulus, porosity) in [
        (0.0, 0.4),
        (-1.0, 0.4),
        (f64::NAN, 0.4),
        (2e6, 0.0),
        (2e6, 1.0),
    ] {
        assert!(WATER.compressible(bulk_modulus, porosity).is_err());
    }
    let stiff = WATER.compressible(f64::INFINITY, 0.4).unwrap();
    assert_eq!(stiff.storage, 0.0);
    // four corners of eight nodes
    assert_eq!(idle_dofs(&s.data).len(), 4);
}

#[test]
fn vtk_has_displacement_and_pressure() {
    let mut s = Soil::new(elastic(Shape::Q8), [1, 1, 1], [1.0; 3], 0.0);
    let n = s.data.num_nodes();
    let u = &mut s.data.field_mut(names::DISPLACEMENT).unwrap().data;
    u.chunks_mut(3)
        .for_each(|u| u.copy_from_slice(&[1.0, 2.0, 3.0]));
    let path = std::env::temp_dir().join(format!("prisma_pore_{}.vtk", std::process::id()));
    io::write_vtk(&s.data, &path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert!(text.contains(&format!(
        "VECTORS displacement double\n{}",
        "1e0 2e0 0e0\n".repeat(n)
    )));
    assert!(text.contains(&format!(
        "FIELD pressure 1\npressure 1 {n} double\n{}",
        "3e0\n".repeat(n)
    )));
    assert!(text.contains("external_flow 1 "));
}
