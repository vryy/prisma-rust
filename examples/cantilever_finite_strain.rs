//! Large bending of a soft cantilever under a dead tip load, with finite
//! strain kinematics and the neo-Hookean material, assembled on the GPU.
//!
//! Shows the nonlinear solution loop: load steps, Newton's method with a new
//! `K` in every iteration, and load steps that grow while Newton converges fast
//! and are halved when an iterate is invalid (inverted element, indefinite `K`)
//! or Newton does not converge.
//!
//! Each load step is compared with the elastica, the exact solution for an
//! inextensible beam without shear. This beam also stretches and shears, so at
//! full load it deflects 1 to 2 % further.
//!
//! Run: `cargo run --release --example cantilever_finite_strain [nx ny nz] [--f64] [--tl]`
//!
//! `--tl` uses the total instead of the updated Lagrangian formulation. The
//! results are the same, but `stress` is then the second Piola-Kirchhoff
//! stress, so von Mises is left out.

use prisma::elements::Hex8Plugin;
use prisma::gpu::{GpuAssembler, GpuContext, Precision};
use prisma::materials::NeoHookean;
use prisma::*;
use std::time::Instant;

const LEN: f64 = 10.0;
const WIDTH: f64 = 1.0;
const HEIGHT: f64 = 1.0;
const YOUNG: f64 = 1e6;
const POISSON: f64 = 0.3;
/// Final load as `P L^2 / (E I)`.
const LOAD: f64 = 10.0;
/// First load step, in the same units; later ones adapt.
const FIRST_STEP: f64 = 0.25;
const MAX_NEWTON: usize = 12;

/// Tip `(deflection, shortening) / L` of the elastica for `k = P L^2 / (E I)`:
/// `theta'' = -k cos(theta)`, `theta(0) = 0`, `theta'(1) = 0`, by shooting.
fn elastica(k: f64) -> (f64, f64) {
    let shoot = |curvature: f64| {
        let n = 1000;
        let h = 1.0 / n as f64;
        let f = |y: [f64; 4]| [y[1], -k * y[0].cos(), y[0].sin(), 1.0 - y[0].cos()];
        let step = |y: [f64; 4], d: [f64; 4], s: f64| [0, 1, 2, 3].map(|i| y[i] + s * d[i]);
        let mut y = [0.0, curvature, 0.0, 0.0];
        for _ in 0..n {
            let a = f(y);
            let b = f(step(y, a, h / 2.0));
            let c = f(step(y, b, h / 2.0));
            let d = f(step(y, c, h));
            y = [0, 1, 2, 3].map(|i| y[i] + h / 6.0 * (a[i] + 2.0 * b[i] + 2.0 * c[i] + d[i]));
        }
        y
    };
    // theta' <= sqrt(2 k) at the clamp, since sin(theta) <= 1 at the tip
    let (mut lo, mut hi) = (0.0, (2.0 * k).sqrt());
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if shoot(mid)[1] > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let y = shoot(lo);
    (y[2], y[3])
}

struct Model<'a> {
    data: GlobalData,
    asm: GpuAssembler<'a>,
    /// Clamped dofs with their increment, zero.
    bc: Vec<(usize, f64)>,
    /// Largest displacement correction accepted as converged.
    tol: f64,
}

impl Model<'_> {
    /// Newton's method at the current load, from the current displacement.
    /// Returns the Newton and CG iterations, or why the load step failed.
    fn solve(&mut self) -> std::result::Result<(usize, usize), String> {
        let mut cg = 0;
        for it in 1..=MAX_NEWTON {
            self.asm
                .upload_field(&self.data, names::DISPLACEMENT)
                .map_err(|e| e.to_string())?;
            self.asm.assemble();
            let r = self.asm.download_residual().map_err(|e| e.to_string())?;
            if r.iter().any(|v| !v.is_finite()) {
                return Err("inverted element".into());
            }
            let mut k = self.asm.download_stiffness().map_err(|e| e.to_string())?;
            let mut rhs: Vec<f64> = r.iter().map(|v| -v).collect();
            solver::apply_dirichlet(&mut k, &mut rhs, &self.bc);
            let mut du = vec![0.0; rhs.len()];
            // fails if K is not positive definite
            let st = solver::amg_pcg(&k, &self.data, &rhs, &mut du, 1e-8, 2000)
                .map_err(|e| e.to_string())?;
            cg += st.iterations;
            let u = &mut self.data.field_mut(names::DISPLACEMENT).unwrap().data;
            u.iter_mut().zip(&du).for_each(|(u, d)| *u += d);
            if du.iter().all(|d| d.abs() < self.tol) {
                return Ok((it, cg));
            }
        }
        Err(format!("no convergence in {MAX_NEWTON} iterations"))
    }
}

fn main() -> Result<()> {
    let flag = |name: &str| std::env::args().any(|a| a == name);
    let total = flag("--tl");
    let precision = if flag("--f64") {
        Precision::F64
    } else {
        Precision::F32
    };
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let (nx, ny, nz) = match args[..] {
        [nx, ny, nz] => (nx, ny, nz),
        _ => (80, 4, 4),
    };

    // model
    let element = if total {
        Hex8Plugin::with_kinematics(TotalLagrangian, NeoHookean::Material)?
    } else {
        Hex8Plugin::with_kinematics(UpdatedLagrangian, NeoHookean::Spatial)?
    };
    let name = element.name().to_string();
    let mut kernels = vec![name.as_str()];
    if !total {
        kernels.push("von_mises");
    }
    let (coords, conn) = mesh_gen::box_hex8(nx, ny, nz, LEN, WIDTH, HEIGHT);
    let mut data = GlobalData::new(3, 3, coords)?;
    data.add_block("beam", 8, &conn, &kernels)?;
    let mut plugins = PluginManager::new();
    plugins.add(element)?.add(plugins::VonMisesPlugin)?;
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(YOUNG);
    data.field_mut("poisson_ratio")?.fill(POISSON);

    // clamp x = 0; unit load on x = LEN, spread evenly over the end face
    let mut bc = Vec::new();
    let mut unit_load = vec![0.0; data.num_dofs()];
    let mut tip = Vec::new();
    for n in 0..data.num_nodes() {
        let x = data.coords().entity(n);
        if x[0] < 1e-9 {
            bc.extend((0..3).map(|c| (data.dof(n, c), 0.0)));
        }
        if x[0] > LEN - 1e-9 {
            let edge = |v: f64, l: f64| if v < 1e-9 || v > l - 1e-9 { 0.5 } else { 1.0 };
            let share = edge(x[1], WIDTH) * edge(x[2], HEIGHT) / (ny * nz) as f64;
            unit_load[data.dof(n, 2)] = -share;
            tip.push((n, share));
        }
    }

    let ctx = GpuContext::new()?;
    println!("device  : {}  [{precision:?}]", ctx.describe());
    println!(
        "model   : {name}, {} elems, {} dofs",
        data.num_elements(),
        data.num_dofs()
    );
    let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, precision)?;
    let mut model = Model {
        data,
        asm,
        bc,
        tol: match precision {
            Precision::F32 => 1e-4 * LEN,
            Precision::F64 => 1e-8 * LEN,
        },
    };

    // load steps
    let bending = YOUNG * WIDTH * HEIGHT.powi(3) / 12.0 / (LEN * LEN); // E I / L^2
    println!("\n                            deflection / L      shortening / L");
    println!("PL^2/EI  Newton    CG       FE   elastica       FE   elastica");
    let t = Instant::now();
    let (mut load, mut step) = (0.0, FIRST_STEP);
    while load < LOAD * (1.0 - 1e-9) {
        let next = (load + step).min(LOAD);
        let force = &mut model.data.field_mut(names::EXTERNAL_FORCE)?.data;
        for (f, u) in force.iter_mut().zip(&unit_load) {
            *f = next * bending * u;
        }
        model.asm.upload_field(&model.data, names::EXTERNAL_FORCE)?;

        let converged = model.data.field(names::DISPLACEMENT)?.data.clone();
        match model.solve() {
            Ok((newton, cg)) => {
                load = next;
                if newton <= 6 {
                    step *= 1.5;
                }
                let u = model.data.field(names::DISPLACEMENT)?;
                let mean = |c| tip.iter().map(|&(n, w)| w * u.get(n, c)).sum::<f64>() / LEN;
                let (w, s) = elastica(load);
                println!(
                    "{load:7.3}  {newton:6}  {cg:4}  {:7.4}    {w:7.4}  {:7.4}    {s:7.4}",
                    -mean(2),
                    -mean(0)
                );
            }
            Err(why) => {
                model.data.field_mut(names::DISPLACEMENT)?.data = converged;
                step *= 0.5;
                println!("{next:7.3}  {why}: retry with half the step");
                if step < 1e-3 * FIRST_STEP {
                    return Err(Error::Solver("load step too small".into()));
                }
            }
        }
    }
    println!("\nsolve   : {:.1} s", t.elapsed().as_secs_f64());

    // stresses and equilibrium at the solution
    let Model {
        mut data, asm, bc, ..
    } = model;
    asm.upload_field(&data, names::DISPLACEMENT)?;
    asm.assemble();
    asm.run_stage(Stage::PostProcess);
    asm.download_field(&mut data, "stress")?;
    let r = asm.download_residual()?;
    let reaction: f64 = bc
        .iter()
        .filter(|(d, _)| d % 3 == 2)
        .map(|(d, _)| r[*d])
        .sum();
    println!(
        "check   : reaction Fz = {reaction:.4e} N (load {:.4e} N)",
        LOAD * bending
    );
    if !total {
        asm.download_field(&mut data, "von_mises")?;
        let vm = data
            .field("von_mises")?
            .data
            .iter()
            .fold(0.0, |m, v| v.max(m));
        println!("result  : max von Mises (element average) {vm:.3e} Pa");
    }

    let file = "cantilever_finite_strain.vtk";
    io::write_vtk(&data, file).map_err(|e| Error::Mesh(e.to_string()))?;
    println!("wrote {file} (undeformed mesh; warp by `displacement` to see the shape)");
    Ok(())
}
