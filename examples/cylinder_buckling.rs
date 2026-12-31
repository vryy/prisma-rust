//! Buckling of a thin cylinder that is pushed down along its axis, as a can on which
//! somebody steps, with the Kirchhoff-Love shell [`prisma::elements::KirchhoffLove`] on
//! NURBS.
//!
//! ```text
//!        | | | |  pushed down
//!      ===========               radius    100 mm      E  = 70000 MPa
//!       |       |                length    300 mm      nu = 0.3
//!       |       |  length        thickness 1 mm
//!       |       |
//!      ===========               both ends clamped in stiff plates
//! ```
//!
//! A perfect cylinder without clamped ends buckles at the classical stress [1]
//!
//! ```text
//! s = E t / (R sqrt(3 (1 - nu^2)))
//! ```
//!
//! Real cylinders carry much less, because the smallest dents matter: beyond the
//! buckling load the force falls steeply, and so does the shortening. The example
//! computes this in the two steps that are usual in practice:
//!
//! 1. **Perfect cylinder.** It is pushed down until `K` gets its first negative eigenvalue.
//!    There buckles branch off from the smooth shape. The eigenvector is their shape.
//! 2. **Imperfect cylinder.** The undeformed surface gets this shape with a small amplitude,
//!    `--imperfection` times the thickness, by default a tenth more at the
//!    bottom and less at the top (`--bias -0.1`; positive values are for the top). The
//!    arc-length method follows it over the largest force and beyond, where the buckles grow.
//!
//! The plates move without tilting and one quarter of the circumference is modelled, so the
//! number of waves around the cylinder is even. The strain is finite (updated Lagrangian, or
//! with `--total-lagrangian` total Lagrangian, which gives the same path but another stress in the
//! output, see below). The material has
//! von Mises plasticity, `--yield` and `--hardening`, or with `--elastic` it is
//! St. Venant-Kirchhoff. The perfect cylinder is always elastic.
//!
//! The buckles start in a ring at each clamped end. Without a bias both rings grow, but this
//! state (`--bias 0`) is unstable (`negative` is 1): a real cylinder has some difference between its ends, and
//! all further shortening goes to one of them.
//!
//! The two ends are not mirror images in the folds: with a positive bias the planes of symmetry
//! keep the dents of the second row equal, and the force stays too high.
//!
//! A long elastic cylinder has very many unstable states, with rings of dents at any height. The
//! path winds from one to the next, and `--max-steps` ends it. `--elastic --length 100` gets
//! through.
//!
//! # How far it is pushed
//!
//! **`--press <mm>` is the way of the upper plate**, by default 80 mm of the 300 mm. It is where
//! the path ends, not a load: the force is a result. On the way the plate can move up again for a
//! while, where the cylinder springs back. `--step` is the first step, relative to the
//! shortening at the classical load, 1.8 mm by default; the longest step is twice that, measured by
//! the displacement of the whole shell. `--max-steps` stops earlier.
//!
//! | `--press` | |
//! |---|---|
//! | 1 | over the largest force, at about 0.8 mm |
//! | 5.5 | a ring of dents, and the first of a second row |
//! | 80 | folds that lie on each other |
//!
//! # Contact
//!
//! Folds that touch each other or a plate push each other apart, without friction, see
//! [`prisma::contact::shell`]; `--no-contact` lets them go through each other.
//!
//! [1] Timoshenko and Gere, Theory of elastic stability (1961)
//!
//! Run: `cargo run --release --example cylinder_buckling -- [--cells <n>] [--degree <p>]
//! [--radius <mm>] [--length <mm>] [--thickness <mm>] [--imperfection <part of the thickness>]
//! [--bias <part>] [--yield <MPa>] [--hardening <MPa>] [--elastic]
//! [--press <mm>] [--no-contact] [--step <part>] [--max-steps <n>]
//! [--updated-lagrangian | --total-lagrangian] [--f32 | --f64] [--cpu] [--minres] [--vtk] [--out <folder>]
//! [--e <file>]`
//!
//! `--cells` is the number of elements around the quarter; along the axis they are as long
//! as they are wide.
//!
//! Assembly is on the GPU in f64 (`--f64`), or on the CPU if the GPU has none or with `--cpu`.
//! `--f32` is inaccurate for thin shells, and the cylinder buckles a little differently.
//!
//! Writes to `output/cylinder_buckling` or the folder of `--out`: `path.csv` with force,
//! shortening and dent, `mode.vtk` with the shape of the buckles, `path.vtk` with the last
//! point, and with `--vtk` a file for every step. `scripts/plot/cylinder_buckling.py` plots them.
//!
//! `--e <file>` writes the second step, the cylinder with its imperfection, as an input file, which
//! `prisma --i <file>` runs with `*STATIC, RIKS` and `*SHELL SELF CONTACT`. The buckling mode is computed
//! for it, but the path is not followed. Plates that are pushed far make the path sensitive to round-off: the file has 13
//! digits of each number, and beyond the first folds small differences can grow.
//!
//! # What is in the VTK files
//!
//! The surface is the undeformed middle surface of the quarter, in mm, with the imperfection
//! (`mode.vtk`: without). In ParaView, *Warp By Vector* with `displacement` and a factor of 1
//! shows the deformed shell, and *Reflect* the other quarters. Every element of the mesh is drawn
//! as 2x2 cells with the same values.
//!
//! | variable | at | |
//! |---|---|---|
//! | `displacement` | points | mm, x and y sideways, z along the axis. In `mode.vtk` the shape of the buckles, with a largest value of 1 inwards |
//! | `von_mises` | cells | MPa, von Mises stress of the Cauchy stress at the centre of the element, the larger value of the two faces. Not with `--total-lagrangian` |
//! | `stress_top`, `stress_bottom` | cells | MPa, stress on the inner (top) and the outer face (bottom) at the centre of the element, as xx, yy, zz, xy, yz, xz in the global axes. Cauchy stress; with `--total-lagrangian` the second Piola-Kirchhoff stress |
//! | `equivalent_plastic_strain` | cells | plastic strain that has accumulated, without unit: the mean over the volume of the element. The faces have more where the shell bends |
//! | `youngs_modulus`, `poisson_ratio`, `yield_stress`, `hardening_modulus`, `thickness` | cells | input, MPa and mm; the thickness is that of the undeformed shell |
//! | `hardening_strain` | cells | input, the plastic strain at which `yield_stress` holds: 0 |
//!
//! Where the material yields, `von_mises` is about `yield_stress + hardening_modulus *` the plastic
//! strain *on that face*, so it can be larger than the yield stress. `mode.vtk` has only the
//! displacement; the stresses there are zero.

#[path = "common/export.rs"]
mod export;
#[path = "common/host.rs"]
mod host;
#[path = "common/lagrangian.rs"]
mod lagrangian;
#[path = "common/mesh_args.rs"]
mod mesh_args;
#[path = "common/output.rs"]
mod output;
#[path = "common/precision.rs"]
mod precision;

use lagrangian::Strain;
use prisma::arc_length::{ArcLengthOptions, PathStep};
use prisma::contact::shell::ShellSelfContact;
use prisma::elements::shell::add_von_mises;
use prisma::elements::{KirchhoffLove, KirchhoffLovePlugin};
use prisma::gpu::GpuAssembler;
use prisma::ldl::SparseLdl;
use prisma::materials::{IsotropicHardening, MetalPlasticity, StVenantKirchhoff};
use prisma::memory::{MemSpace, fmt_bytes, process_rss};
use prisma::model::{Law, Material, Plasticity, ShellContact, StepProcedure};
use prisma::nurbs::{NurbsMesh, NurbsPart, Patch, arc};
use prisma::sparsity::CsrMatrix;
use prisma::statics::{self, LoadPath, PathSolver, Statics, StaticsOptions};
use prisma::*;
use std::cell::RefCell;
use std::f64::consts::{FRAC_PI_2, PI};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

const YOUNG: f64 = 70000.0;
const POISSON: f64 = 0.3;
/// Pressure for an overlap of the faces by the thickness, relative to Young's modulus.
const CONTACT_STIFFNESS: f64 = 0.1;
/// Longest step, relative to the first.
const MAX_STEP: f64 = 2.0;

struct Options {
    cells: usize,
    degree: usize,
    radius: f64,
    length: f64,
    thickness: f64,
    /// Amplitude relative to the thickness.
    imperfection: f64,
    /// How much larger it is at the top than in the middle, and smaller at the bottom. Negative
    /// for the other way round.
    bias: f64,
    yield_stress: Option<f64>,
    hardening: f64,
    /// How far the upper plate moves down, in mm.
    press: f64,
    /// First step, relative to the classical shortening.
    step: f64,
    max_steps: usize,
    strain: Strain,
    contact: bool,
    cpu: bool,
    minres: bool,
    vtk: bool,
}

impl Options {
    fn from_args() -> std::result::Result<Self, String> {
        let strain = Strain::from_args(&[Strain::Updated, Strain::Total]);
        let mut o = Self {
            cells: 24,
            degree: 3,
            radius: 100.0,
            length: 300.0,
            thickness: 1.0,
            imperfection: 0.1,
            bias: -0.1,
            yield_stress: Some(200.0),
            hardening: 500.0,
            press: 80.0,
            step: 0.3,
            max_steps: 400,
            strain: strain.map_err(|e| e.to_string())?,
            contact: true,
            cpu: false,
            minres: false,
            vtk: false,
        };
        let (mut elastic, mut plastic) = (false, false);
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            let mut number = |zero: bool| {
                let v = args.next().and_then(|v| v.parse::<f64>().ok());
                v.filter(|v| v.is_finite() && (*v > 0.0 || zero && *v == 0.0))
                    .ok_or(format!("{a} needs a positive number"))
            };
            match a.as_str() {
                "--radius" => o.radius = number(false)?,
                "--length" => o.length = number(false)?,
                "--thickness" => o.thickness = number(false)?,
                "--imperfection" => o.imperfection = number(false)?,
                "--bias" => {
                    let v = args.next().and_then(|v| v.parse::<f64>().ok());
                    o.bias = (v.filter(|v| v.abs() < 1.0))
                        .ok_or("--bias needs a number between -1 and 1")?;
                }
                "--yield" => {
                    o.yield_stress = Some(number(false)?);
                    plastic = true;
                }
                "--hardening" => {
                    o.hardening = number(true)?;
                    plastic = true;
                }
                "--elastic" => elastic = true,
                "--press" => o.press = number(false)?,
                "--no-contact" => o.contact = false,
                "--step" => o.step = number(false)?,
                "--cells" => o.cells = mesh_args::count(&a, &mut args)?,
                "--degree" => o.degree = mesh_args::count(&a, &mut args)?,
                "--max-steps" => o.max_steps = mesh_args::count(&a, &mut args)?,
                "--cpu" => o.cpu = true,
                "--minres" => o.minres = true,
                "--vtk" => o.vtk = true,
                // read by `output::folder` and `export::file`
                "--out" | "--e" => drop(args.next()),
                _ if Strain::FLAGS.contains(&a.as_str()) => {}
                _ if precision::FLAGS.contains(&a.as_str()) => _ = precision::wanted()?,
                _ => return Err(mesh_args::unknown(&a, "--cells <n>")),
            }
        }
        if !(2..=4).contains(&o.degree) {
            return Err("--degree must be 2, 3 or 4".into());
        }
        if o.press >= o.length {
            return Err("--press must be less than the length".into());
        }
        if elastic && plastic {
            return Err("--elastic has no --yield and --hardening".into());
        }
        if elastic {
            o.yield_stress = None;
        }
        Ok(o)
    }
    /// Buckling stress of the perfect cylinder without clamped ends.
    fn classical_stress(&self) -> f64 {
        YOUNG * self.thickness / (self.radius * (3.0 * (1.0 - POISSON * POISSON)).sqrt())
    }
    /// The force on the whole cylinder at this stress.
    fn classical_force(&self) -> f64 {
        2.0 * PI * self.radius * self.thickness * self.classical_stress()
    }
    fn classical_shortening(&self) -> f64 {
        self.classical_stress() / YOUNG * self.length
    }
    /// One quarter: `u` runs along the axis z from the bottom, `v` around it.
    fn mesh(&self) -> Result<NurbsMesh> {
        let quarter = arc(FRAC_PI_2);
        let width = FRAC_PI_2 * self.radius / self.cells as f64;
        let along = ((self.length / width).round() as usize).max(1);
        Patch::new([1, 2], |i, j| {
            let [x, y, w] = quarter[j];
            [
                self.radius * x,
                self.radius * y,
                i as f64 * self.length * w,
                w,
            ]
        })
        .refine(self.degree, [along, self.cells])
    }
    fn element(&self, plastic: bool) -> Result<KirchhoffLove> {
        let shell = match plastic {
            false => KirchhoffLove::finite_strain(self.degree, StVenantKirchhoff::Material),
            true => {
                let law = MetalPlasticity::finite_strain(IsotropicHardening::linear());
                KirchhoffLove::finite_strain(self.degree, law)
            }
        }?;
        Ok(match self.strain {
            Strain::Updated => shell.updated_lagrangian(),
            _ => shell,
        })
    }
}

struct Model {
    data: GlobalData,
    plugins: PluginManager,
    name: String,
}

impl Model {
    fn new(opts: &Options, mesh: &NurbsMesh, plastic: bool) -> Result<Self> {
        let shell = opts.element(plastic)?;
        let mut plugins = PluginManager::new();
        plugins.add(KirchhoffLovePlugin::from(shell.clone()))?;
        let mut data = GlobalData::new(3, 3, mesh.coords.clone())?;
        let elems = shell.add_block(&mut data, "cylinder", mesh)?;
        plugins.setup(&mut data)?;
        if opts.strain == Strain::Updated {
            // now, because the GPU assembler does not accept new fields later
            data.register_field(FieldSpec::element("von_mises", 1))?;
        }
        shell.init_block(&mut data, elems, mesh)?;
        data.field_mut("youngs_modulus")?.fill(YOUNG);
        data.field_mut("poisson_ratio")?.fill(POISSON);
        data.field_mut("thickness")?.fill(opts.thickness);
        if let (true, Some(y)) = (plastic, opts.yield_stress) {
            data.field_mut("yield_stress")?.fill(y);
            data.field_mut("hardening_modulus")?.fill(opts.hardening);
        }
        Ok(Self {
            data,
            plugins,
            name: shell.name().to_string(),
        })
    }
}

/// Dofs that are prescribed, and those that are equal to others.
struct Supports {
    /// With the displacement when the top has moved down by 1.
    prescribed: Vec<(usize, f64)>,
    ties: Vec<(usize, usize)>,
    /// Vertical dofs of the upper edge.
    top: Vec<usize>,
}

impl Supports {
    fn new(mesh: &NurbsMesh) -> Self {
        let [nu, nv] = mesh.size();
        let dof = |i: usize, j: usize, c: usize| 3 * mesh.node(i, j) + c;
        let mut value = std::collections::BTreeMap::new();
        for j in 0..nv {
            // A clamped edge does not move sideways and does not turn: there are no
            // rotations, so the row next to it does not move sideways either.
            for i in [0, 1, nu - 2, nu - 1] {
                value.insert(dof(i, j, 0), 0.0);
                value.insert(dof(i, j, 1), 0.0);
            }
            value.insert(dof(0, j, 2), 0.0);
            value.insert(dof(nu - 1, j, 2), -1.0);
        }
        // Planes of symmetry y = 0 and x = 0: the tangent across the edge stays normal to
        // the plane, so the other components are those of the next row.
        let mut ties = Vec::new();
        for i in 0..nu {
            for (edge, next, normal) in [(0, 1, 1), (nv - 1, nv - 2, 0)] {
                value.insert(dof(i, edge, normal), 0.0);
                for c in [1 - normal, 2] {
                    let tie = (dof(i, edge, c), dof(i, next, c));
                    // at the clamped edges both are prescribed
                    if !value.contains_key(&tie.0) {
                        ties.push(tie);
                    }
                }
            }
        }
        Self {
            prescribed: value.into_iter().collect(),
            ties,
            top: (0..nv).map(|j| dof(nu - 1, j, 2)).collect(),
        }
    }
    fn at(&self, shortening: f64) -> Vec<(usize, f64)> {
        let scaled = self.prescribed.iter().map(|&(d, v)| (d, shortening * v));
        scaled.collect()
    }
    /// Force of the upper plate on the whole cylinder.
    fn force(&self, residual: &[f64]) -> f64 {
        -4.0 * self.top.iter().map(|&d| residual[d]).sum::<f64>()
    }
}

/// Where buckles branch off from the smooth shape of the perfect cylinder.
struct Bifurcation {
    shortening: f64,
    force: f64,
    /// Displacement of the control points, with a largest value of 1 inwards.
    mode: Vec<f64>,
    /// Number of matrices that were factorised.
    matrices: usize,
}

/// `K` of the last assembly with the supports, ready for a solution.
fn factorise(k: &CsrMatrix, supports: &Supports) -> Result<(CsrMatrix, SparseLdl)> {
    let mut k = k.clone();
    let mut zero = vec![0.0; k.nrows()];
    solver::tie_dofs(&mut k, &mut zero, &supports.ties)?;
    solver::apply_dirichlet(&mut k, &mut zero, &supports.at(0.0));
    k.symmetrize();
    let f = SparseLdl::new(&k, 3)?;
    Ok((k, f))
}

/// Push the cylinder down in steps until `K` has a negative eigenvalue, and halve the last
/// step until the shortening there is known to 1e-5.
fn bifurcation(opts: &Options, mesh: &NurbsMesh, supports: &Supports) -> Result<Bifurcation> {
    let mut model = Model::new(opts, mesh, false)?;
    let mut matrices = 0;
    let unit = opts.classical_shortening();
    let (mut stable, mut step) = (0.0, 0.1 * unit);
    let mut unstable = f64::INFINITY;
    let mut state = model.data.field(names::DISPLACEMENT)?.data.clone();
    while unstable - stable > 1e-5 * unit {
        if stable > 5.0 * unit {
            return Err(Error::Solver("the perfect cylinder does not buckle".into()));
        }
        let shortening = stable + step;
        let prescribed = supports.at(shortening);
        // conjugate gradients would fail beyond the bifurcation
        let mut direct = |k: &CsrMatrix, _: &GlobalData, b: &[f64], x: &mut [f64]| {
            matrices += 1;
            let mut k = k.clone();
            k.symmetrize();
            SparseLdl::new(&k, 3)?.solve_refined(&k, b, x)?;
            Ok(0)
        };
        model.data.field_mut(names::DISPLACEMENT)?.data = state.clone();
        let options = StaticsOptions {
            tol: 1e-7,
            line_search: statics::LineSearch::Never,
            ..Default::default()
        };
        let solved = Statics::new(&mut model.data, &model.plugins, &prescribed)
            .ties(&supports.ties)
            .linear_solver(&mut direct)
            .solve(&options);
        let negative = match solved {
            Ok(_) => {
                let (k, _) = cpu::assemble(&mut model.data, &model.plugins)?;
                matrices += 1;
                factorise(&k, supports)?.1.negative()
            }
            // a step across the bifurcation need not converge
            Err(_) => usize::MAX,
        };
        if negative == 0 {
            stable = shortening;
            state = model.data.field(names::DISPLACEMENT)?.data.clone();
        } else {
            unstable = shortening;
        }
        if unstable.is_finite() {
            step = 0.5 * (unstable - stable);
        }
    }

    // inverse iteration for the eigenvector of the eigenvalue closest to zero
    model.data.field_mut(names::DISPLACEMENT)?.data = state;
    let (k, r) = cpu::assemble(&mut model.data, &model.plugins)?;
    let force = supports.force(&r);
    let (k, f) = factorise(&k, supports)?;
    matrices += 1;
    let mut free = vec![true; k.nrows()];
    supports.prescribed.iter().for_each(|p| free[p.0] = false);
    supports.ties.iter().for_each(|t| free[t.0] = false);
    let mut seed = 1u64;
    let mut mode: Vec<f64> = (free.iter())
        .map(|&free| {
            // any start will do, but the same in every run
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if free {
                (seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5
            } else {
                0.0
            }
        })
        .collect();
    for _ in 0..200 {
        let mut next = vec![0.0; mode.len()];
        f.solve_refined(&k, &mode, &mut next)?;
        let size = next.iter().map(|x| x * x).sum::<f64>().sqrt();
        next.iter_mut().for_each(|x| *x /= size);
        let along: f64 = next.iter().zip(&mode).map(|(a, b)| a * b).sum();
        mode = next;
        if 1.0 - along.abs() < 1e-12 {
            break;
        }
    }
    solver::copy_tied(&mut mode, &supports.ties)?;
    let deepest = (radial(mesh, &mode).into_iter())
        .fold(0.0, |m: f64, w| if w.abs() > m.abs() { w } else { m });
    mode.iter_mut().for_each(|x| *x /= -deepest);
    Ok(Bifurcation {
        shortening: stable,
        force,
        mode,
        matrices,
    })
}

/// Points for [`radial`] in each element and direction.
const SAMPLES: usize = 4;

/// Displacement away from the axis on a grid of points of the surface, first along the axis.
fn radial(mesh: &NurbsMesh, displacement: &[f64]) -> Vec<f64> {
    let [nu, nv] = mesh.n.map(|n| SAMPLES * n);
    let mut w = Vec::with_capacity((nu + 1) * (nv + 1));
    for j in 0..=nv {
        for i in 0..=nu {
            let (u, v) = (i as f64 / nu as f64, j as f64 / nv as f64);
            let [x, y, _]: [f64; 3] = mesh.eval(&mesh.coords, u, v);
            let [dx, dy, _]: [f64; 3] = mesh.eval(displacement, u, v);
            w.push((x * dx + y * dy) / x.hypot(y));
        }
    }
    w
}

/// Waves around the whole cylinder, at the height of the deepest dent, and half waves along
/// the axis beside it.
fn waves(mesh: &NurbsMesh, mode: &[f64]) -> (usize, usize) {
    let w = radial(mesh, mode);
    let row = SAMPLES * mesh.n[0] + 1;
    let deepest = (0..w.len()).fold(0, |m, i| if w[i] < w[m] { i } else { m });
    // ripples below a tenth of the deepest dent do not count
    let changes = |w: &mut dyn Iterator<Item = f64>| {
        let (mut last, mut n) = (0.0, 0);
        for w in w.filter(|w| w.abs() > 0.1) {
            n += usize::from(w * last < 0.0);
            last = w;
        }
        n
    };
    let around = changes(&mut w.iter().copied().skip(deepest % row).step_by(row));
    let start = deepest / row * row;
    let along = changes(&mut w[start..start + row].iter().copied());
    (2 * around, along + 1)
}

fn max(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |m, v| m.max(*v))
}

/// Get the stresses and the plastic strain of the last assembly into `data`, and add the von
/// Mises stress.
fn results(opts: &Options, asm: Option<&GpuAssembler>, data: &mut GlobalData) -> Result<()> {
    if let Some(asm) = asm {
        let mut fields = vec!["stress_top", "stress_bottom"];
        fields.extend(opts.yield_stress.map(|_| "equivalent_plastic_strain"));
        for name in fields {
            asm.download_field(data, name)?;
        }
    }
    match opts.strain {
        Strain::Updated => add_von_mises(data),
        // it makes sense only for the Cauchy stress
        _ => Ok(()),
    }
}

fn write_vtk(mesh: &NurbsMesh, data: &GlobalData, path: &Path) -> Result<()> {
    let part = NurbsPart {
        mesh: mesh.clone(),
        nodes: (0..data.num_nodes() as u32).collect(),
        elements: (0..data.num_elements() as u32).collect(),
    };
    io::write_vtk_nurbs(data, &[part], path).map_err(|e| cannot_write(path, e))
}

fn cannot_write(path: &Path, e: std::io::Error) -> Error {
    Error::Input(format!("cannot write {}: {e}", path.display()))
}

fn main() -> Result<()> {
    let opts = Options::from_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let file = export::file()?;
    let perfect = opts.mesh()?;
    let supports = Supports::new(&perfect);
    let (unit, classical) = (opts.classical_shortening(), opts.classical_force());

    println!(
        "cylinder  : radius {} mm, length {} mm, thickness {} mm, radius / thickness = {}",
        opts.radius,
        opts.length,
        opts.thickness,
        opts.radius / opts.thickness
    );
    match opts.yield_stress {
        None => println!("material  : St. Venant-Kirchhoff, E = {YOUNG} MPa, nu = {POISSON}"),
        Some(y) => println!(
            "material  : von Mises, E = {YOUNG} MPa, nu = {POISSON}, yield stress {y} MPa, hardening modulus {} MPa",
            opts.hardening
        ),
    }
    println!(
        "mesh      : a quarter, {} elements along the axis x {} around, NURBS of degree {}, {} dofs",
        perfect.n[0],
        perfect.n[1],
        opts.degree,
        perfect.coords.len()
    );
    println!(
        "classical : {classical:.0} N on the whole cylinder ({:.1} MPa), at a shortening of {unit:.4} mm",
        opts.classical_stress()
    );

    let timer = Instant::now();
    let b = bifurcation(&opts, &perfect, &supports)?;
    let (around, along) = waves(&perfect, &b.mode);
    println!(
        "
1. Perfect cylinder, elastic, on the CPU: {} matrices, {:.1} s
buckles at: {:.0} N = {:.3} of the classical load, shortening {:.4} mm = {:.3} of the classical one
shape     : {around} waves around the cylinder, {along} half waves along it",
        b.matrices,
        timer.elapsed().as_secs_f64(),
        b.force,
        b.force / classical,
        b.shortening,
        b.shortening / unit
    );
    // the results of this example are not needed for a file
    let folder = match &file {
        Some(_) => None,
        None => Some(output::folder("cylinder_buckling")?),
    };
    let mut shape = Model::new(&opts, &perfect, false)?.data;
    (shape.field_mut(names::DISPLACEMENT)?.data).copy_from_slice(&b.mode);
    if let Some(folder) = &folder {
        write_vtk(&perfect, &shape, &folder.join("mode.vtk"))?;
    }

    let mut mesh = perfect.clone();
    let amplitude = opts.imperfection * opts.thickness;
    for (x, m) in mesh.coords.chunks_mut(3).zip(b.mode.chunks(3)) {
        let part = 1.0 + opts.bias * (2.0 * x[2] / opts.length - 1.0);
        (x.iter_mut().zip(m)).for_each(|(x, m)| *x += amplitude * part * m);
    }
    let model = Model::new(&opts, &mesh, opts.yield_stress.is_some())?;
    match (file, folder) {
        (None, Some(folder)) => follow(&opts, &mesh, model, &supports, &b, &folder),
        (Some(file), _) => export::write(&deck(&opts, &mesh, &model.data, &supports)?, &file),
        (None, None) => unreachable!("one of them is given"),
    }
}

/// The path of the imperfect cylinder as a model for an input file (`--e`).
fn deck(
    opts: &Options,
    mesh: &NurbsMesh,
    data: &GlobalData,
    supports: &Supports,
) -> Result<prisma::model::Model> {
    let material = Material {
        law: Some(Law::Elastic {
            young: YOUNG,
            poisson: POISSON,
        }),
        // a straight line, far beyond the strain that is reached
        plasticity: opts.yield_stress.map(|y| {
            let far = 10.0;
            Plasticity::Mises(match opts.hardening > 0.0 {
                true => vec![(y, 0.0), (y + far * opts.hardening, far)],
                false => vec![(y, 0.0)],
            })
        }),
        ..Default::default()
    };
    let (prescribed, ties) = (supports.at(opts.press), &supports.ties);
    let mut m = io::abaqus::shell::model(data, Some(mesh), material, &prescribed, ties)?;
    m.title = "Buckling of a thin cylinder (mm, N, MPa)\n\
         A quarter. The force on the whole cylinder is 4 times that of the upper plate.\n\
         The dents of the imperfection are in the coordinates.\n\
         Written by the example cylinder_buckling with --e"
        .into();
    if opts.contact {
        let node = |dof: usize| ((dof / 3) as u32, dof % 3);
        let bottom = 3 * mesh.node(0, 0) + 2;
        m.contact = Some(ShellContact {
            stiffness: CONTACT_STIFFNESS * YOUNG / opts.thickness,
            mirrored: [true, true, false],
            plates: vec![(node(bottom), true), (node(supports.top[0]), false)],
        });
    }
    // its force is among the results of the program
    let plate = supports.top.iter().map(|d| (d / 3) as u32).collect();
    m.node_sets.insert("PLATE".into(), plate);
    let step = m.step.as_mut().expect("the shell model has a step");
    step.name = "PRESS".into();
    step.procedure = StepProcedure::Riks;
    step.nlgeom = true;
    step.max_increments = Some(opts.max_steps);
    let first = opts.step * opts.classical_shortening() / opts.press;
    step.increments = prisma::model::Increments {
        initial: first,
        period: 1.0,
        min: 1e-4 * first,
        max: MAX_STEP * first,
    };
    Ok(m)
}

/// The path of the imperfect cylinder, with a table, a summary and the files.
fn follow(
    opts: &Options,
    mesh: &NurbsMesh,
    model: Model,
    supports: &Supports,
    perfect: &Bifurcation,
    folder: &Path,
) -> Result<()> {
    let Model {
        mut data,
        plugins,
        name,
    } = model;
    let (unit, classical) = (opts.classical_shortening(), opts.classical_force());
    // f32 is inaccurate for thin shells, so not by default
    let (ctx, precision) = precision::device(opts.cpu, precision::Default::F64OrCpu)?;
    precision::warn_if_thin(precision);
    let asm = match &ctx {
        Some(c) => Some(GpuAssembler::with_precision(c, &data, &plugins, precision)?),
        None => None,
    };
    let contact = match opts.contact {
        true => {
            let stiffness = CONTACT_STIFFNESS * YOUNG / opts.thickness;
            // the planes of symmetry, so that opposite walls can touch as well
            let contact = ShellSelfContact::new(mesh, opts.thickness, stiffness)?
                .plate(3 * mesh.node(0, 0) + 2, true)
                .plate(supports.top[0], false);
            Some(RefCell::new(contact.mirrored(0).mirrored(1)))
        }
        false => None,
    };
    let options = ArcLengthOptions {
        first_load: opts.step * unit / opts.press,
        // a thin shell is limited by round-off, about 1e-16 (radius / thickness)^2
        tol: precision::tolerance(precision, 1e-7, 1e-4),
        max_step: MAX_STEP,
        ..Default::default()
    };
    println!(
        "
2. Imperfect cylinder, with dents of {} mm = {} of the thickness in this shape,
   {}
element   : {name}, Kirchhoff-Love, 3 dofs per control point
strain    : {}
assembly  : {} [{precision:?}]",
        opts.imperfection * opts.thickness,
        opts.imperfection,
        match opts.bias {
            0.0 => "the same at both ends".to_string(),
            b if b > 0.0 => format!("{b} times more at the top and less at the bottom"),
            b => format!("{} times more at the bottom and less at the top", -b),
        },
        opts.strain.describe(),
        (ctx.as_ref()).map_or("CPU".into(), |c| c.describe()),
    );
    host::print(10);
    println!(
        "solver    : {}

The upper plate is moved down with the arc-length method, which also follows the cylinder
where it springs back. Every step starts along the tangent of the path, with a given length.
Newton's method then corrects displacement and shortening together.
  shortening   of the cylinder in mm
  force        of the plate on the whole cylinder in N
  / classical  the same relative to the classical buckling load
  dent         largest displacement towards the axis in mm
  contacts     points at which the shell touches itself or a plate, of {}
  negative     negative eigenvalues of K: 0 is stable while the plate is held, 1 or more
               unstable; `-` if the solver does not count them
  corrections  Newton corrections until the last one is below {:.0e} of the displacement
  cuts         how often the step was halved and tried again",
        match (opts.minres, &ctx) {
            (true, Some(_)) => "MINRES with SA-AMG on the GPU, AMG setup on the CPU",
            (true, None) => "MINRES with SA-AMG on the CPU",
            (false, _) => "direct (LDL) on the CPU",
        },
        contact.as_ref().map_or(0, |c| c.borrow().points()),
        options.tol,
    );
    if opts.minres {
        println!(
            "  minres       MINRES iterations of all linear systems in the step, in brackets the
               mean for one; two systems for each correction, one for the tangent"
        );
    }
    let minres = if opts.minres { "  minres" } else { "" };
    println!(
        "\nstep  shortening       force  / classical        dent  contacts  negative  corrections  cuts{minres}"
    );

    let csv_path = folder.join("path.csv");
    let failed = |e| cannot_write(&csv_path, e);
    let mut csv = std::fs::File::create(&csv_path).map_err(failed)?;
    writeln!(
        csv,
        "shortening,force,shortening_over_classical,force_over_classical,dent,contacts,negative_eigenvalues,minres_iterations\n0,0,0,0,0,0,0,0"
    )
    .map_err(failed)?;

    let timer = Instant::now();
    let mut solver: Box<PathSolver> = match (opts.minres, &ctx) {
        (true, Some(c)) => Box::new(statics::solve_amg_minres_gpu(c, precision)),
        (true, None) => Box::new(statics::solve_amg_minres),
        (false, _) => Box::new(statics::solve_direct),
    };
    let prescribed = supports.at(opts.press);
    // shared, to count the points in contact after each step
    let mut shared = contact.as_ref();
    let mut path = LoadPath::new(&mut data, &plugins, &prescribed)?
        .ties(&supports.ties)?
        .gpu(asm.as_ref())
        .linear_solver(&mut *solver);
    if let Some(contact) = &mut shared {
        path = path.interaction(contact);
    }
    let (mut touched, mut overlap): (Option<f64>, f64) = (None, 0.0);
    let mut steps: Vec<PathStep> = Vec::new();
    // shortening, force
    let mut points = vec![[0.0; 2]];
    while path.load() < 1.0 && steps.len() < opts.max_steps {
        let s = path.step(&options)?;
        if opts.yield_stress.is_some() {
            match &asm {
                Some(asm) => asm.run_stage(COMMIT_STATE),
                None => {
                    cpu::run_stage(path.data_mut(), &plugins, COMMIT_STATE)?;
                }
            }
        }
        steps.push(s);
        let (down, force) = (s.load * opts.press, supports.force(path.reactions()));
        points.push([down, force]);
        let u = &path.data().field(names::DISPLACEMENT)?.data;
        let dent = radial(mesh, u)
            .into_iter()
            .fold(0.0, |m: f64, w| if -w > m { -w } else { m });
        let touching = contact.as_ref().map_or(0, |c| c.borrow().contacts());
        if let Some(contact) = &contact {
            overlap = contact.borrow().overlap().max(overlap);
        }
        if touching > 0 {
            touched.get_or_insert(down);
        }
        let negative = s.negative.map_or("-".into(), |n| n.to_string());
        print!(
            "{:4}  {down:10.5}  {force:10.1}  {:11.4}  {dent:10.4}  {touching:>8}  {negative:>8}  {:11}  {:4}",
            steps.len(),
            force / classical,
            s.iterations,
            s.cuts
        );
        let its = s.linear_iterations;
        if opts.minres {
            print!("  {its:6} ({})", its / s.systems);
        }
        println!();
        writeln!(
            csv,
            "{down},{force},{},{},{dent},{touching},{negative},{its}",
            down / unit,
            force / classical
        )
        .map_err(failed)?;
        if opts.vtk {
            let file = folder.join(format!("step_{:04}.vtk", steps.len()));
            results(opts, asm.as_ref(), path.data_mut())?;
            write_vtk(mesh, path.data(), &file)?;
        }
    }

    let sum = |f: fn(&PathStep) -> usize| steps.iter().map(f).sum::<usize>();
    println!("\n================ summary ================\n");
    println!(
        "solve     : {} steps, {} corrections, {} cuts, {} matrices, {:.1} s",
        steps.len(),
        sum(|s| s.iterations),
        sum(|s| s.cuts),
        sum(|s| s.solves),
        timer.elapsed().as_secs_f64()
    );
    if opts.minres {
        let n = sum(|s| s.linear_iterations);
        println!("            {n} MINRES iterations");
    }
    if path.load() < 1.0 {
        println!(
            "            stopped after --max-steps {} before the end of the path",
            opts.max_steps
        );
    }
    println!(
        "perfect   : buckles at {:.0} N, {:.3} of the classical load",
        perfect.force,
        perfect.force / classical
    );
    // the first maximum; later ones belong to other buckles
    let peak = (1..points.len() - 1).find(|&i| points[i + 1][1] < points[i][1]);
    match peak {
        Some(i) => {
            let force = maximum([points[i - 1], points[i], points[i + 1]]);
            println!(
                "imperfect : largest force {force:.0} N, {:.3} of the classical load, {:.3} of the perfect cylinder",
                force / classical,
                force / perfect.force
            );
            let least = points[i..].iter().map(|p| p[1]).fold(f64::MAX, f64::min);
            println!(
                "            falls to {least:.0} N, {:.3} of the classical load",
                least / classical
            );
        }
        None => println!("imperfect : the force has no maximum up to here"),
    }
    if let Some(contact) = &contact {
        let first = touched.map_or("the folds touch nothing".into(), |mm| {
            format!("folds touch from a shortening of {mm:.1} mm")
        });
        println!(
            "contact   : {first}; largest overlap of the faces {:.1} % of the thickness, now {} points",
            100.0 * overlap / opts.thickness,
            contact.borrow().contacts()
        );
    }
    if let Some((count, seconds, report)) = path.preconditioner_report() {
        println!("AMG       : {count} setups, {seconds:.2} s in total. The last one:");
        (report.lines()).for_each(|line| println!("            {line}"));
    }
    let memory = path.memory_report();
    drop(path);
    results(opts, asm.as_ref(), &mut data)?;
    if opts.strain == Strain::Updated {
        let largest = max(&data.field("von_mises")?.data);
        println!(
            "stress    : largest von Mises stress {largest:.1} MPa, at the faces of the shell"
        );
    }
    if opts.yield_stress.is_some() {
        let p = &data.field("equivalent_plastic_strain")?.data;
        println!(
            "plastic   : largest equivalent plastic strain {:.3e} (mean of an element)",
            max(p)
        );
    }
    write_vtk(mesh, &data, &folder.join("path.vtk"))?;
    println!("output    : {}", folder.display());
    println!(
        "            path.vtk and mode.vtk hold the undeformed quarter with
              displacement               mm
              von_mises                  MPa, larger value of both faces{}
              stress_top, stress_bottom  MPa, {} stress on the inner and outer face,
                                         xx yy zz xy yz xz
              equivalent_plastic_strain  mean of the element (with plasticity)
              and the input of the material. mode.vtk has only the displacement.",
        match opts.strain {
            Strain::Updated => "",
            _ => " (only with --updated-lagrangian)",
        },
        match opts.strain {
            Strain::Updated => "Cauchy",
            _ => "2nd Piola-Kirchhoff",
        }
    );
    print!("\n{memory}");
    let per_dof = |space| fmt_bytes(memory.total(space) / data.num_dofs());
    print!("  per dof: host {}", per_dof(MemSpace::Host));
    if asm.is_some() {
        print!(", device {}", per_dof(MemSpace::Device));
    }
    println!();
    if let Some((_, peak)) = process_rss() {
        let driver = if ctx.is_some() {
            ", with the GPU driver"
        } else {
            ""
        };
        println!("  process: peak {} resident{driver}", fmt_bytes(peak));
    }
    Ok(())
}

/// Largest force of the parabola through three points of the path, over their distance along
/// it, because the shortening may turn back between them.
fn maximum(p: [[f64; 2]; 3]) -> f64 {
    let scale = p[1].map(f64::abs);
    let distance =
        |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]) / scale[0]).hypot((a[1] - b[1]) / scale[1]);
    let (l, r) = (-distance(p[0], p[1]), distance(p[1], p[2]));
    let (fl, fr) = (p[0][1] - p[1][1], p[2][1] - p[1][1]);
    // f = f1 + b s + a s^2
    let a = (fl / l - fr / r) / (l - r);
    let b = fl / l - a * l;
    match a < 0.0 {
        true => p[1][1] - b * b / (4.0 * a),
        false => p[1][1],
    }
}
