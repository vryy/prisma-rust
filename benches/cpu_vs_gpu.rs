//! Run time on the CPU (one and all threads) and on the GPU (f32 and f64) for
//!
//! * `assembly`: K and R of a beam, for several elements and mesh sizes,
//! * `stress`: stress evaluation, i.e. von Mises stress from the element stresses,
//! * `solver`: PCG with the smoothed-aggregation AMG preconditioner,
//! * `analysis`: a complete linear analysis, from assembly to displacements.
//!
//! Every GPU result is compared with that of the CPU; the program fails if they
//! do not agree. Times are medians after one warm-up run.
//!
//! Run: `cargo bench -- [group ...] [options]`, see `--help`.

use prisma::amg::{Amg, AmgOptions};
use prisma::cpu::CpuAssembler;
use prisma::elements::{Hex8Plugin, Shape, SolidPlugin};
use prisma::gpu::{GpuAssembler, GpuContext, GpuPcg, GpuPreconditioner, Precision};
use prisma::materials::{LinearElastic, NeoHookean};
use prisma::plugins::VonMisesPlugin;
use prisma::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

const HELP: &str = "\
Usage: cargo bench -- [group ...] [options]

Groups (default: all):
  assembly          stiffness matrix K and residual R
  stress            stress evaluation: von Mises stress of every element
  solver            PCG with AMG preconditioner, without its setup
  analysis          a complete linear analysis

Options:
  --quick           small meshes only, one to two minutes
  --large           adds a mesh of 256,000 Hex8 (4.3 GiB of memory without GPU)
  --threads 1,4,8   CPU thread counts (default: 1 and all)
  --reps N          timed runs per entry (default: 3 to 50, for about 1 s)
  --cpu-only        do not use a GPU
  --csv FILE        also write the results to FILE";

const GROUPS: [&str; 4] = ["assembly", "stress", "solver", "analysis"];
const RTOL: f64 = 1e-8;

struct Options {
    groups: Vec<String>,
    quick: bool,
    large: bool,
    threads: Vec<usize>,
    reps: Option<usize>,
    cpu_only: bool,
    csv: Option<String>,
}

impl Options {
    fn from_args() -> std::result::Result<Self, String> {
        let all = std::thread::available_parallelism().map_or(1, |n| n.get());
        let mut o = Self {
            groups: Vec::new(),
            quick: false,
            large: false,
            threads: vec![1, all],
            reps: None,
            cpu_only: false,
            csv: None,
        };
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            let mut value = || args.next().ok_or(format!("{a} needs a value"));
            let count = |s: &str| match s.trim().parse() {
                Ok(n) if n > 0 => Ok(n),
                _ => Err(format!("{a}: '{s}' is not a positive number")),
            };
            match a.as_str() {
                "--bench" => {} // passed by cargo
                "--quick" => o.quick = true,
                "--large" => o.large = true,
                "--cpu-only" => o.cpu_only = true,
                "--threads" => {
                    o.threads = value()?
                        .split(',')
                        .map(count)
                        .collect::<std::result::Result<_, _>>()?
                }
                "--reps" => o.reps = Some(count(&value()?)?),
                "--csv" => o.csv = Some(value()?),
                "--help" | "-h" => {
                    println!("{HELP}");
                    std::process::exit(0);
                }
                g if GROUPS.contains(&g) => o.groups.push(a),
                _ => return Err(format!("unknown argument '{a}'\n\n{HELP}")),
            }
        }
        if o.groups.is_empty() {
            o.groups = GROUPS.map(String::from).to_vec();
        }
        o.threads.sort_unstable();
        o.threads.dedup();
        Ok(o)
    }
}

// ---- models ----

#[derive(Clone, Copy)]
enum Element {
    Hex8,
    Hex8NeoHooke,
    H20,
    T10,
}

/// Steel beam of 10 x 1 x 1 m with its weight as uniform nodal load, slightly
/// bent (so that the finite strain kernel has something to do) or straight.
#[derive(Clone, Copy)]
struct Beam {
    element: Element,
    cells: [usize; 3],
    bent: bool,
}

struct Model {
    label: String,
    data: GlobalData,
    plugins: PluginManager,
}

impl Beam {
    fn build(self) -> Result<Model> {
        let (element, n) = (self.element, self.cells);
        let l = [10.0, 1.0, 1.0];
        let (name, shape, kernel) = match element {
            Element::Hex8 => ("Hex8", None, "hex8_elastic"),
            Element::Hex8NeoHooke => ("Hex8 neo-Hooke", None, "hex8_ul_neo_hooke"),
            Element::H20 => ("H20", Some(Shape::H20), "h20_elastic"),
            Element::T10 => ("T10", Some(Shape::T10), "t10_elastic"),
        };
        let (coords, conn) = match shape {
            None => mesh_gen::box_hex8(n[0], n[1], n[2], l[0], l[1], l[2]),
            Some(s) => mesh_gen::box_mesh(s, n, l),
        };
        let mut data = GlobalData::new(3, 3, coords)?;
        let nodes = shape.map_or(8, |s| s.num_nodes());
        data.add_block("beam", nodes, &conn, &[kernel, "von_mises"])?;
        let mut plugins = PluginManager::new();
        match element {
            Element::Hex8NeoHooke => plugins.add(Hex8Plugin::with_kinematics(
                UpdatedLagrangian,
                NeoHookean::Spatial,
            )?)?,
            _ => match shape {
                None => plugins.add(Hex8Plugin::new(LinearElastic))?,
                Some(s) => plugins.add(SolidPlugin::new(s, LinearElastic))?,
            },
        };
        plugins.add(VonMisesPlugin)?;
        plugins.setup(&mut data)?;
        data.field_mut("youngs_modulus")?.fill(210e9);
        data.field_mut("poisson_ratio")?.fill(0.3);
        let weight = 7850.0 * 9.81 * 10.0 / data.num_nodes() as f64;
        for f in data.field_mut(names::EXTERNAL_FORCE)?.data.chunks_mut(3) {
            f[2] = -weight;
        }
        if self.bent {
            let x = data.coords().data.clone();
            let u = &mut data.field_mut(names::DISPLACEMENT)?.data;
            for (u, x) in u.chunks_mut(3).zip(x.chunks(3)) {
                u[2] = -2e-3 * x[0] * x[0];
                u[0] = 4e-3 * x[0] * (x[2] - 0.5);
            }
        }
        Ok(Model {
            label: format!("{name} {}x{}x{}", n[0], n[1], n[2]),
            data,
            plugins,
        })
    }
}

impl Model {
    /// Clamped at x = 0.
    fn dirichlet(&self) -> Vec<(usize, f64)> {
        (0..self.data.num_nodes())
            .filter(|&n| self.data.coords().get(n, 0) < 1e-12)
            .flat_map(|n| (0..3).map(move |c| (3 * n + c, 0.0)))
            .collect()
    }
}

// ---- measuring ----

/// One entry of the table: seconds, or why there are none.
type Time = std::result::Result<f64, String>;

struct Row {
    group: &'static str,
    label: String,
    elements: usize,
    dofs: usize,
    /// One per CPU thread count, then one per GPU precision.
    times: Vec<Time>,
    /// Largest deviation of the GPU from the CPU, per precision.
    errors: Vec<Option<f64>>,
}

struct Bench {
    opt: Options,
    pools: Vec<ThreadPool>,
    gpu: Option<GpuContext>,
    precisions: Vec<Precision>,
    rows: Vec<Row>,
    failures: Vec<String>,
}

/// Largest deviation relative to the largest entry; NaN if there is any.
fn deviation(a: &[f64], b: &[f64]) -> f64 {
    let max = |v: &mut dyn Iterator<Item = f64>| {
        v.fold(0.0f64, |m, v| match v.partial_cmp(&m) {
            Some(std::cmp::Ordering::Greater) => v,
            Some(_) => m,
            None => f64::NAN,
        })
    };
    max(&mut a.iter().zip(b).map(|(a, b)| (a - b).abs())) / max(&mut b.iter().map(|b| b.abs()))
}

fn column(precision: Precision) -> String {
    format!("GPU {precision:?}")
        .to_lowercase()
        .replace("gpu", "GPU")
}

impl Bench {
    /// Median time of `f` after one warm-up run.
    fn time(&self, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
        f()?;
        let start = Instant::now();
        let mut t = Vec::new();
        while match self.opt.reps {
            Some(n) => t.len() < n,
            None => t.len() < 3 || (t.len() < 50 && start.elapsed() < Duration::from_secs(1)),
        } {
            let t0 = Instant::now();
            f()?;
            t.push(t0.elapsed().as_secs_f64());
        }
        t.sort_by(f64::total_cmp);
        Ok((t[(t.len() - 1) / 2] + t[t.len() / 2]) / 2.0)
    }

    /// Measure one model. `cpu` runs in the pool of each thread count, `gpu` in
    /// the largest one, for what the host does. Both return the time and the
    /// result to compare, and build their own model, because plugins cannot be
    /// shared between threads; `tol` is the deviation allowed in f32 and f64.
    fn row(
        &mut self,
        group: &'static str,
        beam: Beam,
        tol: [f64; 2],
        cpu: impl Fn(&Self, Model) -> Result<(f64, Vec<f64>)> + Sync,
        gpu: impl Fn(&Self, Model, &GpuContext, Precision) -> Result<(f64, Vec<f64>)> + Sync,
    ) -> Result<()> {
        let model = beam.build()?;
        eprint!("{group}: {} ... ", model.label);
        let start = Instant::now();
        let mut times: Vec<Time> = Vec::new();
        let mut reference = Vec::new();
        for pool in &self.pools {
            let (t, result) = pool.install(|| cpu(self, beam.build()?))?;
            times.push(Ok(t));
            reference = result;
        }
        let mut errors = Vec::new();
        let mut failures = Vec::new();
        for &p in &self.precisions {
            let (Some(ctx), Some(pool)) = (&self.gpu, self.pools.last()) else {
                break;
            };
            match pool.install(|| gpu(self, beam.build()?, ctx, p)) {
                Ok((t, result)) => {
                    let e = deviation(&result, &reference);
                    let tol = tol[(p == Precision::F64) as usize];
                    if e.is_nan() || e > tol {
                        failures.push(format!(
                            "{group}, {}, {}: deviates by {e:.1e} from the CPU, allowed is {tol:.0e}",
                            model.label,
                            column(p),
                        ));
                    }
                    times.push(Ok(t));
                    errors.push(Some(e));
                }
                // a buffer above the limit of the device is no failure
                Err(Error::Gpu(m))
                    if m.contains("storage buffer limit")
                        || m.contains("storage binding limit") =>
                {
                    times.push(Err("too large".into()));
                    errors.push(None);
                }
                Err(e) => {
                    failures.push(format!("{group}, {}, {}: {e}", model.label, column(p)));
                    times.push(Err("failed".into()));
                    errors.push(None);
                }
            }
        }
        eprintln!("{:.1} s", start.elapsed().as_secs_f64());
        self.failures.extend(failures);
        self.rows.push(Row {
            group,
            label: model.label.clone(),
            elements: model.data.num_elements(),
            dofs: model.data.num_dofs(),
            times,
            errors,
        });
        Ok(())
    }

    // ---- groups ----

    fn assembly(&mut self, beam: Beam) -> Result<()> {
        // compares K; R is a small difference of large forces
        self.row(
            "assembly",
            beam,
            [1e-4, 1e-10],
            |b, m| {
                let mut data = m.data.clone();
                let mut asm = CpuAssembler::new(&data);
                let t = b.time(|| asm.assemble(&mut data, &m.plugins))?;
                Ok((t, asm.stiffness().values))
            },
            |b, m, ctx, p| {
                let asm = GpuAssembler::with_precision(ctx, &m.data, &m.plugins, p)?;
                let t = b.time(|| {
                    asm.assemble();
                    asm.sync()
                })?;
                Ok((t, asm.download_stiffness()?.values))
            },
        )
    }

    fn stress(&mut self, beam: Beam) -> Result<()> {
        self.row(
            "stress",
            beam,
            [1e-3, 1e-10],
            |b, m| {
                let mut data = m.data.clone();
                let mut asm = CpuAssembler::new(&data);
                asm.assemble(&mut data, &m.plugins)?;
                let t = b.time(|| asm.run_stage(&mut data, &m.plugins, Stage::PostProcess))?;
                Ok((t, data.field("von_mises")?.data.clone()))
            },
            |b, m, ctx, p| {
                let mut data = m.data.clone();
                let asm = GpuAssembler::with_precision(ctx, &data, &m.plugins, p)?;
                asm.assemble();
                let t = b.time(|| {
                    asm.run_stage(Stage::PostProcess);
                    asm.sync()
                })?;
                asm.download_field(&mut data, "von_mises")?;
                Ok((t, data.field("von_mises")?.data.clone()))
            },
        )
    }

    fn solver(&mut self, beam: Beam) -> Result<()> {
        let mut m = beam.build()?;
        let mut asm = CpuAssembler::new(&m.data);
        asm.assemble(&mut m.data, &m.plugins)?;
        let (k, rhs) = system(&m, asm.stiffness(), asm.residual());
        let data = m.data;
        drop(asm);
        self.row(
            "solver",
            beam,
            [1e-5, 1e-5],
            |b, _| {
                let mut amg = Amg::for_model(&k, &data, &AmgOptions::default())?;
                let mut u = vec![0.0; rhs.len()];
                let t = b.time(|| {
                    u.fill(0.0);
                    solver::pcg_with(&k, &rhs, &mut u, &mut amg, RTOL, 1000).map(|_| ())
                })?;
                Ok((t, u))
            },
            |b, _, ctx, p| {
                let amg = Amg::for_model(&k, &data, &AmgOptions::default())?;
                let pcg = GpuPcg::new(ctx, &k, GpuPreconditioner::Amg(&amg), p)?;
                let mut u = vec![0.0; rhs.len()];
                let t = b.time(|| {
                    u.fill(0.0);
                    pcg.solve(&k, &rhs, &mut u, RTOL, 1000).map(|_| ())
                })?;
                Ok((t, u))
            },
        )
    }

    /// K is assembled on the device, and the AMG hierarchy set up on the host in
    /// both cases. Sparsity, coloring and shaders of the assembler are reused.
    fn analysis(&mut self, beam: Beam) -> Result<()> {
        self.row(
            "analysis",
            beam,
            [1e-3, 1e-5],
            |b, m| {
                let mut data = m.data.clone();
                let mut asm = CpuAssembler::new(&data);
                let mut u = vec![0.0; data.num_dofs()];
                let t = b.time(|| {
                    asm.assemble(&mut data, &m.plugins)?;
                    let (k, rhs) = system(&m, asm.stiffness(), asm.residual());
                    let mut amg = Amg::for_model(&k, &data, &AmgOptions::default())?;
                    u.fill(0.0);
                    solver::pcg_with(&k, &rhs, &mut u, &mut amg, RTOL, 1000).map(|_| ())
                })?;
                Ok((t, u))
            },
            |b, m, ctx, p| {
                let asm = GpuAssembler::with_precision(ctx, &m.data, &m.plugins, p)?;
                let mut u = vec![0.0; m.data.num_dofs()];
                let t = b.time(|| {
                    asm.assemble();
                    let mut k = asm.download_stiffness()?;
                    if p == Precision::F32 {
                        // without this the deflection is off by 11 % on 80x20x20
                        k.restore_translations(3);
                    }
                    let (k, rhs) = system(&m, k, asm.download_residual()?);
                    let amg = Amg::for_model(&k, &m.data, &AmgOptions::default())?;
                    let pcg = GpuPcg::new(ctx, &k, GpuPreconditioner::Amg(&amg), p)?;
                    u.fill(0.0);
                    pcg.solve(&k, &rhs, &mut u, RTOL, 1000).map(|_| ())
                })?;
                Ok((t, u))
            },
        )
    }

    // ---- output ----

    fn columns(&self) -> Vec<String> {
        let cpu = self.opt.threads.iter().map(|n| format!("CPU {n} thr"));
        let gpu = self.precisions.iter().map(|&p| column(p));
        cpu.chain(gpu).collect()
    }

    /// Markdown, so that it can be pasted into an issue or the README.
    fn table(&self) -> String {
        let num_cpu = self.opt.threads.len();
        let most = self.opt.threads[num_cpu - 1];
        let mut head = vec!["elements".to_string(), "   dofs".into()];
        head.extend(self.columns().iter().map(|c| format!("{c} [ms]")));
        if num_cpu > 1 {
            head.push(format!("{most} thr vs {}", self.opt.threads[0]));
        }
        for &p in &self.precisions {
            head.push(format!("{} vs {most} thr", column(p)));
        }
        let mut out = String::new();
        for group in GROUPS {
            let rows: Vec<&Row> = self.rows.iter().filter(|r| r.group == group).collect();
            if rows.is_empty() {
                continue;
            }
            let width = rows.iter().map(|r| r.label.len()).max().unwrap_or(0);
            let width = width.max(group.len());
            let _ = write!(out, "\n| {group:<width$} |");
            head.iter().for_each(|h| out += &format!(" {h} |"));
            let _ = write!(out, "\n|{}|", "-".repeat(width + 2));
            (head.iter()).for_each(|h| out += &format!("{}:|", "-".repeat(h.len() + 1)));
            for r in rows {
                let mut cells = vec![r.elements.to_string(), r.dofs.to_string()];
                cells.extend(r.times.iter().map(|t| match t {
                    Ok(t) if *t < 0.1 => format!("{:.3}", 1e3 * t),
                    Ok(t) => format!("{:.0}", 1e3 * t),
                    Err(why) => why.clone(),
                }));
                let ratio = |base: &Time, t: &Time| match (base, t) {
                    (Ok(base), Ok(t)) => format!("{:.2}x", base / t),
                    _ => "-".into(),
                };
                let (cpu, gpu) = r.times.split_at(num_cpu);
                if num_cpu > 1 {
                    cells.push(ratio(&cpu[0], &cpu[num_cpu - 1]));
                }
                cells.extend(gpu.iter().map(|t| ratio(&cpu[num_cpu - 1], t)));
                let _ = write!(out, "\n| {:<width$} |", r.label);
                for (c, h) in cells.iter().zip(&head) {
                    let _ = write!(out, " {c:>w$} |", w = h.len());
                }
            }
            out.push('\n');
        }
        out
    }

    fn csv(&self) -> String {
        let mut out = String::from("group,case,elements,dofs,backend,seconds,deviation\n");
        for r in &self.rows {
            for (i, (column, t)) in self.columns().iter().zip(&r.times).enumerate() {
                let gpu = i.checked_sub(self.opt.threads.len());
                let e = gpu.and_then(|i| r.errors[i]);
                let _ = writeln!(
                    out,
                    "{},{},{},{},{column},{},{}",
                    r.group,
                    r.label,
                    r.elements,
                    r.dofs,
                    t.as_ref().map_or(String::new(), |t| format!("{t:e}")),
                    e.map_or(String::new(), |e| format!("{e:e}")),
                );
            }
        }
        out
    }
}

/// `K u = rhs` with the boundary conditions.
fn system(m: &Model, mut k: CsrMatrix, r: Vec<f64>) -> (CsrMatrix, Vec<f64>) {
    let mut rhs: Vec<f64> = r.iter().map(|r| -r).collect();
    solver::apply_dirichlet(&mut k, &mut rhs, &m.dirichlet());
    (k, rhs)
}

fn run(opt: Options) -> Result<bool> {
    let gpu = if opt.cpu_only {
        None
    } else {
        GpuContext::new()
            .inspect_err(|e| println!("skipping GPU: {e}"))
            .ok()
    };
    let mut precisions = Vec::new();
    if let Some(ctx) = &gpu {
        println!("GPU: {}", ctx.describe());
        precisions.push(Precision::F32);
        if ctx.supports_f64() {
            precisions.push(Precision::F64);
        }
        if ctx.adapter.get_info().device_type == wgpu::DeviceType::Cpu {
            println!(
                "     WARNING: this is a software renderer that runs on the CPU. The GPU times \
                 say nothing about a real GPU."
            );
        }
    }
    let threads = opt.threads.iter().map(|n| n.to_string());
    println!(
        "CPU: f64, {} thread(s)",
        threads.collect::<Vec<_>>().join(" and ")
    );
    let pool = |&n: &usize| ThreadPoolBuilder::new().num_threads(n).build().unwrap();
    let mut b = Bench {
        pools: opt.threads.iter().map(pool).collect(),
        opt,
        gpu,
        precisions,
        rows: Vec::new(),
        failures: Vec::new(),
    };

    use Element::*;
    let mut sizes = vec![[20, 5, 5], [40, 10, 10]];
    if !b.opt.quick {
        sizes = vec![[40, 10, 10], [80, 20, 20], [120, 30, 30]];
    }
    if b.opt.large {
        sizes.push([160, 40, 40]);
    }
    for group in GROUPS {
        if !b.opt.groups.iter().any(|g| g == group) {
            continue;
        }
        let bent = matches!(group, "assembly" | "stress");
        for &n in &sizes {
            let m = Beam {
                element: Hex8,
                cells: n,
                bent,
            };
            match group {
                "assembly" => b.assembly(m)?,
                "stress" => b.stress(m)?,
                "solver" => b.solver(m)?,
                _ => b.analysis(m)?,
            }
        }
        if group == "assembly" {
            // the other elements on one mesh, about as many nodes as Hex8
            let n = sizes[1];
            let half = n.map(|n| n / 2);
            for (element, cells) in [(Hex8NeoHooke, n), (H20, half), (T10, half)] {
                b.assembly(Beam {
                    element,
                    cells,
                    bent,
                })?;
            }
        }
    }

    println!("{}", b.table());
    println!("Medians; the last columns are speed-ups. The CPU always computes in f64.");
    if let Some(file) = &b.opt.csv {
        std::fs::write(file, b.csv()).map_err(|e| Error::Input(format!("{file}: {e}")))?;
        println!("Written to {file}");
    }
    for f in &b.failures {
        eprintln!("error: {f}");
    }
    Ok(b.failures.is_empty())
}

fn main() {
    let opt = Options::from_args().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    match run(opt) {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}
