//! Run time on the CPU (one and all threads) and on the GPU (f32 and f64) for
//!
//! * `assembly`: K and R of a beam, for several elements and mesh sizes,
//! * `stress`: stress evaluation, i.e. von Mises stress from the element stresses,
//! * `solver`: PCG with the smoothed-aggregation AMG preconditioner,
//! * `analysis`: a complete linear analysis, from assembly to displacements.
//!
//! Every GPU result is compared with that of the CPU; the program fails if they
//! do not agree. With `--gpu-only`, f32 is compared with f64. Times are medians after one warm-up run.
//!
//! `--mem=6gb` runs a single mesh instead, the largest that fits into the memory.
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
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

#[path = "../examples/common/host.rs"]
mod host;

const HELP: &str = "\
Usage: cargo bench -- [group ...] [options]

Groups (default: all):
  assembly          stiffness matrix K and residual R
  stress            stress evaluation: von Mises stress of every element
  solver            PCG with AMG preconditioner, without its setup
  analysis          a complete linear analysis

Options:
  --quick           small meshes only, one to two minutes
  --large           adds a mesh of 256,000 Hex8 (2.5 GiB of memory without GPU)
  --mem 6gb         run only one mesh, the largest whose GPU memory stays below
                    this (gb, mb: powers of 1000; gib, mib: powers of 1024)
  --check           only tell whether the memory of the host is enough, by the
                    exit code, too: 0 if it is, 1 if not
  --ignore-host-memory
                    run even if the memory of the host does not seem enough
  --threads 1,4,8   CPU thread counts (default: 1 and all)
  --reps N          timed runs per entry (default: 3 to 50, for about 1 s)
  --cpu-only        do not use a GPU
  --gpu-only        do not time the CPU; f32 is then compared with f64 on the GPU
  --csv FILE        also write the results to FILE

Values can also be given as --mem=6gb.";

const GROUPS: [&str; 4] = ["assembly", "stress", "solver", "analysis"];
const RTOL: f64 = 1e-8;

struct Options {
    groups: Vec<String>,
    quick: bool,
    large: bool,
    mem: Option<u64>,
    check: bool,
    ignore_host_memory: bool,
    threads: Vec<usize>,
    reps: Option<usize>,
    cpu_only: bool,
    gpu_only: bool,
    csv: Option<String>,
}

impl Options {
    fn from_args() -> std::result::Result<Self, String> {
        let all = std::thread::available_parallelism().map_or(1, |n| n.get());
        let mut o = Self {
            groups: Vec::new(),
            quick: false,
            large: false,
            mem: None,
            check: false,
            ignore_host_memory: false,
            threads: vec![1, all],
            reps: None,
            cpu_only: false,
            gpu_only: false,
            csv: None,
        };
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            let (a, mut inline) = match a.split_once('=') {
                Some((name, v)) => (name.to_string(), Some(v.to_string())),
                None => (a, None),
            };
            let mut value =
                || (inline.take().or_else(|| args.next())).ok_or(format!("{a} needs a value"));
            let count = |s: &str| match s.trim().parse() {
                Ok(n) if n > 0 => Ok(n),
                _ => Err(format!("{a}: '{s}' is not a positive number")),
            };
            match a.as_str() {
                "--bench" => {} // passed by cargo
                "--quick" => o.quick = true,
                "--large" => o.large = true,
                "--check" => o.check = true,
                "--ignore-host-memory" => o.ignore_host_memory = true,
                "--cpu-only" => o.cpu_only = true,
                "--gpu-only" => o.gpu_only = true,
                "--mem" => o.mem = Some(parse_bytes(&value()?)?),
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
                g if GROUPS.contains(&g) => o.groups.push(g.into()),
                _ => return Err(format!("unknown argument '{a}'\n\n{HELP}")),
            }
            if let Some(v) = inline {
                return Err(format!("{a} takes no value, but got '{v}'"));
            }
        }
        if o.cpu_only && o.gpu_only {
            return Err("--cpu-only and --gpu-only exclude each other".into());
        }
        if o.mem.is_some() && (o.quick || o.large) {
            return Err("--mem chooses the mesh, so it excludes --quick and --large".into());
        }
        if o.groups.is_empty() {
            o.groups = GROUPS.map(String::from).to_vec();
        }
        o.threads.sort_unstable();
        o.threads.dedup();
        Ok(o)
    }
}

/// Bytes of e.g. `6gb`, `5.5GiB` or `800mb`.
fn parse_bytes(s: &str) -> std::result::Result<u64, String> {
    let lower = s.trim().to_lowercase();
    let digits = lower.trim_end_matches(|c: char| c.is_ascii_alphabetic());
    let unit = match &lower[digits.len()..] {
        "gb" | "g" => 1e9,
        "mb" | "m" => 1e6,
        "gib" => (1u64 << 30) as f64,
        "mib" => (1u64 << 20) as f64,
        _ => 0.0,
    };
    match digits.trim().parse::<f64>() {
        Ok(n) if n.is_finite() && n * unit > 0.0 => Ok((n * unit) as u64),
        _ => Err(format!("--mem: '{s}' is not a size such as 6gb or 800mb")),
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
            Element::Hex8 => ("Hex8", None, "h8_elastic"),
            Element::Hex8NeoHooke => ("Hex8 neo-Hooke", None, "h8_ul_neo_hooke"),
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

// ---- choosing a mesh for --mem ----

/// Memory in bytes that a group needs on one mesh, and whether its indices fit.
#[derive(Clone, Copy, Default)]
struct Need {
    /// All buffers that exist on the device at the same time.
    device: u64,
    /// The largest array that must be in a single buffer.
    largest: u64,
    /// The longest array; the device has 32-bit indices.
    entries: u64,
}

/// Upper bound of the device memory for a beam of `cells` Hex8, without
/// building it. `small` is the same model on any mesh, for its fields.
///
/// The assembler and K are exact. The size of the AMG hierarchy is only known
/// after its setup; the bounds hold for 4n x n x n cells with n = 2 to 44.
fn device_memory(small: &GlobalData, cells: [usize; 3], group: &str, p: Precision) -> Need {
    let real = match p {
        Precision::F32 => 4,
        Precision::F64 => 8,
    };
    let (elements, dofs, nnz) = beam_size(cells);

    // GpuAssembler: elem_ptr, connectivity, color list and map_ptr in one buffer
    let index = 4 * (11 * elements + 2);
    let map = (8 + 8 * 8) * elements;
    let fields = small.fields.iter().map(|(_, f)| {
        let entities = match f.spec.location {
            Location::Node => dofs / 3,
            Location::Element => elements,
            Location::Global => 1,
        };
        real * entities * f.spec.ncomp as u64
    });
    let fields = fields.sum::<u64>();
    let assembler = index + 4 * map + fields + real * (nnz + dofs);

    // GpuPcg: K and the AMG hierarchy, whose coarsest level is a dense inverse
    let hierarchy = nnz * 95 / 100;
    let coarse = AmgOptions::default().max_coarse as u64;
    // one column index per block: 3x3 in K, at least 3x3 in the hierarchy, which is in f32
    let indices = (nnz + hierarchy) / 9 + dofs + 1;
    let values = hierarchy + dofs * 3 / 2;
    let vectors = real * (dofs * 17 / 2 + 2 * coarse + coarse * coarse);
    // and K, which is in the buffer of the assembler if there is one
    let solver = 4 * (indices + values) + vectors;

    // K is downloaded buffer by buffer, each at most 2 GiB
    let download = (real * nnz).min(1 << 31);
    // wgpu fills buffers through others, which can be in GPU memory, too: at most
    // 64 MiB for the assembler, the same for the solver, and its vectors b and x
    let upload = |bytes: u64| bytes.min(64 << 20);
    let assembler_upload = upload(index + 4 * map + fields);
    let solver_upload = upload(real * nnz + solver - vectors) + 2 * real * dofs;
    let small_buffers = 1 << 20; // dispatch tables, scalars, 512 KiB of wgpu itself

    let whole = index.max(fields);
    let (device, largest, entries) = match group {
        "solver" => (
            real * nnz + solver + solver_upload,
            vectors,
            nnz.max(values),
        ),
        "analysis" => (
            assembler + assembler_upload + (solver + solver_upload).max(download),
            whole.max(vectors),
            map.max(nnz).max(values),
        ),
        // K is downloaded for the comparison
        "assembly" => (
            assembler + assembler_upload.max(download),
            whole,
            map.max(nnz),
        ),
        _ => (assembler + assembler_upload, whole, map.max(nnz)),
    };
    Need {
        device: device + small_buffers,
        largest,
        entries,
    }
}

/// Host memory in bytes that a group needs for a beam of Hex8. Measured per
/// element on up to 200,000 Hex8, and rounded up. With a GPU measured before the AMG setup
/// was changed to need less, so these are on the safe side.
fn host_memory(cells: [usize; 3], group: &str, with_gpu: bool) -> u64 {
    let per_element = match (group, with_gpu) {
        ("assembly" | "stress", false) => 13_000,
        ("assembly" | "stress", true) => 18_000,
        ("solver", false) => 10_000,
        ("solver", true) => 24_000,
        (_, false) => 18_000,
        (_, true) => 33_000,
    };
    let program = if with_gpu { 256 << 20 } else { 16 << 20 };
    beam_size(cells).0 * per_element + program
}

/// Print whether the host has enough memory for `cells`. `None` if the system
/// does not tell how much is available.
fn check_host_memory(cells: [usize; 3], groups: &[String], with_gpu: bool) -> Option<bool> {
    let need = groups.iter().map(|g| host_memory(cells, g, with_gpu));
    let need = need.max().unwrap_or(0) as usize;
    let enough = memory::host_has(need);
    let available = memory::available_host().map_or("an unknown amount".into(), memory::fmt_bytes);
    println!(
        "Host memory: needs about {}, {available} available: {}",
        memory::fmt_bytes(need),
        match enough {
            Some(true) => "enough",
            Some(false) => "NOT ENOUGH",
            None => "cannot tell",
        }
    );
    enough
}

/// Elements, dofs and nonzeros of K of a beam of Hex8.
fn beam_size(cells: [usize; 3]) -> (u64, u64, u64) {
    let [x, y, z] = cells.map(|n| n as u64);
    // a node is coupled with itself and its neighbours: 3 per direction, 2 at the ends
    let nnz = 9 * (3 * x + 1) * (3 * y + 1) * (3 * z + 1);
    (x * y * z, 3 * (x + 1) * (y + 1) * (z + 1), nnz)
}

/// The largest beam that all chosen groups can run in `budget` bytes of device
/// memory, and in f64 if the device supports it.
fn mesh_for_memory(
    budget: u64,
    groups: &[String],
    precision: Precision,
    ctx: Option<&GpuContext>,
) -> Result<[usize; 3]> {
    let cells = |n: usize| [4 * n, n, n];
    let small = Beam {
        element: Element::Hex8,
        cells: cells(1),
        bent: false,
    };
    let small = small.build()?.data;
    let need = |n: usize| {
        let all = groups
            .iter()
            .map(|g| device_memory(&small, cells(n), g, precision));
        all.fold(Need::default(), |a, b| Need {
            device: a.device.max(b.device),
            largest: a.largest.max(b.largest),
            entries: a.entries.max(b.entries),
        })
    };
    let limit = ctx.map_or(u64::MAX, |ctx| {
        let l = ctx.device.limits();
        l.max_storage_buffer_binding_size.min(l.max_buffer_size)
    });
    let allowed = |n: Need| n.largest <= limit && n.entries <= u32::MAX as u64;
    let size = |b: u64| memory::fmt_bytes(b as usize);

    const MIN: usize = 2;
    if need(MIN).device > budget || !allowed(need(MIN)) {
        return Err(Error::Input(format!(
            "--mem: the smallest mesh needs {} of GPU memory",
            size(need(MIN).device)
        )));
    }
    let mut n = MIN;
    while need(n + 1).device <= budget && allowed(need(n + 1)) {
        n += 1;
    }
    let c = cells(n);
    println!(
        "Mesh: {}x{}x{} Hex8, needs at most {} of GPU memory (--mem: {})",
        c[0],
        c[1],
        c[2],
        size(need(n).device),
        size(budget)
    );
    let next = need(n + 1);
    if next.device <= budget {
        let why = match next.largest > limit {
            true => format!(
                "the device allows only {} per buffer, and the next mesh needs {}",
                size(limit),
                size(next.largest)
            ),
            false => "the next mesh has more entries than 32-bit indices can count".into(),
        };
        println!("      NOTE: more would fit, but {why}.");
    }
    Ok(c)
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
    /// Largest deviation of the GPU from the CPU, or of f32 from f64 without the
    /// CPU, per precision.
    errors: Vec<Option<f64>>,
}

struct Bench {
    opt: Options,
    pools: Vec<ThreadPool>,
    gpu: Option<GpuContext>,
    precisions: Vec<Precision>,
    rows: Vec<Row>,
    failures: Vec<String>,
    /// Largest device memory seen by [`Bench::note_memory`].
    memory: AtomicU64,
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

    /// With `--mem`, record the device memory in use. Called where it peaks: when
    /// new buffers are filled, but their upload buffers not yet released.
    fn note_memory(&self, ctx: &GpuContext) {
        if self.opt.mem.is_some()
            && let Some(r) = ctx.device.generate_allocator_report()
        {
            self.memory.fetch_max(r.total_allocated_bytes, Relaxed);
        }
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
        // the result to compare with, and where it is from
        let mut reference: Option<(Vec<f64>, String)> = None;
        let cpu_pools = match self.opt.gpu_only {
            true => &[],
            false => &self.pools[..],
        };
        for pool in cpu_pools {
            let (t, result) = pool.install(|| cpu(self, beam.build()?))?;
            times.push(Ok(t));
            reference = Some((result, "the CPU".into()));
        }
        let mut errors = Vec::new();
        let mut gpu_times: Vec<Time> = Vec::new();
        let mut failures = Vec::new();
        // f64 first, because it is the reference if there is none from the CPU
        for &p in self.precisions.iter().rev() {
            let (Some(ctx), Some(pool)) = (&self.gpu, self.pools.last()) else {
                break;
            };
            match pool.install(|| gpu(self, beam.build()?, ctx, p)) {
                Ok((t, result)) => {
                    let run = format!("{group}, {}, {}", model.label, column(p));
                    if let Some((reference, from)) = &reference {
                        let e = deviation(&result, reference);
                        let tol = tol[(p == Precision::F64) as usize];
                        if e.is_nan() || e > tol {
                            failures.push(format!(
                                "{run}: deviates by {e:.1e} from {from}, allowed is {tol:.0e}"
                            ));
                        }
                        errors.push(Some(e));
                    } else {
                        if result.iter().any(|v| !v.is_finite()) {
                            failures.push(format!("{run}: the result is not finite"));
                        }
                        errors.push(None);
                        reference = Some((result, column(p)));
                    }
                    gpu_times.push(Ok(t));
                }
                // a buffer above the limit of the device is no failure
                Err(Error::Gpu(m))
                    if m.contains("storage buffer limit")
                        || m.contains("storage binding limit") =>
                {
                    gpu_times.push(Err("too large".into()));
                    errors.push(None);
                }
                Err(e) => {
                    failures.push(format!("{group}, {}, {}: {e}", model.label, column(p)));
                    gpu_times.push(Err("failed".into()));
                    errors.push(None);
                }
            }
        }
        times.extend(gpu_times.into_iter().rev());
        errors.reverse();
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
                b.note_memory(ctx);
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
                b.note_memory(ctx);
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
                b.note_memory(ctx);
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
                let mut warm_up = true;
                let t = b.time(|| {
                    asm.assemble();
                    let mut k = asm.download_stiffness()?;
                    if p == Precision::F32 {
                        // without this the deflection is off by 11 % on 80x20x20
                        k.restore_translations(3);
                    }
                    let (k, rhs) = system(&m, k, asm.download_residual()?);
                    let amg = Amg::for_model(&k, &m.data, &AmgOptions::default())?;
                    let pre = GpuPreconditioner::Amg(&amg);
                    let pcg = GpuPcg::sharing(ctx, &asm.stiffness_buffer(), &k, pre)?;
                    if std::mem::take(&mut warm_up) {
                        b.note_memory(ctx);
                    }
                    u.fill(0.0);
                    pcg.solve(&k, &rhs, &mut u, RTOL, 1000).map(|_| ())
                })?;
                Ok((t, u))
            },
        )
    }

    // ---- output ----

    /// Thread counts of the timed CPU runs.
    fn cpu_threads(&self) -> &[usize] {
        match self.opt.gpu_only {
            true => &[],
            false => &self.opt.threads,
        }
    }

    fn columns(&self) -> Vec<String> {
        let cpu = self.cpu_threads().iter().map(|n| format!("CPU {n} thr"));
        let gpu = self.precisions.iter().map(|&p| column(p));
        cpu.chain(gpu).collect()
    }

    /// Markdown, so that it can be pasted into an issue or the README.
    fn table(&self) -> String {
        let threads = self.cpu_threads();
        let num_cpu = threads.len();
        let mut head = vec!["elements".to_string(), "   dofs".into()];
        head.extend(self.columns().iter().map(|c| format!("{c} [ms]")));
        if num_cpu > 1 {
            head.push(format!("{} thr vs {}", threads[num_cpu - 1], threads[0]));
        }
        if let Some(most) = threads.last() {
            for &p in &self.precisions {
                head.push(format!("{} vs {most} thr", column(p)));
            }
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
                if let Some(cpu) = cpu.last() {
                    cells.extend(gpu.iter().map(|t| ratio(cpu, t)));
                }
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
                let gpu = i.checked_sub(self.cpu_threads().len());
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
    if opt.gpu_only && gpu.is_none() {
        return Err(Error::Input(
            "--gpu-only needs a GPU, and there is none".into(),
        ));
    }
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
    let (cpu, host) = host::describe();
    if opt.gpu_only {
        let most = opt.threads.last().unwrap_or(&1);
        println!("CPU: {cpu}; not timed, prepares the GPU runs with {most} thread(s)");
        if precisions.len() < 2 {
            println!(
                "     NOTE: without f64 on the GPU, there is nothing to compare the results with."
            );
        }
    } else {
        let threads = opt.threads.iter().map(|n| n.to_string());
        println!(
            "CPU: {cpu}; f64 on {} thread(s)",
            threads.collect::<Vec<_>>().join(" and ")
        );
    }
    println!("Host: {host}");
    let pool = |&n: &usize| ThreadPoolBuilder::new().num_threads(n).build().unwrap();
    let mut b = Bench {
        pools: opt.threads.iter().map(pool).collect(),
        opt,
        gpu,
        precisions,
        rows: Vec::new(),
        failures: Vec::new(),
        memory: AtomicU64::new(0),
    };

    use Element::*;
    let mut sizes = vec![[20, 5, 5], [40, 10, 10]];
    if !b.opt.quick {
        sizes = vec![[40, 10, 10], [80, 20, 20], [120, 30, 30]];
    }
    if b.opt.large {
        sizes.push([160, 40, 40]);
    }
    if let Some(budget) = b.opt.mem {
        // f64 needs more, so it decides; without a GPU, take the mesh of one with f64
        let p = b.precisions.last().copied().unwrap_or(Precision::F64);
        sizes = vec![mesh_for_memory(budget, &b.opt.groups, p, b.gpu.as_ref())?];
    }
    if let Some(&largest) = sizes.last() {
        let enough = check_host_memory(largest, &b.opt.groups, b.gpu.is_some());
        if b.opt.check {
            return Ok(enough != Some(false));
        }
        if enough == Some(false) && !b.opt.ignore_host_memory {
            return Err(Error::Input(
                "not enough host memory; choose a smaller --mem, fewer groups or --quick, or run \
                 anyway with --ignore-host-memory"
                    .into(),
            ));
        }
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
        if group == "assembly" && b.opt.mem.is_none() {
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
    if b.opt.gpu_only {
        let compared = match b.precisions.len() {
            2.. => "f32 was compared with f64 on the GPU",
            _ => "the results were not compared",
        };
        println!("Medians. The CPU was not timed; {compared}.");
    } else {
        println!("Medians; the last columns are speed-ups. The CPU always computes in f64.");
    }
    let used = b.memory.load(Relaxed);
    if let (Some(budget), 1..) = (b.opt.mem, used) {
        let size = |b: u64| memory::fmt_bytes(b as usize);
        println!("GPU memory used: {} of {}", size(used), size(budget));
        if used > budget {
            b.failures
                .push("more GPU memory used than --mem allows".into());
        }
    }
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
