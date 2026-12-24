//! Steel cantilever under self-weight, assembled on the GPU.
//!
//! Shows a *user-defined plugin* (`BodyForcePlugin`) that
//!   * adds a global field `gravity` and an elemental field `density`,
//!   * contributes a second assembly kernel on the same element block, and
//!   * fills tables with the shape functions, so that one kernel serves all shapes,
//!
//! without touching the core library.
//!
//! The linear system is solved with SA-AMG-preconditioned CG (`--jacobi` for
//! the point-Jacobi preconditioner instead), on the CPU or, with `--gpu-solve`,
//! on the GPU (AMG setup stays on the CPU; the iteration runs on the device in
//! the assembly precision, with f64 iterative refinement in f32 mode).
//!
//! Run: `cargo run --release --example cantilever [nx ny nz] [--shape <name>] [--f64] [--jacobi] [--gpu-solve]`
//!
//! `--shape` is `hex8` (default), `h20`, `h27`, `t4`, `t10`, or in plane strain
//! `q4`, `q8`, `q9`; `hex8r`, `h20r`, `h27r`, `t10r`, `q8r` and `q9r` use reduced
//! integration. `nx ny nz` are cells along the length, width and height; a cell
//! has six tetrahedra, and 2-D ignores `ny`.

mod common;

use common::Element;
use prisma::amg::{Amg, AmgOptions};
use prisma::elements::{Hex8, Shape, Solid};
use prisma::gpu::{GpuAssembler, GpuContext, GpuPcg, GpuPreconditioner, Precision};
use prisma::materials::LinearElastic;
use prisma::*;
use std::sync::Arc;
use std::time::Instant;

// ------------------------------------------------------------ user plugin ---
/// Self-weight for any element: `f_a = integral(N_a rho g) dV`.
struct BodyForce {
    name: String,
    dim: usize,
    nen: usize,
    /// At each integration point: weight, and for each node the shape function
    /// followed by its derivatives in natural coordinates.
    points: Vec<(f64, Vec<[f64; 4]>)>,
}

impl BodyForce {
    fn new(element: Element) -> Self {
        let points = match element.shape {
            Some(s) => (s.quadrature().into_iter())
                .map(|(x, w)| {
                    let (n, d) = s.eval(x);
                    let rows = n.iter().zip(&d).map(|(n, d)| [*n, d[0], d[1], d[2]]);
                    (w, rows.collect())
                })
                .collect(),
            None => hex8_points(),
        };
        Self {
            name: format!("{}_body_force", element.name()),
            dim: element.dim(),
            nen: element.num_nodes(),
            points,
        }
    }
}

/// Trilinear shape functions at 2x2x2 points. The corners of the H20 are those
/// of the Hex8.
fn hex8_points() -> Vec<(f64, Vec<[f64; 4]>)> {
    let corners = Shape::H20.node_coords()[..8].to_vec();
    let at = |q: &[f64; 3]| {
        let x = q.map(|v| v / 3f64.sqrt());
        let row = |s: &[f64; 3]| {
            let f = [0, 1, 2].map(|i| 0.5 * (1.0 + s[i] * x[i]));
            let d = s.map(|s| 0.5 * s);
            [
                f[0] * f[1] * f[2],
                d[0] * f[1] * f[2],
                f[0] * d[1] * f[2],
                f[0] * f[1] * d[2],
            ]
        };
        (1.0, corners.iter().map(row).collect())
    };
    corners.iter().map(at).collect()
}

impl ElementKernel for BodyForce {
    fn name(&self) -> &str {
        &self.name
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some(self.nen)
    }
    fn dim(&self) -> Option<usize> {
        Some(self.dim)
    }
    fn fields(&self) -> Vec<FieldSpec> {
        let nqp = self.points.len();
        let mut fields = vec![
            FieldSpec::element("density", 1),
            FieldSpec::global("gravity", self.dim),
            FieldSpec::global("bf_weight", nqp),
            FieldSpec::global("bf_shape", nqp * self.nen * 4),
        ];
        if self.dim == 2 {
            fields.push(FieldSpec::element("thickness", 1).with_default(1.0));
        }
        fields
    }
    fn init_fields(&self, data: &mut GlobalData) -> Result<()> {
        data.field_mut("bf_weight")?.data = self.points.iter().map(|p| p.0).collect();
        let shape = self.points.iter().flat_map(|p| p.1.as_flattened().to_vec());
        data.field_mut("bf_shape")?.data = shape.collect();
        Ok(())
    }
    fn wgsl(&self) -> String {
        let thickness = match self.dim {
            2 => "thickness_get(e, 0u)",
            _ => "1.0",
        };
        // the load is external, so it is subtracted from R
        format!(
            "const NEN: u32 = {}u;\nconst NQP: u32 = {}u;\n{}",
            self.nen,
            self.points.len(),
            r#"
fn element_kernel(e: u32) {
    var x: array<vec3<real>, NEN>;
    for (var a = 0u; a < NEN; a++) {
        let n = node_of(e, a);
        for (var c = 0u; c < DIM; c++) { x[a][c] = coords_get(n, c); }
    }
    var wn: array<real, NEN>;   // integral(N_a) dV
    for (var q = 0u; q < NQP; q++) {
        var c0 = vec3<real>(0.0); var c1 = vec3<real>(0.0); var c2 = vec3<real>(0.0);
        if (DIM == 2u) { c2.z = 1.0; }
        for (var a = 0u; a < NEN; a++) {
            let i = 4u * (q * NEN + a);
            c0 += x[a] * bf_shape_get(0u, i + 1u);
            c1 += x[a] * bf_shape_get(0u, i + 2u);
            c2 += x[a] * bf_shape_get(0u, i + 3u);
        }
        let dv = dot(c0, cross(c1, c2)) * bf_weight_get(0u, q);
        for (var a = 0u; a < NEN; a++) { wn[a] += bf_shape_get(0u, 4u * (q * NEN + a)) * dv; }
    }
    let rho = density_get(e, 0u) * THICKNESS;
    for (var a = 0u; a < NEN; a++) {
        for (var i = 0u; i < DIM; i++) { add_r(e, DIM * a + i, -rho * gravity_get(0u, i) * wn[a]); }
    }
}
"#
            .replace("THICKNESS", thickness)
        )
    }
}

struct BodyForcePlugin(Element);
impl Plugin for BodyForcePlugin {
    fn name(&self) -> &str {
        "body-force"
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![Arc::new(BodyForce::new(self.0))]
    }
}

// ------------------------------------------------------------------- main ---
fn main() -> Result<()> {
    let f64_mode = std::env::args().any(|a| a == "--f64");
    let jacobi = std::env::args().any(|a| a == "--jacobi");
    let gpu_solve = std::env::args().any(|a| a == "--gpu-solve");
    let element = Element::from_args()?;
    let cells = element.cells([80, 6, 6]);
    let (len, b, h) = (10.0, 1.0, 1.0);
    let (young, nu, rho, grav) = (210e9, 0.3, 7850.0, 9.81);

    // global data; the height is the last coordinate
    let dim = element.dim();
    let up = dim - 1;
    let mut plugins = PluginManager::new();
    let kernel = element.add_to(
        &mut plugins,
        || Ok(Hex8::new(LinearElastic)),
        |s| Ok(Solid::new(s, LinearElastic)),
    )?;
    plugins
        .add(plugins::VonMisesPlugin)?
        .add(BodyForcePlugin(element))?;

    let (coords, conn) = element.mesh(cells, [len, b, h]);
    let mut data = GlobalData::new(dim, dim, coords)?;
    let body_force = format!("{}_body_force", element.name());
    let kernels = [&kernel, &body_force, "von_mises"];
    data.add_block("beam", element.num_nodes(), &conn, &kernels)?;
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(young);
    data.field_mut("poisson_ratio")?.fill(nu);
    data.field_mut("density")?.fill(rho);
    if dim == 2 {
        data.field_mut("thickness")?.fill(b);
    }
    data.field_mut("gravity")?.data[up] = -grav;

    let names: Vec<_> = data
        .fields
        .iter()
        .map(|(_, f)| format!("{}({:?}x{})", f.spec.name, f.spec.location, f.ncomp()))
        .collect();
    println!("plugins : {:?}", plugins.plugin_names());
    println!("fields  : {}", names.join(", "));

    // GPU setup
    let ctx = GpuContext::new()?;
    let precision = if f64_mode {
        Precision::F64
    } else {
        Precision::F32
    };
    println!(
        "device  : {}  [{precision:?}, f64 supported: {}]",
        ctx.describe(),
        ctx.supports_f64()
    );
    let t = Instant::now();
    let asm = GpuAssembler::with_precision(&ctx, &data, &plugins, precision)?;
    println!(
        "mesh    : {kernel}, {} elems, {} dofs, nnz(K) = {}, {} colors  (setup {:.0} ms)",
        data.num_elements(),
        data.num_dofs(),
        asm.pattern().nnz(),
        asm.colors_per_block[0],
        t.elapsed().as_secs_f64() * 1e3
    );

    // assemble on GPU
    asm.assemble();
    asm.sync()?;
    let t = Instant::now();
    const REPS: usize = 5;
    for _ in 0..REPS {
        asm.assemble();
    }
    asm.sync()?;
    println!(
        "assembly: {:.2} ms per K+R assembly on GPU",
        t.elapsed().as_secs_f64() * 1e3 / REPS as f64
    );

    // one Newton step (exact for linear elasticity): K du = -R, du = 0 on x = 0
    let mut k = asm.download_stiffness()?;
    let mut rhs: Vec<f64> = asm.download_residual()?.iter().map(|r| -r).collect();
    let mut bc = Vec::new();
    for n in 0..data.num_nodes() {
        if data.coords().get(n, 0) < 1e-12 {
            bc.extend((0..dim).map(|c| (data.dof(n, c), 0.0)));
        }
    }
    solver::apply_dirichlet(&mut k, &mut rhs, &bc);
    let mut du = vec![0.0; data.num_dofs()];
    let t = Instant::now();
    let mut amg = if jacobi {
        None
    } else {
        Some(Amg::for_model(&k, &data, &AmgOptions::default())?)
    };
    let mut gpu_solver_mem = None;
    let (where_, its, note) = if gpu_solve {
        let pre = match &amg {
            Some(m) => GpuPreconditioner::Amg(m),
            None => GpuPreconditioner::Jacobi,
        };
        let g = GpuPcg::new(&ctx, &k, pre, precision)?;
        let st = g.solve(&k, &rhs, &mut du, 1e-10, 20_000)?;
        gpu_solver_mem = Some(g.memory_report());
        let note = format!(
            ", {} device solve(s), true ‖r‖/‖b‖ = {:.1e}{}",
            st.refinements,
            st.rel_residual,
            if st.converged {
                ""
            } else {
                " (f64 round-off floor)"
            }
        );
        ("GPU", st.iterations, note)
    } else {
        let st = match &mut amg {
            Some(m) => solver::pcg_with(&k, &rhs, &mut du, m, 1e-10, 1_000)?,
            None => solver::pcg(&k, &rhs, &mut du, 1e-10, 20_000)?,
        };
        ("CPU", st.iterations, String::new())
    };
    println!(
        "solve   : {where_} {}-PCG {its} its in {:.0} ms (incl. setup){note}",
        if jacobi { "Jacobi" } else { "SA-AMG" },
        t.elapsed().as_secs_f64() * 1e3
    );
    if let Some(m) = &amg {
        for line in m.report().lines() {
            println!("          {line}");
        }
    }
    for (u, d) in data
        .field_mut(names::DISPLACEMENT)?
        .data
        .iter_mut()
        .zip(&du)
    {
        *u += d;
    }

    // re-assemble at the new state (residual check + stresses), post-process
    asm.upload_field(&data, names::DISPLACEMENT)?;
    asm.assemble();
    asm.run_stage(Stage::PostProcess);
    let r = asm.download_residual()?;
    for f in ["stress", "von_mises"] {
        asm.download_field(&mut data, f)?;
    }
    let free_res = (0..data.num_dofs())
        .filter(|d| !bc.iter().any(|(b, _)| b == d))
        .map(|d| r[d].abs())
        .fold(0.0, f64::max);
    let reaction_z: f64 = bc
        .iter()
        .filter(|(d, _)| d % dim == up)
        .map(|(d, _)| r[*d])
        .sum();

    let end: Vec<usize> = (0..data.num_nodes())
        .filter(|&n| (data.coords().get(n, 0) - len).abs() < 1e-9)
        .collect();
    let u = data.field(names::DISPLACEMENT)?;
    let tip = end.iter().map(|&n| u.get(n, up)).sum::<f64>() / end.len() as f64;
    let q = rho * grav * b * h;
    let inertia = b * h.powi(3) / 12.0;
    let tip_beam = -q * len.powi(4) / (8.0 * element.beam_modulus(young, nu) * inertia);
    let vm_max = data
        .field("von_mises")?
        .data
        .iter()
        .cloned()
        .fold(0.0, f64::max);

    println!(
        "check   : max |R| at free dofs = {free_res:.2e} N, reaction Fz = {reaction_z:.4e} N (weight {:.4e} N)",
        q * len
    );
    println!(
        "result  : tip deflection {tip:.4e} m (Euler-Bernoulli {tip_beam:.4e} m, ratio {:.3})",
        tip / tip_beam
    );
    println!(
        "          max von Mises (element average) {:.3e} Pa",
        vm_max
    );

    io::write_vtk(&data, "cantilever.vtk").map_err(|e| Error::Mesh(e.to_string()))?;
    println!("wrote cantilever.vtk");

    // ------------------------------------------------------ memory report ---
    use prisma::memory::{MemSpace, MemoryReport, fmt_bytes, process_rss};
    println!("\n================ memory footprint ================\n");
    let host_data = data.memory_report();
    let gpu_mem = asm.memory_report();
    let mut sys = k.memory_report("Global stiffness K + solver");
    let n = data.num_dofs();
    sys.add(
        "rhs, du",
        MemSpace::Host,
        2 * n * 8,
        format!("f64: 2 x {n}"),
    );
    if let Some(m) = &amg {
        sys.add(
            "PCG work vectors",
            MemSpace::Host,
            4 * n * 8,
            format!("f64: r, z, p, Ap (4 x {n})"),
        );
        sys.extend(m.memory_report());
    } else {
        sys.add(
            "PCG work vectors",
            MemSpace::Host,
            5 * n * 8,
            format!("f64: r, z, p, Ap, diag^-1 (5 x {n})"),
        );
    }
    sys.add(
        "Dirichlet list",
        MemSpace::Host,
        bc.capacity() * std::mem::size_of::<(usize, f64)>(),
        format!("{} dofs", bc.len()),
    );
    println!("{host_data}\n{gpu_mem}\n{sys}");
    let solver_dev = gpu_solver_mem
        .as_ref()
        .map_or(0, |r| r.total(MemSpace::Device));
    if let Some(r) = &gpu_solver_mem {
        println!("{r}");
    }

    let mut all = MemoryReport::new("Summary");
    all.add(
        "global data",
        MemSpace::Host,
        host_data.total(MemSpace::Host),
        "",
    );
    all.add(
        "assembler (host side)",
        MemSpace::Host,
        gpu_mem.total(MemSpace::Host),
        "",
    );
    all.add(
        "linear system + solver",
        MemSpace::Host,
        sys.total(MemSpace::Host),
        "",
    );
    all.add(
        "persistent GPU buffers",
        MemSpace::Device,
        asm.device_bytes(),
        "",
    );
    if solver_dev > 0 {
        all.add("GPU solver buffers", MemSpace::Device, solver_dev, "");
    }
    let gpu_peak = gpu_mem.total(MemSpace::Device) + solver_dev;
    all.add(
        "transient staging (peak)",
        MemSpace::Device,
        gpu_peak - asm.device_bytes() - solver_dev,
        "",
    );
    print!("{all}");
    let ne = data.num_elements();
    println!(
        "  per element: host {} | GPU {}    per dof: host {} | GPU {}",
        fmt_bytes(all.total(MemSpace::Host) / ne),
        fmt_bytes(gpu_peak / ne),
        fmt_bytes(all.total(MemSpace::Host) / n),
        fmt_bytes(gpu_peak / n)
    );
    if let Some((rss, peak)) = process_rss() {
        println!(
            "  process RSS: current {}, peak {}  (includes GPU driver; a software",
            fmt_bytes(rss),
            fmt_bytes(peak)
        );
        println!("               driver such as lavapipe keeps \"GPU\" buffers in host RAM)");
    }
    Ok(())
}
