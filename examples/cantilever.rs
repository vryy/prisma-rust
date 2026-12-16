//! Steel cantilever under self-weight, assembled on the GPU.
//!
//! Shows a *user-defined plugin* (`BodyForcePlugin`) that
//!   * adds a global field `gravity` and an elemental field `density`, and
//!   * contributes a second assembly kernel on the same element block,
//!
//! without touching the core library.
//!
//! The linear system is solved with SA-AMG-preconditioned CG (`--jacobi` for
//! the point-Jacobi preconditioner instead), on the CPU or, with `--gpu-solve`,
//! on the GPU (AMG setup stays on the CPU; the iteration runs on the device in
//! the assembly precision, with f64 iterative refinement in f32 mode).
//!
//! Run: `cargo run --release --example cantilever [nx ny nz] [--f64] [--jacobi] [--gpu-solve]`

use prisma::amg::{Amg, AmgOptions};
use prisma::gpu::{GpuAssembler, GpuContext, GpuPcg, GpuPreconditioner, Precision};
use prisma::*;
use std::sync::Arc;
use std::time::Instant;

// ------------------------------------------------------------ user plugin ---
struct BodyForce;

impl ElementKernel for BodyForce {
    fn name(&self) -> &str {
        "hex8_body_force"
    }
    fn nodes_per_element(&self) -> Option<usize> {
        Some(8)
    }
    fn dim(&self) -> Option<usize> {
        Some(3)
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            FieldSpec::element("density", 1),
            FieldSpec::global("gravity", 3),
        ]
    }
    fn wgsl(&self) -> String {
        // consistent body load  f_a = integral(N_a rho g) dV  (external, so subtracted from R)
        r#"
fn bf_sign(a: u32) -> vec3<real> {
    return vec3<real>(select(real(-1.0), real(1.0), ((a + 1u) & 2u) != 0u),
                     select(real(-1.0), real(1.0), (a & 2u) != 0u),
                     select(real(-1.0), real(1.0), a >= 4u));
}
fn element_kernel(e: u32) {
    let rho = density_get(e, 0u);
    let g = vec3<real>(gravity_get(0u, 0u), gravity_get(0u, 1u), gravity_get(0u, 2u));
    var x: array<vec3<real>, 8>;
    for (var a = 0u; a < 8u; a++) {
        let n = node_of(e, a);
        x[a] = vec3<real>(coords_get(n, 0u), coords_get(n, 1u), coords_get(n, 2u));
    }
    var wn: array<real, 8>;
    for (var q = 0u; q < 8u; q++) {
        let xi = bf_sign(q) * 0.5773502691896258;
        var c0 = vec3<real>(0.0); var c1 = vec3<real>(0.0); var c2 = vec3<real>(0.0);
        for (var a = 0u; a < 8u; a++) {
            let s = bf_sign(a);
            c0 += x[a] * (0.125 * s.x * (1.0 + s.y * xi.y) * (1.0 + s.z * xi.z));
            c1 += x[a] * (0.125 * s.y * (1.0 + s.x * xi.x) * (1.0 + s.z * xi.z));
            c2 += x[a] * (0.125 * s.z * (1.0 + s.x * xi.x) * (1.0 + s.y * xi.y));
        }
        let detj = dot(c0, cross(c1, c2));
        for (var a = 0u; a < 8u; a++) {
            let s = bf_sign(a);
            wn[a] += 0.125 * (1.0 + s.x * xi.x) * (1.0 + s.y * xi.y) * (1.0 + s.z * xi.z) * detj;
        }
    }
    for (var a = 0u; a < 8u; a++) {
        for (var i = 0u; i < 3u; i++) { add_r(e, 3u * a + i, -rho * g[i] * wn[a]); }
    }
}
"#
        .into()
    }
}

struct BodyForcePlugin;
impl Plugin for BodyForcePlugin {
    fn name(&self) -> &str {
        "body-force"
    }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        vec![Arc::new(BodyForce)]
    }
}

// ------------------------------------------------------------------- main ---
fn main() -> Result<()> {
    let f64_mode = std::env::args().any(|a| a == "--f64");
    let jacobi = std::env::args().any(|a| a == "--jacobi");
    let gpu_solve = std::env::args().any(|a| a == "--gpu-solve");
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let (nx, ny, nz) = if args.len() == 3 {
        (args[0], args[1], args[2])
    } else {
        (80, 6, 6)
    };
    let (len, b, h) = (10.0, 1.0, 1.0);
    let (young, nu, rho, grav) = (210e9, 0.3, 7850.0, 9.81);

    // global data
    let (coords, conn) = mesh_gen::box_hex8(nx, ny, nz, len, b, h);
    let mut data = GlobalData::new(3, 3, coords)?;
    data.add_block(
        "beam",
        8,
        &conn,
        &["hex8_elastic", "hex8_body_force", "von_mises"],
    )?;

    let mut plugins = PluginManager::new();
    plugins
        .add(elements::ElasticityPlugin)?
        .add(plugins::VonMisesPlugin)?
        .add(BodyForcePlugin)?;
    plugins.setup(&mut data)?;
    data.field_mut("youngs_modulus")?.fill(young);
    data.field_mut("poisson_ratio")?.fill(nu);
    data.field_mut("density")?.fill(rho);
    data.field_mut("gravity")?
        .data
        .copy_from_slice(&[0.0, 0.0, -grav]);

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
        "mesh    : {} elems, {} dofs, nnz(K) = {}, {} colors  (setup {:.0} ms)",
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
            bc.extend((0..3).map(|c| (data.dof(n, c), 0.0)));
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
        .filter(|(d, _)| d % 3 == 2)
        .map(|(d, _)| r[*d])
        .sum();

    let tip = (0..data.num_nodes())
        .filter(|&n| (data.coords().get(n, 0) - len).abs() < 1e-9)
        .map(|n| data.field(names::DISPLACEMENT).unwrap().get(n, 2))
        .sum::<f64>()
        / ((ny + 1) * (nz + 1)) as f64;
    let q = rho * grav * b * h;
    let inertia = b * h.powi(3) / 12.0;
    let tip_beam = -q * len.powi(4) / (8.0 * young * inertia);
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
