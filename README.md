# Prisma — parallel finite element kernel in Rust

Prisma is the computational core of an FE code. All model data lives in flat global arrays that plugins can extend, and element residuals and stiffness matrices are assembled into the global system on the GPU. The GPU code is vendor-neutral through [`wgpu`](https://wgpu.rs) and WGSL compute shaders, so it runs on Vulkan, Metal, DX12, OpenGL/ES and WebGPU, on NVIDIA, AMD, Intel, Apple, mobile GPUs or software rasterisers.

```
src/
  field.rs        Field, FieldSpec, FieldRegistry   – named flat arrays (Node / Element / Global)
  data.rs         GlobalData                         – coords, CSR connectivity, blocks, fields
  sparsity.rs     CsrPattern, CsrMatrix              – global K pattern + element→CSR scatter map
  coloring.rs     ColorPlan                          – element coloring for race-free assembly
  kernel.rs       ElementKernel, CpuElementKernel    – element interface (WGSL + optional f64 host twin)
  plugin.rs       Plugin, PluginManager              – registers fields and kernels
  gpu/            GpuContext, GpuAssembler, codegen  – device buffers, WGSL generation, dispatch
  cpu.rs          host reference assembler
  solver.rs       Dirichlet elimination, Jacobi-PCG (f64)
  elements/       hex8_elastic  (8-node hex, small-strain isotropic elasticity, 2×2×2 Gauss)
  plugins/        von_mises     (post-processing kernel)
  io.rs           legacy VTK export of every field
```

## Global data

| Data | Storage |
|---|---|
| Nodal coordinates | field `coords` (Node × dim) |
| Element connectivity | `GlobalData::connectivity: Vec<u32>` + `elem_ptr` (CSR, so mixed element types fit in one vector) |
| Displacement / external load | fields `displacement`, `external_force` (Node × ndof) |
| Anything else | `data.register_field(FieldSpec::{node,element,global}(name, ncomp))` |

A field is one contiguous `Vec<f64>` laid out `data[entity * ncomp + comp]`. Plugins can register any number of fields. Registering the same name twice with the same layout returns the existing field, so independent plugins can share `stress` or `displacement`. A conflicting layout is an error.

## GPU assembly

1. **Arenas.** All fields are packed into one device buffer, the *field arena*. Connectivity, the color lists and the scatter-map offsets go into one `u32` *index arena*. The whole kernel therefore uses only six bindings, however many fields the plugins add.
2. **Code generation.** For every field, the prelude generates `<name>_get(i, c)` and `<name>_set(i, c, v)`. It also generates `node_of(e, a)`, `add_r(e, i, v)` and `add_k(e, i, j, v)`. An element plugin writes only `fn element_kernel(e: u32)`.
3. **Scatter map.** For each element entry `(i, j)`, the host precomputes its slot in the CSR value array, so `add_k` is a direct write on the device with no searching.
4. **Coloring.** Elements are greedily colored so that no two elements of one color share a node. Each color is one dispatch, so scatter-adds need no atomics. WGSL has no portable float atomics, and this also makes results bit-reproducible.
5. **Stages.** `assemble()` clears `K`, sets `R = −f_ext`, then runs all `Stage::Assemble` kernels. `run_stage(Stage::PostProcess)` runs the update kernels, such as stress recovery. `Stage::Custom("name")` is available for user stages.

**Precision.** Kernels are written against the generated alias `real`.

* **`Precision::F32` (default):** runs everywhere.
* **`Precision::F64`:** for adapters with `SHADER_F64` (most desktop Vulkan and DX12 GPUs; not Metal or WebGPU). Use it when residual accuracy matters: on the cantilever example, f32 leaves ~50 N of round-off in the free-dof residual and a 0.55 % error in the support reaction, while f64 leaves 7e-7 N and an exact reaction.

In WGSL, write `real(1.0)` rather than a bare literal inside `select(...)`.

## Writing a plugin

```rust
struct BodyForce;
impl ElementKernel for BodyForce {
    fn name(&self) -> &str { "hex8_body_force" }
    fn nodes_per_element(&self) -> Option<usize> { Some(8) }
    fn dim(&self) -> Option<usize> { Some(3) }
    fn fields(&self) -> Vec<FieldSpec> {            // auto-registered
        vec![FieldSpec::element("density", 1), FieldSpec::global("gravity", 3)]
    }
    fn wgsl(&self) -> String { r#"
        fn element_kernel(e: u32) {
            let rho = density_get(e, 0u);
            ...  add_r(e, 3u * a + i, -rho * gravity_get(0u, i) * w);
        }"#.into() }
}
struct BodyForcePlugin;
impl Plugin for BodyForcePlugin {
    fn name(&self) -> &str { "body-force" }
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> { vec![Arc::new(BodyForce)] }
}
```

The full version is in `examples/cantilever.rs`. Several kernels can run on the same block, for example `&["hex8_elastic", "hex8_body_force", "von_mises"]`. WGSL compile errors are reported with the offending source line.

## Usage

```rust
let (coords, conn) = mesh_gen::box_hex8(80, 6, 6, 10.0, 1.0, 1.0);
let mut data = GlobalData::new(3, 3, coords)?;
data.add_block("beam", 8, &conn, &["hex8_elastic", "von_mises"])?;
let mut plugins = PluginManager::new();
plugins.add(elements::ElasticityPlugin)?.add(plugins::VonMisesPlugin)?;
plugins.setup(&mut data)?;

let ctx = gpu::GpuContext::new()?;                   // honours WGPU_BACKEND / WGPU_ADAPTER_NAME
let asm = gpu::GpuAssembler::new(&ctx, &data, &plugins)?;
asm.assemble();
let (k, r) = (asm.download_stiffness()?, asm.download_residual()?);
// ... solve, update `displacement`, then:
asm.upload_field(&data, names::DISPLACEMENT)?;
asm.run_stage(Stage::PostProcess);
asm.download_field(&mut data, "von_mises")?;
```

```
cargo test --release
cargo run --release --example cantilever            # 80x6x6 steel cantilever under self-weight
cargo run --release --example cantilever -- --f64   # f64 device precision
```

## Verification (run on Mesa lavapipe, Vulkan)

| Test | Result |
|---|---|
| GPU vs f64 CPU reference, distorted mesh, heterogeneous material | rel. error 1.5e-7 (f32), 3e-16 (f64) |
| Displacement patch test (arbitrary linear field, distorted hexes) | nodal error < 1e-4 · u_max, uniform stress, interior R ≈ 0 |
| Coloring | no node shared within a color; 8 colors on structured hex |
| Multi-block vs single-block mesh | identical K |
| Cantilever under self-weight | tip deflection 0.989 × Euler–Bernoulli (f64) |

## Memory footprint

Every major container reports its own allocation as a `MemoryReport`, which prints as a table:

* `data.memory_report()`: connectivity and every field, including plugin fields (host, f64, allocated capacity).
* `asm.memory_report()`: every GPU buffer, with one line per field in the field arena, the transient readback staging buffer and the assembler's host copy of the CSR pattern. `asm.device_bytes()` gives persistent device memory.
* `k.memory_report("K")`: the downloaded CSR matrix.
* `memory::process_rss()`: current and peak resident memory of the process (Linux).

The cantilever example prints all of these at the end. For its 80×6×6 Hex8 mesh (11,907 dofs):

| | f32 device | f64 device |
|---|---|---|
| Host total (data + pattern + K + PCG) | 13.3 MiB | 13.3 MiB |
| GPU persistent buffers | 9.7 MiB | 13.0 MiB |
| GPU peak incl. readback staging | 12.7 MiB | 19.0 MiB |
| GPU per element | 4.5 KiB | 6.8 KiB |

The scatter map (`(nen·ndof)² × 4 B` = 2.25 KiB per Hex8) and `K` dominate device memory. On the host, the downloaded `K` in f64 dominates.

## Current limits and natural next steps

* The linear solve runs on the host (Jacobi-PCG). `device_buffers()` exposes the device `K` and `R` so a GPU Krylov solver can be chained without a round trip.
* The scatter map stores `(nen·ndof)²` `u32` per element (2.3 KB for Hex8). Index offsets are `u32`, which allows about 7 M Hex8 elements per assembler.
* Only one element formulation is included (Hex8 elasticity). Tet4, Hex20, 2-D elements and nonlinear materials go in as further plugins without core changes.
