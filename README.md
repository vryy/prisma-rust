# Prisma — massively parallel finite element kernel in Rust

[![Tests](https://github.com/vryy/prisma-rust/actions/workflows/tests.yml/badge.svg?branch=master)](https://github.com/vryy/prisma-rust/actions/workflows/tests.yml?query=branch%3Amaster)
[![Nightly](https://github.com/vryy/prisma-rust/actions/workflows/nightly.yml/badge.svg?branch=master)](https://github.com/vryy/prisma-rust/actions/workflows/nightly.yml?query=branch%3Amaster)

Prisma is the computational core of an FE code. All model data lives in flat global arrays that plugins can extend, and element residuals and stiffness matrices are assembled into the global system on the GPU. The GPU code is vendor-neutral through [`wgpu`](https://wgpu.rs) and WGSL compute shaders, so it runs on Vulkan, Metal, DX12, OpenGL/ES and WebGPU, on NVIDIA, AMD, Intel, Apple, mobile GPUs or software rasterisers. The same kernels also run multithreaded on the CPU, and a [benchmark suite](#performance-benchmarks) compares the two.

```
src/
  field.rs        Field, FieldSpec, FieldRegistry   – named flat arrays (Node / Element / Global)
  data.rs         GlobalData                         – coords, CSR connectivity, blocks, fields
  sparsity.rs     CsrPattern, CsrMatrix              – global K pattern + element→CSR scatter map
  coloring.rs     ColorPlan                          – element coloring for race-free assembly
  kernel.rs       ElementKernel, CpuElementKernel    – element interface (WGSL + optional f64 host twin)
  kinematics/     Kinematics                         – strain measure and configuration of the formulation:
                  SmallStrain, TotalLagrangian, UpdatedLagrangian
  constitutive.rs ConstitutiveLaw, MaterialPoint     – material interface (WGSL + optional f64 host twin)
  plugin.rs       Plugin, PluginManager              – registers fields and kernels
  gpu/            GpuContext, GpuAssembler, codegen  – device buffers, WGSL generation, dispatch
                  GpuPcg, GpuMinres (gpu/solver.rs)  – PCG and MINRES + AMG V-cycle on the device
                  GpuGmres (gpu/gmres.rs)            – GMRES + multigrid for unsymmetric systems, setup and solution on the device
                  GpuLu (gpu/lu.rs)                  – direct solver for unsymmetric systems of 2-D meshes
  cpu.rs          host assembly: serial reference and CpuAssembler (multithreaded)
  solver.rs       Dirichlet elimination, PCG, MINRES and GMRES with pluggable preconditioner (f64)
  ldl.rs          SparseLdl                          – direct solver for symmetric indefinite systems
  newton.rs       Newton-Raphson with line search
  arc_length.rs   ArcLength                          – arc-length method
  nurbs.rs        Patch, NurbsMesh                   – NURBS surfaces with Bézier extraction, for Kirchhoff–Love shells
  statics.rs      Statics                            – equilibrium of a solid under one load increment
                  LoadPath                           – equilibrium path beyond limit points
  contact/        Contact, Surface                   – contact of non-matching meshes with friction, mortar method
                  ShellSelfContact                   – folds of a thin shell on each other, penalty method
  dynamics/       solid: Dynamics, Newmark           – explicit and implicit solid dynamics with adaptive steps
  cahn_hilliard.rs CahnHilliard                      – phase field: time steps, block preconditioner
  heat.rs         Heat                               – heat conduction in solids and through a contact, heating by friction and plastic flow
  flow.rs         NavierStokes                       – fluid dynamics: time steps, steady flow, boundary conditions, forces
  ilu.rs          BlockIlu                           – incomplete LU with node blocks, a preconditioner for GMRES
  amg/            smoothed-aggregation AMG preconditioner (pure Rust, rayon)
                  schwarz       (plan of the multigrid method of GpuGmres)
  elements/       shape, solid  (T3, T6, T15, Q4, Q8, Q9 in plane strain, plane stress or axisymmetric, T4, T10, H20, H27,
                                 the wedges W6, W15 and the pyramids P5, P13
                                 and H8, for which Hex8 is a short form; also with reduced integration or
                                 incompatible modes; any kinematics and constitutive law)
                  cahn_hilliard (T3, T6, Q4, Q8, Q9, H8, H20, H27; concentration and chemical potential)
                  embedded_crack (T3 and Q4 in plane stress, T4, H8; cohesive crack inside the element, SKON)
                  shell/        reissner_mindlin (shell with 4 or 3 nodes, MITC4 and MITC3, six dofs per node, finite strain),
                                kirchhoff_love (thin shell on NURBS of degree 2 to 4, three dofs per node, finite strain)
                  flow          (all shapes; Navier-Stokes: pressure, velocity and temperature)
                  pore_water    (water in the pores of soil, on top of a quadratic solid; consolidation)
                  implicit_gradient  (averages one variable of a softening material by gradient theory, part of the solid)
  materials/      linear_elastic (isotropic, small strain), st_venant_kirchhoff (large rotation, small strain), neo_hookean (finite strain)
                  plasticity    (von Mises with isotropic hardening, Johnson-Cook; small and finite strain)
                  thermal_plasticity (the same with a stiffness that depends on the temperature, and thermal expansion)
                  gurson        (metals with voids, GTN: ductile fracture; small and finite strain)
                  mohr_coulomb  (soils: friction, cohesion, dilation; associated or not; small and finite strain)
                  modified_cam_clay  (soils: Modified Cam Clay, critical state; small strain)
                  casm          (clay and sand: CASM, critical state with a yield surface of any shape; small strain)
                  hardening_soil  (soils: stress-dependent stiffness, shear and compression hardening; small and finite strain)
                  umat          (user subroutine UMAT of Abaqus in Fortran; small and finite strain)
                  viscosity     (Newtonian, Sutherland, Carreau-Yasuda, Herschel-Bulkley)
  plugins/        von_mises     (post-processing kernel)
  model.rs        Model, Analysis                    – format-neutral model → global data, plugins, constraints
  io.rs           legacy VTK export of every field, and of lines such as cracks
  io/abaqus/      Abaqus .inp reader and writer      – input deck ↔ Model
  main.rs         the prisma program                 – input deck → VTK
benches/
  cpu_vs_gpu.rs   run time on the CPU and the GPU    – cargo bench
```

## Running and installing the program

```
scripts/install.sh --prefix /opt/prisma      # Linux and macOS, default ~/.local
cd /opt/prisma/bin
./prisma --i a.inp --o xxx --vtk               # writes xxx_000.vtk, ... and xxx.vtk.series
```

`-i` takes an [Abaqus input file](#abaqus-input-files). `-o` is the name of the result, with or without `.vtk`; it may be a folder, and without it the result is named after the input file and written to the current folder. `--vtk` writes every converged increment as a VTK file; open `xxx.vtk.series` in ParaView. Without it no VTK files are written. `--cpu` assembles on the CPU, which also happens, with a warning, if no GPU is found. `--gpu-solve` solves the linear systems on the GPU as well. `prisma --help` lists everything. The exit code is 0 on success, 1 if the analysis fails and 2 for wrong arguments.

| Installed | |
|---|---|
| `bin/prisma` | the program |
| `lib/prisma/libprisma.so` | this library, including its Rust dependencies |
| `lib/prisma/libstd-*.so` | the Rust standard library |
| `lib/prisma/libvulkan.so.1` | Vulkan loader, Linux only |

* **Relocatable.** The program finds its libraries relative to itself, so the folder can be moved or copied to another machine with the same system and processor type. Rust is only needed for building.
* **Taken from the machine:** the C runtime (glibc, `libgcc_s`) and the GPU driver. A driver has to match the hardware, and drivers need the machine's own C runtime. glibc must not be older than on the build machine, so build on the oldest system you want to support.
* **`libprisma.so`** has a Rust interface. Other programs can link to it only with the same compiler version; there is no C interface.
* **Windows:** `cargo install --path . --root <folder>` installs a single `bin\prisma.exe` without separate libraries. This works on the other systems too.

From the source tree, `cargo run --release -- --i a.inp --o xxx --vtk` does the same without installing.

For static solves, each row summarizes one requested increment. `time` is the end time and `min_dt` is the smallest accepted substep. `cuts` counts step halvings and `parts` counts accepted substeps. `LS` counts accepted substeps that used line search. `min_alpha` gives the shortest Newton step fraction used during line search (a dash means no search). `discard` counts Newton iterations discarded when restarting those substeps with line search.

## Global data

| Data | Storage |
|---|---|
| Nodal coordinates | field `coords` (Node × dim) |
| Element connectivity | `GlobalData::connectivity: Vec<u32>` + `elem_ptr` (CSR, so mixed element types fit in one vector) |
| Displacement / external load | fields `displacement`, `external_force` (Node × ndof) |
| Anything else | `data.register_field(FieldSpec::{node,element,global}(name, ncomp))` |

A field is one contiguous `Vec<f64>` laid out `data[entity * ncomp + comp]`. Plugins can register any number of fields. Registering the same name twice with the same layout returns the existing field, so independent plugins can share `stress` or `displacement`. A conflicting layout is an error.

## GPU assembly

1. **Arenas.** All fields are packed into one device buffer, the *field arena*. Connectivity, the color lists and the scatter-map offsets go into one `u32` *index arena*. The whole kernel therefore uses only six bindings, however many fields the plugins add. Large meshes are the exception: wgpu binds at most 2 GiB of a buffer (many phones and software renderers 128 MiB), so the scatter map and the values of `K` are split into several buffers above that, and `add_k` picks the right one. Everything else must fit into one buffer.
2. **Code generation.** For every field, the prelude generates `<name>_get(i, c)` and `<name>_set(i, c, v)`. It also generates `node_of(e, a)`, `add_r(e, i, v)` and `add_k(e, i, j, v)`. An element plugin writes only `fn element_kernel(e: u32)`.
3. **Scatter map.** For each element entry `(i, j)`, the host precomputes its slot in the CSR value array, so `add_k` is a direct write on the device with no searching.
4. **Coloring.** Elements are greedily colored so that no two elements of one color share a node. Each color is one dispatch, so scatter-adds need no atomics. WGSL has no portable float atomics, and this also makes results bit-reproducible.
5. **Stages.** `assemble()` clears `K`, sets `R = −f_ext`, then runs all `Stage::Assemble` kernels. `run_stage(Stage::PostProcess)` runs the update kernels, such as stress evaluation. `Stage::Custom("name")` is available for user stages.

**Precision.** Kernels are written against the generated alias `real`.

* **`Precision::F32` (default):** runs everywhere.
* **`Precision::F64`:** for adapters with `SHADER_F64` (most desktop Vulkan and DX12 GPUs; not Metal or WebGPU). Use it when residual accuracy matters: on the cantilever example, f32 leaves ~50 N of round-off in the free-dof residual and a 0.55 % error in the support reaction, while f64 leaves 7e-7 N and an exact reaction.
* **Linear analysis with K in f32:** call `k.restore_translations(3)` on the downloaded matrix, before `apply_dirichlet`. Rounding makes the rows of K no longer sum to zero, which acts like weak springs to the ground. On fine meshes of slender bodies this is a large error: 2 % in the deflection of a 10:1 beam of 40×10×10 Hex8, 11 % with 80×20×20, and more with every refinement. The function resets the diagonal blocks, after which the error is about 2e-5 on all meshes up to 160×40×40. It must not be used with springs, mass terms or axisymmetric elements. Newton's method does not need it, because it converges on the residual.

In WGSL, write `real(1.0)` rather than a bare literal inside `select(...)`.

## CPU assembly

`cpu::CpuAssembler` is the multithreaded counterpart in f64, for every kernel with a host version. It uses the same scatter map and coloring, and runs the elements of one color in parallel with `rayon`:

```rust
let mut asm = cpu::CpuAssembler::new(&data);          // once per mesh
asm.assemble(&mut data, &plugins)?;                   // K, R and element fields such as stress
let (k, r) = (asm.stiffness(), asm.residual());
asm.run_stage(&mut data, &plugins, Stage::PostProcess)?;
```

The result is bit-identical for any number of threads. `RAYON_NUM_THREADS` sets their number (default: all). `cpu::assemble` is the serial reference that the tests compare with; it sets up the sparsity pattern in every call. `prisma --cpu`, `Statics`, `Dynamics` and `CahnHilliard` still use the serial one.

## Writing a plugin

```rust
struct BodyForce;
impl ElementKernel for BodyForce {
    fn name(&self) -> &str { "h8_body_force" }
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

The version in `examples/cantilever.rs` (used with `--load weight`) works for every shape, with tables filled by `ElementKernel::init_fields`. Several kernels can run on the same block, for example `&["h8_elastic", "h8_body_force", "von_mises"]`. WGSL compile errors are reported with the offending source line.

## Elements

| | nodes | Gauss points | | Abaqus | kernel, e.g. |
|---|---|---|---|---|---|
| `Hex8` | 8 | 2×2×2, or 1 with [hourglass control](#reduced-integration) | trilinear hexahedron | `C3D8`, `C3D8R` | `h8_elastic`, `h8r_elastic` |
| `Shape::T3` | 3 | 1 | linear triangle | `CPE3` | `t3_elastic` |
| `Shape::T6` | 6 | 3, also [modified](#modified-triangle-and-tetrahedron) | quadratic triangle | `CPE6`, `CPE6M` | `t6_elastic`, `t6m_elastic` |
| `Shape::T15` | 15 | 12 | quartic triangle | – (`CPE15` in input files) | `t15_elastic` |
| `Shape::Q4` | 4 | 2×2, also with [incompatible modes](#incompatible-modes) or [B-bar/F-bar](#b-bar-and-f-bar) | bilinear quadrilateral | `CPE4`, `CPE4I` | `q4_elastic`, `q4i_elastic`, `q4b_elastic` |
| `Shape::Q8` | 8 | 3×3 | serendipity quadrilateral | `CPE8`, `CPE8R` | `q8_elastic` |
| `Shape::Q9` | 9 | 3×3 | biquadratic quadrilateral | – (`CPE9`, `CPE9R` in input files) | `q9_elastic` |
| `Shape::T4` | 4 | 1 | linear tetrahedron | `C3D4` | `t4_elastic` |
| `Shape::T10` | 10 | 4, also [modified](#modified-triangle-and-tetrahedron) | quadratic tetrahedron | `C3D10`, `C3D10M` | `t10_elastic`, `t10m_elastic` |
| `Shape::H8` | 8 | 2×2×2, also with [incompatible modes](#incompatible-modes) or [B-bar/F-bar](#b-bar-and-f-bar) | trilinear hexahedron; `Hex8` is a short form of it | `C3D8I` | `h8_elastic`, `h8i_elastic`, `h8b_elastic` |
| `Shape::H20` | 20 | 3×3×3 | serendipity hexahedron | `C3D20` | `h20_elastic` |
| `Shape::H27` | 27 | 3×3×3 | triquadratic hexahedron | `C3D27` | `h27_elastic` |
| `Shape::W6` | 6 | 1×2 | linear wedge | `C3D6` | `w6_elastic` |
| `Shape::W15` | 15 | 3×3 | quadratic wedge | `C3D15` | `w15_elastic` |
| `Shape::P5` | 5 | 2×2×1 | linear pyramid | `C3D5` | `p5_elastic` |
| `Shape::P13` | 13 | 3×3×2 | quadratic pyramid | – | `p13_elastic` |

All but the first are one element, `Solid`, with different shape functions. It takes any kinematics and constitutive law, on the GPU and the CPU:

```rust
use prisma::elements::{Shape, SolidPlugin};
let (coords, conn) = mesh_gen::box_mesh(Shape::H20, [40, 3, 3], [10.0, 1.0, 1.0]);   // works for every shape
data.add_block("beam", Shape::H20.num_nodes(), &conn, &["h20_elastic", "von_mises"])?;
plugins.add(SolidPlugin::new(Shape::H20, LinearElastic))?;                                       // "h20_elastic"
plugins.add(SolidPlugin::with_kinematics(Shape::T10, UpdatedLagrangian, NeoHookean::Spatial)?)?; // "t10_ul_neo_hooke"
```

* **Node order** is that of the VTK cell; see the docs of `elements::shape`.
* **2-D is plane strain** by default; see [below](#plane-stress-and-axisymmetry) for the alternatives. Create the data with `GlobalData::new(2, 2, coords)`. The element field `thickness` (default 1) scales forces and stiffness. The law sees a 3-D strain without z components, and `stress` keeps all six, including `zz`.
* **T4** is very stiff in bending (0.50 × beam theory with two cells through the thickness, against 0.99 for T10) and locks near incompressibility. Prefer T10.
* **T3** is the same in 2-D: 0.95 × beam theory with six cells through the thickness, against 0.99 for Q4. The generated meshes have two triangles in each cell, with diagonals that alternate, so that a symmetric problem stays symmetric. Prefer T6.
* **T6** gives the same deflection as Q8 in `cantilever`, 1.005 × beam theory, and does not lock in plastic flow: the largest force of `necking` is that of `q8r`. There is no reduced integration, as its three points are few already. Shells and embedded cracks do not take it, and contact only when it is [modified](#modified-triangle-and-tetrahedron).
* **T15** converges with order 5 in the displacement and 4 in the stress if the solution is smooth, the same for ν = 0.499999. On the same nodes as T6 its errors are then hundreds of times smaller, and at the collapse of a circular footing on clay, which is not smooth, a third smaller for twice the time (`tests/t15_tests.rs`). SA-AMG-PCG takes 94 iterations on a cantilever where T6 takes 37 with the same cells, so a quarter of the nodes. `--shape t15` is in `strip_footing`, `necking`, `upsetting` and `perforated_sheet`. There is no reduced integration, and no T15 for `PoreWater`, `CahnHilliard`, contact, shells and cracks.
* **T10** integrates elements with curved edges only approximately with its four points; straight-sided ones are exact.
* **Wedges and pyramids** join hexahedra and tetrahedra: W6 and P5 fit H8 and T4, and W15 and P13 fit H20 and T10, in one block per shape. W15 and P13 are as good as H20 in bending (0.99 × beam theory with two cells through the thickness, like H20 and T10). W6 and P5 are too stiff, W6 with 0.61 more so than H8 (0.87) if its triangles lie in the plane of bending, P5 with 0.80. They have no reduced integration, incompatible modes or B-bar. W15 and P13 integrate elements with curved edges only approximately, as T10 does. Contact, embedded cracks and Cahn–Hilliard do not take wedges and pyramids.
* **Pyramids have rational shape functions**, because polynomials cannot fit the neighbours on all five faces. At the apex their gradient has no unique value, but no integration point is there.
* **`stress`** is the volume average over the element.
* **New shapes** need only an entry in `Shape`: nodes, shape functions and quadrature. The shader reads them from tables in global fields (`h20_dshape`, `h20_weight`) that `ElementKernel::init_fields` fills.

### Plane stress and axisymmetry

Every 2-D element, with any integration, exists in three versions (B-bar and F-bar not in plane stress). They differ in the out-of-plane displacement gradient `h_zz`, so every kinematics and law works in all of them unchanged:

```rust
plugins.add(SolidPlugin::new(Shape::Q8, LinearElastic))?;                                            // plane strain, "q8_elastic"
plugins.add(SolidPlugin::from(Solid::new(Shape::Q8, LinearElastic).plane_stress()?))?;               // "q8_ps_elastic"
plugins.add(SolidPlugin::from(Solid::new(Shape::Q8, LinearElastic).reduced()?.axisymmetric()?))?;    // "q8r_ax_elastic"
```

| | `h_zz` | Abaqus |
|---|---|---|
| plane strain | 0 | `CPE...` |
| plane stress | makes `stress_zz` zero, by a local Newton iteration at each point; the tangent is condensed | `CPS...` |
| axisymmetric | `u_r / r` | `CAX...` |

* **Plane stress** in finite strain changes the thickness; the field `thickness` is the undeformed one. The law must not couple the plane to out-of-plane shear. Where no thickness makes the stress vanish, `R` is not finite, as for inverted elements.
* **Axisymmetric:** x is the radius and y the axis of revolution. `stress` holds the hoop stress in `zz`. Volumes, forces and `K` are those of the whole ring (2π), and `thickness` is not used. Radii must not be negative, and nodes on the axis need `u_x = 0`.
* **Mixing.** Plane strain and plane stress can be used in one model, axisymmetric elements only among themselves (`Model::build` checks this).

### Incompatible modes

`Solid::incompatible()` cures Q4 and H8 of shear locking in bending and most volumetric locking, at the price of a small local iteration per element:

```rust
plugins.add(SolidPlugin::from(Solid::new(Shape::H8, LinearElastic).incompatible()?))?;                   // "h8i_elastic"
plugins.add(SolidPlugin::from(Solid::new(Shape::Q4, LinearElastic).incompatible()?.plane_stress()?))?;   // "q4i_ps_elastic"
```

* **Formulation:** the modes of Wilson as corrected by Taylor, Beresford and Wilson, 9 amplitudes in 3-D and 4 in 2-D, as an enhanced displacement gradient in finite strain (Simo and Armero). Axisymmetric elements have a fifth, for the hoop strain.
* **Condensed.** The amplitudes are solved for within the element, always from zero. Nothing is stored, and `R` and `K` depend on the nodal displacement only.
* **Accuracy.** A 16×2×2 cantilever reaches 0.98 × beam theory, against 0.87 for the plain hexahedron; with ν = 0.4999 and 32×4×4 elements 0.91 against 0.30. On rectangular meshes pure bending is exact. The gain shrinks with distortion.
* **Strong compression** can trigger hourglass patterns that are not physical, a known weakness of these elements.

### B-bar and F-bar

`Solid::mean_dilatation()` cures Q4 and H8 of volumetric locking, near incompressibility and in plastic flow. All points of an element get its average volume change, and keep their own change of shape. In small strain this is the B-bar method, in finite strain F-bar, with any kinematics and law:

```rust
plugins.add(SolidPlugin::from(Solid::new(Shape::H8, LinearElastic).mean_dilatation()?))?;          // B-bar, "h8b_elastic"
let e = Solid::with_kinematics(Shape::Q4, UpdatedLagrangian, NeoHookean::Spatial)?;
plugins.add(SolidPlugin::from(e.mean_dilatation()?))?;                                             // F-bar, "q4b_ul_neo_hooke"
```

* **Formulation:** `ε̄ = ε + ⅓ (mean(div u) − div u) I`, and `F̄ = (J̄ / J)^⅓ F` with `J̄ = v / V`, the volume of the deformed over that of the undeformed element. Forces and `K` are the derivatives of the energy of `F̄`, so `K` stays symmetric if that of the law is, and CG works. The F-bar element of de Souza Neto et al. is a different one: it takes `J` at the centre and has an unsymmetric `K`.
* **Accuracy.** With ν = 0.4999 a 32×4×4 cantilever reaches 0.96 × beam theory, against 0.30 with full integration; with Q4 0.997 against 0.03. `necking --fbar` has the same largest force as the default `q8r`; at 14 mm the force is 23.9 kN, against 22.5 kN with `q8r` and 54.8 kN with `q4`.
* **No local iteration**, unlike incompatible modes.
* **Not for** plane stress, which does not lock, or other shapes.
* **Soil failure:** `strip_footing --bbar` is better than `q4`, but remains less accurate than `q8r` on the same cells: 1.19 × the exact pressure with 4 cells, against 1.33 and 1.03.
* **In the examples:** `--bbar` with small strain, `--fbar` with `--updated-lagrangian` or `--total-lagrangian`, in `cantilever`, `necking`, `upsetting`, `ironing` and `strip_footing`.
* **In [input files](#abaqus-input-files):** `*ELEMENT, TYPE=C3D8, BBAR`, or `FBAR` with `NLGEOM`; also for `CPE4` and `CAX4`. `necking` and `strip_footing` write such files with `--e`.

### Shells

`Shell` is a four-node Reissner–Mindlin shell for thin and moderately thick shells, plates and folded structures: the MITC4 of Dvorkin and Bathe, which does not lock in shear. [Triangles](#triangles) work the same way. Each node has six dofs, the displacement and then the rotation vector, both in global axes:

```rust
use prisma::{elements::{ShellPlugin, shell::reissner_mindlin::add_area_load}, materials::LinearElastic};
let (coords, conn) = mesh_gen::surface_q4([32, 32], |u, v| [u, v, 0.1 * u * u]);   // any surface
let mut data = GlobalData::new(3, 6, coords)?;
let elems = data.add_block("roof", 4, &conn, &["shell4_elastic"])?;
plugins.add(ShellPlugin::new(LinearElastic))?;
plugins.setup(&mut data)?;                                  // also computes the normals at the nodes
data.field_mut("thickness")?.fill(0.01);
add_area_load(&mut data, elems, [0.0, 0.0, -90.0])?;        // force per area
```

`cargo run --release --example shell -- --reissner-mindlin` runs the three shells of the "obstacle course". Deflection relative to the reference value, on n×n elements:

| | reference | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| Scordelis-Lo roof | 0.3024 | 0.947 | 0.974 | 0.989 | 0.995 | 0.997 |
| pinched cylinder | 1.8248e-5 | 0.380 | 0.748 | 0.930 | 0.989 | 1.007 |
| hemisphere with a hole | 0.094 | 1.030 | 0.997 | 0.991 | 0.993 | 0.995 |

* **Assemble in f64**, on the CPU if the GPU has none. The bending stiffness of a thin shell is a small difference of large numbers: with `K` in f32 the hemisphere (radius / thickness = 250, 32×32) is wrong by a factor of two, and nothing warns of it.
* **Solver.** SA-AMG-PCG with the rigid body modes of shells, which `Amg::for_model` chooses for six dofs per node in 3-D. The three shells take 160 to 330 iterations to 1e-8, many more than solids, but no more on finer meshes. Jacobi needs 2400 to 4000 on 32×32.
* **Material:** any law for small strain, in plane stress, see below. `stress_top` and `stress_bottom` hold the stress on both faces at the centre of the element; the top is on the side of the normal.
* **Folds.** Normals are averaged between elements that meet at less than 30°. Neighbours must be numbered in the same sense.
* **Rotation about the normal** has a small artificial stiffness, `drilling_stiffness` (default 1e-3 of the shear modulus). Without it `K` would be singular on flat parts. Smaller values cost iterations, and 1 instead of 1e-3 makes the hemisphere 3 % stiffer on 16×16 elements.
* **Input files:** `S4` and `*SHELL SECTION`, see [below](#shells-in-input-files). `--e <file>` writes the problem of the example as such a file.
* **Not covered:** a thickness that changes in bending, layers, and shells and solids in one model.

#### Triangles

`Shell::new(law).triangle()`, or `Shell::finite_strain(law)?.triangle()`, is the MITC3 of Lee and Bathe, `shell3_...` in place of `shell4_...`, with everything below. `mesh_gen::triangles` divides quadrilaterals. In the example: `--shape t3`. With two triangles in each cell of 32×32:

| | triangles | quadrilaterals |
|---|---|---|
| Scordelis-Lo roof | 0.986 | 0.995 |
| pinched cylinder | 0.953 | 0.989 |
| hemisphere with a hole | 0.984 | 0.993 |

A thin clamped plate is 7 % too stiff on 16×16 cells and 1.4 % on 32×32, where quadrilaterals are within 0.3 %.

#### Finite strain and other materials

```rust
use prisma::{elements::{Shell, ShellPlugin}, materials::*};
let law = MetalPlasticity::finite_strain(IsotropicHardening::linear());
let shell = Shell::finite_strain(law)?;                    // or Shell::finite_strain(law)?.updated_lagrangian()
plugins.add(ShellPlugin::from(shell))?;                    // "shell4_tl_mises" and "shell4_tl_mises_commit"
```

| | kernel | strain | `stress_top`, `stress_bottom` |
|---|---|---|---|
| `Shell::new(law)` | `shell4_<law>` | small, small rotation | Cauchy |
| `Shell::finite_strain(law)?` | `shell4_tl_<law>` | large | second Piola–Kirchhoff |
| `Shell::finite_strain(law)?.updated_lagrangian()` | `shell4_ul_<law>` | large | Cauchy |
| `Shell::new(law).total_lagrangian()`, `.updated_lagrangian()` | `shell4_tl_small_<law>`, `shell4_ul_small_<law>` | about 1 %, any rotation | as above |

* **Total or updated?** Both give the same `R`, `K` and history, to the last bit: they are one element, integrated over the undeformed shell, and differ in the stress of the output only.
* **Laws for finite strain** are those of the solids, for the total or the updated formulation: `StVenantKirchhoff`, `NeoHookean`, `MetalPlasticity::finite_strain`, `Gtn::finite_strain`, `FiniteMohrCoulomb`, `FiniteHardeningSoil`, or your own if it is isotropic. Plasticity is multiplicative, `F = F_e F_p`, and holds for large shear. In its plane the shell equals the Q4 element in plane stress with the same law.
* **Laws for small strain** can be used with large rotation, but only for strains of about 1 %. They take the Green–Lagrange strain for the strain, so in tension the yield stress is 2 % too high at 1 % strain and 22 % at 10 %.
* **Thickness.** The sheet gets thinner as it is stretched, and the forces in it follow. The directors keep their length, so the lever arm in bending stays that of the undeformed shell.
* **History.** Put the commit kernel on the block and run `COMMIT_STATE` after every step, as for solids. There are five points through the thickness then, instead of two; change that with `thickness_points(n)`.
* **Solving.** The rotation vector in `displacement` is the total rotation and is added up like a displacement, so `Statics` and `LoadPath` work as for solids. A node must not turn by a full 360° or more. Moments in `external_force` belong to the rotation vector; about a fixed axis they are ordinary moments. For very thin shells, tolerances below about 1e-7 can be out of reach of f64.

`cargo run --release --example shell -- --problem hemisphere --total-lagrangian` raises the forces to 100 times those of the linear problem. Deflections under the outward and inward force at the factor 100, interpolated between the steps: 3.33 and 5.67 on 16×16 elements, 3.40 and 5.83 on 32×32, 3.41 and 5.86 on 64×64 (radius 10, thickness 0.04). The linear theory gives 9.3 for both. With `--minres` the iterations hardly change along the path: on 16×16 elements 290 at the start and 320 at the end for one linear system.

### Kirchhoff–Love shells

`KirchhoffLove` is the element for thin shells: no transverse shear, so no rotations and only three dofs per node. Its curvature needs shape functions with continuous first derivatives. Therefore it is isogeometric, after Kiendl et al.: the mesh is a NURBS surface, and the nodes are its control points.

```rust
use prisma::elements::{KirchhoffLove, KirchhoffLovePlugin};
use prisma::nurbs::{Patch, arc};
let v = arc(0.7);                                           // a circular arc, exactly
let mesh = Patch::new([1, 2], |i, j| [i as f64 * v[j][2], v[j][1], v[j][0], v[j][2]])   // control points (w x, w y, w z, w)
    .refine(3, [16, 16])?;                                  // 16x16 elements of degree 3, same surface
let mut data = GlobalData::new(3, 3, mesh.coords.clone())?;
let shell = KirchhoffLove::new(3)?;
let elems = shell.add_block(&mut data, "roof", &mesh)?;     // kernel "kl3_elastic"
plugins.add(KirchhoffLovePlugin::new(3)?)?;
plugins.setup(&mut data)?;
shell.init_block(&mut data, elems.clone(), &mesh)?;         // shape functions of the mesh
shell.add_area_load(&mut data, elems, [0.0, 0.0, -90.0])?;
```

The same example with `--kirchhoff-love` runs the same three shells. Deflection relative to the same reference values, on n×n elements:

| | degree | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| Scordelis-Lo roof | 3 | 0.992 | 0.994 | 0.994 | 0.994 | 0.994 |
| | 2 | 0.803 | 0.979 | 0.993 | 0.994 | |
| pinched cylinder | 3 | 0.313 | 0.872 | 0.989 | 0.999 | 1.001 |
| | 2 | 0.090 | 0.483 | 0.882 | 0.971 | |
| hemisphere with a hole | 3 | 0.421 | 0.965 | 0.994 | 0.995 | 0.995 |
| | 2 | 0.018 | 0.261 | 0.849 | 0.983 | |

* **Which shell?** Kirchhoff–Love for thin, smooth shells: with degree 3, the roof is converged on 8×8 elements. Reissner–Mindlin for thicker ones, for folds, and for meshes that are not a grid.
* **Degree 3** is the best choice. Degree 2 locks on coarse meshes, as the table shows; 4 brings little.
* **Clamped edges and symmetry** concern the first two rows of control points, because their difference is the slope at the edge. Clamped: fix both. Symmetry: tie the components in the plane of the first row to the second with `Statics::ties` or `LoadPath::ties`, or for a linear system of your own with `solver::tie_dofs`, and call `solver::copy_tied` after the solution.
* **Displacements** in `displacement` belong to control points, which are not on the surface except at the corners. `NurbsMesh::eval` gives them at any point, and `io::write_vtk_nurbs` writes the surface with the results of the elements.
* **Assemble in f64** here, too: with `K` in f32 the hemisphere (32×32) deflects 27 % too much.
* **Input files:** an extension, `*NURBS SURFACE, TYPE=KIRCHHOFF-LOVE`, see [below](#shells-in-input-files).
* **Not covered:** a thickness that changes in bending, several patches that are joined, and trimmed surfaces.

#### Kirchhoff–Love shells in finite strain

```rust
use prisma::{elements::{KirchhoffLove, KirchhoffLovePlugin}, materials::*};
let law = MetalPlasticity::finite_strain(IsotropicHardening::linear());
let shell = KirchhoffLove::finite_strain(3, law)?;          // "kl3_tl_mises"; add .updated_lagrangian() for the Cauchy stress in the output
plugins.add(KirchhoffLovePlugin::from(shell.clone()))?;     // and "kl3_tl_mises_commit"
```

`KirchhoffLove::with_law(3, law)?` takes a law for small strain. Laws, formulations, history, points through the thickness and names are those of the [Reissner–Mindlin shell](#finite-strain-and-other-materials), and so is the limit that the lever arm in bending does not follow the thinning.

* **Symmetry and clamped edges** need no other conditions than in small strain: `LoadPath::new(..)?.ties(&ties)?` keeps rows of control points together along the path. `Statics` has the same `ties`.
* **Thin shells only.** Terms of the order of thickness / radius of curvature are left out.

With `--problem hemisphere --total-lagrangian --kirchhoff-love`, the deflections at 100 times the forces are 3.07 and 5.18 on 8×8 elements, 3.38 and 5.82 on 16×16, 3.41 and 5.86 on 32×32, the last as Reissner–Mindlin on 64×64.

## Writing a constitutive law

Every element works with any law. The element integrates and assembles, the kinematics (small strain by default) computes the strain, and the law maps strain and history to stress and tangent at one Gauss point:

```rust
struct MyLaw;
impl ConstitutiveLaw for MyLaw {
    fn name(&self) -> &str { "mylaw" }                 // element kernel: "h8_mylaw"
    fn fields(&self) -> Vec<FieldSpec> { vec![FieldSpec::element("my_modulus", 1)] }
    fn num_state(&self) -> usize { 0 }                 // history variables per Gauss point
    fn wgsl(&self) -> String { r#"
        fn constitutive_law(mp: ptr<function, MaterialPoint>) {
            let m = my_modulus_get((*mp).elem, 0u);
            for (var i = 0u; i < 6u; i++) {
                (*mp).stress[i] = m * (*mp).strain[i];
                (*mp).tangent[7u * i] = m;             // d stress_i / d strain_j at [6 * i + j]
            }
        }"#.into() }
}
plugins.add(elements::Hex8Plugin::new(MyLaw))?;
plugins.add(elements::SolidPlugin::new(Shape::T10, MyLaw))?;    // "t10_mylaw", see "Elements"
```

* **Voigt order** is xx, yy, zz, xy, yz, xz with engineering shear strains.
* **Tangent.** All 36 entries are used, so it may be anisotropic or unsymmetric. Conjugate gradients need a symmetric positive definite `K`; for others there is `solver::gmres_with`.
* **Without WGSL.** A law that exists on the host only returns `Some(HostLaw { .. })` from `host()`. `Solid` then sends its stress and tangent to the GPU; assemble with `GpuAssembler::assemble_state` and accept the history with `GpuAssembler::commit`.
* **History.** With `num_state() > 0`, `(*mp).state` holds the last committed history on entry and the updated history on exit. Put both `h8_mylaw` and `h8_mylaw_commit` on the block (`setup` checks this). After Newton has converged, assemble at the solution and call `asm.run_stage(COMMIT_STATE)`. Newton iterates always restart from the committed state.
* **Host version.** Implement `CpuConstitutiveLaw` and return it from `cpu()` to use the host assembler.

* **Nonlocal laws.** A law that softens can depend on a variable that is smoothed by gradient theory: `nonlocal()` and `evaluate_nonlocal()`, see `elements::implicit_gradient` and the [nonlocal GTN](#nonlocal-version-by-gradient-theory).
* **Output of history.** `averages()` names history variables whose element average is written to an element field, such as `equivalent_plastic_strain`.

`tests/constitutive_tests.rs` has two complete laws: general anisotropy, and J2 plasticity with a consistent tangent. For metals, use the built-in [plasticity](#metal-plasticity), also [with voids](#ductile-fracture-gursontvergaardneedleman), for soils [Mohr–Coulomb](#soils-mohrcoulomb), [hardening soil](#soils-hardening-soil), [Modified Cam Clay](#soils-modified-cam-clay) or, also for sand, [CASM](#soils-clay-and-sand-model-casm).

## Metal plasticity

`MetalPlasticity` is von Mises plasticity with associated flow and isotropic hardening. The yield stress comes from a `FlowStress`:

| `FlowStress` | yield stress | kernels, small and finite strain |
|---|---|---|
| `IsotropicHardening` | classical von Mises: `yield_stress + hardening_modulus · p`, or a table | `h8_mises`, `h8_ul_mises` |
| `JohnsonCook` | `(A + B pⁿ) (1 + C ln(ṗ/ṗ₀)) (1 − T*ᵐ)`, `T* = (T − T_ref)/(T_melt − T_ref)` | `h8_johnson_cook`, `h8_ul_johnson_cook` |

```rust
use prisma::materials::{IsotropicHardening, JohnsonCook, JohnsonCookParameters, MetalPlasticity};

// classical von Mises, small strain, linear hardening
let law = MetalPlasticity::small_strain(IsotropicHardening::linear());
plugins.add(Hex8Plugin::from(Hex8::new(law).reduced()))?;                       // "h8r_mises"
let elems = data.add_block("part", 8, &conn, &["h8r_mises", "h8r_mises_commit", "von_mises"])?;
plugins.setup(&mut data)?;
data.field_mut("yield_stress")?.fill(250.0);
data.field_mut("hardening_modulus")?.fill(1000.0);
// or a curve: IsotropicHardening::table(4), then
// table.set_curve(&mut data, elems, &[(250.0, 0.0), (300.0, 0.01), (380.0, 0.1)])?;

// Johnson-Cook, finite strain
let law = MetalPlasticity::finite_strain(JohnsonCook);
plugins.add(SolidPlugin::from(Solid::with_kinematics(Shape::H20, UpdatedLagrangian, law)?.reduced()?))?;  // "h20r_ul_johnson_cook"
// after setup:
JohnsonCookParameters { a: 792.0, b: 510.0, n: 0.26, c: 0.014, rate0: 1.0, m: 1.03,
                        reference_temperature: 293.0, melting_temperature: 1793.0 }.apply(&mut data, elems)?;
data.field_mut("time_increment")?.fill(dt);      // upload it again if it changes: asm.upload_field(...)
data.field_mut("temperature")?.fill(293.0);

// every increment
Statics::new(&mut data, &plugins, &bc).gpu(Some(&asm)).solve(&StaticsOptions::default())?;
asm.run_stage(COMMIT_STATE);                     // or cpu::run_stage(&mut data, &plugins, COMMIT_STATE)?
```

* **Commit** after every converged increment, otherwise the next one starts without the plastic strain. Read stresses before that: with a rate-dependent material an assembly after the commit is already the start of the next increment.
* **Finite strain** is multiplicative plasticity, `F = F_e F_p`, with logarithmic elastic strain, for `UpdatedLagrangian`, or with [`PullBack`](#plasticity-in-the-total-lagrangian-formulation) for `TotalLagrangian`. Any rotation and plastic strain are allowed, and the hardening curve is that of true stress (Kirchhoff, equal to Cauchy up to the elastic volume change) over logarithmic plastic strain.
* **Locking.** Plastic flow keeps the volume, so `Hex8`, `T3`, `Q4` and `T4` with full integration are much too stiff. Use `Hex8::reduced`, reduced Q8 or H20, or incompatible modes. The last can fail where the strain concentrates, as in a neck, also with small increments: they solve for their modes from zero every time, which then no longer converges.
* **Rate** (`C`) needs the time increment in the global field `time_increment`. At zero, the default, or below the reference rate, the rate has no effect.
* **Temperature** is the element field `temperature` plus the rise by plastic work, `ρ c dT = β σ dp`, with the element fields `density`, `specific_heat` and `inelastic_heat_fraction` (β, default 0: no heating). There is no heat conduction. The rise acts from the next increment on.
* **Softening** by heat, or a falling hardening curve, can make `K` indefinite; PCG then stops with an error. The same happens at a plastic limit load in small strain without hardening. Prescribe displacements instead of forces there.
* **Output:** `equivalent_plastic_strain` and, for Johnson–Cook, `temperature_rise`, both element averages. `<kernel>_state` has the history at every integration point.
* **Other hardening laws** need only a `FlowStress`: the yield stress and its derivative, in WGSL and Rust.
* **Not included:** kinematic hardening, anisotropic yield, damage (such as the Johnson–Cook failure model; for voids see [below](#ductile-fracture-gursontvergaardneedleman)), and inertia: the time only enters the yield stress.

`examples/upsetting.rs` squeezes a steel cylinder between two plates, with Johnson–Cook and adiabatic heating. With `--slide` there is no friction and the force follows the closed form to within 0.2 %.

`examples/necking.rs` is the benchmark of Simo and co-workers for plasticity at finite strain: a round bar in tension that forms a neck. It uses Newton's method with line search and SA-AMG-PCG on the GPU, or with `--cpu` on the CPU, and prints the residual, step length and CG iterations of every Newton iteration, then a summary of both solvers and the memory footprint; `upsetting` does the same. Compared with the same mesh (100 axisymmetric Q8 with reduced integration) and the same 100 increments in CalculiX 2.21, `CAX8R`:

| elongation | force | CalculiX | neck radius / initial radius | CalculiX |
|---|---|---|---|---|
| 5.6 mm (largest force) | 77.23 kN | 77.38 kN | 0.9191 | 0.9191 |
| 8.4 mm | 69.00 kN | 69.18 kN | 0.7980 | 0.7983 |
| 11.2 mm | 49.89 kN | 50.14 kN | 0.6076 | 0.6084 |
| 14.0 mm | 22.50 kN | 22.80 kN | 0.3490 | 0.3508 |

* **Shapes:** `--shape` takes `t3`, `t6`, `t15`, `q4`, `q4i`, `q8`, `q8r` (default), `q9`, `q9r`, axisymmetric, and in 3-D, for a quarter of the bar, `h8`, `h8r`, `h8i`, `h20`, `h20r`, `h27`, `h27r`, `t4`, `t10`, `t10r`, `w6`, `w15`, `p5`, `p13`; also in `upsetting`. `t6m` and `t10m` are the [modified](#modified-triangle-and-tetrahedron) ones. All quadratic elements but `t10r` give the same largest force to within 0.01 kN and the same neck there. `t3`, `q4`, `h8`, `t4` and `t10r` are too stiff, and `q4i` and `h8i` stop at an elongation of about 8 mm.
* **Finite strain** is the default, as `--updated-lagrangian`; `--total-lagrangian` gives the same results. Also in `upsetting`.
* **Small strain:** `--small-strain`, also in `upsetting`. The bar then does not neck, because the equilibrium ignores that it becomes thinner. The force agrees with a 1-D bar to 0.03 %.
* **Largest force:** Considère's criterion for a uniform bar gives 76.9 kN.
* **Other materials:** `--mises` is the default. `--johnson-cook` takes the 4340 steel of `upsetting`, with `--rate` (default 1000 1/s) and `--isothermal`: the largest force is 133.4 kN at 2.66 mm (Considère 132.4 kN), and at 14 mm the neck is 597 K warmer. `--gtn` adds voids, see [below](#ductile-fracture-gursontvergaardneedleman).
* **Increments and mesh:** with 1600 increments the force at 14 mm is 0.7 to 0.8 kN larger in both codes (23.3 and 23.5 kN); with four times as many elements Prisma gets 21.3 kN instead of 22.5 kN. Up to the largest force neither matters.
* **Extrapolate the last increment** as the start of the next one, as the example does. Once the neck forms, only part of the bar goes on yielding. Without that information `K` is not positive definite, and PCG stops.

### Stiffness that depends on the temperature, and heat

`ThermalPlasticity` is `MetalPlasticity` with Young's modulus as a curve over the temperature, and thermal expansion:

```rust
let law = ThermalPlasticity::new(MetalPlasticity::finite_strain(JohnsonCook), 3);   // up to 3 points
plugins.add(SolidPlugin::with_kinematics(Shape::Q4, UpdatedLagrangian, law.clone())?)?;   // "q4_ul_johnson_cook_thermal"
law.set_stiffness(&mut data, elems, &[(20.0, 1.0), (600.0, 0.7), (1200.0, 0.4)])?;  // factors of `youngs_modulus`
```

* **Temperature:** the element field `temperature`, fixed during Newton's method, so the tangent is exact and symmetric. The yield stress depends on it with Johnson–Cook.
* **Expansion:** `thermal_expansion`, from the temperature `stress_free_temperature` on.
* **Heat:** `heat::Heat` solves the heat conduction after each increment. Sources are the plastic work (`plastic_work` times `inelastic_heat_fraction`) and, in a [contact](#contact), the friction. Heat passes from one body to the other with a given conductance. Every joule produced is stored.
* **Not included:** heat capacity and conductivity that depend on the temperature, loss at free surfaces. The heat is solved on the CPU.
* **Bodies of revolution:** `Heat::axisymmetric` and `Contact::axisymmetric`, with axisymmetric elements.

The examples [`rolling_contact` and `extrusion`](#contact) use all of it.

## Ductile fracture: Gurson–Tvergaard–Needleman

`Gtn` is plasticity of metals with voids. Voids open around particles, grow under tension and join, which softens the material until it breaks. With the von Mises stress `q`, the mean stress `m`, the yield stress `s` of the matrix and the porosity `f`:

```
yield function  (q/s)² + 2 q₁ f* cosh(3/2 q₂ m/s) − 1 − q₃ f*² = 0,   associated flow
porosity        df = (1 − f) tr(dε_p) + A(p) dp
matrix          (1 − f) s dp = σ : dε_p
```

`A` is a normal distribution (nucleation, only under tension), and `f*` rises faster than `f` from a critical porosity on (coalescence).

```rust
use prisma::materials::{Gtn, GtnParameters, IsotropicHardening};

let matrix = IsotropicHardening::table(60);                                   // as for von Mises plasticity
let steel = Solid::with_kinematics(Shape::Q8, UpdatedLagrangian, Gtn::finite_strain(matrix))?;
plugins.add(SolidPlugin::from(steel.reduced()?))?;                            // "q8r_ul_gtn"
// or, in small strain: Solid::new(Shape::Q8, Gtn::small_strain(matrix)),     // "q8r_gtn"
// after setup, besides youngs_modulus, poisson_ratio and matrix.set_curve(...):
GtnParameters { initial_porosity: 0.001, ..Default::default() }.apply(&mut data, elems)?;
```

* **Parameters:** `q1`, `q2`, `q3`, the initial porosity, the nucleated porosity with mean strain and standard deviation, critical and failure porosity, and the strength that failed material keeps (2 %; elements are not removed). The default are the constants of Tvergaard and Needleman for the fracture of round bars, quoted from memory. They have to be fitted to a material.
* **Stress update:** backward Euler with exact integrals for growth and nucleation, and the exact tangent.
* **Finite strain** as for [metal plasticity](#metal-plasticity), but yield is checked for the Cauchy stress, because the volume changes.
* **Solver:** `K` is unsymmetric and loses definiteness when the material softens. Use `statics::solve_ilu_gmres` and `Criterion::Residual`, as for [Mohr–Coulomb](#soils-mohrcoulomb), and prescribe displacements.
* **The mesh matters** once the strain localises, unless the [nonlocal version](#nonlocal-version-by-gradient-theory) is used. The element size in the fracture zone acts as a parameter of the material.
* **Output:** element averages `porosity` and `equivalent_plastic_strain` (of the matrix).
* **Elements:** reduced integration. Incompatible modes work only up to small strains; plane stress has no such limit.
* **Not included:** the rate and temperature of `JohnsonCook`, void shape and shear modifications, nucleation by stress, and removal of elements.

`necking --gtn` pulls the bar of [`necking`](#metal-plasticity) until it breaks. In finite strain, the default, it necks, fails on the axis and then breaks outwards (100 axisymmetric `q8r`, 100 increments up to 14 mm):

| elongation | force | without voids | largest porosity |
|---|---|---|---|
| 5.60 mm | 77.14 kN | 77.34 kN | 0.002 |
| 8.40 mm | 62.98 kN | 69.17 kN | 0.076 |
| 9.24 mm | 35.49 kN | | 0.257, first element beyond 0.25 |
| 9.80 mm | 0.91 kN | 60.8 kN (CalculiX) | 0.367, broken |

* **Check without voids:** `--no-voids` gives 77.34, 69.17 and 22.77 kN at 5.6, 8.4 and 14 mm; CalculiX, whose yield stress is the Cauchy stress as well, 77.38, 69.18 and 22.80 kN with the same mesh.
* **Voids:** `--f0` sets the initial porosity and `--fN` the one that nucleates. More of either breaks the bar earlier:

  | `--f0` | `--fN` | largest force | first element fails | broken |
  |---|---|---|---|---|
  | 0 | 0.02 | 77.24 kN | 10.50 mm | 11.06 mm |
  | 0 | 0.04 (default) | 77.14 kN | 9.24 mm | 9.80 mm |
  | 0 | 0.08 | 76.96 kN | 7.89 mm | 8.12 mm |
  | 0.001 | 0.04 | 77.00 kN | 9.20 mm | 9.66 mm |
  | 0.01 | 0.04 | 75.69 kN | 8.79 mm | 9.10 mm |
  | 0.05 | 0.04 | 69.96 kN | 7.59 mm | 7.73 mm |
  | 0.01 | 0 | 75.88 kN | 11.06 mm | 11.76 mm |

* **Mesh:** with 5, 8 and 10 cells along the radius the force at 8.4 mm is the same to 0.001 kN. The first element fails at 9.24, 9.06 and 9.03 mm, and the bar is broken at 9.80, 9.52 and 9.45 mm.
* **Increments:** with 400 instead of 100, 63.33 kN at 8.4 mm, and broken at 9.96 mm.
* **In f32** the results are the same to 0.1 % until the first element fails. After that round-off changes how the bar breaks: at 9.80 mm it still carries between 0.9 and 4.5 kN.
* **Small strain** (`--small-strain`): the bar also necks, but only because of the voids, with the largest force of 91.2 kN at 10.6 mm, and it fails at 21.1 mm. During that fracture also tiny increments fail and the run stops. How far it gets, between a half and a fiftieth of the largest force in our runs, already changes with round-off.
* **Input files:** `*POROUS METAL PLASTICITY`, `*VOID NUCLEATION` and `*POROUS FAILURE CRITERIA`, see [below](#abaqus-input-files). `necking --gtn --e <file>` writes the bar as such a file. With `examples/decks/necking_gtn.inp`, up to 9.8 mm, the program `prisma` gives the forces of the table. `--mises` and `--johnson-cook --isothermal` work too.

### Nonlocal version by gradient theory

`Gtn::nonlocal` makes the fracture independent of the mesh. The porosity in the model no longer is that of the point, but follows from a field `phi` that solves one more differential equation with an internal length `l`. There is no integral over neighbours:

```
phi - l² div(grad(phi)) = kappa,   kappa = -ln(1 - f) of the point: plastic volume strain and nucleation
f = 1 - exp(-phi)                  used everywhere in the model
```

```rust
let mut data = GlobalData::new(2, 3, coords)?;                                // one more dof per node: phi
let law = Gtn::finite_strain(matrix).nonlocal();                              // "q8r_ul_gtn_nonlocal"
// ... block, plugins, setup and voids.apply as above, then
implicit_gradient::set_length(&mut data, elems, 0.5)?;
implicit_gradient::set_value(&mut data, voids.initial_nonlocal_value())?;
bc.extend(implicit_gradient::idle_dofs(&data));                               // nodes without phi, in every increment
implicit_gradient::interpolate(&mut data)?;                                   // before output
```

* **Same as the local model** where the strain is uniform.
* **Why `kappa` and not `f` itself:** `f` cannot exceed 1. In a thin row of elements that opens like a crack its average stops rising, the less strength is lost the finer the mesh, and the results depend on the mesh again.
* **Solution** together with the displacements, with the exact tangent. `Statics` scales the equations and also waits for `phi` to converge.
* **Gradient** in the undeformed body; `phi` is linear between the corners of the element.
* **Elements:** all shapes with full or reduced integration, in plane strain, plane stress, axisymmetric and 3-D, in small and finite strain, on the CPU and the GPU. Not the reduced H8, incompatible modes, B-bar, F-bar and shells, which are refused, and not in input files.
* **`l` is a material parameter.** Larger ones make the bar tougher, so the constants of the voids have to be fitted together with it. Elements of about `l / 2` are small enough here.

`necking --gtn --length <mm>` uses it. The bar of above with different meshes, forces in kN:

| cells along the radius | row in the neck | local, 9.10 mm | local, broken | `--length 0.5`, 9.10 mm | 10.50 mm | 11.06 mm | first element fails |
|---|---|---|---|---|---|---|---|
| 5 | 0.38 mm | 49.46 | 9.80 mm | 57.48 | 31.47 | 15.61 | 10.50 mm |
| 8 | 0.23 mm | 41.14 | 9.49 mm | 57.47 | 30.03 | 14.15 | 10.50 mm |
| 10 | 0.18 mm | 38.01 | 9.45 mm | 57.47 | 29.88 | 13.84 | 10.50 mm |
| 16 | 0.11 mm | 32.70 | 9.35 mm | 57.47 | 29.72 | 13.70 | 10.50 mm |
| 20 | 0.09 mm | 33.99 | 9.35 mm | 57.47 | 29.85 | 13.66 | 10.50 mm |

* **Other lengths:** with 0.25 mm the first element fails at 9.5 to 9.7 mm, with 1 mm at 13.4 to 13.6 mm (5 to 10 cells).
* **Increments** now matter more than the mesh: with 100, 200 and 400 (8 cells) the force at 10.50 mm, where it falls steeply, is 30.0, 35.3 and 37.7 kN. That is a shift of the fracture by 0.1 to 0.2 mm.
* **The tail** still depends on the mesh a little: with `--length 1` the force at 14 mm is 11.7, 10.7 and 10.4 kN with 5, 8 and 10 cells.
* **Small strain:** the run now follows the fracture to the end, at 23.4 mm, where the local model stops.
* **Plot:** `scripts/plot/necking.py` runs the local and the nonlocal model on these meshes and plots force against elongation (needs matplotlib):

```
python3 scripts/plot/necking.py                       # all meshes of the table, about an hour; output/necking_plot/necking.png
python3 scripts/plot/necking.py --cells 5 8 10        # a few minutes
python3 scripts/plot/necking.py --compare a b         # plot existing results of the example
```

### Tearing of a sheet with a hole

`examples/perforated_sheet.rs` is GTN in plane stress at large strain: a steel sheet of 40 × 80 × 2 mm with a hole of 10 mm is pulled until it tears from the hole to the edges. `--updated-lagrangian` (default) and `--total-lagrangian` give the same results; `--small-strain` is for comparison. With 180 `q8r` for a quarter of the sheet:

| elongation | force | 3-D (`--shape h20r`) | without voids | largest porosity |
|---|---|---|---|---|
| 1.2 mm | 34.92 kN | 34.94 kN | 34.95 kN | 0.009 |
| 1.4 mm | 35.40 kN, the largest | 35.55 kN | 35.57 kN | 0.024 |
| 2.0 mm | 32.63 kN | 36.15 kN | 35.37 kN | 0.080 |
| 3.0 mm | 20.30 kN | 27.51 kN | 29.73 kN | 0.228 |
| 3.3 mm | 17.33 kN, first element fails | | | 0.25 |
| 6.0 mm | 3.47 kN, torn | | | 0.360 |

* **Where plane stress ends:** it agrees with the 3-D sheet to 0.1 % up to 1.2 mm. Then the sheet necks locally next to the hole. In 3-D that neck is about as wide as the sheet is thick; plane stress has no such length and makes it as narrow as one row of elements. The 3-D sheet therefore carries more (36.2 kN) and tears later.
* **Mesh:** for the same reason the force after the maximum depends on the mesh. The largest force is 35.6, 35.4 and 35.4 kN with `--cells` 4, 6 (default) and 8, but the first element fails at 4.8, 3.3 and 2.7 mm.
* **Increments:** with 180 instead of 90 the largest force is 35.55 kN, and the first element fails at 3.5 mm.
* **Shapes:** `t3`, `t6`, `q4`, `q8`, `q9` and `q9r` have a largest force of 35.5 to 35.7 kN.
* **Small strain** gives 41.8 kN, because the equilibrium ignores that the sheet becomes thinner.

## Soils: Mohr–Coulomb

`MohrCoulomb` is perfect plasticity with cohesion `c`, friction angle `φ` and dilation angle `ψ`, for small strain; `FiniteMohrCoulomb` is the same for [finite strain](#mohrcoulomb-in-finite-strain). With tension positive and `σ₁ ≥ σ₂ ≥ σ₃`:

```
yield function     f = (σ₁ − σ₃) + (σ₁ + σ₃) sin φ − 2 c cos φ
plastic potential  g = (σ₁ − σ₃) + (σ₁ + σ₃) sin ψ
```

`ψ = φ` is associated flow. Real soil dilates less, `ψ < φ`: the flow is nonassociated, and `K` is unsymmetric. `φ = ψ = 0` is Tresca's law.

```rust
use prisma::materials::{MohrCoulomb, MohrCoulombParameters};
use prisma::newton::Criterion;

plugins.add(SolidPlugin::from(Solid::new(Shape::Q8, MohrCoulomb).reduced()?))?;      // "q8r_mohr_coulomb"
let elems = data.add_block("soil", 8, &conn, &["q8r_mohr_coulomb", "q8r_mohr_coulomb_commit"])?;
plugins.setup(&mut data)?;                       // then also set youngs_modulus and poisson_ratio
MohrCoulombParameters { cohesion: 10.0, friction_angle: 20.0, dilation_angle: 10.0 }.apply(&mut data, elems)?;   // degrees

// every increment
let options = StaticsOptions { criterion: Criterion::Residual, ..Default::default() };
Statics::new(&mut data, &plugins, &bc).linear_solver(&mut statics::solve_ilu_gmres).solve(&options)?;
cpu::run_stage(&mut data, &plugins, COMMIT_STATE)?;
```

* **Stress update** in principal stresses, in closed form for the faces, edges and the apex of the yield surface, so it cannot fail for large steps. The tangent is exact.
* **Linear solver.** CG, the default of `Statics`, needs a symmetric `K`. Use `statics::solve_ilu_gmres` or `solve_amg_gmres`, and `Criterion::Residual` for the line search. In the example below ILU needs about 40 iterations per solve and SA-AMG 200 to 300.
* **Much less dilation than friction.** The solution then need not be unique and localises in bands as thin as the mesh allows. Newton's method has trouble close to failure, the more so the finer the mesh; see the example. Associated flow has no such problem.
* **Tension** is limited to `c cot φ`, for every `ψ`. There the stiffness is zero. Incompatible modes and plane stress solve for some strains locally and fail at such points (`R` is not finite).
* **Locking:** use reduced integration of quadratic elements. `Q4` overestimates the limit load below by 29 %.
* **Initial stress**, small strain only: `MohrCoulombParameters::set_initial_stress`, after `youngs_modulus` and `poisson_ratio` are set. It has to be in equilibrium with the loads.
* **Not included:** hardening (see [hardening soil](#soils-hardening-soil)) and softening, and a separate tension cut-off.

`examples/strip_footing.rs` pushes a rigid strip footing into weightless soil until the ground fails. For associated flow the pressure at failure is known exactly (Prandtl). With `φ = ψ = 20°`, `q8r`:

| cells below half the footing | dofs | pressure / Prandtl |
|---|---|---|
| 4 | 1,818 | 1.038 |
| 6 | 2,720 | 1.027 |
| 8 | 3,618 | 1.020 |

The error falls in proportion to the cell size. `--friction`, `--dilatancy`, `--cohesion`, `--poisson`, `--young` and `--shape` set the soil and the element; the 3-D shapes (`h20r`, `t10`, ...) model a slice in plane strain, and `h20r` gives the same as `q8r`. Less dilation carries less, and costs more increments:

| `ψ`, 8 cells | pressure / Prandtl for `ψ = φ` | increments halved |
|---|---|---|
| 20° | 1.020 | 0 |
| 10° (default) | 1.014 | 95 |
| 0° | 0.972 | 101 |

`--e <file>` writes the model as an Abaqus input file for any of these options, with the elements that Abaqus has. `examples/decks/strip_footing.inp` is that of `strip_footing --cells 4 --e`; the program `prisma` gives the same force with it as the example.

With `φ = 25°` and `ψ = 0`, 6 cells, it stopped with an error at 0.83 of that pressure. Close to failure the pressure for `ψ < φ` depends a little on the increments, too.

### Mohr–Coulomb in finite strain

```rust
use prisma::materials::FiniteMohrCoulomb;
let soil = Solid::with_kinematics(Shape::Q8, UpdatedLagrangian, FiniteMohrCoulomb)?;
plugins.add(SolidPlugin::from(soil.reduced()?))?;      // "q8r_ul_mohr_coulomb"
```

Parameters, solver and limits are those above. Input files with `*MOHR COULOMB` use it for `NLGEOM=YES`.

* **Formulation:** that of [metal plasticity](#metal-plasticity), `F = F_e F_p` with logarithmic elastic strain. Any rotation and plastic strain are allowed. The closed-form stress update and the exact tangent stay.
* **Yield** is checked for the Cauchy stress, so `c` is a true stress also when the soil has dilated. (Metals keep their volume; their law uses the Kirchhoff stress.) `K` is therefore slightly unsymmetric even for `ψ = φ`.
* **Dilation never ends**, as there is no critical state. At large strain use a small `ψ`.

`strip_footing --updated-lagrangian` runs the example with it, and `--total-lagrangian` gives the same pressure. The pressure then has no limit: the footing sinks in and pushes up the ground beside it, which has to be moved as well. Pressure / Prandtl for `φ = 20°`, `q8r`:

| cells | `ψ` | settlement | small strain | finite strain |
|---|---|---|---|---|
| 4 | 10° | 10 mm | 0.721 | 0.722 |
| 4 | 10° | 60 mm | 1.032 | 1.070 |
| 4 | 20° | 60 mm | 1.038 | 1.114 |
| 6 | 20° | 60 mm | 1.027 | 1.101 |
| 8 | 20° | 60 mm | 1.020 | 1.092 |
| 4 | 20° | 400 mm | 1.041 | 1.558 |

Far less dilation than friction is as hard for Newton's method as in small strain. With `φ = 20°` and `ψ` of 0 to 2° some runs stop with an error, depending on the mesh and on `--steps`: with 6 cells and `ψ = 0`, 60 steps fail in finite strain and 120 do not, and in small strain it is the other way round.

**CalculiX 2.21** with `NLGEOM` gives 0.1 % less force on the footing at 2 mm and 0.4 % less at 4 mm, in one increment; for more it did not converge. The reason is the elastic law: with a cohesion so large that nothing yields, it gives the same force as Prisma's `StVenantKirchhoff`, that is, linear in the Green–Lagrange strain instead of the logarithmic one.

## Soils: hardening soil

`HardeningSoil` has the strength of Mohr–Coulomb, but the stiffness of real soil, after Schanz, Vermeer and Bonnier (1999), in small and [finite strain](#hardening-soil-in-finite-strain):

* **Shear hardening:** the triaxial test follows a hyperbola up to failure, with the secant stiffness `E50` at half the strength.
* **Compression hardening:** a cap, with the tangent stiffness `Eoed` in the oedometer.
* **Unloading and reloading** are elastic, with `Eur`, usually `3 E50`.
* **All three grow with the stress,** `E = Eref ((σ + c cot φ) / (pref + c cot φ))^m`.

```rust
use prisma::materials::{HardeningSoil, HardeningSoilParameters};

let element = Solid::new(Shape::Q8, HardeningSoil).reduced()?;
let elems = data.add_block("soil", 8, &conn, &["q8r_hardening_soil", "q8r_hardening_soil_commit"])?;
plugins.add(SolidPlugin::from(element.clone()))?;
plugins.setup(&mut data)?;

let soil = HardeningSoilParameters {
    eoed: 12e3,
    ..HardeningSoilParameters::new(10.0, 20.0, 10.0, 15e3)      // c, φ, ψ, E50 in kPa and degrees; usual values for the rest
};
soil.apply(&mut data, elems.clone())?;
let k0 = soil.k0_nc;
soil.set_initial_stress(&mut data, &element, elems, 1.0, |x| {  // OCR 1; weight 18 kN/m³, surface at y = 0
    let v = 18.0 * x[1];
    [k0 * v, v, k0 * v, 0.0, 0.0, 0.0]
})?;
```

* **Initial stress** matters, because the stiffness depends on it. It has to be in equilibrium with the loads; the example uses the residual at zero displacement as `external_force`. Without it soil starts without stress and needs cohesion.
* **Cap:** its shape and hardening follow from `Eoed` and `K0` of normally consolidated soil, in closed form. Combinations for which there is no cap are an error.
* **Stress update** with bracketed scalar iterations, for increments of any size. `Eur` and the dilatancy are those of the start of the increment, so results depend on the increments to first order. The tangent is exact and unsymmetric; solve as for [Mohr–Coulomb](#soils-mohrcoulomb).
* **Differences from the paper and other codes:** the cap uses the von Mises stress and is shifted by `c cot φ`; the dilatancy is Rowe's where that is positive, else zero.
* **Reduced `H20`** fails in normally consolidated ground, which has no shear stiffness between the two directions of equal stress. `H20` and `H27`, also reduced, work.
* **Not included:** small-strain stiffness, softening, end of dilation, tension cut-off.

`strip_footing --hardening-soil` is the strip footing above on such soil, embedded so that a surcharge acts beside it. Besides cohesion, friction and dilatancy angle it takes the parameters `--e50`, `--eoed`, `--eur`, `--power`, `--pref`, `--poisson`, `--k0` and `--failure-ratio`, and the state of the ground, `--surcharge`, `--weight` and `--ocr`. For associated flow the pressure at failure is again known (Prandtl, Reissner). With `φ = ψ = 20°`, `q8r`, `--settlement 1000 --steps 200`:

| cells below half the footing | pressure / exact |
|---|---|
| 4 | 1.037 |
| 6 | 1.026 |
| 8 | 1.019 |

Without surcharge the ratio with 4 cells is 1.040, the same as with Mohr–Coulomb. Far below failure the two differ: at the default settlement of 200 mm (`ψ = 10°`, 4 cells) the pressure is at 0.865, and with `--unload` the footing is 13 times stiffer when it is unloaded there half-way. 50, 100 and 400 increments give 0.863, 0.865 and 0.866.

### Hardening soil in finite strain

`FiniteHardeningSoil` is the same law for large deformation, for `UpdatedLagrangian`, and with `PullBack` for `TotalLagrangian`:

```rust
use prisma::materials::{FiniteHardeningSoil, PullBack};
let element = Solid::with_kinematics(Shape::Q8, UpdatedLagrangian, FiniteHardeningSoil)?.reduced()?;          // "q8r_ul_hardening_soil"
let element = Solid::with_kinematics(Shape::Q8, TotalLagrangian, PullBack(FiniteHardeningSoil))?.reduced()?;  // "q8r_tl_hardening_soil"
```

* **Formulation:** `F = F_e F_p` and the logarithmic elastic strain, as for [Mohr–Coulomb](#mohrcoulomb-in-finite-strain). Yield, `pp` and the stiffness refer to the Cauchy stress. The stiffness is constant within an increment; at its end the elastic strain is replaced by the one that gives the same stress with the stiffness of the next.
* **The two formulations** give the same `K`, `R` and history. The output `stress` is the Cauchy stress or the second Piola–Kirchhoff stress.
* **Example:** `strip_footing --hardening-soil --updated-lagrangian` or `--total-lagrangian`. After 200 mm (4 cells, `ψ = 10°`) the pressure is 249.4 kPa, against 239.0 kPa in small strain, and it goes on rising. Beyond 300 to 500 mm the run can stop, because the surcharge folds over the soft element beside the edge of the footing; with `--surcharge 0`, `--rough` or `--shape q4` it reaches 1000 mm.

### Hardening soil footing as an input file

`--e <file>` writes the model as an [input file](#hardening-soil-in-input-files) for the program `prisma`, for the 2-D shapes and without `--unload`. `examples/decks/strip_footing_hardening_soil.inp` is that of `strip_footing --hardening-soil --cells 4 --e`; the program gives the same force with it as the example.

## Soils: Modified Cam Clay

`ModifiedCamClay` is the critical state model of Roscoe and Burland (1968) for soft clay, in small strain. With the mean effective pressure `p` and the von Mises stress `q`:

```
yield, flow   q²/M² + p (p − pc) = 0,  associated
hardening     dpc/pc = dεᵥᵖ / (λ* − κ*)
elasticity    dp/p = dεᵥᵉ / κ*,  ν constant          λ* = λ/(1 + e0),  κ* = κ/(1 + e0)
```

```rust
use prisma::materials::{ModifiedCamClay, ModifiedCamClayParameters};

let element = Solid::new(Shape::Q8, ModifiedCamClay).reduced()?;
let elems = data.add_block("clay", 8, &conn, &["q8r_modified_cam_clay", "q8r_modified_cam_clay_commit"])?;
plugins.add(SolidPlugin::from(element.clone()))?;
plugins.setup(&mut data)?;

let clay = ModifiedCamClayParameters::new(1.0, 0.2, 0.04, 1.0);      // M, λ, κ, e0; ν = 0.3
clay.apply(&mut data, elems.clone())?;
clay.set_initial_stress(&mut data, &element, elems, 1.0, |_| [-100.0, -100.0, -100.0, 0.0, 0.0, 0.0])?;   // pc 1.0 times that of the stress
```

* **Critical state:** sheared long enough, soil flows at `q = M p` without changing its volume. So the undrained strength is finite and follows from the law, loose clay contracts, and dense clay dilates and softens. There is no dilation angle. `modified_cam_clay::critical_state_ratio` gives `M` for a friction angle.
* **Initial stress is required.** Without pressure this soil has neither stiffness nor strength, and the stress is not finite.
* **Stress update:** the volumetric laws are integrated exactly, so the undrained stress path and compression at a constant ratio of the stresses do not depend on the size of the increments. The tangent is exact and unsymmetric; solve as for [Mohr–Coulomb](#soils-mohrcoulomb).
* **Not included:** finite strain, input files, a dependence of `M` on the third invariant (the strength in extension and plane strain is too high), structure, creep.

`examples/triaxial.rs` makes two laboratory tests and compares each with its exact solution, with `--mcc` (default) on this material, with `--casm` on [CASM](#soils-clay-and-sand-model-casm), with `--mohr-coulomb` on [Mohr–Coulomb](#soils-mohrcoulomb) and with `--hardening-soil` on [hardening soil](#soils-hardening-soil). In the **triaxial test** a cylinder is compressed, with `--undrained` (default) with [water in its pores](#soils-pore-water-pressure) that cannot leave, with `--drained` without; in the **oedometer test** a disc in a stiff ring is loaded, unloaded and loaded again. With the default clay, the parameters above:

| undrained triaxial test, `p0` = 100 kPa | `q` at 20 % strain | exact, `M p0 (OCR/2)^(1 − κ/λ)` |
|---|---|---|
| OCR 1 | 57.435 kPa | 57.435 kPa |
| OCR 4 | 174.111 kPa | 174.110 kPa |
| OCR 8 | 303.158 kPa | 303.143 kPa |
| OCR 1, `--rough` ends | 57.750 kPa | – |

On the way the error of `q` with OCR 1 is at most 0.36 kPa with 100 increments and 0.09 with 400. In the oedometer (50, 400, 100, 1600 kPa) the void ratio is exact to 1e-10 and `K0`, 0.722 in first loading, to 3e-9.

| drained triaxial test, `p0` = 100 kPa | `q` at 20 % strain | exact | volume lost | exact |
|---|---|---|---|---|
| OCR 1 | 124.390 kPa | 124.951 kPa | 8.051 % | 8.086 % |
| OCR 4 | 160.646 kPa | 160.245 kPa | −0.812 % | −0.909 % |
| OCR 8 | 190.170 kPa | 189.394 kPa | −4.875 % | −4.914 % |

These differences are of first order in the increments: with 400 instead of 100, `q` is 124.810 kPa for OCR 1. The drained strength at the critical state is `3 M p0 / (3 − M)` = 150 kPa for every OCR; normally consolidated clay needs more strain to reach it.

**Mohr–Coulomb in the same tests** (`φ = 25°`, `ψ = 0`, `c = 0`, which is `M = 0.984`): the pressure `p` stays until the soil fails, so `q` reaches 98.4 kPa at `p0` = 100 kPa, 1.7 times that of normally consolidated Cam Clay, because the law does not know that soft clay wants to contract. With `--dilatancy` above 0 there is no undrained strength at all. Drained, `q` ends at `3 M p0 / (3 − M)` = 146.4 kPa. The default element is `q8` with full integration, as reduced integration fails in these tests with this material. In the oedometer the settlement is linear in the pressure and comes back when the soil is unloaded.

**Hardening soil in the same tests** (`φ = 25°`, `ψ = 0`, `c = 0`, `E50 = Eoed` = 6000 kPa) contracts before it fails, so undrained `q` ends at 82.4 kPa at `p0` = 100 kPa, between the other two; drained at 146.4 kPa, as Mohr–Coulomb. There is no closed form, and the example compares with the equations of the law at a point, integrated in very small steps: with 100 increments `q` is off by at most 0.14 and 0.58 kPa, of first order in the increments. Undrained and without dilation, the even state is not the only solution any more after failure; with `--cells 4` `q` falls by 1.7 % there, with the default of 2 it does not.

**Water** is in the sample in all tests, and its pressure is in every table and VTK file. `--permeability` (m/s) makes the time count: with `--drained` and in the oedometer it leaves through the two ends while the test takes `--duration` or `--stage-duration` (days). Cam Clay with OCR 1 in one day:

| `--drained`, permeability m/s | `q` at 20 % strain | mean pore pressure | volume lost |
|---|---|---|---|
| not given, full drainage | 124.4 kPa | 0 | 8.05 % |
| 1e-8 | 123.9 kPa | 0.1 kPa | 8.02 % |
| 1e-9 | 119.8 kPa | 1.6 kPa | 7.72 % |
| 1e-10 | 90.3 kPa | 20.4 kPa | 5.07 % |
| 1e-11 | 60.6 kPa | 44.7 kPa | 1.30 % |
| `--undrained` | 57.4 kPa | 61.7 kPa | 0 |

`--bulk-modulus` (kPa) makes the water compressible, with the porosity from `--void-ratio`. The 2.2e6 kPa of water change the undrained `q` by 0.01 kPa; with 2000 kPa, as with air in it, it is 66.0 kPa, and the exact solution 66.0 kPa.

**Loading path from a file:** `--path <file>` drives the triaxial test along a path of the total stress in the p-q plane. The first line is the stress at the start; the examples are in `examples/paths`:

```
100, 0                 # p, q in kPa at the start
200, 0, 20             # p, q, steps, days: straight to this stress
200, 100, 40
strain, 20, 3, 60      # strain in percent, dq/dp, steps, days: by an axial strain, in this direction
```

* **Undrained,** the effective path follows from the test, as `p` is the total pressure. The days count with `--permeability` only; a line that repeats the stress lets the water drain.
* **A stress cannot go beyond the strength.** The run then stops there, tells where, and keeps the results. A line `strain` goes on, through a peak as well: the side pressure follows the axial one.
* **Results** in `output/triaxial/path`: `path.csv` with the total and the effective stress, pore pressure, strains, and the solution of the equations of the law in very small steps; VTK files.

**CSV files:** `triaxial.csv`, `oedometer.csv` and `path.csv` all have `p_kpa`, `q_kpa`, the axial strain `ea_percent`, the volume lost `ev_percent` and the preconsolidation pressure `pc_kpa` (empty for Mohr–Coulomb), averages of the sample, each followed by its exact solution. In `oedometer.csv` `q` is negative after much unloading: the ring keeps the horizontal pressure, so `K0` rises above 1. `scripts/plot/triaxial_csv.py` plots one or several of them, without running anything:

```
python3 scripts/plot/triaxial_csv.py output/triaxial/triaxial/triaxial.csv            # triaxial.png beside it
python3 scripts/plot/triaxial_csv.py a.csv b.csv --labels "OCR 1" "OCR 8" --m 1 --out compare.pdf
```

`scripts/plot/triaxial.py` runs the example several times, for three OCR, also with `--casm`, or with `--mohr-coulomb` or `--hardening-soil` for three cell pressures, and plots stress, stress path, pore pressure, volume and void ratio against the exact solutions. A second figure, `triaxial_pq`, has the stress paths of both tests in the p-q plane with the critical state or failure line, and the yield surfaces of Cam Clay or CASM at the start. Clay with OCR below 2 stays below the critical state line and reaches it from there; with more it yields above the line, softens, and comes down to it. The script needs Python with matplotlib:

```
python3 scripts/plot/triaxial.py                    # output/triaxial_plot/mcc/triaxial.png and triaxial_pq.png
python3 scripts/plot/triaxial.py --casm             # output/triaxial_plot/casm/...
python3 scripts/plot/triaxial.py --mohr-coulomb     # output/triaxial_plot/mohr-coulomb/...
python3 scripts/plot/triaxial.py --hardening-soil   # output/triaxial_plot/hardening-soil/...
python3 scripts/plot/triaxial.py --drained --path examples/paths/drained.csv   # output/triaxial_plot/mcc-drained-path/path.png
python3 scripts/plot/triaxial.py --drained          # output/triaxial_plot/mcc-drained/...
python3 scripts/plot/triaxial.py --ocr 1 4 --format pdf -- --m 1.2   # options after -- go to the example
```

## Soils: Clay And Sand Model (CASM)

`Casm` is the unified critical state model of Yu (1998), in small strain. It is [Modified Cam Clay](#soils-modified-cam-clay) with two more parameters for the shape of the yield surface, so that it also fits sand and strongly overconsolidated clay. With `η = q/p`:

```
yield         (η/M)ⁿ + ln(p/pc) / ln r = 0
flow          dεᵥᵖ/dε_qᵖ = M (1 − (η/M)ⁿ) / (m (η/M)ⁿ⁻¹)        general, m from K0 (default)
                         = 9 (M − η) / (9 + 3M − 2Mη)           Rowe, the original one
hardening     dpc/pc = dεᵥᵖ / (λ* − κ*)                         elasticity as Modified Cam Clay
```

```rust
use prisma::materials::{Casm, CasmFlow, CasmParameters};

let element = Solid::new(Shape::Q8, Casm).reduced()?;                      // "q8r_casm"
let clay = CasmParameters::new(0.9, 0.093, 0.025, 0.6, 4.5, 2.718);        // M, λ, κ, e0, n, r; ν = 0.3, K0 = 1 − sin φ
let clay = CasmParameters { flow: CasmFlow::K0(0.6), ..clay };             // or General(m), Rowe
clay.apply(&mut data, elems.clone())?;
clay.set_initial_stress(&mut data, &element, elems, 1.0, |_| [-100.0, -100.0, -100.0, 0.0, 0.0, 0.0])?;
```

* **`n ≥ 1`** bends the yield surface, and the **spacing ratio `r > 1`** is `pc/p` at the critical state. Clay has about 1 to 5 and 1.5 to 3, sand a far larger `r`. `n = 1`, `r = e` is the yield surface of the original Cam Clay.
* **State parameter:** sand is described by its void ratio less that at the critical state. `ocr_for_state` turns it into the `ocr` of `set_initial_stress`.
* **Flow rule:** `K0` of normally consolidated soil gives the `m` of the general one. The original flow rule of Rowe gives `K0 = 1` in the oedometer for usual parameters, and far below the critical state the equations lose their ellipticity: runs with normally consolidated soil stop. Use it for overconsolidated or dense soil only. The critical state and the undrained stress path are the same with both.
* **Stress update** as for Modified Cam Clay: undrained stress path and `K0` line exact for increments of any size, exact unsymmetric tangent. The initial stress is required.
* **Loose soil softens** after the peak of an undrained test. The even state is then not the only solution, and the mesh leaves it: hardly for the clay below, a lot for loose sand; with very loose sand the run stops soon after the peak.
* **Not included:** as for Modified Cam Clay.

`triaxial --casm` makes the laboratory tests of [Modified Cam Clay](#soils-modified-cam-clay) with the same `M`, `λ`, `κ`, `e0`, and `n` = 4.5, `r` = 2.7:

| `p0` = 100 kPa | undrained: largest `q` | at 20 % strain | exact | drained: largest `q` | at 20 % strain | exact |
|---|---|---|---|---|---|---|
| OCR 1 | 60.32 kPa | 45.71 kPa | 45.67 kPa | 127.62 kPa | 127.62 kPa | 127.89 kPa |
| OCR 4 | 134.63 kPa | 134.63 kPa | 134.75 kPa | 149.67 kPa | 149.67 kPa | 149.66 kPa |
| OCR 8 | 219.61 kPa | 219.61 kPa | 220.21 kPa | 177.16 kPa | 169.10 kPa | 169.09 kPa |

There is no closed form for the strain, so the example compares with the equations of the law at a point, integrated in very small steps. In the oedometer the void ratio is exact to 1e-8 and `K0` = 0.571 to 1e-10. The strength at the critical state is `M p0 (OCR/r)^(1 − κ/λ)` undrained and `3 M p0 / (3 − M)` drained. Sand, dense by a state parameter of −0.02:

```
cargo run --release --example triaxial -- --casm --triaxial --drained --m 1.2 --lambda 0.0135 --kappa 0.005 --void-ratio 0.7 --n 4 --r 1000 --state-parameter -0.02
```

## Soils: pore water pressure

The pores of soil below the water table are full of water. `PoreWater` adds its pressure `p` to a [solid element](#elements) with any small-strain material (consolidation theory of Biot):

```
div(σ' − p I) + b = 0                 equilibrium; the material gives the effective stress σ'
div(u̇) + S ṗ + div(v) = 0             balance of the water
v = −k/γw (grad p − g)                Darcy's law
```

| the soil is loaded | the water | the soil |
|---|---|---|
| fast compared to the flow, **undrained** | cannot leave, `p` rises | keeps its volume; friction does not grow with the load |
| in between, **consolidation** | is squeezed out | settles while the load moves from the water to the grains |
| slowly, **drained** | leaves without resistance | behaves as if dry |

```rust
use prisma::elements::{PoreWater, PoreWaterParameters, PoreWaterPlugin, pore_water};
let mut data = GlobalData::new(2, 3, coords)?;                        // one more dof per node: the pressure
plugins.add(SolidPlugin::from(Solid::new(Shape::Q8, MohrCoulomb).reduced()?))?;
plugins.add(PoreWaterPlugin::new(Shape::Q8)?)?;                       // "q8_pore_water"
let elems = data.add_block("clay", 8, &conn, &["q8r_mohr_coulomb", "q8r_mohr_coulomb_commit", "q8_pore_water"])?;
plugins.setup(&mut data)?;
PoreWaterParameters::new(1e-9, 9.81).apply(&mut data, elems)?;        // k in m/s, γw in kN/m³

let mut bc = pore_water::idle_dofs(&data);                            // nodes without a pressure
bc.push((pore_water::pressure_dof(&data, surface_node), 0.0));        // the water leaves here
// each time step:
pore_water::begin_step(&mut data, None, dt)?;                         // Some(&asm) if it is assembled on the GPU
Statics::new(&mut data, &plugins, &bc).linear_solver(&mut statics::solve_ilu_gmres).solve(&options)?;
// ... commit the history as usual; before output:
pore_water::interpolate_pressure(&mut data)?;
```

* **Elements:** T6, Q8, Q9 (plane strain, or `PoreWater::axisymmetric`), T10, H20, H27, W15, P13, each with the solid in full or, except for T6, W15 and P13, reduced integration. The displacement is quadratic and the pressure linear, given at the corners. Linear elements are refused, because the pressure would oscillate.
* **Boundaries** are impermeable unless a pressure is prescribed. The residual there is minus the volume that flows in during the step.
* **Excess or total pressure.** By default `p` is the pressure above the hydrostatic one, and the weight of the soil that under buoyancy. With `PoreWaterParameters::gravity` it is the whole pressure, for seepage.
* **Compressible water:** `PoreWaterParameters::new(k, γw).compressible(Kw, n)?` with the bulk modulus `Kw` (about 2.2e6 kPa, much less with a little air in it) and the porosity `n` gives `S = n/Kw`. Without it water is incompressible, which hardly differs unless the soil is very stiff.
* **Time steps** are implicit Euler, first order. `dt = 0` is perfectly undrained. Right after a sudden load, steps shorter than `h²/(6 cv)` make the pressure overshoot at the drained surface.
* **Solver:** `K` is indefinite. Use GMRES with an incomplete LU and `Criterion::Residual`. Undrained soil at failure is nearly singular and needs the complete factors (`IluPattern::new(.., usize::MAX)`) and `StaticsOptions::residual_tol`, as in the example. SA-AMG is not made for this system.
* **Results:** `displacement` and `pressure` at the nodes, and for each element `stress` (effective), `pore_pressure` and `water_velocity`.
* **Not included:** finite strain, unsaturated soil, permeability that changes with the volume, inertia, linear elements, and pore water in input files.

**Consolidation.** `examples/consolidation.rs` loads a clay layer and compares settlement and pressure with Terzaghi's solution at every step. With the default 60 steps the degree of consolidation is within 0.011 and the pressure at the base within 0.017 of the initial one; with 240 steps within 0.002 and 0.003. The VTK files hold the exact solution as `terzaghi_pressure` and `terzaghi_displacement` next to the computed one.

Both examples take the bulk modulus of the water in kPa, `--bulk-modulus`, and the `--porosity` (default 0.4). They write all results to one folder, `output/consolidation` and `output/strip_footing` or that of `--out`: the state after every step as `step_*.vtk`, the state at the end and a CSV table; open `steps.vtk.series` there in ParaView, which has the time of each step.

**Strip footing.** `--permeability` saturates the ground of `strip_footing`, for both materials, and `--duration` is the time in days in which the footing sinks in. Mohr–Coulomb with `φ = 20°`, `ψ = 0`, 40 mm in one day, 6 cells below half the footing:

| permeability, m/s | pressure, kPa | |
|---|---|---|
| 1e-15 | 51.8 | undrained; exact `(2 + π) c cos φ` = 48.3 |
| 1e-9 | 64.5 | |
| 1e-8 | 95.7 | |
| 1e-7 | 135.8 | |
| 1 | 146.7 | drained, as dry soil |

The same footing carries a third if it is loaded too fast for the water to leave. The error of the undrained pressure is 8.5, 7.2 and 4.8 % with 4, 6 and 8 cells. Use `--dilatancy 0` for undrained soil: dilation that never ends makes it stronger without limit. On hardening soil (`ψ = 0`, 200 mm, 4 cells) the pressure is 89.6 kPa undrained and 218.4 kPa drained.

### Modified triangle and tetrahedron

`Solid::modified()` makes quadratic triangles and tetrahedra usable in contact:

```rust
plugins.add(SolidPlugin::from(Solid::new(Shape::T10, LinearElastic).modified()?))?;   // "t10m_elastic"
plugins.add(SolidPlugin::from(Solid::new(Shape::T6, LinearElastic).modified()?))?;    // "t6m_elastic"
```

* **Why:** a uniform pressure on a side of the ordinary T10 gives no force at its corners. In the modified ones all nodal forces of pressure, weight and mass are positive, 1/12 and 1/4 of the total for a side of T10, and 1/4, 1/2, 1/4 for an edge of T6.
* **Formulation:** four triangles or twelve tetrahedra with linear displacement, whose gradients are averaged to the points of the full element. T10 also gets the average volume change of B-bar and F-bar, and a small hourglass stiffness (`modified_with(c)`, default 0.01). After Guo et al. (2000) and Thoutireddy et al. (2002).
* **Not identical to Abaqus:** `CPE6M` and `C3D10M` have the same purpose, but their formulation is not published in full. Input files with them give a warning.
* **T6** is as good as the ordinary one in bending and plastic flow. With straight edges, except in axisymmetry, it is the same element with other midside nodes: their distance from the line between the corners is 4/3 of the ordinary one. So the displacement of a midside node is less accurate than that of a corner.
* **T10** does not lock: a cantilever with ν = 0.4999 and two cells through the height reaches 1.00 × beam theory, against 0.93 for the ordinary T10. In bending it is soft on coarse meshes: 1.40 × beam theory with one cell through the height, 1.03 with two, 1.00 with four (ν = 0.3). Use the ordinary T10 where there is neither contact nor locking: it is also closer in `strip_footing` (1.05 × Prandtl against 1.11).
* **Not for** pore water and nonlocal laws.

## Reduced integration

### Hex8

`Hex8::reduced()` turns any Hex8 into the uniform strain element of Flanagan and Belytschko: one material point, average shape function gradients and hourglass stiffness. The kernel is named `h8r_...` instead of `h8_...`. `Solid::new(Shape::H8, law).reduced()?` is the same element.

```rust
plugins.add(Hex8Plugin::from(Hex8::new(LinearElastic).reduced()))?;                  // "h8r_elastic"
plugins.add(Hex8Plugin::from(Hex8::new(LinearElastic).reduced_with(0.01)))?;         // other hourglass coefficient
```

* **Locking.** It does not lock near incompressibility: a 16×4×4 cantilever with ν = 0.4999 reaches 1.02 × beam theory, against 0.16 with full integration.
* **Coarse meshes** in bending depend on the hourglass coefficient (default 0.005, relative to the shear modulus). Use at least four elements through the thickness.
* **`stress`** is the value at the single point.

### Quadratic elements

`Solid::reduced()` does the same for Q8, Q9, T10, H20 and H27. The kernels are named `q8r_...`, `h20r_...` and so on.

```rust
plugins.add(SolidPlugin::from(Solid::new(Shape::H20, LinearElastic).reduced()?))?;             // "h20r_elastic"
plugins.add(SolidPlugin::from(Solid::new(Shape::H27, LinearElastic).reduced_with(0.2)?))?;     // other hourglass coefficient
```

| | points | modes without strain | default coefficient | Abaqus |
|---|---|---|---|---|
| Q8 | 2×2 | 1 | none | `CPE8R` |
| Q9 | 2×2 | 3 | 0.1 | – (`CPE9R` in input files) |
| T10 | 1 | 18 | 1 | – |
| H20 | 2×2×2 | 6 | none | `C3D20R` |
| H27 | 2×2×2 | 27 | 0.1 | `C3D27R` (similar, not identical) |

* **Hourglass control** is an elastic stiffness on the part of the displacement gradient that the reduced points miss. It vanishes for homogeneous deformation and rigid rotation, and for the quadrilaterals and hexahedra also for quadratic displacements on undistorted meshes.
* **Q8 and H20** have none by default, which is the standard formulation. Use at least two elements in each direction across the section: in a single row of H20 the free modes can grow in large bending until `K` is indefinite and PCG stops with a breakdown. `reduced_with(0.001)` cures that.
* **T10 is rarely worth reducing.** With one point its bending stiffness comes entirely from the hourglass control. It converges and is within 1 % of beam theory with two cells through the thickness (ν = 0.3), but with one cell it can be off by 50 %, where the full T10 is within 3 %.
* **Near incompressibility** (ν = 0.4999, 16×2×2 cantilever), relative to beam theory: H20 0.95 instead of 0.94, H27 0.97 instead of 0.94.
* **Curved elements:** in 3-D a uniform stress state is reproduced exactly only if the edges are straight.

## Kinematics

This section uses Hex8 as the example; `SolidPlugin` has the same two constructors. `Hex8Plugin::new(law)` uses small strain. `Hex8Plugin::with_kinematics(kin, law)?` takes any `Kinematics`, and its kernel is named `h8_<kinematics>_<law>`. At each Gauss point the kinematics turns `grad u` into a strain for the law, and says how to form the weak form through two maps and a volume factor. With `g_a = P ∇₀N_a` and `w = vol · dV`, the element assembles

```
R_a  = Σ w A σ g_a
K_ab = Σ w [ A B(g_a)ᵀ C B(g_b) Aᵀ + (g_a·σ g_b) I ]
```

| | strain, law's stress | P (`grad_map`) | A (`disp_map`) | `vol` | geometric term |
|---|---|---|---|---|---|
| `SmallStrain` (default) | sym(∇u), Cauchy | I | I | 1 | no |
| `TotalLagrangian` | Green–Lagrange, 2nd Piola–Kirchhoff | I | F | 1 | yes |
| `UpdatedLagrangian` | Euler–Almansi, Cauchy | F⁻ᵀ | I | det F | yes |

* **Matching law.** Each kinematics declares its `StrainMeasure`, and a law lists the ones it is written for in `accepts()` (default: small strain only). A mismatch is an error when the element is built. Laws also receive the deformation gradient, `(*mp).def_grad`.
* **Incremental formulations**, for rate-form laws, are not built in. They keep the last converged `grad_u` in the kinematics' own history (`num_state()`), committed together with the law's. `tests/kinematics_tests.rs` has a working example.
* **Volumetric locking** near incompressibility is a matter of the element, not of the kinematics: see [B-bar and F-bar](#b-bar-and-f-bar), which work with all of them.

### Finite strain

```rust
use prisma::{elements::Hex8Plugin, materials::NeoHookean, TotalLagrangian, UpdatedLagrangian};
plugins.add(Hex8Plugin::with_kinematics(TotalLagrangian, NeoHookean::Material)?)?;   // "h8_tl_neo_hooke"
plugins.add(Hex8Plugin::with_kinematics(UpdatedLagrangian, NeoHookean::Spatial)?)?;  // "h8_ul_neo_hooke"
```

The two are the same model and give the same `K` and `R`; pick by the stress you want. `StVenantKirchhoff::{Material, Spatial}` is linear elasticity for large rotations and works the same way (`h8_tl_svk`, `h8_ul_svk`); it is meant for small strains and gives no resistance to an element being inverted. `NeoHookean` reads `youngs_modulus` and `poisson_ratio` like `LinearElastic`, and reduces to it at small strain.

#### Plasticity in the total Lagrangian formulation

[Metal plasticity](#metal-plasticity), [`Gtn`](#ductile-fracture-gursontvergaardneedleman) and [`FiniteMohrCoulomb`](#mohrcoulomb-in-finite-strain) are written for `UpdatedLagrangian`. `PullBack` makes them, or any other law for it, work with `TotalLagrangian`:

```rust
let law = PullBack(MetalPlasticity::finite_strain(JohnsonCook));
plugins.add(Hex8Plugin::with_kinematics(TotalLagrangian, law)?)?;                    // "h8_tl_johnson_cook"
```

`K`, `R` and the history are the same to round-off; only `stress` differs. It has no advantage in accuracy or speed.

The examples with finite strain (`cantilever`, `necking`, `perforated_sheet`, `upsetting`, `hertz_contact`, `frictional_contact`, `ironing`, `self_contact`, `overload_stop`, `rolling_contact`, `extrusion`, `strip_footing`, `snap_through`, `snap_back`, `cylindrical_roof`, `cylinder_buckling`) take `--total-lagrangian` or `--updated-lagrangian`. `cantilever`, `necking`, `upsetting`, `ironing` and `strip_footing` also take `--fbar` with them, and `--bbar` with `--small-strain`; the others have incompatible modes, quadratic elements or shells.

#### Notes

* **Solving.** The problem is nonlinear; see [Nonlinear statics](#nonlinear-statics). `examples/cantilever.rs` adds adaptive load steps. `coords` stays the undeformed mesh throughout.
* **`stress` output** is the second Piola–Kirchhoff stress with `TotalLagrangian` and the Cauchy stress with `UpdatedLagrangian`. Use `UpdatedLagrangian` if you want a meaningful `von_mises`.
* **Inverted elements** (`det F ≤ 0`) make `R` and `K` non-finite with `NeoHookean`. `statics` then shortens the step; check for it in a Newton loop of your own.
* **Loads** in `external_force` are dead loads. Follower loads such as pressure need their own kernel.
* **Buckling.** Past a limit or bifurcation point `K` is no longer positive definite and PCG stops with an error. See [Snap-through and snap-back](#snap-through-and-snap-back).

### Nonlinear statics

`statics::Statics` finds the equilibrium for the load in `external_force` and the prescribed displacements, starting from `displacement`. The `prisma` program uses it for every increment.

```rust
let stats = Statics::new(&mut data, &plugins, &prescribed)
    .gpu(Some(&asm))                                 // optional: assemble on the GPU
    .linear_solver(&mut my_solver)                   // optional: default is SA-AMG-PCG on the CPU
    .solve(&StaticsOptions { tol: 1e-4, ..Default::default() })?;   // 1e-4 for f32, default 1e-8
```

* **Newton's method with line search.** By default (`LineSearch::WhenNeeded`) full steps are tried first, as they need fewer iterations where they converge. If they do not, the increment starts again with line search. `Always` and `Never` are the alternatives.
* **Criterion.** A step is shortened until the work `du·R` at its end is no longer clearly positive, so that it does not overshoot the minimum of the potential energy (`newton::Criterion::Work`). `‖R‖` itself has to rise when a slender part bends, so requiring it to fall, as for Cahn–Hilliard, makes no progress there.
* **What it brings.** `cantilever --load tip --updated-lagrangian --one-step` applies the full load (PL²/EI = 10, bending by 0.82 L) in a single increment and converges in 17 iterations, to the same solution as the default run with about ten load steps. Without line search, full steps fail beyond an increment of roughly PL²/EI = 0.5 from the straight beam. With small increments it saves nothing.
* **Limits.** `K` must stay positive definite: past a limit or bifurcation point the solution fails, and so can a large increment in strong compression. *Prescribed displacements* are applied in one full step, which the line search cannot shorten, and need small increments: a bar was stretched reliably in increments of 5 to 10 % of its length, but not of 20 %. After a failure `displacement` is restored, so the increment can be repeated with less load.
* **Unsymmetric `K`,** as with [Mohr–Coulomb](#soils-mohrcoulomb): `.linear_solver(&mut statics::solve_ilu_gmres)`, or `solve_amg_gmres`, and `criterion: Criterion::Residual` in the options, which asks `‖R‖` to fall instead.
* **History** is not committed; do that after `solve`, see [Writing a constitutive law](#writing-a-constitutive-law).

### Snap-through and snap-back

`statics::LoadPath` follows the equilibrium of a structure beyond its limit load with the arc-length method. The loads and prescribed displacements grow in proportion to a load factor, which is an unknown; the length of each step along the path is given instead.

```rust
// `external_force` and `prescribed` hold the values at the load factor 1
let mut path = LoadPath::new(&mut data, &plugins, &prescribed)?.gpu(Some(&asm));   // .gpu is optional
let opts = ArcLengthOptions { first_load: 0.05, max_step: 5.0, ..Default::default() };
while path.load() < 1.0 {
    let step = path.step(&opts)?;            // load, load_rate, limit, negative, ...
    // path.data() has `displacement` and `external_force` at this point
}
```

* **Method.** `|Δu| = Δs` (Crisfield's cylindrical form; `load_weight` adds the load). Each step starts along the tangent of the path in the direction of the last one. The step length adapts to the number of corrections, and a step that fails, or that turns by more than `max_turn`, is halved.
* **Limit loads.** `step.limit` is the load factor at a limit point within the step, interpolated. For a finer path, reduce `max_step`, in units of the first step.
* **Stability.** `step.negative` is the number of negative eigenvalues of `K`: 0 for a stable state. If it changes without a limit point, another path branches off there. `LoadPath` does not switch to it. For buckling, give the mesh or the load a small imperfection, as in the [example below](#buckling-of-a-cylinder).
* **Linear solver.** `K` is indefinite on unstable parts of the path, so conjugate gradients cannot be used. Two solvers for symmetric `K` are included, and `linear_solver` takes any other. The second one also runs on the GPU, with the AMG setup on the CPU: `statics::solve_amg_minres_gpu(&ctx, Precision::F64)`. The times are for 2 CPU threads:

| | `statics::solve_direct` (default) | `statics::solve_amg_minres` |
|---|---|---|
| Method | sparse LDLᵀ, reverse Cuthill–McKee order | MINRES with SA-AMG |
| Use for | slender and thin bodies, small models | compact 3-D bodies beyond about 10,000 dofs |
| `step.negative` | yes | no |
| Roof below, 2,601 dofs, whole path | 10 s | 74 s |
| Cube of Hex8, 6,591 / 46,875 dofs, one matrix | 0.6 s / 140 s | 0.6 s / 4 s |

* **History** is not committed; do that after every step, with `path.data_mut()`.
* **f32.** Thin structures need `Precision::F64`. In f32, use `tol: 1e-4`; the limit loads of the arch in the tests are then off by 0.15 %.
* **Limits.** Damage and other local softening may need a constraint on selected dofs, such as the crack opening; it is not included. The `prisma` program does not use the arc-length method, and `*STATIC, RIKS` is not read.
* **Corrections and cuts.** Each step starts along the tangent, which is not yet an equilibrium. `step.iterations` counts the Newton corrections of displacement and load that follow, each with a new `K`; 3 to 5 are normal. `step.cuts` counts how often the step was halved and tried again, because it did not converge in `max_iter` corrections or turned by more than `max_turn`; 0 is normal. Many cuts mean that `first_load` or `max_step` is too large. The examples explain these columns in their output.
* **Cost.** `step.linear_iterations` counts the MINRES iterations in the step; the examples print them for each step with `--minres`, and at the end the AMG hierarchy, from `path.preconditioner_report()`. `path.memory_report()` lists the memory of the model, assembler, `K` and linear solver on the host and the GPU; the examples print it at the end.

Three classic benchmarks are included. They write the path to `output/<example>/path.csv`:

| Example | Limit loads | Reference |
|---|---|---|
| `snap_back`: Lee's frame, Q8 in plane stress | 1.865, −0.924 | 1.856, −0.941: geometrically exact beam, integrated independently. The difference is due to the thickness; with half of it, it is 0.2 % and 0.6 % |
| `snap_through`: Williams' toggle, two slender bars, Q8 in plane stress | 54.25 lb, 30.74 lb | 54.33 lb, 30.69 lb: the same beam theory |
| `cylindrical_roof`: hinged roof in 3-D, H27, 12.7 mm | 2208 N, 524 N | with 16×16 instead of 8×8 elements 2200 N, 530 N |
| `cylindrical_roof --thickness 6.35`, which also snaps back | 588 N, −384 N | with 16×16 elements 583 N, −383 N |
| `cylindrical_roof --shape q4`, 12.7 mm: shell | 2217 N, 522 N | as above |
| `cylindrical_roof --shape t3`: shell triangles, 16×16 cells | 2216 N, 511 N | as above |
| `snap_back --shape t3`, 480 cells in 8 rows for each bar | 1.956, −0.954 | as above. Linear elements are too stiff in bending; `--rows` and the number of cells refine them |
| `snap_back --shape t6`, 40 cells in one row for each bar | 1.861, −0.929 | as above |
| `snap_through --shape t6`, 40 cells in one row | 54.26 lb, 30.75 lb | as above |
| `snap_through --shape t3`, 400 cells in 8 rows | 55.25 lb, 32.90 lb | as above |

#### Buckling of a cylinder

`examples/cylinder_buckling.rs` pushes a thin cylinder down along its axis, as a can on which somebody steps, with the [Kirchhoff–Love shell](#kirchhofflove-shells). Both ends are clamped in stiff plates. It shows how to get from the perfect structure, where the path goes straight on, to the buckled one:

1. **Perfect cylinder:** push it down with `Statics` until `K` has a negative eigenvalue (`SparseLdl::negative`), and find its eigenvector by inverse iteration. That is the shape of the buckles.
2. **Imperfect cylinder:** add this shape to the undeformed surface, `--imperfection` times the thickness (default 0.1), and follow it with `LoadPath`. The upper plate is prescribed, and it springs back after the largest force.

Radius 100 mm, length 300 mm = 1.5 diameters, thickness 1 mm, `E` = 70000 MPa, yield stress 200 MPa and hardening modulus 500 MPa; a quarter with 46×24 elements of degree 3 (3,969 dofs). Forces relative to the classical buckling load `2π E t² / √(3 (1 − ν²))` = 266 kN, which is that of an elastic, perfect cylinder without clamped ends:

| `--length 300` (default), `--press 5.5` | largest force | then falls to |
|---|---|---|
| Perfect and elastic, 8 waves around the cylinder | 0.921 | |
| Imperfect, plastic | 0.450 | 0.137 at a shortening of 5.5 mm |
| The same with `--bias 0.1` | 0.451 | 0.167 |
| The same with `--bias 0` | 0.452 | 0.174 |

The buckles start as a ring of dents at each clamped end. With `--bias 0` both rings grow; that state has one negative eigenvalue and is unstable. The default `--bias -0.1` makes the imperfection a tenth larger at the bottom and smaller at the top: the upper ring disappears after the largest force, the lower one takes all further shortening, and dents of a second row form above it, only at every second place, four around the cylinder. This state is stable.

**`--bias 0.1` is not the mirror image.** It is up to a shortening of about 1.5 mm. There the dents of the second row lie between the planes of symmetry, which force them to be equal, so that all eight grow and the cylinder carries more. With the default they lie on these planes and are free to differ. The lower force is the one to trust, and a model of the whole circumference might find a still lower one.

**`--press <mm>` controls how far the plate goes,** by default 80 mm. The folds then lie on each other and on the lower plate, with [contact](#folds-of-a-thin-shell) unless `--no-contact` is given:

| shortening | force with contact | without |
|---|---|---|
| 40 mm | 14 kN | 14 kN |
| 60 mm | 26 kN | 18 kN |
| 70 mm | 24 kN | 19 kN |
| 80 mm | 23 kN | 20 kN |

They touch from 52 mm on. Without contact the same folds go on closing, through each other and 9 mm into the lower plate; with it, new dents form above them. The whole run takes 10 to 15 minutes on 2 CPU threads. **The folds depend on the mesh:** with 16, 24 and 32 elements around the quarter they touch at 64, 52 and 43 mm, and the mean force from 5.5 to 50 mm is 25, 17 and 20 kN.

A shorter cylinder with `--length 100 --elastic --bias 0 --press 1.8`:

| | largest force | then falls to |
|---|---|---|
| Perfect, 8 waves around the cylinder | 0.910 | |
| `--imperfection 0.03` | 0.794 | 0.523 |
| `--imperfection 0.1` | 0.672 | 0.520 |
| `--imperfection 0.3` | 0.501 | 0.500 |

* **Mesh:** 32 instead of 24 elements around the quarter change the largest forces by 0.3 % or less, but the force of the plastic cylinder in the folds is 8 % lower at a shortening of 1.7 mm. Refine for the crushing force.
* **Check:** the perfect cylinder of 100 mm buckles at 0.924 and 0.911 with 30×48 and 46×72 of the four-node Reissner–Mindlin shells, which is not part of the example.
* **Even numbers of waves only,** and dents that are mirror images at the planes of symmetry, because a quarter of the circumference is modelled.
* **Long elastic cylinders** have very many unstable states, with rings of dents at any height. The path winds from one to the next and does not reach the end: `--elastic` with 300 mm reaches 0.676 and is still at a shortening of about 1 mm after 150 steps. The same happens with `--length 100 --bias 0 --imperfection 0.01`. `--max-steps` ends it.

**Results in the VTK files** (`path.vtk`, and `step_*.vtk` with `--vtk`), on the undeformed quarter; use *Warp By Vector* with `displacement` in ParaView:

| variable | |
|---|---|
| `displacement` | mm; in `mode.vtk` the shape of the buckles, with a largest value of 1 |
| `von_mises` | MPa, from the Cauchy stress at the centre of the element, the larger value of the two faces |
| `stress_top`, `stress_bottom` | MPa, Cauchy stress on the inner and the outer face, as xx yy zz xy yz xz in global axes |
| `equivalent_plastic_strain` | accumulated plastic strain, mean of the element; the faces have more where the shell bends |
| `youngs_modulus`, `poisson_ratio`, `yield_stress`, `hardening_modulus`, `hardening_strain`, `thickness` | input; `hardening_strain` is the plastic strain at which `yield_stress` holds, 0 here |

With `--total-lagrangian` the stresses are second Piola–Kirchhoff stresses, for which there is no `von_mises`. `elements::shell::add_von_mises` computes it for any shell.

`scripts/plot/cylinder_buckling.py` runs the example with several imperfections and plots the force and the buckled cylinder. It needs Python with matplotlib and numpy.

## Contact

`contact::Contact` solves the contact of two bodies whose meshes do not match, with or without friction, in 2-D and 3-D, with the mortar method:

```rust
use prisma::contact::{Contact, ContactOptions, Surface};
let lower = data.add_block("lower", 4, &conn_lower, &["q4_elastic"])?;             // ranges of elements
let upper = data.add_block("upper", 4, &conn_upper, &["q4_elastic"])?;
// ... plugins, materials, `bc: Vec<(dof, value)>`
let slave = Surface::boundary(&data, lower, |x| x[1] == 0.0)?;                     // the finer mesh or softer body
let master = Surface::boundary(&data, upper, |x| x[1] < 0.5)?;
let contact = Contact::new(&mut data, &slave, &master, &bc, 0.5)?;                 // 0.5: how far apart the surfaces may be
let asm = gpu::GpuAssembler::new(&ctx, &data, &plugins)?;                          // after the contact, which adds fields
let mut contact = contact.friction(0.3).gpu(Some((&ctx, &asm)));                   // without these: no friction, CPU
let stats = contact.solve(&mut data, &plugins, &bc, &ContactOptions::default())?;  // one load increment
```

* **Mortar method:** the gap is zero or positive on average, weighted with the shape functions of a Lagrange multiplier, the pressure. The integrals run over the common parts of the facets, so a uniform pressure is transferred exactly for any two meshes.
* **Dual shape functions** let the multipliers be eliminated node by node. The system stays as large as without contact, symmetric and positive definite, so SA-AMG-PCG works on the CPU and the GPU. It needs about as many iterations as without contact on the same mesh.
* **Active set:** nodes come into contact when their gap is negative and leave it when their pressure is. This runs in one Newton loop with the material.
* **Line search:** `ContactOptions::line_search` takes the same `LineSearch` as `Statics`. By default full steps are tried first, and if they do not converge the increment starts again with line search. It is for materials that are not linear: with a punch on a block that yields, full steps fail in increments where the line search needs 6 to 12 iterations. With linear materials all steps are full.
* **Log:** `contact.log()` has every Newton iteration of the last solve, also of a failed one: step length, residual, overlap of the bodies, nodes in contact. The examples print it.
* **History** is not committed; run `COMMIT_STATE` after `solve`, as with `Statics`.
* **Friction** follows Coulomb's law. Nodes that stick are eliminated completely; at those that slip the friction is a load with the bound `μp` of the last iteration. This keeps the matrix symmetric, so PCG still works, but the convergence is linear and not guaranteed for large `μ`. Slip counts from the start of each increment, so the result depends on the load path, and in a frame that turns with the surface.
* **Smooth friction:** `.creep(c)` replaces stick and slip by `t = μp w / √(w² + c²)` for the slip `w`. It converges for soft bodies such as thin beams, where nodes otherwise change between stick and slip for ever.
* **Large motion:** `Contact::solve_from` starts Newton's method from a guess, such as an extrapolation of the last increments. The slip still counts from the last solution.
* **Free bodies:** a body may be held by the contact alone if it touches the other one at the start, and sideways by friction. If it lifts off or slides away, `solve` returns an error.
* **Results** are the nodal fields `contact_pressure`, `contact_gap`, `contact_friction` and `contact_status` (0 open, 1 stick, 2 slip), and `contact.force()`.
* **On the CPU** in any case: the mortar integrals, the elimination, and the setup of the AMG.
* **Sliding** may be large: the surfaces are integrated again in the deformed state, each time contact and friction have settled. This takes about two to three times as many linear systems as `contact.small_sliding()`, which keeps the integrals of the undeformed bodies and is right only as long as sliding is much smaller than an element. Use f64 for long slides: in f32 the round-off of the internal forces grows with the displacement (0.5 % of the forces after 2 mm in the example below).
* **Self-contact** works between two parts of the surface of one body that are named beforehand and share no nodes, see the examples `self_contact` and `overload_stop` below. `Contact::new_apart` is for parts that do not face each other yet. `Contact` has no search for contact of a surface with itself. Thin shells have one, see below.
* **Not included:** quadratic and axisymmetric elements, several pairs of surfaces.

All five contact examples support `--gpu-solve` and `--matrix-free`. The default assembled solver uses SA-AMG-preconditioned CG on the GPU when available, with a CPU fallback.

* `--gpu-solve` requires a GPU adapter and conflicts with `--cpu`. It selects f64 when available and f32 otherwise. Use `--f64` to require double precision.
* `--matrix-free` avoids forming the global stiffness matrix. By default the host runs Jacobi-preconditioned CG with GPU element products. With `--cpu` the host caches each element tangent for the current Newton iteration. Jacobi can require more iterations, especially for thin beams.
* `--matrix-free --gpu-solve` runs CG, element products, contact projections and friction products on the GPU. The host updates the contact state and prepares the constraints and right-hand side for each Newton step.

```sh
cargo run --release --example hertz_contact -- --gpu-solve --updated-lagrangian
cargo run --release --example frictional_contact -- --matrix-free --gpu-solve --shape q4i
```

All five contact examples accept `--shape q4i` in 2-D. Like `q4`, it uses four corner nodes. The extra displacement modes let each element bend more easily. The solver computes them locally, so the global system stays the same size. In the two-body examples, use `--shape-die q4i` or `--shape-slab q4i` to select it for just one body.

Both `hertz_contact` and `frictional_contact` use small strain by default. Choose `--updated-lagrangian` or `--total-lagrangian` for finite strain with neo-Hookean elasticity. The analytical comparisons still assume small strain. Total Lagrangian output reports second Piola-Kirchhoff stress and omits von Mises stress.

`examples/contact/hertz_contact.rs` presses a steel cylinder, or with `--dim 3` a sphere, onto an aluminium block and compares it with the solution of Hertz. It writes VTK files and the pressure distribution, and prints a summary of the solver and the memory. The load is given by the contact radius in mm that it has according to Hertz (`--radius`), or as the distance in mm by which the top is moved down (`--press`). At the end of the load, largest pressure and rms error of the pressure relative to Hertz:

| | refinement | dofs | largest pressure | rms error | PCG iterations per system |
|---|---|---|---|---|---|
| cylinder, Q4 | 1 | 8,074 | 1.006 | 1.4 % | 78 |
| | 2 | 31,572 | 1.004 | 0.4 % | 108 |
| | 4 | 124,852 | 1.003 | 0.4 % | 132 |
| cylinder, modified T6 | 1 | 8,236 | 1.011 | 1.6 % | 101 |
| cylinder, T3 | 1 | 8,074 | 1.064 | 5.6 % | 72 |
| sphere, H8 | 1 | 27,891 | 1.018 | 3.4 % | 78 |
| | 1.5 | 89,769 | 1.013 | 1.9 % | 90 |
| sphere, T4 | 1 | 27,891 | 1.049 | 7.9 % | 70 |

The theory is for undeformed bodies, so a small difference remains on fine meshes. The iterations grow because the elements far from the contact are stretched: the block alone, without contact, needs 70, 99 and 141 on the meshes of the first three rows.

`examples/contact/frictional_contact.rs` presses a steel cylinder or sphere onto a steel block and then pushes it sideways with a force `Q` below `μP`. The middle of the contact sticks and the edge slips, as in the theory of Cattaneo and Mindlin. With `--cycle` the force is reversed twice, as in fretting. `--press <mm>` sets how far the upper body is pressed down. `--slide <mm>` moves it sideways by a given distance instead of by a force, also so far that the whole contact slides; then `Q = μP`, and the contact moves along with the body. `--steps <pressing> <sliding>` sets the number of steps of each part (default `2 4`). Every step prints its Newton iterations and which nodes stick and slip, and writes a VTK file. For μ = 0.3 and `Q = 0.8 μP`:

| | refinement | dofs | stick radius [mm] | theory | friction, rms error relative to `μp` | linear systems in the last step |
|---|---|---|---|---|---|---|
| cylinder, Q4 | 1 | 16,002 | 0.372–0.438 | 0.389 | 3.7 % | 9 |
| | 2 | 62,856 | 0.372–0.405 | 0.389 | 2.3 % | 11 |
| | 4 | 249,132 | 0.388–0.405 | 0.389 | 1.7 % | 13 |
| sphere, H8 | 1 | 54,369 | 0.796–1.045 | 0.942 | 6.1 % | 10 |
| | 1.5 | 176,475 | 0.795–0.958 | 0.941 | 3.8 % | 13 |

The stick radius lies between the two nodes given. The force `Q` was applied in 4, 4, 2, 2 and 1 steps. The theory is for a flat contact between undeformed bodies; that this one is slightly curved leaves about 2 % on fine meshes. For the sphere the theory itself is approximate, as it neglects friction across the direction of `Q`. In a cycle, the area of the loop of force over displacement and the work of the friction in the contact differ by 2.0 %, 0.3 % and 0.1 % with 4, 8 and 16 steps from 0 to `Q`, because the area is computed with straight lines between the steps.

`examples/contact/ironing.rs` has large strain and large sliding in 3-D: a thin, stiff cylindrical die (half of a tube with radius 3, wall 0.2 and width 5.2) is pressed into a soft slab (9 × 4 × 3) and slides along it, centred on its width. This is the ironing problem of Puso and Laursen (2004), but **elastic constants, distances and how the die is held are from memory, not compared with the paper**; they are at the top of the file. There is no friction unless `--friction <mu>` turns it on. Steps that do not converge are cut into halves. `--shape t3`, `q4` or `q4i` is the same problem in 2-D, a section in plane strain. `--shape` sets the element of both bodies, `--shape-die` and `--shape-slab` that of one.

```
cargo run --release --example ironing -- --friction 0.3 --block mises:E=1,nu=0.3,yield=0.1,H=0.1
cargo run --release --example ironing -- --die linear:E=2000 --block johnson-cook:A=0.1,B=0.2,n=0.4,C=0.05,rate0=0.1 --speed 1
cargo run --release --example ironing -- --small-strain --press 0.4
cargo run --release --example ironing -- --shape t3
cargo run --release --example ironing -- --shape-die q4i --shape-slab t3
```

* **Materials:** `--die` and `--block` take `linear`, `mises` or `johnson-cook` with a list of constants; those left out have defaults, which are not those of any metal. See the top of the file for all of them.
* **Strain:** finite strain is the default, as `--updated-lagrangian`, with neo-Hookean material for `linear`. `--total-lagrangian` gives the same results. `--small-strain` is only right for a small `--press`.
* **Elements:** a plastic body has reduced integration. A linear slab has plain hexahedra and a linear die incompatible modes, because it bends.
* **Centred:** both bodies are meshed in full, but the nodes in the middle plane do not move sideways. Pressed by more than about 1.2 without friction, the slab would otherwise escape to one side.

Default mesh, 15,375 dofs, the edges of the die pressed by 1.4 in 7 steps and moved by 4 in 10:

| | linear | linear, `--friction 0.3` | `--block mises`, `--friction 0.3` |
|---|---|---|---|
| `P` when pressed | 6.38 | 6.74 | 4.06 |
| Lowest line of the die sinks by | 0.76 | 0.75 | 1.16 |
| Largest `P` while sliding | 7.06 | 6.64 | 3.53 |
| Largest `Q` while sliding | 0.33 | 2.01 | 1.53 |
| Largest plastic strain | – | – | 1.22 |
| Linear systems, PCG iterations per system | 398, 132 | 319, 129 | 411, 119 |

The die bends, so its lowest line sinks only about half as far as its edges in the linear slab. Without friction and plastic flow `P` is symmetric about the middle of the way and `Q` antisymmetric, to 4e-5. With friction `Q / P` reaches 0.31 in the linear slab, a little more than `μ`, because the surface is not level, and 0.60 in the plastic one, where the die pushes material ahead of it.

For `self_contact` and `overload_stop`, `--shape` selects the plane strain element. Both default to `q4i` (quadrilaterals with incompatible modes) and also accept `q4`, `t3` and `t6m` (modified quadratic triangles).

`examples/contact/self_contact.rs` has a beam that bends inwards and rolls up until its turns lie on each other: 100 mm long, straight at the start, and thinner towards the tip (1.05 to 0.75 mm), so that it becomes a spiral and not a circle. The tip is gripped, turned by 4.5 turns and led along the way that it takes under a pure moment. Before the turns touch, at about 3.4 turns, the grip exerts the moment of the theory of beams, to 0.6 %, and almost no force. Then the force grows:

| turns | nodes in contact | moment [N] | force of the grip [N/mm] | the same with `--refinement 2` |
|---|---|---|---|---|
| 3.28 | 0 | 0.1292 | 0.0000 | 0.1291, 0.0000 |
| 4.06 | 28 | 0.1606 | 0.0003 | 0.1603, 0.0003 |
| 4.50 | 74 | 0.1849 | 0.0028 | 0.1841, 0.0029 |

* **Reach:** it has to be less than the thickness. Otherwise the two sides of the same piece of the beam, which face away from each other, count as contact.
* **Slave:** the outside. With the inside (`--swap`) the end of the beam covers slave facets only in part, which gives false pressures and a force that is about ten times too large.
* **Overlap:** the gap is closed on average around a node, so the edges of the straight facets overlap a little: 0.14 % of the area at the end, 0.04 % with the finer mesh, most of it at the end of the beam (about 0.04 and 0.015 mm deep).
* **More turns** need a longer beam, because at some point the roll lies on the clamped end: after 4.86, 5.96 and 7.95 turns with 100, 178 and 316 mm. So `--turns` above 4.5 makes the beam `110 (turns / 4.5)²` mm long, and `--length` sets another length. 8 turns (348 mm) took 1,098 linear systems.
* **Start of a step:** the tip turns by 10 degrees in each. The example gives Newton's method a start in which every cross-section goes on turning; with straight ways of the nodes it fails.

`--friction <mu>` lets the turns rub on each other, with smooth friction (`--creep`, 0.01 mm). `--unwind` turns the tip back to the start. The work that the grip does in this loop is then that of the friction, which is found independently from the contact, so this checks the energy balance:

| μ | turns | moment [N] | nodes in contact | work of the grip, there and back [N mm/mm] | work of the friction |
|---|---|---|---|---|---|
| 0 | 4.5 | 0.1849 | 74 | −0.000002 | 0 |
| 0.1 | 4.5 | 0.1941 | 80 | 0.02250 | 0.02229 |
| 0.3 | 4 | 0.1604 | 28 | 0.00449 | 0.00454 |
| 0.3 | 4.5 | 0.2056 | 82 | not computed | |

* **Cost:** with μ = 0.3 about six times as many linear systems as without friction, because many steps are cut into halves. The line search is on in every step then (`--line-search always`, `when-needed` or `never`). It shortens few Newton steps and saves no time here; most failures come from the changing set of nodes in contact.
* **Stick and slip:** the table counts the nodes that slip by at most `--creep` in a step as sticking, and a map shows them along the beam (after every step with `--log`). While the beam is wound up nearly all slip towards the tip. At 4.5 turns with μ = 0.3 the outer turns stick, 23 of 82 nodes:

```
    34.0 -   83.5  ................====.===.===..==..==..===..==..==..==..>>..>>..>>>>>>>>>>>>>.>>>.>>.>>>.>>.>>.>>>>>>
    84.0 -   99.5  .>>>>>>>>.>>.>>>>>>>>>>>>>.....>
```

* **`--creep`:** with μ = 0.3 the moment at 4.5 turns is 0.2035, 0.2056 and 0.2071 N for 0.03, 0.01 and 0.003 mm.

```
cargo run --release --example self_contact
cargo run --release --example self_contact -- --refinement 2 --turns 4
cargo run --release --example self_contact -- --friction 0.1 --unwind
cargo run --release --example self_contact -- --turns 6
```

`examples/contact/overload_stop.rs` has a body that touches itself, with a closed solution: a slot in a steel block leaves an arm, 40 mm long and 2 mm thick, that bends until it lies on the floor of the slot, 0.5 mm below. First its tip touches, then the contact leaves the tip and rolls towards the load. The theory of beams has a closed solution for both; the flexibility of the root, which it lacks, follows from the deflection at a small load before contact. In finite strain, without friction:

| F [N/mm] | contact force | theory | acts at x [mm] | theory |
|---|---|---|---|---|
| 40 | 9.85 | 9.83 | 39.99 | 40.00 |
| 80 | 31.04 | 30.89 | 32.83 | 32.89 |
| 120 | 60.95 | 60.69 | 28.54 | 28.59 |

```
cargo run --release --example overload_stop
cargo run --release --example overload_stop -- --refinement 2 --friction 0.3 --swap
```

`examples/contact/rolling_contact.rs` is hot rolling: a turning steel roll (radius 50 mm) draws a steel strip (10 mm) through the gap by friction alone and makes it 20 % thinner. Friction and plastic flow heat the strip, the cold roll cools its surface, and stiffness and strength follow the temperature. `--initial-temperature` sets that of the strip:

| strip at the start | force [N/mm] | torque [N mm/mm] | hottest point of the strip | coldest point of its surface | hottest point of the roll |
|---|---|---|---|---|---|
| 20 °C (roll 20 °C) | 12,008 | 55,500 | 105 °C | 20 °C | 54 °C |
| 600 °C | 7,129 | 34,100 | 645 °C | 560 °C | 184 °C |
| 900 °C (default) | 4,622 | 22,500 | 930 °C | 811 °C | 213 °C |
| 1200 °C | 2,155 | 10,700 | 1215 °C | 1053 °C | 254 °C |

These are for one roll and 1 mm of width, means over the second half of the way, with the roll at 80 °C unless stated.

* **Checks:** the heat stored is equal to that produced (1e-13). The work put in differs from plastic work and friction by 1.5 % with steps of 0.5 mm and by 0.1 % with steps of half the size. The force changes by about 3 % with half the element size.
* **Stiffness:** a constant modulus of 210 GPa changes the force by less than 1 %, because plastic flow decides it.
* **The constants of the steel are typical values from memory**, to be replaced with `--stiffness` and `--flow`.
* **Plot:** `python3 scripts/plot/rolling_contact.py` runs it and plots the temperature, pressure and friction in the gap, and the force; options of the example follow after `--`.

`examples/contact/extrusion.rs` pushes a round steel bar (radius 10 mm, length 40 mm) through a steel die with a conical part, which halves its cross-section. The model is axisymmetric; material, friction and heat are those of `rolling_contact`:

| bar and die at the start | largest force of the ram [kN] | on the bar [MPa] | hottest point of the bar at the end | of the die |
|---|---|---|---|---|
| 20 °C, 20 °C | 489.8 | 1,559 | 484 °C | 488 °C |
| 1000 °C, 300 °C (default) | 167.1 | 532 | 1047 °C | 689 °C |
| 1200 °C, 300 °C | 101.2 | 322 | 1226 °C | 692 °C |

* **Theory:** without friction and with a constant flow stress, the pressure of the ram relative to this stress is 0.75 for a cone of 20 degrees (0.76 with half the element size) and 0.91 for 40 degrees. It must lie between that of homogeneous flow, 0.70, and the upper bound of Avitzur for a sharp-edged die, 0.98 and 1.28 (formula from memory).
* **Checks:** work of the ram against plastic work and friction 0.5 %, heat stored against heat produced 1e-13, speed of the front end against constant volume 1 %.
* **Cold extrusion** makes the die yield slightly at its corner (plastic strain 0.1 %), with the assumed yield stress of 2000 MPa.
* **Plot:** `python3 scripts/plot/extrusion.py`.

### Folds of a thin shell

`contact::shell::ShellSelfContact` finds by itself where a [Kirchhoff–Love shell](#kirchhofflove-shells) touches itself, or a rigid plate. It is given to `LoadPath`:

```rust
let mut contact = ShellSelfContact::new(&mesh, thickness, 0.1 * young / thickness)?    // `mesh`: the undeformed NURBS
    .mirrored(0)                 // the model ends at the plane of symmetry x = 0
    .plate(dof, true);           // optional: a rigid plate that moves with this dof, the shell on its positive side
let mut path = LoadPath::new(&mut data, &plugins, &prescribed)?.interaction(&mut contact);
```

* **Method.** 4×4 points in each element look for the closest points of the rest of the smooth surface. Where the faces overlap, a penalty pushes them apart. Forces and stiffness are exact derivatives of one energy, so `K` stays symmetric.
* **Stiffness.** The third argument is the pressure for an overlap of 1 mm. Check `contact.overlap()`: with `0.1 E / t` the cylinder below overlaps by less than a tenth of the thickness.
* **Too large steps** could carry one wall through another. An overlap of more than half of the thickness is an error, and `LoadPath` then halves the step.
* **Neighbours:** points closer than three times the thickness in the undeformed shell do not touch.
* **Limits:** no friction, one shell, no contact at its free edges, and only `LoadPath`, not `Statics`. The search runs on the CPU.
* **Any other force** that no element has can be added in the same way, with the trait `statics::Interaction`. `path.reactions()` gives the forces of the supports.

## Cahn–Hilliard phase field

```
∂c/∂t = ∇·(M ∇μ),   μ = W (c³ − c) − κ ∇²c      no flux through the boundary, ∂c/∂n = 0
```

describes a mixture that separates into the phases `c = −1` and `c = 1`. It conserves `∫ c` and lowers the free energy `∫ W/4 (c² − 1)² + κ/2 |∇c|²`. Interfaces have the profile `tanh(x / √(2κ/W))`; use at least two or three elements over `√(2κ/W)`.

```rust
use prisma::{cahn_hilliard::CahnHilliard, elements::CahnHilliardPlugin};
let (coords, conn) = mesh_gen::box_mesh(Shape::Q4, [128, 128, 0], [1.0; 3]);
let mut data = GlobalData::new(2, 2, coords)?;                     // two dofs per node: c, mu
data.add_block("alloy", 4, &conn, &["q4_cahn_hilliard"])?;
plugins.add(CahnHilliardPlugin::new(Shape::Q4)?)?;
plugins.setup(&mut data)?;
data.field_mut("gradient_energy")?.fill(1e-4);                     // also: mobility, well_height

let mut ch = CahnHilliard::new(data, plugins, Some((&ctx, Precision::F32)))?;   // None: assemble on the CPU
ch.set_concentration(|x| ...)?;
let stats = ch.step(dt)?;                                          // on failure the state is unchanged
```

* **Discretisation:** mixed form with `c` and `μ` as nodal unknowns, backward Euler. All quadrilaterals and hexahedra work, in 2-D and 3-D. Tetrahedra are rejected, because their quadrature has too few points for a mass matrix.
* **Newton with line search** (`newton::solve`, usable for any problem). The full step is tried first and shortened only if it does not lower `‖R‖`. `ch.newton` has the options, and `ch.last_newton()` the residuals and step lengths, also of a failed step.
* **Time step.** Up to `ch.unique_time_step()` = 4κ/(MW²) a step has exactly one solution and lowers the energy. Newton then converges, mostly with full steps; the line search helps in the hard cases (6 instead of 11 iterations in one test). Well above that limit it can stop in a local minimum of `‖R‖`, for example when a droplet vanishes within the step. `step` then fails; repeat it with a smaller `dt`, as the example does.
* **Linear solver.** The tangent is symmetric but indefinite, so CG does not apply. GMRES with a block preconditioner of two scalar AMG V-cycles takes about 5 to 25 iterations per Newton step, for any mesh and for time steps from 0.001 to 100 times the limit above once the phases have separated. If a step is far above the limit while they have not, GMRES can fail; that also ends the step with an error. GMRES and AMG run on the CPU; the GPU assembles.
* **Not included:** second-order time integration, other free energies, concentration-dependent mobility, prescribed or periodic boundary values.

`examples/cahn_hilliard.rs` is spinodal decomposition in 2-D or, with `--dim 3`, in 3-D, with adaptive time steps. It writes a series of VTK files and the energy over time, and prints what the line search did; `--verbose` lists every Newton iteration.

## Embedded cracks

`elements::EmbeddedCrack` is an element that can crack inside, so the mesh stays as it is when a crack grows and no dofs are added. There is a T3 and a Q4 in plane stress, a T4 and an H8, with small strain and linear elasticity next to the crack:

```rust
use prisma::elements::{EmbeddedCrackPlugin, Shape, embedded_crack};
plugins.add(EmbeddedCrackPlugin::new(Shape::H8)?)?;                       // "h8_embedded_crack"
embedded_crack::insert(&mut data, Shape::H8, e, &point, &normal)?;        // a plane through element e
embedded_crack::commit(&mut data)?;                                       // after each converged step
```

The formulation is SKON, statically and kinematically optimal and nonsymmetric. With `K_el` the elastic stiffness, `R α` the relative motion of the two parts of the element at the nodes, `H` = 1 for the nodes on the positive side, `S d` the work of the stress on the crack, and `T` the stiffness of the cohesive law:

```
S H R α + ∫ rᵀ t(w) = S d      the traction balances the stress on the crack       (equilibrium, solved in the element)
R = K_el (d − H R α)           the parts of the element move apart without strain   (kinematics)
K = K_el (I − H R (S H R + T)⁻¹ S)
```

In a T3 or T4 the opening is constant. The parts of a Q4 or H8 can also rotate against each other; without that they lock when a crack opens like a hinge. The cohesive law is almost rigid up to `tensile_strength`, then softens exponentially with `fracture_energy`, unloads to the origin and closes in compression.

* **Where cracks are** is input: call `insert` for the elements that a crack passes.
* **`K` is not symmetric**: use `solver::gmres_with`, not conjugate gradients.
* **The crack has to fit the element.** For a T3 or T4 the opening is unique only if cos²θ > ν, or ν / (1 + ν) in plane stress, with θ between the crack normal and ∇φ, where φ is the sum of the shape functions of the nodes on the positive side. `embedded_crack::alignment` returns cos²θ. Use nearly equilateral triangles. For ν = 0.18, 8 % of random cuts violate this in right-angled tetrahedra, as `mesh_gen::box_mesh` makes them, and 2 % in those of a body-centred cubic lattice.
* **No crack tracking in 3-D.** Either give the crack surface, or let the elements [crack on their own](#cracks-without-tracking-in-3-d).
* **One shape per model**, as the fields of the crack differ. `Shape::T3` is there for cracks only, not for the other elements or `mesh_gen`.

### Crack tracking

The elements only model a crack that they are given. Where it goes is decided by the caller. `examples/l_panel_crack.rs` has a local tracking algorithm for 2-D, which works for T3 and Q4. It is part of the example, not of the library.

The crack is one continuous line with a straight segment in each element, and starts at a given place. After each equilibrium the crack may enter the next element, and the equilibrium is then computed again at the same load, until it stops:

1. **Ready?** The crack in the last element must have opened.
2. **Direction.** Turn to where the hoop stress around the tip is largest, within 45° to each side. It is averaged over the elements ahead that are closer than R = 20 mm. The crack makes the turn gradually, over the length R. If there is no maximum in this range, it goes straight on. The first segment is perpendicular to the largest principal stress.
3. **Strength.** With the stress of the next element, the traction on the plane of the crack must exceed the strength: √(⟨tₙ⟩² + tₛ²/b²) > fₜ, with b the `shear_ratio`.
4. **Insert.** The element gets the crack, from the tip to the edge through which it leaves. Its normal stays fixed. The element across that edge is the next one.

Why not simply the principal stress? Ahead of a tip the two principal stresses are nearly equal, so their directions are mostly noise. The hoop stress still has a maximum as long as there is one direction that is better than others.

* **Limits:** one crack, no branching, a given start, and no correction of earlier segments.
* **Not for 3-D**, because plane segments of neighbouring elements do not fit together there. See [below](#cracks-without-tracking-in-3-d).

The formulas are in the documentation at the top of the example.

### Example

`examples/l_panel_crack.rs` simulates the L-shaped concrete panel of Winkler et al. (2001), with the [crack tracking](#crack-tracking) above. Assembly and linear solver (`GpuGmres`) run on the GPU, in f64 or f32, or both on the CPU with `--cpu`. It writes the panel and the crack line, with opening and traction, as two series of VTK files; in ParaView, *Warp By Vector* with `displacement` and a factor of about 50 deforms both. `--shape q4` uses squares instead of triangles. Results with the default material, up to u = 1 mm:

| | dofs | largest force | force at u = 0.3 mm | work − elastic energy | cohesive law |
|---|---|---|---|---|---|
| T3, 10 mm | 4,470 | 6.92 kN | 1.86 kN | 1546 N mm | 1533 N mm |
| T3, 5 mm | 17,950 | 6.85 kN | 1.87 kN | 1534 N mm | 1533 N mm |
| Q4, 10 mm | 3,952 | 6.92 kN | 1.85 kN | 1554 N mm | 1509 N mm |
| Q4, 5 mm | 15,402 | 6.82 kN | 1.87 kN | 1546 N mm | 1532 N mm |

Height y of the crack in mm (the inner corner is at x = y = 250), compared with a separate phase-field calculation. That one is a cohesive model with the same material, needs no rule for the path, and is not part of this repository:

| x | 225 | 200 | 175 | 150 | 125 | 100 | 50 | 25 |
|---|---|---|---|---|---|---|---|---|
| T3, 10 mm | 258 | 262 | 263 | 262 | 261 | 262 | 263 | 263 |
| T3, 5 mm | 259 | 264 | 265 | 263 | 261 | 259 | 254 | 251 |
| Q4, 10 mm | 258 | 264 | 266 | 265 | 264 | 265 | 265 | 265 |
| Q4, 5 mm | 259 | 264 | 266 | 264 | 262 | 259 | 254 | 251 |
| phase field, length 10 mm | 255 | 260 | 262 | 264 | 264 | 264 | 264 | 264 |
| phase field, length 5 mm | 258 | 264 | 267 | 268 | 268 | 268 | 267 | 268 |

Its largest force is 6.92 kN. The path to the left of about x = 140 mm is uncertain: the two principal stresses ahead of the tip are nearly equal there, so nothing defines a direction, and the crack goes straight on. A comparison with the measured crack is still missing.

**When Newton's method fails.** The panel can snap while the crack passes an element, above all a square of which it cuts off a flat corner. Then there is no equilibrium close by, and the line search, which is on, finds no step that lowers the residual. The load step is repeated with half the size, and the crack may enter the next element already at 95 % of the strength. With the defaults this does not happen; with `5 --shape q4 --step 0.0025` it does, once. The summary counts both.

### Cracks without tracking in 3-D

`examples/beam_crack.rs` is a notched concrete beam in three-point bending, 2000 × 200 × 50 mm, with T4. No crack path is computed. Each element decides from the state around it whether it cracks, and turns its crack while the opening is small:

1. **Crack** perpendicular to the largest principal stress, where the traction reaches the strength. The stress is an average over the neighbouring elements: that of a single T4 scatters too much.
2. **Sides.** `embedded_crack::orient` gives a T4 a crack without a place in it. It divides the nodes so that ∇φ fits the normal best. The first cracked element at a node decides on which side the node is, and all others follow.
3. **Rotate** the crack perpendicular to the largest principal strain after each step, as long as it has never opened more than 0.2 G_f / f_t (`--limit`).

Rule 2 matters most. Without it, neighbours put more than half of their common nodes on different sides and lock, and rotating the cracks does not help. The rotation has to follow the strain, not the stress: the stress across a softening crack is soon no longer the largest.

Force in N with 10 mm elements. With `--crack plane` the crack is given, on the vertical plane above the notch:

| | largest | u = 0.4 mm | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|
| T4, rotating cracks | 823 | 814 | 766 | 658 | 556 | 512 |
| T4, the same without rotation, `--crack fixed` | 839 | 828 | 775 | 703 | 656 | 597 |
| T4, given plane | 780 | 777 | 699 | 563 | 445 | 340 |
| H8, given plane | 762 | 759 | 683 | 550 | 415 | 322 |
| Q4 in plane stress, given plane | 760 | 758 | 685 | 547 | 415 | 326 |

* **The crack finds the plane** and stays one element wide over the lower half of the ligament, with normals along the beam.
* **The force is too high**: the maximum by 6 % compared with the given plane, more and more as the beam softens, 25 % at 0.7 mm and 50 % at 0.8 mm. Use the result up to about 0.6 mm. Close to the load, tension turns into compression within a few elements, and the crack gets two elements wide.
* **Smaller elements** help at first. With 5 mm, on a beam 10 mm wide, the difference is 1 % at 0.4 mm and 4 % at 0.5 mm, instead of 5 % and 7 % with 10 mm. That run stops at u = 0.64 mm, where the linear solver fails.
* **Give the plane if you know it.** It is more accurate and several times faster.
* **Newton's method** starts each step from the last two states, continued along a straight line. Before the first crack that is already the solution, so the table shows 0 iterations. The line search is on (`--no-line-search`). It is not needed up to about 0.86 mm, and after that it does not help either, because there the linear solver fails. `--verbose` prints every iteration, also in `l_panel_crack`.

## Fluid dynamics

`flow::NavierStokes` solves the Navier–Stokes equations for mass, momentum and energy, in 2-D and 3-D. One element covers liquids and gases, Newtonian or not, from Mach 0 to supersonic flow:

```rust
use prisma::{elements::FlowPlugin, flow::*, materials::CarreauYasuda};

let mut data = GlobalData::new(2, 4, coords)?;                    // dim + 2 dofs per node: p, u, v, T
data.add_block("fluid", 4, &conn, &["q4_flow_carreau"])?;
plugins.add(FlowPlugin::new(Shape::Q4, CarreauYasuda))?;
plugins.setup(&mut data)?;
data.field_mut("gas_constant")?.fill(287.0);                      // 0 (default): liquid with the field `density`
data.field_mut("reference_pressure")?.fill(101325.0);             // `p` is relative to it
// heat_capacity (c, or cv of a gas), prandtl_number or conductivity, and the fields of the law

let mut ns = NavierStokes::new(data, plugins, Some((&ctx, Precision::F32)))?;   // None: run on the CPU
ns.set_state(|x| FlowState { temperature: 300.0, ..Default::default() })?;
let wall = ns.nodes_where(|x| x[1] == 0.0);
ns.prescribe(&wall, Unknown::Velocity(0), |_| 0.0)?;
// ...
ns.step(1e-3)?;                                                   // in time; `advance` divides the step if it fails; or
ns.steady(&SteadyOptions::new(1e-3))?;                            // until it is steady
let drag = ns.force(&wall)[0];
ns.write_vtk("flow.vtk")?;
```

| Fluid | Law | Fields |
|---|---|---|
| Newtonian | `Newtonian` | `viscosity` |
| gas, viscosity rises with temperature | `Sutherland` | `viscosity`, `sutherland_reference`, `sutherland_temperature` |
| shear thinning or thickening with plateaus | `CarreauYasuda` | `viscosity`, `viscosity_infinite`, `relaxation_time`, `flow_index`, `yasuda_exponent` |
| power law, Bingham, Herschel–Bulkley | `HerschelBulkley` | `yield_stress`, `consistency`, `flow_index`, `regularization_rate` |

* **Own fluids:** implement `materials::ViscosityLaw`, the viscosity for a shear rate and temperature with its derivatives. The stress has no memory, so viscoelastic fluids do not fit.
* **Low and high Mach numbers.** Pressure, velocity and temperature stay meaningful at Mach 0, unlike the conserved quantities. The stabilisation (SUPG/PSPG with grad-div) uses the speed of sound only where the flow is fast. The scheme is conservative and has residual-based shock capturing, which fades out in slow flow (`shock_capturing` scales it).
* **Boundary conditions** are listed in the docs of `flow`: a subsonic inflow needs velocity and temperature, a supersonic one also the pressure, a subsonic outflow the pressure, a supersonic one nothing. Do not place an outflow along the stream, where fluid can come back in.
* **Time:** implicit, backward Euler or BDF2 (`second_order`). The time step is not limited by the speed of sound.
* **Linear solver:** GMRES with multigrid on the GPU, or with an ILU on the CPU; see [below](#solving-the-flow-on-the-gpu).
* **Yield stress** fluids are the hardest: with a small `regularization_rate`, Newton's method needs its line search, which is always on, and up to 40 iterations (`ns.newton`). `ns.advance(dt)` also divides a time step that fails.
* **Shapes:** all of `Shape`, in 2-D and 3-D. In smooth flow the quadratic ones are more accurate for the same number of nodes: the error at the nodes fell like h⁴ in the velocity for Kovasznay flow, compared with h² for `Q4` and `T3`. `T6` is a little worse there, h³ in the velocity and h^2.5 in the pressure. At a shock they overshoot more, so use `Q4` or `H8` there.
* **Not included:** turbulence models, gravity, chemical reactions, real gases, and moving boundaries.

### Solving the flow on the GPU

Assembly, setup of the preconditioner and solution all run on the device. Only the residual and the correction of each Newton step go to the host. The tangent is downloaded once, to plan the multigrid method, and when multigrid fails.

* **GMRES** (`gpu::GpuGmres`) with an algebraic multigrid preconditioner (`amg::schwarz`). The SA-AMG for solids does not apply, as the tangent is neither symmetric nor definite. All unknowns of a node stay together, and nodes are aggregated along strong couplings.
* **Smoother:** overlapping patches of four nodes and their neighbours are solved exactly (restricted additive Schwarz). Pointwise smoothers and coloured incomplete factorisations failed on closed flows, because pressure and velocity are coupled between nodes.
* **Setup on the device:** coarse matrices are sums of fine blocks, and the patches are inverted in parallel. A setup is used again as long as the iterations stay low.
* **Iterations** hardly depend on the mesh: 14.5 per system for the sphere with 51,170 and 14.4 with 82,270 dofs, in f32.
* **Precision:** f32 is enough, as Newton's method corrects the rest. The exception is a gas that is enclosed at a Mach number of about 0.01 or less; use f64 there.
* **Fallback:** systems that multigrid does not solve, or for which the device has too little memory, go to the CPU solver: GMRES with a sequential block ILU, which is also used without a GPU or with `ns.linear_solver = LinearSolver::Ilu`. `ns.linear_stats()` counts them. After three failures in a row only the CPU solver is used. On strongly stretched meshes, such as that of the sphere, multigrid needs many iterations for `H20` or fails; `H27` and `T10` work there.
* **Memory** on the device beyond that of the assembler is about 3 times that of `K` in 3-D and 5 times in 2-D, plus up to 32 MiB of workspace.

Developed and verified on Mesa lavapipe, which runs GPU kernels on the CPU. There multigrid takes up to 11 times as long as the ILU in 2-D, as inverting the patches is made for many threads, and about as long in 3-D (sphere with 51,170 dofs: 60 s against 49 s). How they compare on a real GPU has not been measured.

`examples/navier_stokes.rs` has five flows, each for any Mach number and fluid that makes sense:

| `--case` | Flow | Domain | `--dim 3` |
|---|---|---|---|
| `cylinder` | vortex street, bow shock | circle, or a rectangle without friction at the sides with `--domain box` | sphere; with `--domain box` a cylinder across a box |
| `tunnel` | cylinder between walls, benchmark of Schäfer and Turek | rectangle, 22 × 4.1 diameters | square section |
| `cavity` | driven by a sliding lid | square | cube |
| `channel` | compared with the exact profile of any fluid | rectangle | extruded |
| `wedge` | compared with the exact oblique shock | rectangle | extruded |

`--shape` takes `q4` (default), `t3`, `t6`, `q8`, `q9`, or `h8` (default with `--dim 3`), `h20`, `h27`, `t4`, `t10`, `w6`, `w15`, `p5`, `p13`, which imply `--dim 3`. Quadratic shapes use half as many cells per direction by default, so that the nodes are as dense. The example writes VTK files and prints forces, a summary of the linear solver with the time of each part, and the memory on the host and the GPU (`ns.linear_stats()`, `ns.solver_memory()`, `ns.gpu_solver_memory()`).

For your own meshes, `mesh_gen::CylinderInBox` makes the rectangle with a cylinder in any shape, and `mesh_gen::convert` turns any mesh of `Q4` or `H8` elements into the other shapes, also triangles, tetrahedra, wedges and pyramids.

## Usage

```rust
let (coords, conn) = mesh_gen::box_hex8(80, 6, 6, 10.0, 1.0, 1.0);
let mut data = GlobalData::new(3, 3, coords)?;
data.add_block("beam", 8, &conn, &["h8_elastic", "von_mises"])?;
let mut plugins = PluginManager::new();
plugins.add(elements::ElasticityPlugin)?.add(plugins::VonMisesPlugin)?;
plugins.setup(&mut data)?;

let ctx = gpu::GpuContext::new()?;                   // honours WGPU_BACKEND / WGPU_ADAPTER_NAME
let asm = gpu::GpuAssembler::new(&ctx, &data, &plugins)?;
asm.assemble();
let (k, r) = (asm.download_stiffness()?, asm.download_residual()?);
// ... apply Dirichlet conditions, solve (see "Linear solver"), update `displacement`, then:
asm.upload_field(&data, names::DISPLACEMENT)?;
asm.run_stage(Stage::PostProcess);
asm.download_field(&mut data, "von_mises")?;
```

```
cargo test --release
cargo run --release --example cantilever            # 80x6x6 steel cantilever under self-weight, small strain (--cells 40 3 3 for a coarser mesh)
cargo run --release --example cantilever -- --f64   # f64 device precision
cargo run --release --example cantilever -- --jacobi  # Jacobi-PCG instead of SA-AMG-PCG
cargo run --release --example cantilever -- --gpu-solve  # run the PCG iteration on the GPU
cargo run --release --example cantilever -- --matrix-free --f64  # without the stiffness matrix, in a fraction of the memory; also necking, upsetting, solver_bench
cargo run --release --example cantilever -- --shape h20  # another element, see below
cargo run --release --example cantilever -- --total-lagrangian  # finite strain, or --updated-lagrangian; the same here, because it hardly bends
cargo run --release --example cantilever -- --load tip --updated-lagrangian  # large bending of a soft beam, Newton with adaptive load steps and AMG-PCG on the GPU (or --total-lagrangian, --small-strain; --fbar, or --bbar with small strain; --cpu-solve, --no-line-search, --one-step)
cargo run --release --example cantilever -- --dynamics --shape h20  # swings under its weight, which acts at once, by Newmark's method (--newmark, --beta, --gamma) or --explicit; --load-history, --t, --dt, any load and strain
cargo run --release --example cantilever -- --e cantilever.inp  # export the problem as an input file instead of solving it, also upsetting, perforated_sheet, necking, strip_footing, shell
python3 scripts/plot/cantilever.py                  # runs it with both methods and plots them
cargo run --release --example necking              # necking of a bar in tension, against CalculiX (--cells, --updated-lagrangian, --total-lagrangian or --small-strain, --fbar or --bbar, --shape, --steps, --elongation, --e, --no-line-search, --f32 or --f64, --cpu, --matrix-free)
cargo run --release --example necking -- --johnson-cook  # the same with Johnson-Cook (--rate, --isothermal); --mises is the default
cargo run --release --example necking -- --gtn     # the same with voids until the bar breaks, GTN (--f0, --fN, --length for the nonlocal version, --no-coalescence, --no-voids, --amg)
cargo run --release --example perforated_sheet     # a sheet with a hole tears, GTN in plane stress (--cells, --updated-lagrangian, --total-lagrangian or --small-strain, --shape, --elongation, --steps, --f0, --fN, --no-coalescence, --no-voids, --amg, --e, --f32 or --f64, --cpu)
cargo run --release --example upsetting            # steel cylinder between plates, Johnson-Cook (--cells, --updated-lagrangian, --total-lagrangian or --small-strain, --fbar or --bbar, --shape, --rate, --reduction, --slide, --isothermal, --mises, --e, --no-line-search, --f32 or --f64, --cpu, --matrix-free)
cargo run --release --example strip_footing        # bearing capacity of soil against Prandtl, Mohr-Coulomb, also as --mohr-coulomb (--cells, --friction, --dilatancy, --cohesion, --poisson, --young, --shape, --settlement, --steps, --unload, --small-strain, --updated-lagrangian or --total-lagrangian, --bbar or --fbar, --rough, --amg, --gpu-solve, --e, --out, --f32 or --f64, --cpu)
cargo run --release --example strip_footing -- --gpu-solve  # the linear systems on the GPU, too
cargo run --release --example strip_footing -- --dilatancy 0 --permeability 1e-15  # saturated soil loaded too fast for the water to leave; also with --hardening-soil (--permeability, --duration, --bulk-modulus, --porosity)
cargo run --release --example consolidation        # clay layer whose water is squeezed out, against Terzaghi (--cells, --height, --load, --young, --poisson, --permeability, --bulk-modulus, --porosity, --time-factor, --steps, --shape, --out, --f32 or --f64, --cpu)
cargo run --release --example triaxial            # triaxial test, undrained or --drained, and oedometer test, against the exact solutions, on Modified Cam Clay (--cells, --triaxial, --oedometer, --undrained, --drained, --path, --permeability, --duration, --stage-duration, --bulk-modulus, --m, --lambda, --kappa, --ocr, --void-ratio, --poisson, --cell-pressure, --strain, --steps, --rough, --pressures, --stage-steps, --shape, --out, --f32 or --f64, --cpu)
cargo run --release --example triaxial -- --casm  # the same on the Clay And Sand Model (as Modified Cam Clay, with --n, --r, --k0 or --rowe, --state-parameter)
cargo run --release --example triaxial -- --mohr-coulomb  # the same on Mohr-Coulomb (instead of --m, --lambda, --kappa, --ocr: --friction, --dilatancy, --cohesion, --young)
cargo run --release --example triaxial -- --hardening-soil  # the same on hardening soil (as Mohr-Coulomb, with --ocr, and instead of --young: --e50, --eoed, --eur, --power, --pref, --k0, --failure-ratio)
cargo run --release --example strip_footing -- --hardening-soil  # the same on hardening soil with initial stress (instead of --young: --e50, --eoed, --eur, --power, --pref, --k0, --failure-ratio, --surcharge, --weight, --ocr)
cargo run --release --example snap_through         # slender frame, arc-length method (--cells per bar, --shape, --rows, --total-lagrangian or --updated-lagrangian, --rise, --step, --f32 or --f64, --cpu, --minres, --vtk)
cargo run --release --example cylindrical_roof     # the same in 3-D (--thickness 6.35 also snaps back; --cells per edge, --shape h27|h20|t10, or q4|t3 for shells, --total-lagrangian or --updated-lagrangian, --step, --f32 or --f64, --cpu, --minres, --vtk)
cargo run --release --example snap_back            # Lee's frame, arc-length method (--cells per bar, --shape, --rows, --total-lagrangian or --updated-lagrangian, --step, --f32 or --f64, --cpu, --minres, --vtk)
cargo run --release --example cylinder_buckling    # a thin cylinder is pushed down until it buckles, Kirchhoff-Love shell (--imperfection, --bias, --cells around the quarter, --degree, --radius, --length, --thickness, --yield and --hardening, or --elastic, --press for the way of the plate in mm, --no-contact, --step, --max-steps, --total-lagrangian or --updated-lagrangian, --f32 or --f64, --cpu, --minres, --vtk)
cargo run --release --example navier_stokes        # flow around a cylinder, steady, liquid
cargo run --release --example navier_stokes -- --re 100                  # vortex street; add --mach 0.2 for a gas
cargo run --release --example navier_stokes -- --re 500 --mach 3         # bow shock
cargo run --release --example navier_stokes -- --re 100 --domain box     # vortex street in a rectangle
cargo run --release --example navier_stokes -- --case tunnel --shape q9  # cylinder between walls, quadratic elements
cargo run --release --example navier_stokes -- --dim 3 --re 100          # sphere, 3-D; add --mach 2 for a bow shock
cargo run --release --example navier_stokes -- --case channel --fluid bingham   # also power-law, carreau, sutherland
cargo run --release --example cahn_hilliard        # spinodal decomposition, 128x128 Q4 (--cells, --dim 3 for 32x32x32 H8, --mean 0.4 for droplets, --shape, --f32 or --f64, --cpu)
cargo run --release --example hertz_contact        # cylinder on a block, mortar contact (--dim 3 for a sphere, --refinement 2 for a finer mesh, --radius or --press, --shape, or --shape-die and --shape-slab, --swap, --f32 or --f64, --cpu)
cargo run --release --example frictional_contact   # pushed sideways, stick and slip (--press, --slide or --ratio, --steps 2 4, --cycle for fretting, --friction, --dim 3, --shape, or --shape-die and --shape-slab, ...)
cargo run --release --example self_contact         # a long beam rolls up into a spiral until its turns lie on each other (--friction, --unwind, --turns, --length, --steps, --creep, --line-search, --swap, --log, --total-lagrangian, --refinement 2 for a finer mesh, --f32 or --f64, --cpu)
cargo run --release --example overload_stop        # an arm bends until it touches the block it belongs to, compared with the theory of beams (--force, --steps, --friction, --swap, --total-lagrangian or --small-strain, --refinement 2 for a finer mesh, --f32 or --f64, --cpu)
cargo run --release --example ironing              # 3-D, a thin die is pressed into a soft slab and slides along it, without friction (--friction 0.3 turns it on, --die, --block: linear, mises or johnson-cook, --updated-lagrangian, --total-lagrangian or --small-strain, --fbar or --bbar, --press, --slide, --steps 7 10, --refinement, --shape, or --shape-die and --shape-slab, --f32 or --f64, --cpu)
cargo run --release --example rolling_contact      # hot rolling of a steel strip with friction and heat (--initial-temperature 900, --roll-temperature, --friction, --reduction, --speed, --distance, --steps 12 60, --stiffness, --flow, --conductance, --creep, --total-lagrangian, --refinement, --f32 or --f64, --cpu)
cargo run --release --example extrusion            # a steel bar is pushed through a narrowing die, with friction and heat (--initial-temperature 1000, --die-temperature, --friction, --reduction, --angle, --speed, --distance, --steps, --stiffness, --flow, --conductance, --creep, --total-lagrangian, --refinement, --f32 or --f64, --cpu)
cargo run --release --example shell                # Reissner-Mindlin shell: roof, 64x64 (--cells 32 for a coarser mesh, --shape t3, --problem cylinder or hemisphere, --f32 or --f64, --cpu, --jacobi, --gpu-solve)
cargo run --release --example shell -- --problem hemisphere --total-lagrangian  # finite strain, 16x16 (--updated-lagrangian, --yield and --hardening for plasticity, --load, --step, --minres)
cargo run --release --example shell -- --kirchhoff-love  # the same with Kirchhoff-Love on NURBS, 32x32 of degree 3 (--degree 2 or 4, other options as above, also --total-lagrangian and --yield)
cargo run --release --example beam_crack           # cohesive crack in a notched 3-D beam with T4, no tracking (--size, --crack plane|fixed|rotating, --shape t4|t3|q4|h8, --f32 or --f64, --cpu)
cargo run --release --example l_panel_crack        # cohesive crack in an L-shaped concrete panel (--size 5 for a mesh of 5 mm, --shape q4, --energy, --shear, --f32 or --f64, --cpu)
cargo run --release -- --i examples/decks/cantilever.inp  # the program: any Abaqus deck within the supported subset
cargo run --release -- --i examples/decks/dynamics.inp --o dynamics --vtk  # the same with a dynamic step
cargo run --release --example solver_bench -- --cells 160 16 16  # CPU vs GPU, Jacobi vs SA-AMG (--shape, --rtol, --reps, --skip-jacobi, --matrix-free, --f32 or --f64)
cargo bench                                         # run time on the CPU and the GPU, see "Performance benchmarks"
```

All arguments of the examples are named and come after `--`, which separates them from those of cargo: `cargo run --release --example <name> -- --shape h8`. The mesh is given by

| option | examples |
|---|---|
| `--cells`, number of cells, one for each direction or one in all | `cantilever`, `solver_bench`, `navier_stokes`, `cahn_hilliard`; with a single number `necking`, `upsetting`, `strip_footing`, `consolidation`, `snap_through`, `snap_back`, `cylindrical_roof`, `cylinder_buckling`, `shell` |
| `--refinement`, factor on the number of elements in each direction | `hertz_contact`, `frictional_contact`, `ironing`, `self_contact`, `overload_stop`, `rolling_contact`, `extrusion` |
| `--size`, of the elements in mm | `beam_crack`, `l_panel_crack` |

A number without an option, which used to give the mesh, is an error that names the option to use.

Every example writes its results to `output/<example>` in the current folder, or to the folder given with `--out <folder>`. The one exception to the name is `l_panel_crack --shape q4`, which writes to `output/l_panel_crack_q4`.

Every example also prints the computer it runs on, below the line of the device: the processor with its cores and threads, the operating system and the installed RAM. The processor matters on a GPU, too, because the AMG setup and the direct solvers run on it. The lines come from `examples/common/host.rs`, for example:

```
device    : llvmpipe (LLVM 20.1.2, 256 bits) (Vulkan, Cpu) [F64]
cpu       : Intel(R) Xeon(R) Processor @ 2.10GHz, 2 cores, 2 threads
host      : Linux (Ubuntu 24.04), x86_64, RAM 7.84 GiB
```

Every example but `cylinder_buckling`, which is on NURBS, takes `--shape`. `t3` is one of its values in all of them but `consolidation` and `triaxial`, where the pore water needs quadratic elements, as also in `strip_footing --permeability`:

| example | with `t3` |
|---|---|
| `cantilever`, `solver_bench`, `strip_footing` | plane strain |
| `necking`, `upsetting`, `triaxial` (`t6`, `q8`, `q9`) | axisymmetric |
| `snap_back`, `snap_through`, `perforated_sheet` | plane stress |
| `hertz_contact`, `frictional_contact`, `ironing` | plane strain, in place of the problem in 3-D. `--shape` is for both bodies, `--shape-die` and `--shape-slab` for one; in the first two the round body and the block |
| `cahn_hilliard`, `navier_stokes` | 2-D |
| `beam_crack` (needs `--crack plane`), `l_panel_crack` (default) | plane stress |
| `shell` (not with `--kirchhoff-love`, which is on NURBS), `cylindrical_roof` | Reissner–Mindlin shell |

**Precision of the examples.** Every example takes `--f32` or `--f64` for the GPU. The CPU always computes in f64.

| Without the option | |
|---|---|
| f32 | `cantilever`, `cahn_hilliard`, `navier_stokes` |
| f64, or f32 if the GPU has no f64 | `necking`, `perforated_sheet`, `upsetting`, `strip_footing`, `consolidation`, `triaxial`, `hertz_contact`, `frictional_contact`, `beam_crack`, `l_panel_crack` |
| f64, on the CPU if the GPU has no f64 | `shell`, `snap_through`, `snap_back`, `cylindrical_roof`, `cylinder_buckling`, `ironing`, `self_contact`, `overload_stop` |
| both | `solver_bench` |

With `--f64` on a GPU without f64, the CPU does the work after a warning; `cantilever` and `solver_bench` need the GPU and stop with an error. In f32 Newton's method stops at a looser tolerance, about 1e-4. Thin structures need f64: in f32 `snap_through` fails after the first limit load, and `snap_back` shows limit loads that do not exist.

`t6`, the quadratic triangle, is a value of `--shape` in `cantilever`, `solver_bench`, `strip_footing` (also with `--permeability`), `necking`, `upsetting`, `triaxial`, `consolidation`, `snap_back`, `snap_through`, `perforated_sheet`, `cahn_hilliard` and `navier_stokes`. It is not in the contact, shell and crack examples, whose methods need linear elements. The [modified](#modified-triangle-and-tetrahedron) `t6m` and `t10m` are in `hertz_contact`, `frictional_contact`, `ironing`, `cantilever`, `necking`, `upsetting` and `strip_footing`.

`cantilever` takes `--shape` with `h8` (default), `h20`, `h27`, `t4`, `t10`, `w6`, `w15`, `p5`, `p13` or, in plane strain, `t3`, `t6`, `q4`, `q8`, `q9`, and `h8r`, `h20r`, `h27r`, `t10r`, `q8r`, `q9r` for reduced integration. The optional `--cells <nx> <ny> <nz>` are those along the length, width and height; a cell has six tetrahedra or pyramids, or two wedges or triangles, and 2-D ignores `ny`. Without them, quadratic elements use half as many cells per direction as linear ones, so that the nodes are as dense. With `--dynamics` the default is coarser: 40×4×4, or 10×1×1 with quadratic elements (`t10m` 20×2×2).

Tip deflection of `cantilever` with these default meshes, relative to Euler–Bernoulli: Hex8 0.989, H20 0.999, H27 1.000, T10 0.999, W6 0.994, W15 1.000, P5 0.979, P13 1.000 with `--f64`. In f32, round-off changes it by up to 1 %, and by much more on finer meshes, because the example does not use `restore_translations` (see [GPU assembly](#gpu-assembly)). With `--updated-lagrangian` or `--total-lagrangian` Newton's method removes that error: 0.989 for Hex8 also in f32.

## Abaqus input files

```rust
let model = io::abaqus::read("job.inp")?;            // mesh, sets, materials, sections, one step
let Analysis { data, plugins, prescribed, warnings, .. } = model.build()?;
// data.external_force holds the load, prescribed goes to solver::apply_dirichlet
io::abaqus::write(&model, "copy.inp")?;              // the same model as an input file
```

```
cargo run --release -- --i examples/decks/cantilever.inp --o cantilever --vtk
cargo run --release -- --i examples/decks/strip_footing.inp --o strip_footing --vtk
cargo run --release -- --i examples/decks/necking_gtn.inp --o necking_gtn --vtk      # also necking.inp, necking_johnson_cook.inp
cargo run --release -- --i examples/decks/strip_footing_hardening_soil.inp --o hardening_soil --vtk
cargo run --release -- --i examples/decks/umat_mises.inp --umat examples/umat/mises.f --o umat --vtk   # user subroutine
cargo run --release -- --i examples/decks/umat_neo_hooke.inp --umat examples/umat/neo_hooke.f --o twist --vtk   # NLGEOM: a beam twisted by six turns
cargo run --release -- --i examples/decks/scordelis_lo_roof.inp --o roof --vtk       # shell, S4; also hemisphere_kirchhoff_love.inp
cargo run --release -- --i examples/decks/bending_t15_plane_stress.inp --o bending --vtk  # CPS15; also pressure_t15_axisymmetric.inp, CAX15
```

**Export.** `--e <file>` makes an example write its problem as an input file instead of solving it. The program then gives the same results:

```
cargo run --release --example necking -- --e necking.inp
cargo run --release -- --i necking.inp --o necking --vtk
```

* **Examples:** `cantilever` (also with `--dynamics`), `upsetting`, `perforated_sheet`, `necking`, `strip_footing` and `shell`, with the options of the example. What an input file cannot hold is an error: heating (`--isothermal` leaves it out), nonlocal GTN, pore water, `--beta` and `--gamma`, and elements that Abaqus does not have.
* **Tested** in `tests/inp_export_tests.rs`: displacement, stress and history of both runs agree within 1e-6 in f64.
* **End of the run.** `necking` and `perforated_sheet` stop when the part is broken, and `shell` in finite strain goes a little beyond `--load`. The program goes to the end that the file gives.

* **Writer:** `io::abaqus::write` takes any `Model`, for example one with a generated mesh as in `examples/necking.rs --e`. Reading the file gives the same model, with numbers rounded to 13 digits. Models with something that the reader does not know are an error.
* **Increments** have the initial size given on `*STATIC`. Without `DIRECT`, one that does not converge is halved, up to eight times in a row and down to the minimum size given there. With `DIRECT`, the increment size remains fixed and a failed increment is an error.
* **Selecting nodes and elements by number.** Both `--node-print` and `--el-print` accept a set name, original deck labels, or zero-based indices in input order. Prefix the whole list with `@` for indices. Indices are counted before unused nodes are removed or elements are regrouped by section. Ranges include both ends.

  ```bash
  # Node labels 11 and 22, and element labels 1 through 3
  prisma --i job.inp --node-print 11,22:U3 --el-print 1-3:S11,MISES

  # First and third nodes, and the first element (all available point results)
  prisma --i job.inp --node-print @0,2:RF --el-print @0
  ```

  Each numeric selection appears in the CSV's `nset` or `elset` column. The `node` and `element` columns always contain deck labels. Repeated numbers within one selection are included once. All requested numbers must exist. Named sets and requests in the deck continue to work alongside these selections.

* **Nodal results.** Add a request inside the static step for an existing node set. This example writes the third displacement component at each tip node and all reaction forces at the support.

  ```text
  *NODE PRINT, NSET=TIP
  U3
  *NODE PRINT, NSET=ROOT
  RF
  ```

  The equivalent CLI options are `--node-print TIP:U3 --node-print ROOT:RF`. Use `--node-print ROOT` or the deck variable `ALL` for all available components. Requests merge with the deck, so the existing `U` request in `examples/decks/cantilever.inp` still includes all tip displacements.

  ```bash
  cargo run --release -- --i examples/decks/cantilever.inp --o beam --node-print ROOT:RF --el-print BEAM:S11
  ```

  This writes `beam.node.csv` alongside `beam.ip.csv`. The nodal columns are `time,nset,node,variable,value,x,y,z`. Each accepted static increment contributes one row per requested component per active node, with the original deck label and undeformed coordinates. Nodes omitted from the analysis are skipped.

  Choose `U` for displacements and `RF` for reaction forces. Shells with rotational degrees of freedom also support `UR` for rotations and `RM` for reaction moments. Append a component number to select an axis, for example `U1, U2, RF2` in 2D. Unconstrained degrees of freedom have zero reaction. Use `TOTALS=YES` with `RF` for the separate summed output.

* **Integration points.** To probe element 1 in `examples/decks/cantilever.inp`, define the set before `*STEP` and place the print request inside the static step before `*END STEP`.

  ```text
  *ELSET, ELSET=PROBE
  1
  ```

  ```text
  *EL PRINT, ELSET=PROBE, POSITION=INTEGRATION POINTS
  ALL
  ```

  To use an existing element set without editing the deck, pass `--el-print SET` for `ALL` or `--el-print SET:VARIABLES` for a comma-separated selection. Repeat the option to add sets or variables. Requests merge with the deck and duplicate quantities appear once.

  ```bash
  cargo run --release -- --i examples/decks/cantilever.inp --o beam --el-print BEAM
  cargo run --release -- --i examples/decks/cantilever.inp --o selected --el-print BEAM:S11,E11,MISES
  ```

  With `--o beam`, Prisma writes one row per quantity per point at every accepted static increment to `beam.ip.csv`, even without `--vtk`. A set can contain multiple elements.

  ```csv
  time,elset,element,ip,variable,value,x,y,z,xi,eta,zeta
  ```

  `element` is the parent element's original deck label. `ip` starts at 1 in Prisma quadrature order. The global coordinates `x,y,z` use the undeformed mesh. The local coordinates `xi,eta,zeta` are natural coordinates in the parent element. Unused dimensions are zero.

  `ALL` includes all six stress components (`S`), all six strain components (`E`), von Mises stress (`MISES`) and all stored point history (`SDV`). History uses material output names such as `EQUIVALENT_PLASTIC_STRAIN` where available and one-based storage names such as `SDV1` otherwise. A material without history adds no history rows. Strains use engineering shear and the solver's strain measure (infinitesimal for small displacement, Euler–Almansi for updated Lagrangian). All values precede element averaging.

  To select quantities, replace `ALL` with a comma-separated list such as `S11, E11, MISES`. Both tensors support suffixes `11, 22, 33, 12, 23, 13`.

* **Forces.** With prescribed displacements other than zero, every increment prints the sum of the reaction forces there. The result has them as the field `reaction_force`. `*NODE PRINT, NSET=SUPPORT, TOTALS=YES` followed by `RF` writes the summed reaction components at every static increment to a sibling `.csv` file, using the `--o` output name.
* **Linear solver:** SA-AMG-PCG, or GMRES with an incomplete LU for `*MOHR COULOMB`, `*HARDENING SOIL` and `*POROUS METAL PLASTICITY`, whose stiffness is unsymmetric, and for `*USER MATERIAL` with `UNSYMM`. Its summary and the memory footprint are printed at the end.

A subset of Abaqus/Standard is read, with Abaqus' rules for case, quoting, comments, continuation lines and defaults. Anything else that could change the solution is an error naming the file and line; other output requests are ignored.

| Keyword | Supported | Becomes |
|---|---|---|
| `*NODE` | also with the normal for shells | `coords` |
| `*ELEMENT` | `C3D4`, `C3D5`, `C3D6`, `C3D8`, `C3D8I`, `C3D8R`, `C3D10`, `C3D10M`, `C3D15`, `C3D20`, `C3D20R`, `C3D27`, `C3D27R`; plane strain `CPE3`, `CPE4`, `CPE4I`, `CPE6`, `CPE6M`, `CPE8`, `CPE8R`, `CPE9`, `CPE9R`, `CPE15`; plane stress and axisymmetric the same with `CPS` and `CAX`; shells `S4`, `S4R`, and [`*NURBS SURFACE, TYPE=KIRCHHOFF-LOVE`](#shells-in-input-files) | connectivity, kernel as listed under [Elements](#elements), [reduced](#quadratic-elements) for `R`, [incompatible modes](#incompatible-modes) for `I`; [B-bar and F-bar](#b-bar-and-f-bar) for `C3D8`, `CPE4`, `CAX4` with the parameter `BBAR` (small strain) or `FBAR` (`NLGEOM`), an extension |
| `*NSET`, `*ELSET` | labels, earlier sets, `GENERATE`; `*NSET, ELSET=` | `Model::node_sets`, `elem_sets` |
| `*SOLID SECTION` | `ELSET`, `MATERIAL`, thickness (plane strain and plane stress) | one element block per section and element type |
| `*SHELL SECTION` | `ELSET`, `MATERIAL`, `SECTION INTEGRATION`; thickness, number of points | field `thickness`; see [below](#shells-in-input-files) |
| `*NURBS SURFACE`, `*NURBS WEIGHT` | an extension: elements on a NURBS surface, in place of `*ELEMENT`. `TYPE` says which, so far only `KIRCHHOFF-LOVE`; see [below](#shells-in-input-files) | `KirchhoffLove` elements |
| `*EQUATION` | two terms with opposite factors, nodes or sets | `Analysis::ties`: equal degrees of freedom of neighbouring nodes |
| `*MATERIAL`, `*ELASTIC` | isotropic, no temperature dependence | `LinearElastic`, or `StVenantKirchhoff` with `NLGEOM` |
| `*HYPERELASTIC, NEO HOOKE` | `D1 > 0` | `NeoHookean` with the same initial shear and bulk modulus |
| `*PLASTIC` | `HARDENING=ISOTROPIC`: table of yield stress and plastic strain, constant beyond the last point; `HARDENING=JOHNSON COOK` | [`MetalPlasticity`](#metal-plasticity) on top of `*ELASTIC`, in finite strain with `NLGEOM` |
| `*RATE DEPENDENT` | `TYPE=JOHNSON COOK` | `C` and the reference rate; the time is that of `*STATIC` |
| `*POROUS METAL PLASTICITY` | `RELATIVE DENSITY`; `q1`, `q2`, `q3` | [`Gtn`](#ductile-fracture-gursontvergaardneedleman), with an isotropic `*PLASTIC` for the matrix |
| `*VOID NUCLEATION` | mean strain, standard deviation, volume fraction | |
| `*POROUS FAILURE CRITERIA` | porosity at failure, critical porosity; in Abaqus only in Explicit | |
| `*MOHR COULOMB` | friction and dilation angle | [`MohrCoulomb`](#soils-mohrcoulomb) on top of `*ELASTIC`, or [`FiniteMohrCoulomb`](#mohrcoulomb-in-finite-strain) with `NLGEOM` |
| `*MOHR COULOMB HARDENING` | one line: the cohesion | |
| `*HARDENING SOIL` | an extension, see [below](#hardening-soil-in-input-files) | [`HardeningSoil`](#soils-hardening-soil), in place of `*ELASTIC`, or [`FiniteHardeningSoil`](#hardening-soil-in-finite-strain) with `NLGEOM` |
| `*USER MATERIAL` | `CONSTANTS`, `UNSYMM`, `TYPE=MECHANICAL`; static | [`Umat`](#user-subroutine-umat), the subroutine given with `--umat` |
| `*DEPVAR` | number of state variables | fields `SDV1`, `SDV2`, ..., written with `--vtk` |
| `*DENSITY` | | field `density` |
| `*INITIAL CONDITIONS` | `TYPE=STRESS`, also with `GEOSTATIC`; hardening soil and user materials only | history of the elements |
| `*GEOSTATIC` | the procedure of a first step before that with `*STATIC` | `Analysis::geostatic`: loads and constraints that act in full from the start |
| `*BOUNDARY` | displacements, rotations of shells, `ENCASTRE`, `XSYMM`, ..., `OP`, `AMPLITUDE` | `Analysis::prescribed` |
| `*AMPLITUDE` | `DEFINITION=TABULAR` or `PERIODIC` in step time, for `*BOUNDARY` in a `*STATIC` step; not with `*EQUATION`. Two periodic ones turn a node about an axis, see `examples/decks/umat_neo_hooke.inp` | `Analysis::amplitudes` |
| `*STEP`, `*STATIC` | one static step, and one with `*GEOSTATIC` before it; `UNSYMM` is accepted, the material decides; `DIRECT` keeps the increment size fixed | `NLGEOM=NO`: small strain; `NLGEOM` or `NLGEOM=YES`: `UpdatedLagrangian` |
| `*EL PRINT` | `ELSET`, optional `POSITION=INTEGRATION POINTS` | solid stress, strain, history and coordinates in `<output>.ip.csv` at each accepted static increment |
| `*NODE PRINT` | `NSET`, optional `TOTALS=NO`, data lines with `ALL`, `U`, `RF`, `UR`, `RM` or components | individual static nodal results in `<output>.node.csv` |
| `*NODE PRINT` | `NSET`, `TOTALS=YES`, data line `RF` | summed reaction force components in `<output>.csv`, once per accepted static increment |
| `*STEP`, `*DYNAMIC` | `AMPLITUDE=STEP` (the loads act at once) or `AMPLITUDE=RAMP` (they grow over the step, the default with a warning). One implicit step; its data line is initial increment, total time, minimum and maximum increments. `*DYNAMIC, EXPLICIT` takes the total time as second and the largest increment as fourth value, as in Abaqus: `, 0.1, , 1e-5` | adaptive Newmark average-acceleration or explicit central difference with stability-limited steps; requires positive material density; not after `*GEOSTATIC` |
| `*CLOAD`, `*DLOAD` with `GRAV` | `OP` | consistent nodal forces in `external_force` |
| `*HEADING`, `*INCLUDE` | | |

The Rust API is `Dynamics::new(&mut analysis.data, &analysis.plugins, &analysis.mass, &analysis.prescribed)?.solve(&options)?`. It adds `velocity`, `acceleration` and `time` fields to `GlobalData`; `Analysis::mass` is the HRZ-lumped diagonal mass of the solids (zero for shells). Prescribed displacements grow linearly from zero over the step, and so does the external force, always in the program; with `DynamicsOptions::load` set to `LoadHistory::Step` all of it acts from the start. The tolerance of Newton's method is relative to the largest of the applied, internal and inertia forces; with assembly in f32, a residual within the round-off passes too. Explicit time steps obey a conservative Gershgorin bound on the assembled tangent; implicit steps cut back on Newton failure and grow after easy convergence. The program assembles dynamic steps on the CPU (`examples/decks/dynamics.inp`) and prints accepted and rejected steps, Newton and PCG iterations, the last AMG hierarchy and the memory. In your own code, `.gpu(&assembler)` assembles on the GPU after `Dynamics::register_fields`; `solve_with_step_stats` calls a function after each step with displacement and velocity, and `solve_with_state` with all data, also the stress of this time, for example to write files; `examples/cantilever.rs` uses it with `--dynamics`.

**Initial condition.** A solve starts from the fields `displacement` and `velocity`. They are zero unless you set them after `Dynamics::register_fields`, and always in the program: the body is at rest in its undeformed shape. The acceleration at the start is not an input but follows from the equation of motion, M a = f(0) − f_int(u). For a body at rest under a load that grows from zero (`LoadHistory::Ramp`) it is zero. The body then swings about the static solution of the current load, the less the slower the load grows. Under a load that acts at once (`LoadHistory::Step`) it is the load over the mass, for gravity g everywhere, and a linear structure swings between its state at rest and about twice the static solution.

**Newmark's parameters.** `DynamicsOptions::newmark` holds β and γ. The default is average acceleration, β = 1/4 and γ = 1/2, which is second-order accurate and does not damp. `Newmark::damped(gamma)` with γ up to 1 damps fast oscillations, but is only first-order accurate. With 2β < γ, for example linear acceleration with β = 1/6, only small steps are stable. γ < 1/2 is an error, because oscillations would grow.

`cantilever --dynamics` has both methods for a beam that starts at rest, under its weight or a load at the tip:

| option | |
|---|---|
| `--newmark` (default), `--explicit` | method |
| `--gamma`, `--beta` | Newmark's parameters, by default γ = 1/2 and β = (γ + 1/2)²/4 |
| `--load-history <step \| ramp>` | `step`, the default for `--load weight`: all of the load acts from the start. `ramp`, the default for `--load tip`: it grows from zero in proportion to time until the end |
| `--t`, `--dt` | end of the time and largest step in s, by default 2 and 1/100 periods of the first bending mode |
| `--vtk`, `--vtk-every <n>` | a VTK file with displacement, velocity, acceleration, load and stress for every step (about 100 files with `--explicit`), or for every n-th; open `steps.vtk.series` in ParaView |

It works with any `--shape`, small or finite strain. Under its weight the beam follows the exact solution of beam theory within 3 % of the largest deflection with `--shape h20`, and within 11 % with the default `h8`, which swings a little too fast on this mesh; under a load that grows, within 2 % and 5 %. `scripts/plot/cantilever.py` runs both methods and plots the tip against that solution and the static one. It needs matplotlib:

```
python3 scripts/plot/cantilever.py               # output/cantilever_plot/cantilever.png
python3 scripts/plot/cantilever.py --newmark --format pdf -- --gamma 0.7 --t 0.5   # options after -- go to the example
python3 scripts/plot/cantilever.py -- --load tip --updated-lagrangian   # large deflection
python3 scripts/plot/cantilever.py --no-run      # plot the last run again
```

* **Flat decks only.** `*PART`, `*INSTANCE` and `*ASSEMBLY` are rejected. In Abaqus/CAE, set *Do not use parts and assemblies in input files* in the model attributes.
* **Known differences** from Abaqus are reported in `warnings`: Abaqus integrates the volumetric strain of `C3D8`, `CPE4` and `CAX4` at reduced order and Prisma does so only with `BBAR` or `FBAR`, which Abaqus does not know; it has additional volumetric modes in `C3D8I`, `CPE4I` and `CAX4I`; the hourglass control of `C3D8R` is similar but not identical; `C3D27R` uses 2×2×2 points and hourglass control; `*ELASTIC` with `NLGEOM` uses another strain measure (same at small strain, any rotation); `*PLASTIC` with `NLGEOM` refers to the Kirchhoff instead of the Cauchy stress; `*POROUS METAL PLASTICITY` with `NLGEOM` has the yield stress of Abaqus, but relates the elastic strain to the Kirchhoff stress, and failed elements are not removed; `*MOHR COULOMB` has the yield surface of Abaqus, but a plastic potential with edges and an apex, where that of Abaqus is smooth; `S4` and `S4R` are both the MITC4 [`Shell`](#shells), where Abaqus has other elements; the loads of `*DYNAMIC` grow linearly over the step, as with `AMPLITUDE=RAMP`, unless `*STEP` has `AMPLITUDE=STEP`; and the two neo-Hookean energies differ at large volume change.
* **Temperature** is not read. It is zero everywhere and stays so, also with `HARDENING=JOHNSON COOK`.
* **`*HYPERELASTIC` without `NLGEOM`** is rejected, because the material is finite strain only.
* **After `*GEOSTATIC`** loads and constraints stay in the static step. There, a `*CLOAD` on the same degree of freedom and `GRAV` on the same element replace them, `OP=NEW` removes all loads, and the change is linear in time.
* **2-D decks** must lie in the plane z = 0 and cannot be mixed with 3-D elements.
* **`CPE9`, `CPS9`, `CAX9`** and their `R` versions are an extension, as Abaqus has no 2-D solid elements with 9 nodes: the nodes of `CPE8`, then the centre. With `R` they have 2×2 points and [hourglass control](#quadratic-elements).
* **`CPE15`, `CPS15`, `CAX15`** are an extension as well, quartic triangles: nodes 1–3 are the corners, counter-clockwise, 4–6, 7–9 and 10–12 follow the edges 1-2, 2-3 and 3-1, and 13–15 are inside, next to the corners 1, 2 and 3. All are evenly spaced. A uniform pressure on an edge is 7, 32, 12, 32 and 7 ninetieths of the total in `*CLOAD`; in axisymmetry only if the edge is parallel to the axis.
* **Axisymmetric decks:** `*CLOAD` is the total force on the ring. `GRAV` must act along the axis. A node on the axis that is free to move radially gives a warning.
* **Not covered:** other elements, pressure, amplitudes of loads, several steps, constraints such as `*TIE`, contact, and in dynamics shells, damping and mass scaling.

### User subroutine UMAT

`--umat` takes a material written as a UMAT for Abaqus/Standard, like `user=` of Abaqus:

```
prisma --i job.inp --umat my_umat.f --o result
```

```
*MATERIAL, NAME=STEEL
*USER MATERIAL, CONSTANTS=4
210000., 0.3, 250., 2000.
*DEPVAR
1
```

* **Compiler.** A Fortran file is compiled with `gfortran`, or the compiler in the environment variable `FC` if it takes the same options. `.f` and `.for` are in fixed form with up to 132 columns, `.f90` in free form. A compiled library (`.so`, `.dylib`, `.dll`) is loaded as it is, for example one made with `ifx`. The subroutine runs inside the program, so use only files that you trust.
* **Supported:** static steps in small strain, or with `NLGEOM`, with 3-D, plane strain and axisymmetric solids, every integration, several materials (`CMNAME`), `PNEWDT < 1` (the increment is halved), and an initial stress with `*GEOSTATIC`.
* **Not supported,** and an error: plane stress, shells, `*DYNAMIC`. Temperature and predefined fields are zero.
* **`NLGEOM`.** The subroutine gets the Cauchy stress and the strain at the start turned by `DROT`, the increment of the logarithmic strain as `DSTRAN`, and `DFGRD0` and `DFGRD1`. `DDSDDE` is that of the Jaumann rate of the Kirchhoff stress over `J`, as in Abaqus. State variables that are tensors have to be turned by the subroutine, with `ROTSIG`. Use `FBAR` on `*ELEMENT` for what Abaqus does in `C3D8`, `CPE4` and `CAX4` against locking.
* **Symmetry.** As in Abaqus, `UNSYMM` on `*USER MATERIAL` is needed for an unsymmetric tangent, such as that of nonassociated plasticity. Without it the symmetric part is used, with conjugate gradients.
* **With a GPU** the subroutine still runs on the CPU, at all points before every assembly. Stress and tangent go to the GPU, which assembles `R` and `K`; the history stays on the host. With `--gpu-solve` the linear systems are solved there too, which is most of the work for large meshes (not with `UNSYMM`). `C3D8I`, `CPE4I` and `CAX4I` iterate with the law and need the CPU for everything. The transfer is 216 bytes per integration point in f64, 336 with `UNSYMM`, half of it in f32. The program prints the seconds that the subroutine and the transfer take.
* **On an NVIDIA GPU.** With `nvfortran` of the NVIDIA HPC SDK, in `PATH` or named by the environment variable `NVFORTRAN`, the subroutine itself runs on the GPU, through OpenACC. This needs no option and is checked before the analysis: the compiler is there; a small program made with it computes on a GPU; the source keeps nothing between calls (`COMMON`, `SAVE`, `DATA`, declarations with a value) and reads and writes no files; it compiles for the GPU; it runs there with the constants of each material, in a process of its own. Otherwise it stays on the CPU, and the program prints the reason. `--umat-verbose` prints every step, the commands and messages of `nvfortran` with `-Minfo=accel`, and the kernels that the tests start, and keeps the generated files. During the analysis eight points of every call are compared with the CPU, which takes over if they differ by more than 1e-6. Only UMAT itself may call `XIT` and `STDB_ABQERR`, not a subprogram of it. `--umat-cpu` keeps it on the CPU. Linux only, and the source is needed, not a compiled library. With several GPUs, `ACC_DEVICE_NUM` chooses the one for the subroutine.
* **Threads.** On the CPU the subroutine is called at one point after the other, so `COMMON` blocks and `SAVE` are safe. `--umat-parallel` calls it from all cores, if it has neither, for an assembly on the GPU.
* **Utility routines:** `SINV`, `SPRINC`, `SPRIND`, `ROTSIG`, `XIT`, `STDB_ABQERR`, `GETJOBNAME`, `GETOUTDIR` and `ABA_PARAM.INC`. Others, such as `GETVRM`, and other user subroutines, such as `SDVINI`, are missing; state variables start at zero.
* **Arguments:** see the docs of `materials::umat`. In Rust, set `Model::user_library` to a `UserLibrary` before `Model::build`.

`examples/umat` has `elastic.f`, `mises.f` and, for `NLGEOM` only, `neo_hooke.f`. The decks for the last two are `umat_mises.inp` and `umat_neo_hooke.inp` in `examples/decks`; the second twists a soft beam by six full turns, prescribed with `*AMPLITUDE`, and pulls it to 1.5 times its length. Without the pull the beam buckles sideways after about 1.4 turns, and CG stops. In small strain `mises.f` gives the forces of `*PLASTIC` to round-off, and CalculiX 2.21 with the same file compiled in gives them within 3e-6. With `NLGEOM`, in large bending with plastic flow, CalculiX gives forces within 3e-4 of these; it turns the stress with the rotation of the whole deformation instead of the Jaumann rate. Not compared with Abaqus.

### Shells in input files

| Shell | In the file | Unknowns at a node | Small complete deck |
|---|---|---|---|
| Reissner–Mindlin | `*ELEMENT, TYPE=S4` | displacement 1–3, rotation 4–6 | `examples/decks/strip_reissner_mindlin.inp` |
| Kirchhoff–Love | `*NURBS SURFACE, TYPE=KIRCHHOFF-LOVE` | displacement 1–3 | `examples/decks/strip_kirchhoff_love.inp` |

Abaqus has no elements on NURBS. `*NURBS SURFACE` is an extension that takes the place of `*ELEMENT`: it describes a surface by a grid of control points, and `TYPE`, which is required, says which elements are made on it. So far there is only `KIRCHHOFF-LOVE`. Other programs do not read such a file:

```
** the nodes that are control points, row by row, 19 in each
*NURBS SURFACE, TYPE=KIRCHHOFF-LOVE, ELSET=ROOF, DEGREE=3, POINTS=19
1, 2, 3, ...
** for circles and other conics; 1 where none is given
*NURBS WEIGHT
2, 0.9876
** as for S4: thickness, points through it
*SHELL SECTION, ELSET=ROOF, MATERIAL=CONCRETE, SECTION INTEGRATION=GAUSS
0.25, 5
```

* **The full description** is in the documentation of `io::abaqus::shell` ([source](src/io/abaqus/shell.rs), or `cargo doc --open`): all parameters, the numbering of the elements, normals, and supports.
* **Edges of Kirchhoff–Love shells:** there are no rotations, so `XSYMM` or `ENCASTRE` are errors. Hold two rows of control points for a clamped edge, and tie the first row to the second with `*EQUATION` for symmetry.
* **Section:** the points through the thickness are always those of Gauss; without `SECTION INTEGRATION=GAUSS`, a number of points gives a warning. All materials but `*HARDENING SOIL` can be used, with and without `NLGEOM`.
* **Writing:** `io::abaqus::shell::model` turns the shell of your program into a `Model` for `io::abaqus::write`. The example does so with `--e <file>`.
* **Results:** stress on both faces, `stress_top` and `stress_bottom`, and as `von_mises` the larger of the two. Kirchhoff–Love shells are written as points of the surface, not as control points.
* **Not covered:** `S3` and other shell elements, pressure, `OFFSET`, `*SHELL GENERAL SECTION`, layers, and shells of both kinds or shells and solids in one model.

### Hardening soil in input files

Abaqus has no such material, so `*HARDENING SOIL` is an extension, and other programs do not read such a file. The initial stress is given as in Abaqus:

```
*MATERIAL, NAME=SOIL
*HARDENING SOIL, OCR=1.
** c, phi, psi, E50, Eoed, Eur, nu_ur, m
10., 20., 10., 15000., 15000., 45000., 0.2, 0.5
** pref, K0, Rf
100., 0.658, 0.9
*DENSITY
1.8,
*INITIAL CONDITIONS, TYPE=STRESS, GEOSTATIC
** elements, vertical stress and height at two points, horizontal / vertical stress
SOIL, -141.3, -8., 0., 0., 0.658
*STEP
*GEOSTATIC
*DLOAD
SOIL, GRAV, 9.81, 0., -1.
*END STEP
*STEP
*STATIC
...
```

* **Defaults** of blank fields: `Eoed = E50`, `Eur = 3 E50`, `nu_ur = 0.2`, `m = 0.5`, `K0 = 1 − sin φ`, `Rf = 0.9`, `OCR = 1`. `pref` is required, as it depends on the units.
* **Height** is the second coordinate in 2-D and the third in 3-D. Without `GEOSTATIC` the line has the elements and the stresses 11, 22, 33, 12, 13, 23.
* **Equilibrium.** The loads of the first step should hold the initial stress. The program prints by how much they do not; if it is more than rounding, it lets the ground move until they do, in one increment.
* **Not supported:** plane stress and incompatible modes. `C3D20R` can fail with `OCR = 1`, as above.

## Linear solver

The system is solved on the host with preconditioned conjugate gradients in f64. `solver::pcg_with` takes any `solver::Preconditioner`. Two are included:

* `solver::Jacobi`: point Jacobi. `solver::pcg` uses it and keeps its old signature.
* `amg::Amg`: smoothed-aggregation algebraic multigrid (Vaněk, Mandel & Brezina 1996), written in Rust with `rayon` as its only dependency.

```rust
solver::apply_dirichlet(&mut k, &mut rhs, &bc);
let mut amg = amg::Amg::for_model(&k, &data, &amg::AmgOptions::default())?;  // reuse across solves
let stats = solver::pcg_with(&k, &rhs, &mut du, &mut amg, 1e-10, 1000)?;
// one-shot: solver::amg_pcg(&k, &data, &rhs, &mut du, 1e-10, 1000)?
```

For matrices that are not symmetric positive definite, `solver::gmres_with` is restarted GMRES with the same arguments and any `Preconditioner`.

How the AMG works:

* **Coarsening.** All dofs of a mesh node are aggregated together. The near-nullspace is the rigid-body modes from `coords` when `ndof_per_node == dim`, and one constant per component otherwise.
* **Prolongator.** A local QR of the near-nullspace on each aggregate gives the tentative prolongator; dependent columns are dropped. It is then smoothed with `ω = 4/(3 λ_max(D⁻¹A))`, where λ is estimated by Lanczos.
* **Coarse levels.** Coarse operators are Galerkin products `PᵀAP`, and the coarsest level is solved with dense LDLᵀ.
* **Cycle.** The preconditioner is one symmetric V-cycle with a Jacobi-Chebyshev smoother of degree 2. Damped Jacobi and symmetric Gauss–Seidel are available through `AmgOptions`.
* **Dirichlet rows.** Rows left by `apply_dirichlet`, with only their unit diagonal, are detected and kept out of coarsening.
* **Reduced systems.** `Amg::new` also accepts a reduced system with the eliminated dofs removed, given `DofBlocks` and a `NearNullspace`.
* **Memory.** The fine matrix is borrowed, not copied. `amg.report()` prints the levels, operator complexity and a setup-time breakdown, and `amg.memory_report()` gives a `MemoryReport`.
* **Reproducibility.** SpMV, SpGEMM and the vector kernels run in parallel. Dot products are reduced over fixed-size chunks, so a solve is bit-identical for any number of threads.

Steel Hex8, clamped at x = 0, CPU with 2 threads. PCG time includes the AMG setup. The cantilever rows come from `examples/cantilever.rs`. The cube rows use the same element, assembled on the host by the standalone harness the module was developed in:

| Problem | dofs | Jacobi-PCG | SA-AMG-PCG |
|---|---|---|---|
| `cantilever` 80×6×6, rtol 1e-10 | 11,907 | 317 it, 0.13 s | 21 it, 0.13 s |
| `cantilever` 160×12×12, rtol 1e-10 | 81,627 | 760 it, 1.71 s | 22 it, 0.98 s |
| cube 40³, rtol 1e-8 | 201,720 | 356 it, 4.5 s | 17 it, 3.0 s |
| cube 30³, ν = 0.49, 30 % distortion, rtol 1e-8 | 86,490 | 1884 it, 4.6 s | 53 it, 1.8 s |

AMG iterations stay nearly flat under refinement: 19, 21 and 23 on a beam refined ×4, and 15, 16 and 16 on 3-D Poisson. Jacobi iterations grow like 1/h, so the speed-up grows with the mesh. The hierarchy costs about as much host memory as `K` (operator complexity ≈ 1.17). Setup is about half of the one-shot solve time, so keep the `Amg` across load cases, or across Newton steps while `K` changes little.

`AmgOptions` defaults suit elasticity. Raise `strength_threshold` to 0.02–0.1 for strongly anisotropic or stretched meshes. `Smoother::Chebyshev { degree: 1, .. }` is about 20 % cheaper on easy problems but much weaker on hard ones.

### MINRES

For symmetric matrices with eigenvalues of both signs, such as `K` past a limit point, where PCG breaks down. The preconditioner must stay positive definite, so build the AMG with `indefinite: true`, which changes only its coarsest solve:

```rust
let opts = amg::AmgOptions { indefinite: true, ..Default::default() };
let mut amg = amg::Amg::for_model(&k, &data, &opts)?;
let stats = solver::minres_with(&k, &rhs, &mut du, &mut amg, 1e-9, 1000)?;      // on the CPU
let g = gpu::GpuMinres::new(&ctx, &k, gpu::GpuPreconditioner::Amg(&amg), Precision::F64)?;
let stats = g.solve(&k, &rhs, &mut du, 1e-9, 1000)?;                            // on the GPU
```

* **Check `rel_residual`.** Both stop when round-off does not let the residual fall any more, which can be above the tolerance if `K` is almost singular.
* **GPU.** `GpuMinres` shares the setup, V-cycle, batches and f32 refinement with [`GpuPcg`](#pcg-on-the-gpu). In f64 it needs about as many iterations as on the CPU, in f32 3 to 5 times as many if `K` has negative eigenvalues. Close to a limit point, refinement in f32 can fail.

### PCG on the GPU

`gpu::GpuPcg` runs the PCG iteration on the device, with either preconditioner:

```rust
let amg = amg::Amg::for_model(&k, &data, &amg::AmgOptions::default())?;              // setup: CPU
let g = gpu::GpuPcg::new(&ctx, &k, gpu::GpuPreconditioner::Amg(&amg), Precision::F64)?; // upload once
let stats = g.solve(&k, &rhs, &mut du, 1e-8, 1000)?;          // iteration: GPU
```

* **Split.** The AMG setup (aggregation, QR, sparse products) stays on the CPU. `GpuPcg::new` uploads K, every level's A, P, `R = Pᵀ` and D⁻¹, the Chebyshev coefficients and a dense inverse of the coarsest level (column-major, up to 2048 dofs; above that, Chebyshev relaxation). It then records the dispatch lists for initialisation and for one iteration.
* **Memory.** `GpuPcg::sharing(&ctx, &asm.stiffness_buffer(), &k, pre)` puts `K` into the buffer that the assembler has for it, instead of a second one. The next `assemble()` overwrites it, so build a new solver after each assembly, as Newton's method needs anyway. Matrices have one column index per block of dofs (3×3 for `K` in 3-D), if the dofs of a node have the same columns; otherwise one per entry. The hierarchy is always in f32, which does not change the iterations noticeably, except for the inverse of its coarsest matrix.
* **Iteration.** Everything in an iteration runs in WGSL: SpMV (8 threads per row for K, P and R), the Chebyshev or Jacobi V-cycle, dot products, and the CG scalars α and β. Iterations are submitted in batches of 10, and the host reads back only a few scalars per batch. After convergence a batch's remaining iterations leave x unchanged. The layout follows the assembler: arenas plus one dynamic-offset uniform table, with seven bindings. The arenas of the matrices are split like the scatter map if they exceed the limit of the device.
* **GPU memory.** Everything the solver uses stays in GPU memory; splitting a buffer does not change how much is needed. The assembler's scatter map and `K`, however, are not used during the solve. If the memory is full, they are freed and the next assembly builds them again, so the larger of assembler and solver has to fit, not both. With `GpuPcg::sharing`, the solver uses this `K`, and only the scatter map is freed. `asm.freed_bytes()` tells whether that happened. It needs `K` to be downloaded before, as all analyses here do; `GpuGmres` uses the assembler's `K` and keeps it. If the memory is still not enough, the result is `Error::GpuMemory` with what is needed. `GpuContext::with_memory_limit(bytes)` imitates a GPU with less memory, for tests.
* **Reproducibility.** Dot products use a fixed reduction tree (1024 entries per workgroup, then one workgroup over the partial sums), so device solves are bit-reproducible.
* **Precision.** With `Precision::F64` the device solve matches the host iteration for iteration. With `Precision::F32` (Metal, WebGPU and most mobile GPUs), `solve` wraps the device solve in f64 iterative refinement: the host computes `r = b − K x` in f64, and the GPU solves for the correction to 3e-2. K rounded to f32 limits each correction to about a 30× gain, so reaching 1e-8 takes about 6 device solves and 2–3× the iterations of f64. The result has f64 accuracy.
* **Tolerance floor.** `solve` measures the true residual `‖b − K x‖/‖b‖` in f64. On these steel beams it has a round-off floor of about 1.5e-10, while the CPU solver checks the recursively updated residual. If refinement stagnates above `rtol`, `solve` stops at the floor and returns `converged = false`.
* **Smoothers.** Chebyshev (default) and Jacobi run on the device. Symmetric Gauss–Seidel is sequential and is rejected.

**Performance.** One AMG-PCG iteration moves K about five times (four smoother/residual SpMVs plus the CG SpMV), plus P, R and the coarse levels. It is memory-bandwidth bound, so the device solve should scale with GPU versus CPU memory bandwidth. The CPU AMG setup is unchanged and becomes the dominant cost once the solve is fast, so build the `Amg` once and reuse it across load cases and Newton steps. Per-iteration overhead is about 30 dispatches, which matters for small meshes.

`examples/solver_bench.rs` compares, on the same K, CPU Jacobi-PCG, CPU SA-AMG-PCG and GPU Jacobi/SA-AMG-PCG in f32 and f64. For each it reports setup and median solve times, iterations, true residual and the deviation from the CPU AMG solution. The GPU solver was developed and verified on Mesa lavapipe, which runs "GPU" kernels on the CPU, so the timings there say nothing about real hardware. Run the benchmark on your GPU to measure.

### Matrix-free

`gpu::GpuMatrixFree` solves without `K`, which needs by far the most memory. Conjugate gradients only need products with `K`, and these are computed element by element on the GPU. `cantilever`, `necking`, `upsetting` and `solver_bench` do it with `--matrix-free`.

```rust
let asm = gpu::GpuAssembler::matrix_free(&ctx, &data, &plugins, Precision::F64)?;   // assembles R only
let pre = gpu::FreePreconditioner::default();                                       // multigrid, or Jacobi
let mut solver = gpu::GpuMatrixFree::new(&ctx, &asm, &data, &plugins, pre)?;
let mut linear = |d: &GlobalData, rhs: &[f64], bc: &[(usize, f64)], du: &mut [f64]| {
    Ok(solver.solve(d, rhs, bc, du, 1e-8, 2000)?.iterations)
};
Statics::new(&mut data, &plugins, &bc).gpu(Some(&asm)).matrix_free(&mut linear).solve(&options)?;
```

| Hex8 48×24×24 (91,875 dofs), f64 | GPU memory | AMG-PCG iterations |
|---|---|---|
| with `K`, `GpuPcg::new` | 155 MiB | 52 |
| with `K`, `GpuPcg::sharing` | 102 MiB | 52 |
| matrix-free, multigrid | 25 MiB | 52 |

Without what is only there for a moment: the readback of `K`, or 16 MiB for a batch of element matrices.

* **Products.** `Solid` applies the tangent at the integration points (`ElementKernel::product_wgsl`). For incompatible modes and kernels of other elements all entries of the element matrix are computed in every product: right, but several times slower.
* **Multigrid** is the [smoothed aggregation](#linear-solver) above with about the same iterations. The smoothed prolongator to the finest level is applied as an operator, which takes 7 instead of 5 products with `K` per iteration. The matrix of the next level is built from batches of element matrices. All of this is new for every `K`.
* **Speed.** Not known on a real GPU. On the CPU a direct product took 1 to 3 times as long as one with an assembled matrix for elastic materials, and about 9 times for von Mises plasticity, because the stress is computed again in every product. Use it if `K` does not fit.
* **Precision.** f32 has no iterative refinement, so the error of a slender structure can be larger than with `K`. Use f64.
* **Not covered:** unsymmetric or indefinite `K` (Mohr–Coulomb, GTN, arc-length method), tied dofs, contact, dynamics, pore water, and the CPU.

## Performance benchmarks

`benches/cpu_vs_gpu.rs` measures how long the main steps of an analysis take on the CPU, with one and with all threads, and on the GPU, in f32 and, where supported, f64. Every backend gets the same problem, and the results are compared, so the suite also checks that CPU and GPU agree.

```
cargo bench                                 # everything
cargo bench -- --quick                      # small meshes, one to two minutes
cargo bench -- assembly solver --large      # some groups, with a mesh of 256,000 Hex8
cargo bench -- --mem=6gb                    # one mesh only, the largest that fits into 6 GB of GPU memory
cargo bench -- --mem=6gb --check            # is the memory of the host enough for that?
cargo bench -- --threads 1,4,8,16 --csv results.csv
```

### The test problem

A steel beam of 10 × 1 × 1 m (E = 210 GPa, ν = 0.3), clamped at x = 0, with its weight as a uniform nodal load. For `assembly` and `stress` it has a given bent shape, so that the finite strain kernel does not run on an undeformed mesh. `solver` and `analysis` start from the straight beam.

| Hex8 mesh | elements | dofs | `K` on the GPU, f64 | run with |
|---|---|---|---|---|
| 20×5×5 | 500 | 2,268 | 1 MiB | `--quick` |
| 40×10×10 | 4,000 | 14,883 | 8 MiB | always |
| 80×20×20 | 32,000 | 107,163 | 62 MiB | default |
| 120×30×30 | 108,000 | 348,843 | 205 MiB | default |
| 160×40×40 | 256,000 | 811,923 | 484 MiB | `--large` |

`--large` can be combined with `--quick`.

### Direct solution on the GPU

`gpu::GpuLu` solves 2-D problems with an unsymmetric `K` directly, also nearly singular ones such as soil at failure. There iterative methods get stuck: the multigrid method of `GpuGmres` stalls as soon as plastic zones spread.

```rust
let lu = gpu::GpuLu::new(&ctx, &k.pattern, 2, Precision::F64)?;   // once for a mesh
let stats = lu.solve(&k, &rhs, &mut du, 1e-8, 100)?;              // eliminates, then GMRES around it
```

* **Method.** The nodes are ordered breadth first from one end of the mesh, in layers that couple only to their neighbours. The device eliminates layer by layer and keeps the dense inverses of the layers, with pivoting within blocks of 16 unknowns. `K`, the inverses and the vectors stay in GPU memory.
* **Precision.** GMRES on the host takes the residual in f64. In f64 one iteration is enough, in f32 about 4 for soil, more if `K` is ill-conditioned.
* **Cost.** The memory is about `n` times the width of a layer, the work `n` times its square: 2.7 MiB in f64 for 2,720 unknowns in layers of up to 206. For slices one cell thick it works, too, but solid 3-D meshes have far too wide layers.
* **Example:** `strip_footing --gpu-solve`, with any of its materials, shapes and strains and with pore water. The path is the same as with the CPU. What fails on the GPU is solved on the CPU, and counted in the summary; without enough GPU memory the run stops with an error.

Not timed on a real GPU yet.

### A mesh for a given GPU memory

`--mem=6gb` replaces these meshes by a single one of 4n × n × n Hex8, the largest whose GPU memory stays below the given size, and runs the chosen groups on it. The other elements of `assembly` are left out.

| `--mem` | all groups, or `analysis` | `solver` | `assembly`, `stress` |
|---|---|---|---|
| `6gb` | 288×72×72 | 300×75×75 | 292×73×73 |
| `8gb` | 316×79×79 | 332×83×83 | 336×84×84 |
| `16gb` | 400×100×100 | 420×105×105 | 448×112×112 |
| `32gb` | 508×127×127 | 532×133×133 | 576×144×144 |

The last mesh of the first column has 8.2 million Hex8 and 25 million dofs. This is for a GPU with f64, which needs more memory than f32 and therefore decides; without f64 the meshes are larger. If a limit of the device or of 32-bit indices requires a smaller mesh, the program says so.

* **Units.** `gb` and `mb` are powers of 1000, `gib` and `mib` powers of 1024. A "6 GB" card has 6 GiB, so `6gb` leaves 0.4 GiB for the driver and the desktop. Give less if other programs use the GPU.
* **What counts.** All buffers that exist at the same time, with those that wgpu needs for transfers. The latter are in GPU memory only if the CPU can access all of it (Resizable BAR, integrated GPUs).
* **Estimate.** The assembler and K are computed exactly. The AMG hierarchy is only known after its setup, so an upper bound is used, which was checked for up to 341,000 Hex8. At the end the program prints the memory really used (Vulkan and DirectX 12), and fails if it is above `--mem`.
* **Time.** The CPU solves the same problem, once for each number of threads. For large meshes, `--gpu-only` leaves that out, and `--threads 16 --reps 1` only the run with one thread and the repetitions.

### Is the host memory enough?

Before the first mesh, the program prints how much memory the host needs and has:

```
$ cargo bench -- --mem=32gb --check
Host memory: needs about 252.07 GiB, 480.12 GiB available: enough
```

* **`--check`** stops after this line. The exit code is 0 if the memory is enough and 1 if not.
* **Without it,** the benchmark does not start if the memory is not enough; `--ignore-host-memory` overrides that.
* **Need.** 33 kB per Hex8 for `analysis` with a GPU, less for the other groups or without a GPU. This is measured on small meshes and rounded up.
* **Available** is what `memory::available_host()` returns: `MemAvailable` on Linux and Android, or less if a container or batch job has a lower limit. On other systems it is unknown, and the program runs. `memory::host_has(bytes)` answers the question in your own code.

### What is measured

| Group | Timed | CPU | GPU |
|---|---|---|---|
| `assembly` | K, R and the element stresses | `CpuAssembler::assemble` | `GpuAssembler::assemble` until the device has finished; the results stay there |
| `stress` | stress evaluation: the von Mises stress of every element from its stress tensor | `CpuAssembler::run_stage` | `GpuAssembler::run_stage`, likewise |
| `solver` | AMG-PCG from zero to a relative residual of 1e-8 | `solver::pcg_with` | `GpuPcg::solve`, with the transfer of the right-hand side and solution |
| `analysis` | assembly, boundary conditions, AMG setup and solution | everything on the CPU | assembly and PCG on the GPU; boundary conditions and AMG setup on the CPU, so K goes to the host and back; in f32 with `restore_translations` |

* **`assembly`** runs all Hex8 meshes. On the second mesh size it also runs the neo-Hookean Hex8 (updated Lagrangian), and, with half as many cells per direction, H20 and T10 (six per cell). This shows the cost of a costlier material and of larger element matrices.
* **`stress`** is a very cheap kernel. On small meshes its time is mostly the overhead of starting threads or GPU work. The stress tensor itself is computed at the Gauss points and averaged over the element during `assembly`, and its cost is included there.
* **`solver`** is limited by memory bandwidth rather than arithmetic. In f32 the GPU needs several passes of iterative refinement to reach the same tolerance.
* **`analysis`** is what a user waits for in one linear load case. The GPU can gain less here than in `assembly` and `solver`, because the AMG setup stays on the CPU and `GpuPcg` is built anew, with its shaders, in every run.
* **Not timed:** mesh generation and the preparation of the assembler (sparsity pattern, scatter map, coloring, shaders), which is needed once per mesh. In `solver`, the AMG setup and the upload of K are not timed either.

### How it is measured

* **Repetitions.** One warm-up run, then at least 3 runs, and up to 50 as long as they take less than a second in total. `--reps N` sets a fixed number. The table shows the median.
* **Threads.** Each CPU column has its own thread pool of that size. The CPU part of the GPU columns uses the largest one.
* **Precision.** The CPU always computes in f64, so GPU f64 is the like-for-like comparison. GPU f32 is what devices without `SHADER_F64` offer.
* **Checked.** K, the von Mises stress or the displacement from the GPU is compared with that from the CPU. The largest deviation, relative to the largest entry, may be:

| | `assembly` | `stress` | `solver` | `analysis` |
|---|---|---|---|---|
| f32 | 1e-4 | 1e-3 | 1e-5 | 1e-3 |
| f64 | 1e-10 | 1e-10 | 1e-5 | 1e-5 |

With `--gpu-only` there is no result from the CPU. Then f32 is compared with f64 on the GPU, with the limits for f32, and f64 is not checked. The CPU still prepares the runs: meshes, sparsity, K for `solver`, the AMG setup. The host therefore needs as much memory as before. In `analysis`, the boundary conditions and the AMG setup on the CPU are part of the time of the GPU, with as many threads as the largest of `--threads`.

If a result deviates more, or a GPU run fails, the program names it and exits with 1.

### Reading the output

One table per group, in Markdown, with times in milliseconds. This row shows the format only; its "GPU" is lavapipe, a software renderer on a virtual machine with 2 cores:

| assembly | elements | dofs | CPU 1 thr [ms] | CPU 2 thr [ms] | GPU f32 [ms] | GPU f64 [ms] | 2 thr vs 1 | GPU f32 vs 2 thr | GPU f64 vs 2 thr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hex8 80x20x20 | 32000 | 107163 | 348 | 207 | 126 | 190 | 1.68x | 1.65x | 1.09x |

* **The last columns are speed-ups:** the time of the backend named second divided by that of the first. Above 1 the first is faster. `2 thr vs 1` is how well the CPU code scales, and `GPU ... vs 2 thr` compares the GPU with the largest number of CPU threads.
* **`too large`:** a buffer would exceed the limit of the device. This is not a failure. The scatter map and the matrices are split into several buffers, so it only happens for fields, vectors and the connectivity, or if a shader cannot use enough buffers.
* **`failed`:** the GPU run ended with an error, which is printed below the tables.
* **CSV.** `--csv FILE` writes one line per mesh and backend with the time in seconds and, for the GPU, the deviation from the CPU.

### Options

| | |
|---|---|
| `assembly`, `stress`, `solver`, `analysis` | run only these groups |
| `--quick` | only the two smallest meshes |
| `--large` | adds 160×40×40; needs 4.3 GiB of memory on the CPU alone, more with a GPU |
| `--mem 6gb` | only the largest mesh that fits into this much GPU memory; excludes `--quick` and `--large` |
| `--check` | only tell whether the host memory is enough |
| `--ignore-host-memory` | run even if it does not seem enough |
| `--threads 1,4,8` | CPU thread counts, default 1 and all |
| `--reps N` | number of timed runs |
| `--cpu-only` | do not use a GPU, which also happens, with a message, if none is found |
| `--gpu-only` | do not time the CPU |
| `--csv FILE` | also write the results to a file |

Values can be given as `--mem 6gb` or `--mem=6gb`.

`WGPU_BACKEND` and `WGPU_ADAPTER_NAME` select the device, which is printed first, followed by the processor, the operating system and the RAM. For timings that mean something:

* **Use a real GPU.** Software renderers such as lavapipe run the "GPU" kernels on the CPU. The program warns about that.
* **Leave the machine idle,** and on a laptop plug it in. Repeat the run to see how much the times vary.

`examples/solver_bench.rs` looks at the linear solver in more detail: Jacobi against AMG, iterations, setup times and residuals.

## Running on Android

The library has no desktop-only dependencies. wgpu uses the phone's Vulkan driver, and rayon and `memory::process_rss` work as on Linux. The examples run as command-line programs on the phone over `adb`: the phone's CPU and GPU do the work, output prints in your computer's terminal, and files such as `cantilever.vtk` are written on the phone.

One-time setup on your computer:

```
rustup target add aarch64-linux-android
cargo install cargo-ndk
export ANDROID_NDK_HOME=/path/to/android-ndk     # from Android Studio's SDK Manager or developer.android.com/ndk
```

On Windows, set the NDK path in PowerShell instead, and make sure `adb.exe` (Android SDK *platform-tools*) is on `PATH`:

```powershell
$env:ANDROID_NDK_HOME = "$env:LOCALAPPDATA\Android\Sdk\ndk\<version>"   # Android Studio's default location
```

On the phone, enable Developer options (tap *Build number* seven times) and *USB debugging*, then connect it and check `adb devices`. No root is needed. Then, on Linux or macOS:

```
scripts/android-run.sh cantilever --gpu-solve          # build, push to /data/local/tmp/prisma, run
scripts/android-run.sh solver_bench --cells 80 8 8
adb pull /data/local/tmp/prisma/output/cantilever/cantilever.vtk .
```

or on Windows (PowerShell; `-ExecutionPolicy Bypass` is only needed if script execution is disabled):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\android-run.ps1 cantilever --gpu-solve
powershell -ExecutionPolicy Bypass -File scripts\android-run.ps1 solver_bench --cells 80 8 8
adb pull /data/local/tmp/prisma/output/cantilever/cantilever.vtk .
```

For 32-bit devices, set `ANDROID_ABI=armeabi-v7a` and `ANDROID_TRIPLE=armv7-linux-androideabi` (in PowerShell: `$env:ANDROID_ABI = 'armeabi-v7a'`, `$env:ANDROID_TRIPLE = 'armv7-linux-androideabi'`).

Phone GPUs have no `SHADER_F64`, so use the default `Precision::F32`. `GpuPcg` then applies f64 iterative refinement automatically. Phones typically allow about 128 MiB per storage buffer. The scatter map and the matrices are split into several buffers above that. Fields, vectors and the connectivity are not: `GpuAssembler::new` and `GpuPcg::new` check them and return `Error::Gpu` naming the buffer that is too large. Long runs heat the phone, and it lowers its clocks, so repeat benchmark timings and expect drift.

## Tests on pull requests

`.github/workflows/tests.yml` runs the test suite on Mesa software Vulkan (lavapipe) for every pull request, and again on `master` after a merge. It uses the same script as the nightly tests, so a skipped GPU test counts as a failure. It also runs the small [benchmarks](#performance-benchmarks) once, to check the results and not the times, and installs the program with `scripts/install.sh` and runs it.

## Nightly tests

`.github/workflows/nightly.yml` runs the test suite every night on `master`, and on demand from the *Actions* tab. Every job uses `scripts/ci-gpu-test.sh`, which fails if the wrong device is picked or a GPU test is skipped.

| Job | Device | Runner |
|---|---|---|
| `lavapipe` | Mesa software Vulkan, f32 and f64 | GitHub |
| `metal` | Apple silicon GPU (virtualised), f32 | GitHub |
| `android-emulator` | software Vulkan in the Android emulator | GitHub |
| `desktop-gpu` | NVIDIA and AMD, Vulkan, f32 and f64 | self-hosted |
| `android-phone` | the phone's GPU, arm64 | self-hosted |

The self-hosted jobs are skipped until a runner exists. To switch one on, add the machine under *Settings → Actions → Runners* with the label `nvidia`, `amd` or `android`. It needs `rustup`, a C linker and the GPU driver. Then set a repository variable under *Settings → Secrets and variables → Actions → Variables*:

* `GPU_RUNNERS`: JSON list of the desktop labels, e.g. `["nvidia", "amd"]`.
* `ANDROID_PHONE`: `true`. The machine runs x86-64 Linux with `adb` on `PATH`, `ANDROID_NDK_HOME` set and the phone connected with USB debugging enabled.

On Android, the `inp_*` tests are left out because they use files of the build machine. `lavapipe` and `metal` also install the program with `scripts/install.sh` and run it.

## Verification (run on Mesa lavapipe, Vulkan)

| Test | Result |
|---|---|
| GPU vs f64 CPU reference, distorted mesh, heterogeneous material | rel. error 1.5e-7 (f32), 3e-16 (f64) |
| Displacement patch test (arbitrary linear field, distorted hexes) | nodal error < 1e-4 · u_max, uniform stress, interior R ≈ 0 |
| Large bending (`cantilever --load tip --updated-lagrangian`, 80×4×4, PL²/EI = 10) | tip deflection 0.8221 L; beam theory with axial stretch and shear 0.8225 L, elastica 0.8106 L |
| Nonlinear statics (`tests/statics_tests.rs`, `tests/inp_cli_tests.rs`) | bending by 0.8 L in one increment with line search equals 40 increments of full steps (1e-7), also from an input file; GPU matches CPU (1e-3 in f32, 1e-7 in f64); linear problems take the same steps as without; stretching by 10 % with prescribed displacements gives the same in 1 and 5 increments |
| Arc-length method (`tests/arc_length_tests.rs`, `src/arc_length.rs`) | truss with a spring: closed form of the path and its limit loads, snap-through and snap-back; Williams' toggle: limit loads within 1 % of the beam; Lee's frame: limit loads within 1 % and 2.5 % of a geometrically exact beam, one negative eigenvalue exactly where the load falls; arch: every state equals the one `Statics` finds with the displacement prescribed (1e-6), and the reaction is the load; same limit loads for other step lengths, constraints and MINRES (0.2 %); GPU matches CPU (1.5e-3 in f32, 1e-12 in f64); a failed step restores the state |
| Folds of a thin shell (`tests/shell_contact_tests.rs`) | forces against the energy and K against the forces by finite differences, with images and a plate; a flat fold: pressure of the overlap (3 %) and balance (1e-9); a clamped beam pressed on its own image: contact and supports carry the load (2 %) |
| Indefinite solvers (`src/ldl.rs`, `tests/arc_length_tests.rs`) | number of negative eigenvalues; MINRES equals LDLᵀ where PCG breaks down; bit-identical on 1 and 3 threads |
| Finite strain patch test (`tests/patch_test.rs`: large affine deformation, distorted hexes, perturbed interior) | Newton recovers the affine field to 1e-10 (f64) and 1e-5 (f32), uniform exact stress; total and updated Lagrangian, CPU and GPU |
| Constitutive laws (`tests/constitutive_tests.rs`) | K matches finite differences of R for an unsymmetric anisotropic law and J2 plasticity; J2 shear cycle matches the closed form; quadratic Newton convergence; GPU matches CPU including history |
| Metal plasticity (`tests/plasticity_tests.rs`, `tests/inp_model_tests.rs`) | uniaxial tension, unloading and reversal along the hardening curve (1e-9), in finite strain up to twice the length; Johnson–Cook with rate, temperature and heating against the closed form; K matches finite differences of R for five kinds of elements, both laws, small and finite strain, from an existing history; finite strain is objective, keeps the plastic volume (1e-12) and reduces to small strain; GPU matches CPU including history (1e-12 in f64; in f32 1e-6, in plane stress 2e-4). `C3D20R` beam beyond yield: displacements within 2e-6 of CalculiX 2.21 in small strain, and within 2e-3 with `NLGEOM`, where its elastic law differs. Johnson–Cook has no counterpart in CalculiX 2.21; without rate and temperature it matches a `*PLASTIC` table there |
| Metals with voids, GTN (`tests/gurson_tests.rs`) | 3,000 strains for each of five sets of parameters: yield condition, flow rule, plastic work, growth and nucleation checked independently of the solution; tangent against finite differences (2e-5); hydrostatic tension against the closed form (1e-10); equal to von Mises plasticity without voids; residual strength; finite strain: small strain limit, rotation, Cauchy stress on the yield surface, plastic volume `(1 − f₀)/(1 − f)`; K matches finite differences of R for five kinds of elements; plane stress up to 30 % strain: in uniaxial tension the same as a cube with free sides (1e-7), and a sheet between rigid plates; plane stress until failure on four paths, where every committed state is in equilibrium; GPU matches CPU including history (1e-3 required, about 1e-6 found in f32; 1e-9 in f64) |
| Nonlocal GTN (`tests/gtn_nonlocal_tests.rs`) | all four blocks of K match finite differences of R (1e-5 required, about 1e-8 found) for nine kinds of elements in small strain, updated and total Lagrangian; GPU matches CPU including history (1e-5 found in f32, 1e-14 in f64); uniform strain gives the local model (1e-7), also at a stretch of 30 %, where K is still exact between rigid plates and updated and total Lagrangian agree; the averaging equation against its exact solution; a bar that softens: the force changes by less than 0.7 % from 8 to 16 elements and four times less from 16 to 32, without the gradient by more than half |
| Mohr–Coulomb (`tests/mohr_coulomb_tests.rs`) | 4,000 strains for each of four soils, in all parts of the yield surface: yield condition and flow rule; tangent against finite differences (1e-8), symmetric for associated flow only; stress continuous and isotropic; strength and dilation in triaxial compression and extension against the closed form; initial stress; K matches finite differences of R for six kinds of elements; GPU matches CPU including history (1e-4 in f32, 1e-13 in f64). Force on the strip footing within 1e-5 of CalculiX 2.21 for a load in one increment (`tests/inp_model_tests.rs`); with several, CalculiX does not carry the plastic strain along. Finite strain: small strain limit; Cauchy stress on the yield surface and rotation from a history at large deformation; triaxial compression to 60 % of the height against the closed form; K for six kinds of elements and GPU against CPU as above |
| Plasticity, total Lagrangian (`tests/pull_back_tests.rs`) | same K, R and history as updated Lagrangian (1e-9 required, at most 3e-14 found) for von Mises, Johnson–Cook, GTN and Mohr–Coulomb in six kinds of elements, from an existing history; stress is the second Piola–Kirchhoff stress; GPU matches CPU (1e-3 required, about 1e-6 found in f32; 1e-9 in f64) |
| Hardening soil (`tests/hardening_soil_tests.rs`, `tests/inp_*.rs`) | triaxial test against the hyperbola and the Mohr–Coulomb strength (1e-6), at three cell pressures; oedometer test gives `Eoed` and `K0` (1 %); elastic unloading; yield conditions, plastic volume and tangent for 13,500 random steps from random states; stress continuous; first-order convergence with the increments; K matches finite differences of R; initial stress in equilibrium with the weight; GPU matches CPU including history; the program gives the force of the example for its deck; finite strain: K matches finite differences for strains of tens of percent with rotation, total and updated Lagrangian agree (1e-9), rotation turns the stress exactly, triaxial strength in true stress, same as small strain for small strain |
| Modified Cam Clay (`tests/modified_cam_clay_tests.rs`) | undrained triaxial test: stress path (1e-9) for increments of any size, strain of first order, strength at the critical state, for four OCR; drained test ends on the critical state line; oedometer with unloading and reloading (1e-9); yield condition, flow rule, hardening and elastic law for 9,000 random steps, tangent against finite differences (1e-8); K matches finite differences of R for six kinds of elements; cylinder with pore water; GPU matches CPU including history (1e-6 in f32, 1e-15 in f64) |
| CASM (`tests/casm_tests.rs`) | four soils, both flow rules: undrained stress path (1e-9) for increments of any size, strain of first order against the rate equations, strength at the critical state, for four OCR; loose sand loses its strength after a peak; drained test ends on the critical state line; oedometer with the given `K0`, unloading and reloading (1e-8); yield condition, flow rule, hardening and elastic law for 18,000 random steps, also at the tip of the yield surface; tangent against finite differences (1e-7); K matches finite differences of R for six kinds of elements; GPU matches CPU including history (2e-6 in f32, 1e-14 in f64) |
| Pore water (`tests/pore_water_tests.rs`) | K matches finite differences of R for twelve elements, symmetric with an elastic solid; GPU matches CPU (2e-5 in f32, 1e-12 in f64); a solid gives the same K and R with and without the dof of the pressure; column against Terzaghi (0.007 of the load), first order in time; pressure in a cylinder against the coupled solution, which first rises (Mandel and Cryer); undrained and drained strength in plane strain against the closed form (1e-6); steady and hydrostatic flow; volume of the water that leaves equals the settlement; independent of the units |
| Kinematics (`tests/kinematics_tests.rs`) | total and updated Lagrangian, neo-Hookean: K matches finite differences of R; same K and R as each other and as an independent incremental formulation (1e-12); stress matches the closed form for J from 0.06 to 24; rigid rotation is stress free; K at u = 0 is that of linear elasticity; GPU matches CPU, in f32 also at 1e-6 strain; cantilever under PL²/EI = 2 bends to within 0.3 % (deflection) and 0.6 % (shortening) of the elastica; incremental update converges to the log strain |
| Abaqus input (`tests/inp_parser_tests.rs`, `tests/inp_model_tests.rs`) | every keyword, its defaults and its errors; same K as the generated mesh; displacement patch test, uniaxial tension (small and finite strain) and gravity against closed forms; displacements of the example deck within 2e-6 of CalculiX 2.21 |
| Export with `--e` (`tests/inp_export_tests.rs`) | six examples solved by themselves and by the program from the exported file: statics in small and finite strain, dynamics, plasticity, GTN, soil and shells; same displacement, velocity, stress, plastic strain and porosity in every node and element (1e-6 in f64, 1e-5 for shells in finite strain, 5 % on a GPU with f32 only) |
| Shells in input files (`tests/inp_shell_tests.rs`, `tests/inp_cli_tests.rs`) | `S4` strip under force, moment and weight against beam theory (0.3 %), rolled up to a half circle by an end moment (0.5 %), plastic bending against the closed form (1.5 %); NURBS strip against beam theory and the elastica (0.2 %), same K as the element used directly for degrees 2 to 4; symmetry with `S4` and with `*EQUATION`; errors; decks written and read again are the same. Not compared with Abaqus |
| Reduced integration, St. Venant-Kirchhoff (`tests/hex8r_tests.rs`) | exactly 6 zero-energy modes with hourglass control, 18 without; homogeneous deformation of a distorted mesh exact; invariant under rigid rotation; K matches finite differences of R; GPU matches CPU. Both elements within 2e-6 of CalculiX 2.21 for a cantilever that bends by up to 0.8 L (with CalculiX's hourglass coefficient) |
| T3, T6, T15, Q4, Q8, Q9, T4, T10, H20, H27, W6, W15, P5, P13 (`tests/solid_tests.rs`, `tests/inp_model_tests.rs`; T15 not against CalculiX) | shape functions and quadrature exact to their order; only rigid body modes have no energy; patch test on distorted meshes in small and finite strain; quadratic elements bend exactly; reduced integration: as many spurious modes as expected without hourglass control, invariant under rigid rotation; K matches finite differences of R; Q4 equals a slice of Hex8; patch test, and pure bending for the quadratic ones, on a mesh that joins hexahedra, wedges, pyramids and tetrahedra; GPU matches CPU including history (2e-5 in f32, 1e-12 in f64). `CPE3`, `CPE4`, `CPE6`, `CPE8`, `C3D4`, `C3D6`, `C3D10`, `C3D15`, `C3D20`, `CPE8R`, `C3D20R` within 2e-6 of CalculiX 2.21, small strain and large bending |
| Plane stress and axisymmetry (`tests/stress_state_tests.rs`, `tests/inp_model_tests.rs`) | plane stress equals plane strain with the equivalent constants (1e-11, also St. Venant-Kirchhoff in finite strain); neo-Hookean stress against the closed form for stretches from 0.4 to 3; axisymmetric patch test and force on the ring; thick cylinder against Lamé, also for ν = 0.4999; K matches finite differences of R; total and updated Lagrangian agree; GPU matches CPU including history (4e-5 in f32, 1e-11 in f64). `CPS4`, `CPS6`, `CPS8`, `CPS8R` within 2e-6 (as the equivalent plane strain deck) and `CAX6`, `CAX8`, `CAX8R` within 1e-5 of CalculiX 2.21, small strain and large bending. `CAX4` against an independent implementation, because that of CalculiX converges to another solution |
| Incompatible modes (same files) | patch test on distorted meshes, no spurious modes, exact pure bending, little locking at ν = 0.4999; K matches finite differences of R; GPU matches CPU. `C3D8I` within 2e-6 of CalculiX 2.21 for parallelepipeds, small strain and large bending; on distorted elements the formulations differ (0.2 % on the cantilever of the tests) |
| B-bar and F-bar (same files) | patch test on distorted meshes, no spurious modes, little locking at ν = 0.4999; the law sees the volume change of the element; F-bar becomes B-bar at small strain; total and updated Lagrangian agree; K matches finite differences of R, also in plastic flow; GPU matches CPU |
| Cahn–Hilliard (`tests/cahn_hilliard_tests.rs`) | K symmetric and matches finite differences of R; L2 error of order 2 (T3, Q4) and 3 (T6, Q8, Q9) for a manufactured solution; growth and decay of small waves within 0.2 % of linear theory; flat interface with the exact profile and energy (1e-4); mass conserved, energy falls in every step in 2-D and 3-D; 3-D reproduces 2-D for a state that does not depend on z; GPU matches CPU (4e-5 in f32, 1e-13 in f64), also over several time steps |
| Embedded crack in T3, Q4, T4, H8 (`tests/embedded_crack_tests.rs`) | without a crack equal to the elastic element; separation under uniform stress exact on distorted meshes, mode I and mixed mode, loading and unloading; the traction balances the stress; Q4 and H8 open like a hinge without stress; an H8 slab with ν = 0 equals Q4 in plane stress; K, unsymmetric, matches finite differences of R; GPU matches CPU (1e-3 in f32, 1e-9 in f64) |
| Reissner–Mindlin shell (`tests/shell_tests.rs`) | patch tests for membrane, bending and transverse shear on distorted meshes in an inclined plane; exactly 6 modes without energy; no force under rigid motion of a curved, warped mesh; clamped plate within 0.3 % of Kirchhoff for thickness / length from 1e-2 to 1e-4 on the same mesh, and of the shear-flexible solution for 0.1 within 1 %; pinched cylinder 0.988 of the reference on 32×32; GPU matches CPU (1e-6 in f32, 1e-15 in f64) |
| Reissner–Mindlin shell, finite strain and other laws (`tests/shell_finite_tests.rs`) | K matches finite differences of R for elasticity, von Mises, GTN and Mohr–Coulomb, with laws for small and for finite strain; in its plane the same R, K and plastic strain as the Q4 in plane stress, for shear up to 2 (1e-10); constant shear stress in perfect plasticity for shear up to 4 (1e-3); strip clamped at both ends, bent and stretched by up to 17 %, within 2.5 % of Q8 solids once the middle has moved by two thicknesses, before that within 6 %; at zero displacement it is that of small strain (1e-14); a rigid rotation gives no force, and one on top of a deformation turns the forces and the Cauchy stress and leaves the second Piola–Kirchhoff stress and the history (1e-13); strip rolled up to 0.9 of a circle by an end moment, within 0.6 % of the length on 32 elements, second order; elastica within 2e-4 on 20 elements; elastic-plastic strip within 1 % of beam theory; clamped roof within 2.5 % of 27-node solids up to a deflection of five thicknesses on 12×12; limit loads of the hinged roof within 2 % (of the first) of solids; GPU matches CPU including history (1e-4 in f32, 1e-14 in f64) |
| Kirchhoff–Love shell (`tests/kirchhoff_love_tests.rs`) | refinement keeps a sphere exact (1e-14); patch tests for membrane and bending on a skewed mesh in an inclined plane, degrees 2 to 4; no force under rigid motion of a doubly curved, rational surface; energy equals that from finite differences of metric and curvature (1e-3); simply supported and clamped plates within 5e-5 of the series solutions on 16×16 for degree 3, second order for degree 2; a quarter with tied dofs equals the whole plate (1e-7); pinched cylinder 0.989 of the reference on 16×16; GPU matches CPU (1e-6 in f32, 2e-15 in f64) |
| Kirchhoff–Love shell, finite strain (`tests/kirchhoff_love_finite_tests.rs`) | K matches finite differences of R (1e-8) for elasticity, von Mises, GTN and Mohr–Coulomb on a doubly curved, rational surface after a large rotation; at zero displacement it is that of small strain; a rotation on top of a deformation turns the forces and the Cauchy stress and leaves the second Piola–Kirchhoff stress and the history (1e-13); constant shear stress in perfect plasticity for shear up to 4 (1e-3); elastica within 2e-4 on 10 elements; strip clamped at both ends, bent and stretched by up to 17 %, within 2.5 % of Q8 solids once the middle has moved by two thicknesses, before that within 6 %; limit loads of the hinged roof within 3 % (of the first) of solids, with tied dofs; GPU matches CPU including history (1e-4 in f32, 1e-13 in f64) |
| Multithreaded CPU assembly (`tests/cpu_assembler_tests.rs`) | K, R, stress and von Mises stress equal the serial reference (1e-13) for a mesh of hexahedra and tetrahedra in finite strain; bit-identical on 1, 3 and 8 threads |
| K in f32 (`tests/cpu_assembler_tests.rs`) | rounding K changes the deflection of a slender beam by more than 1 %, with `restore_translations` by less than 1e-4; no force under translation; K in f64 is unchanged (1e-12) |
| Navier–Stokes (`tests/flow_tests.rs`) | K matches finite differences of R for all shapes and four viscosity laws, gas and liquid; GPU matches CPU (1e-4 in f32, 1e-12 in f64), also over several time steps; uniform flow is preserved on distorted meshes; Kovasznay flow: order 2 in velocity and pressure for Q4 (T3: 1.8 and 1.5 at least), above 3 for Q8, Q9, T10, H20, W15 and P13 (T6: 3 and 2.5 at least); cylinder in a channel (Schäfer and Turek 2D-1): drag within 0.04 of 5.5795 for Q4, 0.03 for T6, Q8 and Q9; BDF2 of order 2; lid-driven cavity against Ghia et al. at Re 100 and 1000; the gas tends to the liquid like M², 1e-6 at Mach 10⁻³; channel flow of power law and Bingham fluids within 0.5 % of the exact profiles; compressible Couette flow with viscous heating: velocity, temperature, friction and heat flow within 1e-4; Sod's shock tube, mass conserved to 1e-8; oblique shock at Mach 2.5: angle within 0.3°, pressure within 0.1 %; H8 reproduces Q4; GPU multigrid reaches the residual asked for, measured in f64, with iterations that hardly grow from 16² to 64² and 4³ to 8³ cells, and gives the same flow as the ILU. Not a test: drag of the sphere at Re 100 1.084 (82,270 dofs), 1.092 after Schiller and Naumann |
| Heat and stiffness over temperature (`tests/thermal_tests.rs`) | uniaxial tension with E(T) and yield stress at six temperatures against the closed form (1e-7); free expansion without stress; K matches finite differences of R; GPU matches CPU including history (2e-4 in f32, 1e-10 in f64); decay of a cosine; radial mode of a cylinder; two blocks, and two rings, that exchange heat through a contact; pressure of a press fit against Lamé (2e-3, axisymmetric contact); friction `μ P` times slip and plastic work turn into heat completely |
| Contact (`tests/contact_tests.rs`, `src/contact/mortar.rs`) | mortar operator exact for linear functions, also on partly covered facets; patch test through non-matching T3, Q4, T4, modified T6 (1e-9) and T10 (1e-8) and distorted H8 (1e-5) with either body as the slave; a gap closes and opens; forces balance; pressure of a cylinder within 2 % and of a sphere within 6 % of Hertz on coarse meshes; friction: sticking bodies equal one body (1e-9), sliding there and back with `μP` in the direction of the motion, stick and slip zones of Cattaneo; a body slid over many elements without friction gives the same pressure as one put there directly (1e-6), and forces and moments balance in the deformed state, also with friction; line search: converges on a block that yields, with and without friction, where full steps fail, and keeps full steps for linear materials; GPU matches CPU (2e-3 in f32, 1e-6 in f64); a body that touches itself against the theory of beams (1.5 %), with either side as the slave; friction does not depend on a rotation of both bodies in the same increment (1e-5); smooth friction approaches Coulomb's law |
| User subroutine (`tests/inp_umat_tests.rs`) | order of the components and all arguments; von Mises UMAT equals `*PLASTIC` within 1e-7 for `C3D8` (also `BBAR`, `C3D8R`, `C3D8I`), `CPE4`, `CPE4I`, `CAX4`, with CG and GMRES; neo-Hookean UMAT equals the built-in law in `K` and forces (also `FBAR`); any rotation in one increment exact; simple shear converges to `G sin(gamma)` of the Jaumann rate; bar pulled to 1.5 times its length against the closed form; `PNEWDT`, initial stress, utility routines, errors of the compiler |
| User subroutine with a GPU (`tests/inp_umat_gpu_tests.rs`) | `K`, `R`, stress and history over two plastic increments equal the CPU for 12 kinds of elements in small and finite strain (2e-4 in f32, 1e-10 in f64); products without `K`; the program with half of the elements on `*PLASTIC`, `PNEWDT`, `UNSYMM`, `--gpu-solve` and `--umat-parallel` |
| User subroutine with `nvfortran` (`tests/inp_umat_nvidia_tests.rs`) | with gfortran and OpenACC on the host in place of the compiler: same forces as the CPU (1e-9) for two materials, hourglass control, `BBAR`, `NLGEOM`, `PNEWDT` and free form; every reason to stay on the CPU; wrong results are noticed; `XIT`. Not a test: GCC generates code for NVIDIA GPUs from the same sources. Not run with `nvfortran` or on such a GPU |
| Coloring | no node shared within a color; 8 colors on structured hex |
| Multi-block vs single-block mesh | identical K |
| Cantilever under self-weight | tip deflection 0.989 × Euler–Bernoulli (f64) |
| GPU PCG (`tests/gpu_solver_tests.rs`) | f64 device AMG-PCG matches the host iteration count (±1) and solution (1e-8); f32 + refinement and Jacobi reach 1e-10 true residual; Chebyshev-relaxed coarse level and Jacobi smoother; bit-identical repeat solves; matrices split into several buffers give bit-identical `K` and solutions; so do an assembler and a solver that do not fit into the memory together; too little memory is an error |
| GPU MINRES (`tests/gpu_solver_tests.rs`, `tests/arc_length_tests.rs`) | system with 11 negative eigenvalues, on which PCG breaks down: AMG and Jacobi, f32 and f64, equal LDLᵀ (1e-6); iterations as on the host in f64; bit-identical repeat solves; whole path of the arch with the limit loads of the direct solver (1e-5) |
| Matrix-free (`tests/matrix_free_tests.rs`) | products equal those with `K` (1e-15 in f64, 3e-7 in f32) for all integrations and stress states of solids, in small and finite strain and plasticity; coarse matrix equals the Galerkin product with `K` (1e-12); same solution as with `K` (1e-9) with at most 1 more iteration; Newton's method with plasticity and B-bar reaches the same states |
| SA-AMG (`tests/amg_tests.rs`) | rigid-body modes in ker K; `P_tent B_c = B` with orthonormal columns; symmetric SPD V-cycle for all smoothers; same solution as Jacobi-PCG and as the eliminated system; bit-identical on 1 and 3 threads |

## Memory footprint

Every major container reports its own allocation as a `MemoryReport`, which prints as a table:

* `data.memory_report()`: connectivity and every field, including plugin fields (host, f64, allocated capacity).
* `asm.memory_report()`: every GPU buffer, with one line per field in the field arena, the transient readback staging buffer and the assembler's host copy of the CSR pattern. `asm.device_bytes()` gives persistent device memory. `CpuAssembler` has a `memory_report()` as well.
* `k.memory_report("K")`: the downloaded CSR matrix.
* `path.memory_report()`: everything a `LoadPath` holds, including its linear solver.
* `memory::process_rss()`: current and peak resident memory of the process (Linux).
* `memory::available_host()` and `memory::host_has(bytes)`: memory that the host has left, and whether it is enough (Linux, Android).

`cantilever` prints all of these at the end. For its default mesh of 80×6×6 Hex8 (11,907 dofs):

| | f32 device | f64 device |
|---|---|---|
| Host total (data + pattern + K + SA-AMG-PCG) | 22.5 MiB | 22.5 MiB |
| Host total with `--jacobi` | 13.4 MiB | 13.4 MiB |
| GPU persistent buffers | 4.2 MiB | 7.5 MiB |
| GPU peak incl. readback staging | 7.2 MiB | 13.5 MiB |
| GPU per element | 2.6 KiB | 4.8 KiB |
| GPU solver with `--gpu-solve`, in addition | 3.8 MiB | 4.2 MiB |

`K` dominates device memory. The scatter map has one entry per pair of nodes (`(nen² + nen) × 4 B` = 288 B per Hex8), because the dofs of a node have the same columns. On the host, the downloaded `K` in f64 dominates, followed by the AMG hierarchy (9.1 MiB here, listed per level).

## Current limits and natural next steps

* Parallel means the threads of one GPU or one CPU. There is no domain decomposition across several GPUs or machines.
* The PCG solve runs on the CPU or the GPU (`GpuPcg`), but the AMG setup and `apply_dirichlet` run on the host. `GpuPcg` therefore uploads K from the host, though `GpuPcg::sharing` can put it into the assembler's buffer. Applying Dirichlet conditions on the device would remove that round trip for Newton loops.
* `GpuPcg` issues about 30 dispatches per AMG iteration. Fusing the vector updates into the SpMV and smoother kernels would cut the launch overhead on small meshes.
* For the arc-length method, MINRES runs on the CPU or the GPU, the direct solver only on the CPU.
* AMG setup is dominated by the Galerkin product `A·P` (≈ 45 %).
* Positions in `K` are `u32`, which allows about 17 M Hex8 elements per assembler. The quadratic hexahedra need much more memory than Hex8: `K` has about 9 KiB per H20 and 19 KiB per H27 in f32. Above the buffer limit of the device it is split.
* Included are the [elements](#elements) above, three kinematics (small strain, total and updated Lagrangian) and the materials isotropic linear elasticity, [user subroutines](#user-subroutine-umat), St. Venant-Kirchhoff, neo-Hookean, [metal plasticity](#metal-plasticity), [metals with voids](#ductile-fracture-gursontvergaardneedleman), [Mohr–Coulomb](#soils-mohrcoulomb) and [hardening soil](#soils-hardening-soil), the last two also with [pore water](#soils-pore-water-pressure). The [shells](#shells) take these materials, in plane stress, and the Cahn–Hilliard and Navier–Stokes elements are not coupled to solids. Missing are reduced integration of Q4, and remedies for volumetric locking other than reduced integration, incompatible modes, B-bar and F-bar, and kinematic hardening.
