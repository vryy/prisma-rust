//! # Prisma — massively parallel finite element kernel in Rust
//!
//! * **Global data** ([`GlobalData`]): nodal coordinates, element connectivity
//!   (flat CSR vector), displacement and every other nodal / elemental /
//!   global quantity live in flat global arrays. Plugins extend the set of
//!   arrays at run time through [`GlobalData::register_field`].
//! * **Element kernels** ([`ElementKernel`]): WGSL compute code (plus an
//!   optional f64 host twin) provided by [`Plugin`]s.
//! * **Constitutive laws** ([`ConstitutiveLaw`]): the material model an
//!   element such as [`elements::Hex8`] or [`elements::Solid`] evaluates at its
//!   quadrature points.
//! * **Kinematics** ([`Kinematics`]): the strain measure and configuration of
//!   the formulation: small strain, or finite strain in total or updated
//!   Lagrangian form.
//! * **GPU assembly** ([`gpu::GpuAssembler`]): element residuals and
//!   stiffness matrices are scattered into the global CSR matrix and residual
//!   vector on any GPU supported by `wgpu` (Vulkan, Metal, DX12, GL, WebGPU),
//!   race-free via element coloring.
//! * **CPU assembly** ([`cpu`]): the same on the host in f64, multithreaded
//!   with [`cpu::CpuAssembler`].
//! * **Input** ([`io::abaqus`]): Abaqus `.inp` decks are read into a
//!   format-neutral [`Model`], which builds the global data and plugins, and
//!   written from it.
//! * **Linear solver** ([`solver`]): preconditioned CG on the host, with
//!   point Jacobi or smoothed-aggregation AMG ([`amg::Amg`]), and GMRES. Direct
//!   for symmetric indefinite systems ([`ldl::SparseLdl`]), or MINRES with AMG.
//! * **Nonlinear solver** ([`newton`]): Newton-Raphson with line search;
//!   [`statics`] applies it to the equilibrium of solids. The arc-length method
//!   ([`arc_length`]) follows the path beyond limit points, for snap-through and
//!   snap-back.
//! * **Contact** ([`contact`]): contact of two bodies with non-matching meshes,
//!   with or without friction, by the mortar method.
//! * **NURBS** ([`nurbs`]): smooth surfaces for Kirchhoff-Love shells.
//! * **Nonlocal softening** ([`elements::implicit_gradient`]): gradient-enhanced materials, such as
//!   [`materials::Gtn::nonlocal`], whose fracture does not depend on the mesh.
//! * **Interfaces** ([`elements::interface`]): elements without thickness between solids, with any
//!   [`InterfaceLaw`], such as [`materials::MasonryJoint`] for the detailed micro-model of masonry.
//! * **Pore water** ([`elements::pore_water`]): consolidation of saturated soil, coupled
//!   to a solid element with any material.
//! * **Phase field** ([`cahn_hilliard`]): the Cahn-Hilliard equation.
//! * **Fluid dynamics** ([`flow`]): the Navier-Stokes equations for liquids and
//!   gases, Newtonian or not, from low to supersonic Mach numbers.
//!
//! ```no_run
//! use prisma::*;
//! let (coords, conn) = mesh_gen::box_hex8(10, 2, 2, 10.0, 1.0, 1.0);
//! let mut data = GlobalData::new(3, 3, coords)?;
//! data.add_block("solid", 8, &conn, &["h8_elastic", "von_mises"])?;
//!
//! let mut plugins = PluginManager::new();
//! plugins.add(elements::ElasticityPlugin)?.add(plugins::VonMisesPlugin)?;
//! plugins.setup(&mut data)?;                       // registers all plugin fields
//!
//! let gpu = gpu::GpuContext::new()?;
//! let asm = gpu::GpuAssembler::new(&gpu, &data, &plugins)?;
//! asm.assemble();                                   // K and R on the GPU
//! let k = asm.download_stiffness()?;
//! let r = asm.download_residual()?;
//! # Ok::<(), prisma::Error>(())
//! ```

#![allow(clippy::needless_range_loop)] // index loops read best in tensor code

pub mod amg;
pub mod arc_length;
pub mod cahn_hilliard;
pub mod coloring;
pub mod constitutive;
pub mod contact;
pub mod cpu;
pub mod data;
pub mod dynamics;
pub mod error;
pub mod field;
pub mod flow;
pub mod gpu;
pub mod ilu;
pub mod interface;
pub mod io;
pub mod kernel;
pub mod kinematics;
pub mod ldl;
pub mod memory;
pub mod mesh_gen;
pub mod model;
pub mod newton;
pub mod nurbs;
pub mod plugin;
pub mod solver;
pub mod sparsity;
pub mod statics;
mod tensor;

pub mod elements {
    pub mod cahn_hilliard;
    mod common;
    pub mod embedded_crack;
    pub mod flow;
    pub mod implicit_gradient;
    pub mod interface;
    pub mod pore_water;
    pub mod shape;
    pub mod shell;
    pub mod solid;
    pub use cahn_hilliard::{CahnHilliard, CahnHilliardPlugin};
    pub use embedded_crack::{EmbeddedCrack, EmbeddedCrackPlugin};
    pub use flow::{Flow, FlowPlugin};
    pub use interface::{Interface, InterfacePlugin, InterfaceShape};
    pub use pore_water::{PoreWater, PoreWaterParameters, PoreWaterPlugin};
    pub use shape::Shape;
    pub use shell::{KirchhoffLove, KirchhoffLovePlugin, Shell, ShellPlugin};
    pub use solid::{
        ElasticityPlugin, Hex8, Hex8Plugin, Integration, Solid, SolidPlugin, StressState,
    };
}

pub mod materials {
    pub mod casm;
    pub mod gurson;
    pub mod hardening_soil;
    pub mod linear_elastic;
    mod log_strain;
    pub mod masonry_joint;
    pub mod modified_cam_clay;
    pub mod mohr_coulomb;
    pub mod neo_hookean;
    pub mod plasticity;
    pub mod pull_back;
    pub mod st_venant_kirchhoff;
    pub mod viscosity;
    pub use casm::{Casm, CasmFlow, CasmParameters};
    pub use gurson::{Gtn, GtnParameters};
    pub use hardening_soil::{FiniteHardeningSoil, HardeningSoil, HardeningSoilParameters};
    pub use linear_elastic::LinearElastic;
    pub use masonry_joint::{MasonryJoint, MasonryJointParameters};
    pub use modified_cam_clay::{ModifiedCamClay, ModifiedCamClayParameters};
    pub use mohr_coulomb::{FiniteMohrCoulomb, MohrCoulomb, MohrCoulombParameters};
    pub use neo_hookean::NeoHookean;
    pub use plasticity::{
        FlowStress, IsotropicHardening, JohnsonCook, JohnsonCookParameters, MetalPlasticity,
    };
    pub use pull_back::PullBack;
    pub use st_venant_kirchhoff::StVenantKirchhoff;
    pub use viscosity::{CarreauYasuda, HerschelBulkley, Newtonian, Sutherland, ViscosityLaw};
}

pub mod plugins {
    pub mod von_mises;
    pub use von_mises::VonMisesPlugin;
}

pub use constitutive::{
    COMMIT_STATE, ConstitutiveLaw, CpuConstitutiveLaw, MaterialPoint, NonlocalPoint,
};
pub use data::{ElementBlock, GlobalData, names};
pub use dynamics::{
    Dynamics, DynamicsMethod, DynamicsOptions, DynamicsState, DynamicsStats, LoadHistory, Newmark,
};
pub use error::{Error, Result};
pub use field::{Field, FieldId, FieldSpec, Location};
pub use interface::{CpuInterfaceLaw, InterfaceLaw, InterfacePoint};
pub use kernel::{CpuElementKernel, ElementKernel, ElementOutput, Stage};
pub use kinematics::{
    CpuKinematics, KinematicPoint, KinematicTerms, Kinematics, SmallStrain, StrainMeasure,
    TotalLagrangian, UpdatedLagrangian,
};
pub use memory::{MemSpace, MemoryReport};
pub use model::{Analysis, Model, StepProcedure};
pub use plugin::{Plugin, PluginManager};
pub use sparsity::{CsrMatrix, CsrPattern};
