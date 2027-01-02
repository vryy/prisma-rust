//! Format-neutral description of an analysis: mesh, sets, materials, sections,
//! constraints, initial stress and one load step.
//!
//! Input readers such as [`crate::io::abaqus`] fill a [`Model`];
//! [`Model::build`] turns it into [`GlobalData`] and the plugins that run it.
//! All references between entities are 0-based indices into the model's arrays;
//! the numbers used in the input file are kept as labels.

use crate::constitutive::ConstitutiveLaw;
use crate::data::{GlobalData, names};
use crate::dynamics::LoadHistory;
use crate::elements::shell::reissner_mindlin::nodal_areas;
use crate::elements::{
    Integration, KirchhoffLove, KirchhoffLovePlugin, Shape, Shell, ShellPlugin, Solid, SolidPlugin,
    StressState,
};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kinematics::UpdatedLagrangian;
use crate::materials::{
    FiniteHardeningSoil, FiniteMohrCoulomb, FlowStress, Gtn, GtnParameters, HardeningSoil,
    HardeningSoilParameters, IsotropicHardening, JohnsonCook, JohnsonCookParameters, LinearElastic,
    MetalPlasticity, MohrCoulomb, MohrCoulombParameters, NeoHookean, StVenantKirchhoff, Umat,
    UserLibrary, UserMaterial,
};
use crate::nurbs::{NurbsMesh, NurbsPart};
use crate::plugin::{Plugin, PluginManager};
use crate::plugins::VonMisesPlugin;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

/// Element formulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementType {
    /// [`Hex8`](crate::elements::Hex8), 2x2x2 Gauss points.
    Hex8,
    /// [`Hex8::reduced`](crate::elements::Hex8::reduced), one point and hourglass control.
    Hex8Reduced,
    /// [`Solid`]. Not every shape allows every integration, and 3-D shapes only
    /// the default stress state.
    Solid {
        shape: Shape,
        integration: Integration,
        state: StressState,
    },
    /// The Reissner-Mindlin shell [`Shell`], four nodes with displacement and rotation.
    Shell,
    /// The Kirchhoff-Love shell [`KirchhoffLove`] on NURBS of this degree, for the elements
    /// of a [`NurbsSurface`].
    KirchhoffLove { degree: usize },
}

impl ElementType {
    /// [`Solid`] with full integration, in plane strain if it is 2-D.
    pub fn solid(shape: Shape) -> Self {
        Self::Solid {
            shape,
            integration: Integration::Full,
            state: StressState::PlaneStrain,
        }
    }
    /// The same with another integration; [`Hex8`](Self::Hex8) is left as it is.
    pub fn with_integration(mut self, new: Integration) -> Self {
        if let Self::Solid { integration, .. } = &mut self {
            *integration = new;
        }
        self
    }
    /// The same shape and stress state with the average volume change at all points, B-bar or
    /// F-bar: [`Solid::mean_dilatation`]. Also for [`Hex8`](Self::Hex8), which becomes a
    /// [`Solid`](Self::Solid). Shells are left as they are.
    pub fn mean_dilatation(self) -> Self {
        match self {
            Self::Hex8 | Self::Hex8Reduced => Self::solid(Shape::H8),
            Self::Solid { .. } | Self::Shell | Self::KirchhoffLove { .. } => self,
        }
        .with_integration(Integration::MeanDilatation)
    }
    /// The same in another stress state; [`Hex8`](Self::Hex8) is left as it is.
    pub fn with_stress_state(mut self, new: StressState) -> Self {
        if let Self::Solid { state, .. } = &mut self {
            *state = new;
        }
        self
    }
    pub fn is_axisymmetric(self) -> bool {
        matches!(
            self,
            Self::Solid {
                state: StressState::Axisymmetric,
                ..
            }
        )
    }
    /// [`Solid::modified`]
    fn is_modified(self) -> bool {
        matches!(
            self,
            Self::Solid {
                integration: Integration::Modified,
                ..
            }
        )
    }
    pub fn is_shell(self) -> bool {
        matches!(self, Self::Shell | Self::KirchhoffLove { .. })
    }
    /// `None` for shells.
    pub fn shape(self) -> Option<Shape> {
        match self {
            Self::Hex8 | Self::Hex8Reduced => Some(Shape::H8),
            Self::Solid { shape, .. } => Some(shape),
            Self::Shell | Self::KirchhoffLove { .. } => None,
        }
    }
    /// Spatial dimension, 2 or 3.
    pub fn dim(self) -> usize {
        match self {
            Self::Solid { shape, .. } => shape.dim(),
            _ => 3,
        }
    }
    /// Degrees of freedom of each node: displacements, and rotations of [`Self::Shell`].
    pub fn dofs_per_node(self) -> usize {
        match self {
            Self::Shell => 6,
            _ => self.dim(),
        }
    }
    pub fn num_nodes(self) -> usize {
        match self {
            Self::Hex8 | Self::Hex8Reduced => 8,
            Self::Solid { shape, .. } => shape.num_nodes(),
            Self::Shell => 4,
            Self::KirchhoffLove { degree } => (degree + 1) * (degree + 1),
        }
    }
    /// `integral(N_a) dV` (area in plane strain and stress, and of the middle surface of
    /// shells); `None` if the element is inverted. Not for [`Self::KirchhoffLove`].
    fn nodal_volumes(self, x: &[[f64; 3]]) -> Option<Vec<f64>> {
        match self {
            Self::Hex8 | Self::Hex8Reduced => Shape::H8.nodal_volumes(x, false),
            Self::Solid { shape, .. } if self.is_modified() => {
                shape.composite_volumes(x, self.is_axisymmetric())
            }
            Self::Solid { shape, .. } => shape.nodal_volumes(x, self.is_axisymmetric()),
            Self::Shell => Some(nodal_areas(x).to_vec()).filter(|a| a.iter().all(|a| *a > 0.0)),
            Self::KirchhoffLove { .. } => None,
        }
    }
    fn lumped_mass_weights(self, x: &[[f64; 3]]) -> Option<Vec<f64>> {
        match self {
            Self::Hex8 | Self::Hex8Reduced => Shape::H8.lumped_mass_weights(x, false),
            Self::Solid { .. } if self.is_modified() => self.nodal_volumes(x),
            Self::Solid { shape, .. } => shape.lumped_mass_weights(x, self.is_axisymmetric()),
            Self::Shell | Self::KirchhoffLove { .. } => None,
        }
    }
}

/// Isotropic material model, by its small-strain constants or parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Law {
    /// [`LinearElastic`], or [`StVenantKirchhoff`] in finite strain.
    Elastic { young: f64, poisson: f64 },
    /// [`NeoHookean`], finite strain only.
    NeoHooke { young: f64, poisson: f64 },
    /// [`HardeningSoil`], or [`FiniteHardeningSoil`] with `nlgeom`. `ocr` is the largest pressure so far over the
    /// initial one; it needs an [`InitialStress`].
    HardeningSoil {
        soil: HardeningSoilParameters,
        ocr: f64,
    },
}

/// Plasticity on top of [`Law::Elastic`]: von Mises ([`MetalPlasticity`]) or Mohr-Coulomb.
#[derive(Clone, Debug, PartialEq)]
pub enum Plasticity {
    /// `(yield stress, plastic strain)`, as for
    /// [`IsotropicHardening::set_curve`]; constant beyond the last point.
    Mises(Vec<(f64, f64)>),
    JohnsonCook(JohnsonCookParameters),
    /// [`MohrCoulomb`], or [`FiniteMohrCoulomb`] in finite strain.
    MohrCoulomb(MohrCoulombParameters),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Material {
    pub law: Option<Law>,
    pub plasticity: Option<Plasticity>,
    /// Voids in the material: [`Gtn`] with the curve of [`Plasticity::Mises`], which it needs.
    pub voids: Option<GtnParameters>,
    /// A user subroutine in place of `law`: [`Umat`], with [`Model::user_library`].
    pub user: Option<UserMaterial>,
    pub density: Option<f64>,
}

/// Assigns a material to an element set.
#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    pub elem_set: String,
    pub material: String,
    /// Used in plane strain, in plane stress and for shells.
    pub thickness: f64,
}

/// Surface of [`ElementType::KirchhoffLove`] elements, see [`Model::add_nurbs_surface`].
#[derive(Clone, Debug, PartialEq)]
pub struct NurbsSurface {
    pub degree: usize,
    /// Control points in both directions.
    pub size: [usize; 2],
    /// The control points, first direction fastest.
    pub nodes: Vec<u32>,
    /// Its first element. The others follow, first direction fastest.
    pub first_element: u32,
}

impl NurbsSurface {
    /// Number of elements, whose knots are at equal distances.
    pub fn num_elements(&self) -> usize {
        (self.size.iter().map(|s| s - self.degree)).product()
    }
    fn mesh(&self, model: &Model) -> Result<NurbsMesh> {
        let coords = self.nodes.iter().flat_map(|&n| model.coords[n as usize]);
        let weight = |n: &u32| model.nurbs_weights.get(n).copied().unwrap_or(1.0);
        let weights = self.nodes.iter().map(weight).collect();
        NurbsMesh::new(self.degree, self.size, coords.collect(), weights)
    }
}

/// Time incrementation of a static or dynamic step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Increments {
    pub initial: f64,
    pub period: f64,
    pub min: f64,
    pub max: f64,
}

impl Increments {
    /// Number of equal increments of (about) the `initial` size.
    pub fn count(&self) -> usize {
        // 1 / 0.1 must not become 11 increments
        (self.period / self.initial - 1e-9).ceil() as usize
    }
}

/// Procedure selected inside an Abaqus-style step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepProcedure {
    #[default]
    Static,
    DynamicImplicit,
    DynamicExplicit,
}

/// Uniform acceleration acting on some elements.
#[derive(Clone, Debug, PartialEq)]
pub struct Gravity {
    pub elements: Vec<u32>,
    pub acceleration: [f64; 3],
}

/// How a prescribed displacement follows the time in the step: a factor on its value.
#[derive(Clone, Debug, PartialEq)]
pub enum Amplitude {
    /// `(time, factor)` with increasing times; linear in between, constant outside.
    Tabular(Vec<(f64, f64)>),
    /// `constant + sum(a cos(n w (t - start)) + b sin(n w (t - start)))` with `(a, b)` from
    /// `terms` for `n = 1, 2, ...`, and `constant` before `start`.
    Periodic {
        /// `w`, radians per unit of time.
        frequency: f64,
        start: f64,
        constant: f64,
        terms: Vec<(f64, f64)>,
    },
}

impl Amplitude {
    /// The factor at a time of the step.
    pub fn at(&self, t: f64) -> f64 {
        match self {
            Self::Tabular(points) => {
                let i = points.partition_point(|p| p.0 <= t);
                match (i.checked_sub(1).map(|i| points[i]), points.get(i)) {
                    (Some((t0, a0)), Some((t1, a1))) => a0 + (a1 - a0) * (t - t0) / (t1 - t0),
                    (Some((_, a)), None) | (None, Some(&(_, a))) => a,
                    (None, None) => 1.0,
                }
            }
            Self::Periodic {
                constant, start, ..
            } if t < *start => *constant,
            Self::Periodic {
                frequency,
                start,
                constant,
                terms,
            } => {
                let angle = |n: usize| (n + 1) as f64 * frequency * (t - start);
                let term = |(n, (a, b)): (usize, &(f64, f64))| {
                    let (sin, cos) = angle(n).sin_cos();
                    a * cos + b * sin
                };
                constant + terms.iter().enumerate().map(term).sum::<f64>()
            }
        }
    }
}

/// A static or dynamic analysis step.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub name: String,
    pub procedure: StepProcedure,
    /// Keep the time increment fixed, as with `*STATIC, DIRECT`.
    pub fixed_increments: bool,
    /// Finite strain and rotation.
    pub nlgeom: bool,
    pub increments: Increments,
    /// How the loads of a dynamic step act over time. `None` is [`LoadHistory::Ramp`] with a
    /// warning, because Abaqus applies them at once.
    pub load_history: Option<LoadHistory>,
    /// `(node, component, force)`, at most one entry per node and component.
    pub point_loads: Vec<(u32, usize, f64)>,
    pub gravity: Vec<Gravity>,
}

/// What holds the [`InitialStress`]: loads and constraints that act in full before the
/// [`Step`] begins. During the step they change linearly to those of the step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Geostatic {
    /// As in [`Step`].
    pub point_loads: Vec<(u32, usize, f64)>,
    pub gravity: Vec<Gravity>,
    /// `(node, component)` held in place.
    pub fixed: Vec<(u32, usize)>,
}

/// A stress, tension positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StressField {
    /// In the order xx, yy, zz, xy, yz, xz.
    Uniform([f64; 6]),
    /// The vertical stress varies linearly with the height, which is the last coordinate of
    /// the model (y in 2-D, z in 3-D).
    Layered {
        /// `(vertical stress, height)` at two heights.
        vertical: [(f64, f64); 2],
        /// Horizontal over vertical stress: along x, and along y in 3-D or z in 2-D.
        lateral: [f64; 2],
    },
}

impl StressField {
    /// Stress at a position, in the order xx, yy, zz, xy, yz, xz.
    pub fn at(&self, x: [f64; 3], dim: usize) -> [f64; 6] {
        match *self {
            Self::Uniform(s) => s,
            Self::Layered { vertical, lateral } => {
                let [(s1, h1), (s2, h2)] = vertical;
                let v = match h1 == h2 {
                    true => s1,
                    false => s1 + (s2 - s1) * (x[dim - 1] - h1) / (h2 - h1),
                };
                let [k1, k2] = lateral.map(|k| k * v);
                match dim {
                    3 => [k1, k2, v, 0.0, 0.0, 0.0],
                    _ => [k1, v, k2, 0.0, 0.0, 0.0],
                }
            }
        }
    }
}

/// Stress of some elements at the start. Only [`Law::HardeningSoil`] and user materials
/// support it.
#[derive(Clone, Debug, PartialEq)]
pub struct InitialStress {
    pub elements: Vec<u32>,
    pub stress: StressField,
}

/// A single nodal output component, indexed by zero-based local degree of freedom.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum NodeComponent {
    Displacement(usize),
    Reaction(usize),
}

impl NodeComponent {
    pub fn dof(self) -> usize {
        match self {
            Self::Displacement(i) | Self::Reaction(i) => i,
        }
    }

    /// Abaqus variable group, including shell rotations and moments.
    pub fn group(self) -> &'static str {
        match self {
            Self::Displacement(i) if i < 3 => "U",
            Self::Displacement(_) => "UR",
            Self::Reaction(i) if i < 3 => "RF",
            Self::Reaction(_) => "RM",
        }
    }
}

impl std::fmt::Display for NodeComponent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}", self.group(), self.dof() % 3 + 1)
    }
}

/// An analysis as described by an input file.
#[derive(Clone, Debug, Default)]
pub struct Model {
    pub title: String,
    pub coords: Vec<[f64; 3]>,
    pub node_labels: Vec<u32>,
    /// Connectivity (node indices), in the node order of [`Shape`].
    /// All elements must have the same dimension; in 2-D, z must be zero.
    /// Axisymmetric elements revolve about y and cannot be mixed with others.
    pub elements: Vec<Vec<u32>>,
    pub elem_types: Vec<ElementType>,
    pub elem_labels: Vec<u32>,
    /// Sorted node indices.
    pub node_sets: BTreeMap<String, Vec<u32>>,
    /// Node sets whose total reaction force is requested by `*NODE PRINT, TOTALS=YES`.
    pub reaction_force_sets: Vec<String>,
    /// Individual nodal results requested by node set.
    pub node_output: BTreeMap<String, Vec<NodeComponent>>,
    /// Solid integration-point output, keyed by element set.
    pub point_output: BTreeMap<String, Vec<String>>,
    /// Sorted element indices.
    pub elem_sets: BTreeMap<String, Vec<u32>>,
    pub materials: BTreeMap<String, Material>,
    /// The subroutine of all materials with [`Material::user`]. It is not part of an input file.
    pub user_library: Option<Arc<UserLibrary>>,
    pub sections: Vec<Section>,
    /// Gauss points through the thickness of all shells, see [`Shell::thickness_points`];
    /// `None` for the default of the element.
    pub shell_points: Option<usize>,
    /// Normal of [`ElementType::Shell`] elements at a node, of any length and sign, instead of
    /// the average of the elements there.
    pub normals: BTreeMap<u32, [f64; 3]>,
    pub nurbs: Vec<NurbsSurface>,
    /// Weights of control points other than 1.
    pub nurbs_weights: BTreeMap<u32, f64>,
    /// `(node, component)` that moves like another `(node, component)`. The first may appear
    /// only once as such. If one of them is constrained, so is the other.
    pub ties: Vec<((u32, usize), (u32, usize))>,
    /// `(node, component, value)`, at most one entry per node and component. Components 3 to 5
    /// are the rotations of [`ElementType::Shell`].
    pub constraints: Vec<(u32, usize, f64)>,
    pub amplitudes: BTreeMap<String, Amplitude>,
    /// Amplitude of entries of `constraints`, by node and component. Without one a displacement
    /// grows linearly over the step. Static steps only.
    pub constraint_amplitudes: BTreeMap<(u32, usize), String>,
    /// A later entry replaces an earlier one for the same element.
    pub initial_stress: Vec<InitialStress>,
    pub geostatic: Option<Geostatic>,
    pub step: Option<Step>,
    /// Things the reader accepted but that behave differently from the
    /// program the file was written for. Show them to the user.
    pub warnings: Vec<String>,
}

/// A [`Model`] ready to assemble.
pub struct Analysis {
    /// Solid formulations used to locate and interpret requested point results by kernel.
    pub point_solids: BTreeMap<String, Solid>,
    /// One block per section and element type, material fields set, and the full load of the
    /// step in `external_force`.
    pub data: GlobalData,
    pub plugins: PluginManager,
    /// Prescribed `(dof, displacement)` at the end of the step, for
    /// [`solver::apply_dirichlet`](crate::solver::apply_dirichlet).
    pub prescribed: Vec<(usize, f64)>,
    /// Those of them that do not grow linearly over the step: by dof, a displacement and the
    /// factor on it.
    pub amplitudes: BTreeMap<usize, (f64, Amplitude)>,
    /// `(slave, master)` dofs from [`Model::ties`], for
    /// [`Statics::ties`](crate::statics::Statics::ties).
    pub ties: Vec<(usize, usize)>,
    /// The surfaces of Kirchhoff-Love shells, for
    /// [`io::write_vtk_nurbs`](crate::io::write_vtk_nurbs).
    pub surfaces: Vec<NurbsPart>,
    /// What acts before the step, from [`Model::geostatic`].
    pub geostatic: Option<Preload>,
    /// Node in `data` of each model node; `None` if no element uses it.
    pub node_map: Vec<Option<u32>>,
    /// Element in `data` of each model element.
    pub elem_map: Vec<u32>,
    /// Diagonal, HRZ-lumped mass in global degree-of-freedom order.
    /// Zero when a material has no density; dynamics requires positive mass.
    pub mass: Vec<f64>,
    pub warnings: Vec<String>,
}

/// Loads and constraints before the step, in terms of [`Analysis::data`]. They should be in
/// equilibrium with the initial stress; the step then starts from there.
#[derive(Clone, Debug, PartialEq)]
pub struct Preload {
    /// In place of the field `external_force`.
    pub external_force: Vec<f64>,
    /// Dofs held in place.
    pub fixed: Vec<usize>,
}

fn err<T>(m: String) -> Result<T> {
    Err(Error::Mesh(m))
}

/// Makes an element with a law for small strain, or with one for the updated Lagrangian
/// formulation.
trait Build {
    type Element;
    fn small(&self, law: impl ConstitutiveLaw + 'static) -> Result<Self::Element>;
    fn finite(&self, law: impl ConstitutiveLaw + 'static) -> Result<Self::Element>;
}

impl Build for Shape {
    type Element = Solid;
    fn small(&self, law: impl ConstitutiveLaw + 'static) -> Result<Solid> {
        Ok(Solid::new(*self, law))
    }
    fn finite(&self, law: impl ConstitutiveLaw + 'static) -> Result<Solid> {
        Solid::with_kinematics(*self, UpdatedLagrangian, law)
    }
}

/// Reissner-Mindlin shells, with the points through the thickness.
struct ShellWith(Option<usize>);

impl Build for ShellWith {
    type Element = Shell;
    fn small(&self, law: impl ConstitutiveLaw + 'static) -> Result<Shell> {
        let shell = Shell::new(law);
        match self.0 {
            None => Ok(shell),
            Some(n) => shell.thickness_points(n),
        }
    }
    fn finite(&self, law: impl ConstitutiveLaw + 'static) -> Result<Shell> {
        let shell = Shell::finite_strain(law)?.updated_lagrangian();
        match self.0 {
            None => Ok(shell),
            Some(n) => shell.thickness_points(n),
        }
    }
}

/// Kirchhoff-Love shells, with the degree and the points through the thickness.
struct KirchhoffLoveWith(usize, Option<usize>);

impl Build for KirchhoffLoveWith {
    type Element = KirchhoffLove;
    fn small(&self, law: impl ConstitutiveLaw + 'static) -> Result<KirchhoffLove> {
        self.with_points(KirchhoffLove::with_law(self.0, law)?)
    }
    fn finite(&self, law: impl ConstitutiveLaw + 'static) -> Result<KirchhoffLove> {
        self.with_points(KirchhoffLove::finite_strain(self.0, law)?.updated_lagrangian())
    }
}
impl KirchhoffLoveWith {
    fn with_points(&self, shell: KirchhoffLove) -> Result<KirchhoffLove> {
        match self.1 {
            None => Ok(shell),
            Some(n) => shell.thickness_points(n),
        }
    }
}

/// The element for a material and formulation. Neo-Hooke is always finite
/// strain. `points` is the length of the hardening curves.
fn element<B: Build>(
    build: B,
    law: Law,
    plasticity: Option<&Plasticity>,
    voids: bool,
    nlgeom: bool,
    points: usize,
) -> Result<B::Element> {
    fn plastic<B: Build>(
        build: B,
        flow: impl FlowStress + 'static,
        nlgeom: bool,
    ) -> Result<B::Element> {
        match nlgeom {
            false => build.small(MetalPlasticity::small_strain(flow)),
            true => build.finite(MetalPlasticity::finite_strain(flow)),
        }
    }
    if voids {
        let matrix = IsotropicHardening::table(points);
        return match nlgeom {
            false => build.small(Gtn::small_strain(matrix)),
            true => build.finite(Gtn::finite_strain(matrix)),
        };
    }
    match (law, plasticity, nlgeom) {
        (_, Some(Plasticity::Mises(_)), _) => {
            plastic(build, IsotropicHardening::table(points), nlgeom)
        }
        (_, Some(Plasticity::JohnsonCook(_)), _) => plastic(build, JohnsonCook, nlgeom),
        (_, Some(Plasticity::MohrCoulomb(_)), false) => build.small(MohrCoulomb),
        (_, Some(Plasticity::MohrCoulomb(_)), true) => build.finite(FiniteMohrCoulomb),
        (Law::Elastic { .. }, None, false) => build.small(LinearElastic),
        (Law::Elastic { .. }, None, true) => build.finite(StVenantKirchhoff::Spatial),
        (Law::HardeningSoil { .. }, None, false) => build.small(HardeningSoil),
        (Law::HardeningSoil { .. }, None, true) => build.finite(FiniteHardeningSoil),
        (Law::NeoHooke { .. }, None, _) => build.finite(NeoHookean::Spatial),
    }
}

/// The element with the integration and stress state of its type.
fn finish_element(element: Solid, ty: ElementType) -> Result<Solid> {
    match ty {
        ElementType::Hex8 => Ok(element),
        ElementType::Hex8Reduced => element.reduced(),
        ElementType::Solid {
            integration, state, ..
        } => (element.with_integration(integration)?).with_stress_state(state),
        ElementType::Shell | ElementType::KirchhoffLove { .. } => unreachable!("not a solid"),
    }
}

/// Add an element, unless it is there already, and return the kernels it needs.
fn add_element(plugins: &mut PluginManager, plugin: impl Plugin + 'static) -> Result<Vec<String>> {
    let name = plugin.name().to_string();
    if plugins.kernel(&name).is_err() {
        plugins.add(plugin)?;
    }
    let mut kernels = plugins.kernel(&name)?.required_kernels();
    kernels.insert(0, name);
    Ok(kernels)
}

impl Model {
    /// Add a surface of Kirchhoff-Love elements: `nodes` are the `size[0] x size[1]` control
    /// points, first direction fastest. The knots are uniform, with `degree + 1` equal ones at
    /// both ends. The elements get the labels from `first_label` on.
    pub fn add_nurbs_surface(
        &mut self,
        degree: usize,
        size: [usize; 2],
        nodes: Vec<u32>,
        first_label: u32,
    ) -> Result<()> {
        let surface = NurbsSurface {
            degree,
            size,
            nodes,
            first_element: self.elements.len() as u32,
        };
        for c in surface.mesh(self)?.conn.chunks((degree + 1).pow(2)) {
            let label = first_label + self.elements.len() as u32 - surface.first_element;
            let nodes = c.iter().map(|&i| surface.nodes[i as usize]).collect();
            self.elements.push(nodes);
            self.elem_types.push(ElementType::KirchhoffLove { degree });
            self.elem_labels.push(label);
        }
        self.nurbs.push(surface);
        Ok(())
    }

    /// Whether `K` is unsymmetric, so that conjugate gradients cannot be used. See
    /// [`solve_ilu_gmres`](crate::statics::solve_ilu_gmres).
    pub fn is_unsymmetric(&self) -> bool {
        (self.sections.iter())
            .filter_map(|s| self.materials.get(&s.material))
            .any(|m| {
                m.voids.is_some()
                    || m.user.as_ref().is_some_and(|u| u.unsymmetric)
                    || matches!(m.law, Some(Law::HardeningSoil { .. }))
                    || matches!(m.plasticity, Some(Plasticity::MohrCoulomb(_)))
            })
    }

    /// Create the global data, plugins and boundary conditions.
    ///
    /// * Elements are grouped by section and element type, so their order may change
    ///   ([`Analysis::elem_map`]).
    /// * Nodes that no element uses (reference points, construction nodes) are
    ///   left out, as they would make `K` singular ([`Analysis::node_map`]).
    /// * Kernels are `h8_elastic` in small strain, `h8_ul_svk` or
    ///   `h8_ul_neo_hooke` with `nlgeom`, and `h8r_...` for reduced
    ///   integration; `h20_...`, `h20r_...`, `q4i_ps_...` etc. for the other
    ///   elements, see [`solid`](crate::elements::solid). With plasticity they end
    ///   in `_mises`, `_gtn`, `_johnson_cook` or `_mohr_coulomb`, on hardening soil in
    ///   `_hardening_soil`, and come with their `_commit` kernel; the
    ///   caller must run [`COMMIT_STATE`](crate::COMMIT_STATE) between increments.
    ///   `time_increment` is that of [`Increments::count`] increments. `stress` is the Cauchy stress in all of them, and
    ///   `von_mises` runs in the post-processing stage.
    /// * Shells have `shell4_...` or `kl<p>_...` kernels, a node of the former six dofs, and
    ///   the fields `stress_top` and `stress_bottom` instead of `stress` and `von_mises`.
    /// * Gravity becomes consistent nodal forces in `external_force`. It is a
    ///   dead load on the reference mass, so this is exact for finite strain.
    /// * The initial stress is in the history of the elements. The loads that hold it are in
    ///   [`Analysis::geostatic`]; apply them first.
    pub fn build(&self) -> Result<Analysis> {
        let nlgeom = self.step.as_ref().is_some_and(|s| s.nlgeom);
        let dim = self.elem_types.first().map_or(3, |t| t.dim());
        if self.elem_types.iter().any(|t| t.dim() != dim) {
            return err("2-D and 3-D elements cannot be used in the same model".into());
        }
        let axisymmetric = self.elem_types.first().is_some_and(|t| t.is_axisymmetric());
        if (self.elem_types.iter()).any(|t| t.is_axisymmetric() != axisymmetric) {
            return err("axisymmetric and plane elements cannot be used in the same model".into());
        }
        let shells = self.elem_types.first().is_some_and(|t| t.is_shell());
        let ndof = self.elem_types.first().map_or(3, |t| t.dofs_per_node());
        if (self.elem_types.iter()).any(|t| t.is_shell() != shells || t.dofs_per_node() != ndof) {
            return err(
                "shells cannot be used in the same model with solids, nor shells with \
                 rotations together with NURBS shells"
                    .into(),
            );
        }
        if shells && self.shell_points.is_some_and(|n| !(2..=20).contains(&n)) {
            return err("shells need 2 to 20 points through the thickness".into());
        }
        if let Some(step) = &self.step
            && step.procedure == StepProcedure::Static
            && step.load_history == Some(LoadHistory::Step)
        {
            return err("AMPLITUDE=STEP is only for *DYNAMIC".into());
        }
        if !self.constraint_amplitudes.is_empty() {
            if self.step.as_ref().map(|s| s.procedure) != Some(StepProcedure::Static) {
                return err("*BOUNDARY with AMPLITUDE is only supported in a *STATIC step".into());
            }
            if !self.ties.is_empty() {
                return err("*BOUNDARY with AMPLITUDE cannot be combined with *EQUATION".into());
            }
        }
        let mut warnings = self.warnings.clone();
        if let Some(step) = &self.step
            && step.procedure != StepProcedure::Static
        {
            if shells {
                return err("*DYNAMIC is not supported for shells".into());
            }
            if !self.ties.is_empty() {
                return err("*DYNAMIC is not supported together with *EQUATION".into());
            }
            let moved = self.constraints.iter().any(|c| c.2 != 0.0);
            if moved && step.load_history == Some(LoadHistory::Step) {
                return err("AMPLITUDE=STEP: a prescribed displacement cannot act at once".into());
            }
            let loaded = moved || !step.point_loads.is_empty() || !step.gravity.is_empty();
            if loaded && step.load_history.is_none() {
                warnings.push(
                    "*DYNAMIC: loads and prescribed displacements grow linearly from zero over \
                     the step. Abaqus applies them at once by default, and like this only with \
                     AMPLITUDE=RAMP on *STEP"
                        .into(),
                );
            }
        }

        // nodes
        let mut used = vec![false; self.coords.len()];
        self.elements
            .iter()
            .flatten()
            .for_each(|&n| used[n as usize] = true);
        let mut count = 0;
        let node_map: Vec<Option<u32>> = used
            .iter()
            .map(|&u| {
                u.then(|| {
                    count += 1;
                    count - 1
                })
            })
            .collect();
        let unused = used.len() - count as usize;
        if unused > 0 {
            warnings.push(format!(
                "{unused} node(s) belong to no element and are left out"
            ));
        }
        if dim == 2
            && let Some(n) = (0..used.len()).find(|&n| used[n] && self.coords[n][2] != 0.0)
        {
            return err(format!(
                "node {} of a 2-D element is not in the plane z = 0",
                self.node_labels[n]
            ));
        }
        if axisymmetric {
            if let Some(n) = (0..used.len()).find(|&n| used[n] && self.coords[n][0] < 0.0) {
                return err(format!(
                    "node {} of an axisymmetric element has a negative radius",
                    self.node_labels[n]
                ));
            }
            let free = |n: &usize| {
                let fixed = |c: &(u32, usize, f64)| (c.0 as usize, c.1) == (*n, 0);
                used[*n] && self.coords[*n][0] == 0.0 && !self.constraints.iter().any(fixed)
            };
            if let Some(n) = (0..used.len()).find(free) {
                warnings.push(format!(
                    "node {} is on the axis of revolution but free to move radially; constrain \
                     degree of freedom 1 there (XSYMM)",
                    self.node_labels[n]
                ));
            }
        }
        let coords = (self.coords.iter().zip(&used))
            .filter(|(_, u)| **u)
            .flat_map(|(x, _)| x[..dim].to_vec())
            .collect();
        let mut data = GlobalData::new(dim, ndof, coords)?;

        // one block per section and element type
        let mut plugins = PluginManager::new();
        if !shells {
            plugins.add(VonMisesPlugin)?;
        }
        let mut elem_map = vec![u32::MAX; self.elements.len()];
        let mut props = Vec::with_capacity(self.elements.len()); // E, nu, density, thickness
        let mut plastic = Vec::new(); // elements and their plasticity
        let mut porous = Vec::new(); // elements and their voids
        let mut soils = Vec::new(); // elements, their formulation and parameters
        let users = self.user_materials(nlgeom, shells)?;
        let mut point_solids = BTreeMap::new();
        let mut user_blocks = Vec::new(); // elements, their formulation and law
        let mut nurbs = Vec::new(); // elements with their Kirchhoff-Love formulation
        let points = (self.sections.iter())
            .filter_map(|s| match &self.materials.get(&s.material)?.plasticity {
                Some(Plasticity::Mises(curve)) => Some(curve.len()),
                _ => None,
            })
            .max()
            .unwrap_or(1)
            .max(1);
        for s in &self.sections {
            let name = &s.material;
            let Some(mat) = self.materials.get(name) else {
                return err(format!("material '{name}' is not defined"));
            };
            let umat = users.get(name);
            let law = match (mat.law, umat) {
                (Some(law), None) => law,
                // not used: the element has the user's law
                (None, Some(_)) => Law::Elastic {
                    young: 0.0,
                    poisson: 0.0,
                },
                _ => return err(format!("material '{name}' has no elastic behaviour")),
            };
            let (young, poisson) = match law {
                Law::Elastic { young, poisson } | Law::NeoHooke { young, poisson } => {
                    (young, poisson)
                }
                Law::HardeningSoil { soil, .. } => (soil.eur, soil.poisson_ur),
            };
            if matches!(law, Law::NeoHooke { .. }) && !nlgeom {
                return err(format!(
                    "material '{name}': the neo-Hookean material needs finite strain (NLGEOM)"
                ));
            }
            let plasticity = mat.plasticity.as_ref();
            if plasticity.is_some() && !matches!(law, Law::Elastic { .. }) {
                return err(format!(
                    "material '{name}': plasticity needs linear elasticity"
                ));
            }
            if let Some(Plasticity::MohrCoulomb(p)) = plasticity
                && p.cohesion.is_nan()
            {
                return err(format!(
                    "material '{name}': the cohesion is missing (*MOHR COULOMB HARDENING)"
                ));
            }
            if mat.voids.is_some() && !matches!(plasticity, Some(Plasticity::Mises(_))) {
                return err(format!(
                    "material '{name}': porous metal plasticity needs isotropic hardening (*PLASTIC)"
                ));
            }
            let Some(set) = self.elem_sets.get(&s.elem_set) else {
                return err(format!("element set '{}' is not defined", s.elem_set));
            };
            // in order of first appearance
            let mut types: Vec<ElementType> = Vec::new();
            for &e in set {
                let ty = self.elem_types[e as usize];
                if !types.contains(&ty) {
                    types.push(ty);
                }
            }
            if shells && matches!(law, Law::HardeningSoil { .. }) {
                return err(format!(
                    "material '{name}': hardening soil is not supported for shells"
                ));
            }
            if shells && (s.thickness.is_nan() || s.thickness <= 0.0) {
                return err(format!(
                    "the section of element set '{}' needs a thickness",
                    s.elem_set
                ));
            }
            for ty in types {
                if let (
                    Some(_),
                    ElementType::Solid {
                        state: StressState::PlaneStress,
                        ..
                    },
                ) = (umat, ty)
                {
                    return err(format!(
                        "material '{name}': a UMAT is not supported in plane stress"
                    ));
                }
                if shells && matches!(plasticity, Some(Plasticity::MohrCoulomb(_))) {
                    warnings.push(format!(
                        "material '{name}': Mohr-Coulomb plasticity in shells fails where the \
                         soil reaches its limit in tension"
                    ));
                }
                if let (
                    Some(Plasticity::MohrCoulomb(_)),
                    ElementType::Solid {
                        integration, state, ..
                    },
                ) = (plasticity, ty)
                    && (integration == Integration::Incompatible
                        || state == StressState::PlaneStress)
                {
                    warnings.push(format!(
                        "material '{name}': Mohr-Coulomb plasticity in plane stress or with \
                         incompatible modes fails where the soil reaches its limit in tension"
                    ));
                }
                if let (
                    Some(_),
                    ElementType::Solid {
                        integration, state, ..
                    },
                ) = (mat.voids, ty)
                    && (integration == Integration::Incompatible
                        || state == StressState::PlaneStress)
                {
                    warnings.push(format!(
                        "material '{name}': porous metal plasticity in plane stress or with \
                         incompatible modes fails beyond a few percent of strain"
                    ));
                }
                if let (
                    Law::HardeningSoil { ocr, .. },
                    ElementType::Solid {
                        shape,
                        integration,
                        state,
                    },
                ) = (law, ty)
                {
                    if integration == Integration::Incompatible || state == StressState::PlaneStress
                    {
                        return err(format!(
                            "material '{name}': hardening soil is not supported in plane stress or \
                             with incompatible modes"
                        ));
                    }
                    if (shape, integration) == (Shape::H20, Integration::Reduced) && ocr == 1.0 {
                        warnings.push(format!(
                            "material '{name}': C3D20R has modes without strain that normally \
                             consolidated hardening soil (OCR = 1) does not hold. If the linear \
                             solver fails, use C3D20 or C3D27R"
                        ));
                    }
                }
                let mut conn = Vec::new();
                for &e in set {
                    let e = e as usize;
                    if self.elem_types[e] != ty {
                        continue;
                    }
                    if elem_map[e] != u32::MAX {
                        return err(format!(
                            "element {} is in more than one section",
                            self.elem_labels[e]
                        ));
                    }
                    elem_map[e] = props.len() as u32;
                    props.push((young, poisson, mat.density, s.thickness));
                    let nodes = self.elements[e].iter();
                    conn.extend(nodes.map(|&n| node_map[n as usize].expect("node is used")));
                }
                let voids = mat.voids.is_some();
                let mut solid = None;
                let kernels = match (ty, ty.shape()) {
                    (_, Some(shape)) => {
                        let e = match umat {
                            Some(umat) if nlgeom => shape.finite(umat.clone())?,
                            Some(umat) => shape.small(umat.clone())?,
                            None => element(shape, law, plasticity, voids, nlgeom, points)?,
                        };
                        let mut e = finish_element(e, ty)?;
                        e.output_stress = !self.point_output.is_empty();
                        e.output_strain = self
                            .point_output
                            .values()
                            .flatten()
                            .any(|v| v == "ALL" || v.starts_with('E'));
                        solid = Some(e.clone());
                        let mut kernels = add_element(&mut plugins, SolidPlugin::from(e))?;
                        kernels.push("von_mises".into());
                        kernels
                    }
                    (ElementType::KirchhoffLove { degree }, _) => {
                        let build = KirchhoffLoveWith(degree, self.shell_points);
                        let e = element(build, law, plasticity, voids, nlgeom, points)?;
                        let first = props.len() - conn.len() / ty.num_nodes();
                        nurbs.push((first..props.len(), e.clone()));
                        add_element(&mut plugins, KirchhoffLovePlugin::from(e))?
                    }
                    _ => {
                        let build = ShellWith(self.shell_points);
                        let e = element(build, law, plasticity, voids, nlgeom, points)?;
                        add_element(&mut plugins, ShellPlugin::from(e))?
                    }
                };
                if let Some(e) = &solid
                    && e.output_stress
                {
                    point_solids
                        .entry(kernels[0].clone())
                        .or_insert_with(|| e.clone());
                }
                let kernels: Vec<&str> = kernels.iter().map(String::as_str).collect();
                let elems = data.add_block(&s.elem_set, ty.num_nodes(), &conn, &kernels)?;
                if let Some(umat) = umat {
                    let solid = solid.clone().expect("not supported for shells");
                    user_blocks.push((elems.clone(), solid, umat));
                }
                porous.extend(mat.voids.map(|v| (elems.clone(), v)));
                if let Law::HardeningSoil { soil, ocr } = law {
                    let solid = solid.expect("not supported for shells");
                    soils.push((elems.clone(), solid, soil, ocr, name));
                }
                plastic.extend(plasticity.map(|p| (elems, p)));
            }
        }
        if let Some(e) = elem_map.iter().position(|&e| e == u32::MAX) {
            return err(format!("element {} has no section", self.elem_labels[e]));
        }

        // material fields
        plugins.setup(&mut data)?;
        data.register_field(FieldSpec::element("density", 1))?;
        data.register_field(FieldSpec::element("youngs_modulus", 1))?;
        data.register_field(FieldSpec::element("poisson_ratio", 1))?;
        data.field_mut("youngs_modulus")?.data = props.iter().map(|p| p.0).collect();
        data.field_mut("poisson_ratio")?.data = props.iter().map(|p| p.1).collect();
        data.field_mut("density")?.data = props.iter().map(|p| p.2.unwrap_or(0.0)).collect();
        if shells || (dim == 2 && !axisymmetric) {
            data.register_field(FieldSpec::element("thickness", 1))?;
            data.field_mut("thickness")?.data = props.iter().map(|p| p.3).collect();
        }

        let surfaces = self.set_up_shells(&mut data, &nurbs, &node_map, &elem_map)?;

        for (elems, voids) in porous {
            voids.apply(&mut data, elems)?;
        }
        for (elems, plasticity) in plastic {
            match plasticity {
                Plasticity::Mises(curve) => {
                    IsotropicHardening::table(points).set_curve(&mut data, elems, curve)?
                }
                Plasticity::MohrCoulomb(p) => p.apply(&mut data, elems)?,
                Plasticity::JohnsonCook(p) => {
                    p.apply(&mut data, elems)?;
                    if let Some(s) = &self.step {
                        let dt = s.increments.period / s.increments.count() as f64;
                        data.field_mut("time_increment")?.fill(dt);
                    }
                }
            }
        }

        // initial stress, by element of `data`
        let mut initial: BTreeMap<usize, StressField> = BTreeMap::new();
        for s in &self.initial_stress {
            let to_data = s.elements.iter().map(|&e| elem_map[e as usize] as usize);
            initial.extend(to_data.map(|e| (e, s.stress)));
        }
        for (elems, element, soil, ocr, name) in soils {
            let in_material = |e: Error| Error::Mesh(format!("material '{name}': {e}"));
            soil.apply(&mut data, elems.clone()).map_err(in_material)?;
            for e in elems {
                match initial.remove(&e) {
                    Some(s) => soil
                        .set_initial_stress(&mut data, &element, e..e + 1, ocr, |x| s.at(x, dim))
                        .map_err(in_material)?,
                    None if soil.cohesion == 0.0 || ocr != 1.0 => {
                        return err(format!(
                            "material '{name}': hardening soil without cohesion or with OCR needs \
                             an initial stress (*INITIAL CONDITIONS, TYPE=STRESS)"
                        ));
                    }
                    None => {}
                }
            }
        }
        self.set_up_umats(&mut data, &user_blocks, &elem_map, &mut initial)?;
        if let Some((&e, _)) = initial.first_key_value() {
            let label = elem_map.iter().position(|&m| m as usize == e);
            return err(format!(
                "element {} has an initial stress, which only hardening soil and user materials \
                 support",
                self.elem_labels[label.expect("every element is mapped")]
            ));
        }
        if !self.initial_stress.is_empty() && self.geostatic.is_none() {
            return err(
                "an initial stress needs the loads that hold it, in a step with \
                 *GEOSTATIC before the one with *STATIC"
                    .into(),
            );
        }

        // loads
        let mut volumes = Vec::with_capacity(self.elements.len());
        let mut mass = vec![0.0; data.num_dofs()];
        for (e, nodes) in self.elements.iter().enumerate() {
            let in_data = elem_map[e] as usize;
            if let Some((_, shell)) = nurbs.iter().find(|(r, _)| r.contains(&in_data)) {
                volumes.push(shell.nodal_areas(&data, in_data));
                continue;
            }
            let x: Vec<[f64; 3]> = nodes.iter().map(|&n| self.coords[n as usize]).collect();
            match self.elem_types[e].nodal_volumes(&x) {
                Some(v) => {
                    let mapped_elem = elem_map[e] as usize;
                    if let (Some(rho), false) =
                        (props[mapped_elem].2, self.elem_types[e].is_shell())
                    {
                        if !(rho > 0.0 && rho.is_finite()) {
                            return err(format!(
                                "material density for element {} must be positive and finite",
                                self.elem_labels[e]
                            ));
                        }
                        let weights =
                            self.elem_types[e].lumped_mass_weights(&x).ok_or_else(|| {
                                Error::Mesh(format!(
                                    "element {} has invalid geometry for a mass matrix",
                                    self.elem_labels[e]
                                ))
                            })?;
                        let thickness = if dim == 2 && !axisymmetric {
                            props[mapped_elem].3
                        } else {
                            1.0
                        };
                        for (&n, weight) in nodes.iter().zip(weights) {
                            let node = node_map[n as usize].expect("node is used") as usize;
                            for c in 0..dim {
                                mass[data.dof(node, c)] += rho * weight * thickness;
                            }
                        }
                    }
                    volumes.push(v)
                }
                None => {
                    return err(format!(
                        "element {} is inverted or badly distorted; check its node order",
                        self.elem_labels[e]
                    ));
                }
            }
        }
        let num_dofs = data.num_dofs();
        let forces = |point_loads: &[(u32, usize, f64)], gravity: &[Gravity]| {
            let mut force = vec![0.0; num_dofs];
            for &(n, c, f) in point_loads {
                if c >= ndof {
                    return err(format!(
                        "node {} carries a load {}",
                        self.node_labels[n as usize],
                        match dim {
                            2 => "in z, but the model is 2-D",
                            _ => "on a degree of freedom that its elements do not have",
                        }
                    ));
                }
                let Some(m) = node_map[n as usize] else {
                    return err(format!(
                        "node {} carries a load but belongs to no element",
                        self.node_labels[n as usize]
                    ));
                };
                force[ndof * m as usize + c] += f;
            }
            for g in gravity {
                if g.acceleration[dim..].iter().any(|&a| a != 0.0) {
                    return err("gravity has a z component, but the model is 2-D".into());
                }
                if axisymmetric && g.acceleration[0] != 0.0 {
                    return err("gravity has a radial component, but the model is \
                         axisymmetric; it must act along the axis (2)"
                        .into());
                }
                for &e in &g.elements {
                    let e = e as usize;
                    let (_, _, density, thickness) = props[elem_map[e] as usize];
                    let Some(rho) = density else {
                        return err(format!(
                            "element {} has a gravity load but its material has no density",
                            self.elem_labels[e]
                        ));
                    };
                    for (n, v) in self.elements[e].iter().zip(&volumes[e]) {
                        let m = node_map[*n as usize].expect("node is used") as usize;
                        let v = match dim {
                            _ if shells => v * thickness,
                            2 if !axisymmetric => v * thickness,
                            _ => *v,
                        };
                        for c in 0..dim {
                            force[ndof * m + c] += rho * v * g.acceleration[c];
                        }
                    }
                }
            }
            Ok(force)
        };
        if let Some(step) = &self.step {
            let force = forces(&step.point_loads, &step.gravity)?;
            data.field_mut(names::EXTERNAL_FORCE)?.data = force;
        }
        let geostatic = match &self.geostatic {
            None => None,
            Some(g) => {
                let fixed: BTreeSet<usize> = (g.fixed.iter())
                    .filter(|&&(_, c)| c < ndof)
                    .filter_map(|&(n, c)| Some(data.dof(node_map[n as usize]? as usize, c)))
                    .collect();
                Some(Preload {
                    external_force: forces(&g.point_loads, &g.gravity)?,
                    fixed: fixed.into_iter().collect(),
                })
            }
        };

        let mut dropped = false;
        let mut prescribed: Vec<(usize, f64)> = (self.constraints.iter())
            .filter(|&&(_, c, v)| {
                dropped |= c >= ndof && v != 0.0;
                c < ndof
            })
            .filter_map(|&(n, c, v)| node_map[n as usize].map(|m| (data.dof(m as usize, c), v)))
            .collect();
        if dropped {
            return err(match dim {
                2 => "a displacement in z is prescribed, but the model is 2-D".into(),
                _ => "a rotation is prescribed, but the elements have none".to_string(),
            });
        }
        let ties = self.resolve_ties(&data, &node_map, &mut prescribed)?;
        let period = self.step.as_ref().map_or(1.0, |s| s.increments.period);
        let mut amplitudes = BTreeMap::new();
        for ((n, c), name) in &self.constraint_amplitudes {
            let Some(amplitude) = self.amplitudes.get(name) else {
                return err(format!("amplitude '{name}' is not defined"));
            };
            let Some(m) = node_map[*n as usize] else {
                continue;
            };
            let dof = data.dof(m as usize, *c);
            if let Some((_, v)) = prescribed.iter_mut().find(|p| p.0 == dof) {
                amplitudes.insert(dof, (*v, amplitude.clone()));
                *v *= amplitude.at(period);
            }
        }
        Ok(Analysis {
            point_solids,
            data,
            plugins,
            prescribed,
            amplitudes,
            ties,
            surfaces,
            geostatic,
            node_map,
            elem_map,
            mass,
            warnings,
        })
    }

    /// The law of each material with a user subroutine.
    fn user_materials(&self, nlgeom: bool, shells: bool) -> Result<BTreeMap<&String, Umat>> {
        let mut laws: BTreeMap<&String, Umat> = BTreeMap::new();
        for s in &self.sections {
            let Some((name, mat)) = self.materials.get_key_value(&s.material) else {
                continue; // reported later
            };
            let Some(user) = &mat.user else {
                continue;
            };
            let fail = |m: &str| err(format!("material '{name}': {m}"));
            if mat.law.is_some() || mat.plasticity.is_some() || mat.voids.is_some() {
                return fail("a user material cannot be combined with another material behaviour");
            }
            if shells {
                return fail("a UMAT is not supported for shells");
            }
            if (self.step.as_ref()).is_some_and(|s| s.procedure != StepProcedure::Static) {
                return fail("a UMAT is only supported in static steps");
            }
            let Some(library) = &self.user_library else {
                return fail(
                    "*USER MATERIAL needs a user subroutine; give its Fortran file with --umat",
                );
            };
            if laws.contains_key(name) {
                continue;
            }
            // kernels are named after the law
            let mut law = Umat::new(library.clone(), name, user.clone());
            if nlgeom {
                law = law.finite_strain();
            }
            if laws.values().any(|l| l.name() == law.name()) {
                law = law.with_suffix(laws.len());
            }
            laws.insert(name, law);
        }
        Ok(laws)
    }

    /// Time, initial stress, and what the subroutine is told about its elements.
    fn set_up_umats(
        &self,
        data: &mut GlobalData,
        blocks: &[(Range<usize>, Solid, &Umat)],
        elem_map: &[u32],
        initial: &mut BTreeMap<usize, StressField>,
    ) -> Result<()> {
        if blocks.is_empty() {
            return Ok(());
        }
        let increments = self.step.as_ref().map(|s| s.increments);
        let dt = increments.map_or(1.0, |i| i.period / i.count() as f64);
        data.field_mut("time_increment")?.fill(dt);
        let dim = data.dim;
        let mut labels = vec![0; elem_map.len()];
        for (&e, &label) in elem_map.iter().zip(&self.elem_labels) {
            labels[e as usize] = label;
        }
        for (elems, solid, umat) in blocks {
            umat.describe_elements(data, solid, elems.clone(), |e| labels[e]);
            for e in elems.clone() {
                if let Some(s) = initial.remove(&e) {
                    umat.set_initial_stress(data, solid, e, |x| s.at(x, dim))?;
                }
            }
        }
        Ok(())
    }

    /// Normals of Reissner-Mindlin shells, and shape functions of Kirchhoff-Love shells.
    fn set_up_shells(
        &self,
        data: &mut GlobalData,
        nurbs: &[(Range<usize>, KirchhoffLove)],
        node_map: &[Option<u32>],
        elem_map: &[u32],
    ) -> Result<Vec<NurbsPart>> {
        if self.elem_types.contains(&ElementType::Shell) {
            for (nodes, &e) in self.elements.iter().zip(elem_map) {
                let directors = data.field_mut("director")?.entity_mut(e as usize);
                for (n, d) in nodes.iter().zip(directors.chunks_mut(3)) {
                    let Some(normal) = self.normals.get(n) else {
                        continue;
                    };
                    let length = normal.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let cos = normal.iter().zip(&*d).map(|(a, b)| a * b).sum::<f64>() / length;
                    // also not a number; an angle above 60 degrees is hardly on purpose
                    if cos.is_nan() || cos.abs() < 0.5 {
                        return err(format!(
                            "the normal given for node {} is not normal to its elements",
                            self.node_labels[*n as usize]
                        ));
                    }
                    let f = length.copysign(cos);
                    d.iter_mut().zip(normal).for_each(|(d, n)| *d = n / f);
                }
            }
        }
        if nurbs.is_empty() {
            return Ok(Vec::new());
        }
        for (n, &w) in &self.nurbs_weights {
            if let Some(m) = node_map[*n as usize] {
                data.field_mut("nurbs_weight")?.data[m as usize] = w;
            }
        }
        let mut parts = Vec::new();
        let mut done = 0;
        for surface in &self.nurbs {
            let mesh = surface.mesh(self)?;
            let mut part = NurbsPart {
                nodes: (surface.nodes.iter())
                    .map(|&n| node_map[n as usize].expect("node is used"))
                    .collect(),
                elements: Vec::with_capacity(mesh.num_elements()),
                mesh,
            };
            for i in 0..part.mesh.num_elements() {
                let e = elem_map[surface.first_element as usize + i] as usize;
                let Some((_, shell)) = nurbs.iter().find(|(r, _)| r.contains(&e)) else {
                    return err("a NURBS surface has elements of another type".into());
                };
                shell.init_element(data, e, &part.mesh, i)?;
                part.elements.push(e as u32);
            }
            done += part.elements.len();
            parts.push(part);
        }
        match done == self.elements.len() {
            true => Ok(parts),
            false => err("every Kirchhoff-Love element must belong to one NURBS surface".into()),
        }
    }

    /// [`Model::ties`] as `(slave, master)` dofs. Dofs tied to prescribed ones become
    /// prescribed instead. Which dof of an equation comes first does not matter: the master is
    /// the one at the node with the most neighbours, where [`crate::solver::tie_dofs`] finds
    /// room for the sums.
    fn resolve_ties(
        &self,
        data: &GlobalData,
        node_map: &[Option<u32>],
        prescribed: &mut Vec<(usize, f64)>,
    ) -> Result<Vec<(usize, usize)>> {
        if self.ties.is_empty() {
            return Ok(Vec::new());
        }
        type Dof = (u32, usize);
        let label = |(n, c): Dof| {
            let node = self.node_labels[n as usize];
            format!("node {node}, degree of freedom {}", c + 1)
        };
        let dof = |(n, c): Dof| match node_map[n as usize] {
            Some(m) if c < data.ndof_per_node => Ok(data.dof(m as usize, c)),
            _ => err(format!("{} is tied but does not exist", label((n, c)))),
        };

        // groups of equal dofs, each known by its smallest member
        let mut group: BTreeMap<Dof, Dof> = BTreeMap::new();
        let mut slaves = BTreeSet::new();
        for &(slave, master) in &self.ties {
            dof(slave)?;
            dof(master)?;
            if slave == master || !slaves.insert(slave) {
                return err(format!("{} is tied twice or to itself", label(slave)));
            }
            let a = *group.entry(slave).or_insert(slave);
            let b = *group.entry(master).or_insert(master);
            for g in group.values_mut().filter(|g| **g == a || **g == b) {
                *g = a.min(b);
            }
        }
        let mut members: BTreeMap<Dof, Vec<Dof>> = BTreeMap::new();
        for (&d, &g) in &group {
            members.entry(g).or_default().push(d);
        }

        // nodes that share an element with a tied one, itself included
        let mut near: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        near.extend(group.keys().map(|&(n, _)| (n, BTreeSet::new())));
        for nodes in &self.elements {
            for n in nodes {
                if let Some(near) = near.get_mut(n) {
                    near.extend(nodes);
                }
            }
        }

        let mut values: BTreeMap<usize, f64> = prescribed.iter().copied().collect();
        let mut masters: BTreeMap<Dof, Dof> = BTreeMap::new();
        for dofs in members.values() {
            let mut value: Option<f64> = None;
            for &d in dofs {
                match (value, values.get(&dof(d)?).copied()) {
                    (Some(v), Some(w)) if v != w => {
                        return err(format!(
                            "tied degrees of freedom are prescribed with different values, {v} \
                             and {w}: {}",
                            label(d)
                        ));
                    }
                    (_, Some(w)) => value = Some(w),
                    _ => {}
                }
            }
            if let Some(v) = value {
                for &d in dofs {
                    values.insert(dof(d)?, v);
                }
                continue;
            }
            let master = *(dofs.iter().max_by_key(|d| near[&d.0].len())).expect("not empty");
            masters.extend(dofs.iter().map(|&d| (d, master)));
        }
        *prescribed = values.into_iter().collect();

        let mut ties = Vec::with_capacity(masters.len());
        for (&(n, c), &master) in masters.iter().filter(|(d, m)| d != m) {
            for &j in &near[&n] {
                for c1 in 0..data.ndof_per_node {
                    let other = masters.get(&(j, c1)).map_or(j, |m| m.0);
                    if !near[&master.0].contains(&other) {
                        return err(format!(
                            "{} cannot be tied to {}: only nodes next to each other can be, such \
                             as the first two rows of control points at an edge",
                            label((n, c)),
                            label(master)
                        ));
                    }
                }
            }
            ties.push((dof((n, c))?, dof(master)?));
        }
        Ok(ties)
    }
}
