//! Format-neutral description of an analysis: mesh, sets, materials, sections,
//! constraints, initial stress and one load step.
//!
//! Input readers such as [`crate::io::abaqus`] fill a [`Model`];
//! [`Model::build`] turns it into [`GlobalData`] and the plugins that run it.
//! All references between entities are 0-based indices into the model's arrays;
//! the numbers used in the input file are kept as labels.

use crate::data::{GlobalData, names};
use crate::elements::{Integration, Shape, Solid, SolidPlugin, StressState};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kinematics::UpdatedLagrangian;
use crate::materials::{
    FiniteHardeningSoil, FiniteMohrCoulomb, FlowStress, Gtn, GtnParameters, HardeningSoil,
    HardeningSoilParameters, IsotropicHardening, JohnsonCook, JohnsonCookParameters, LinearElastic,
    MetalPlasticity, MohrCoulomb, MohrCoulombParameters, NeoHookean, StVenantKirchhoff,
};
use crate::plugin::{Plugin, PluginManager};
use crate::plugins::VonMisesPlugin;
use std::collections::{BTreeMap, BTreeSet};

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
    /// [`Solid`](Self::Solid).
    pub fn mean_dilatation(self) -> Self {
        match self {
            Self::Hex8 | Self::Hex8Reduced => Self::solid(Shape::H8),
            Self::Solid { .. } => self,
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
    pub fn shape(self) -> Shape {
        match self {
            Self::Hex8 | Self::Hex8Reduced => Shape::H8,
            Self::Solid { shape, .. } => shape,
        }
    }
    /// Spatial dimension, 2 or 3.
    pub fn dim(self) -> usize {
        match self {
            Self::Hex8 | Self::Hex8Reduced => 3,
            Self::Solid { shape, .. } => shape.dim(),
        }
    }
    pub fn num_nodes(self) -> usize {
        match self {
            Self::Hex8 | Self::Hex8Reduced => 8,
            Self::Solid { shape, .. } => shape.num_nodes(),
        }
    }
    /// `integral(N_a) dV` (area in plane strain and stress); `None` if the element is inverted.
    fn nodal_volumes(self, x: &[[f64; 3]]) -> Option<Vec<f64>> {
        match self {
            Self::Hex8 | Self::Hex8Reduced => Shape::H8.nodal_volumes(x, false),
            Self::Solid { shape, .. } => shape.nodal_volumes(x, self.is_axisymmetric()),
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
    pub density: Option<f64>,
}

/// Assigns a material to an element set.
#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    pub elem_set: String,
    pub material: String,
    /// Used in plane strain and plane stress only.
    pub thickness: f64,
}

/// Time incrementation of a static step.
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

/// Uniform acceleration acting on some elements.
#[derive(Clone, Debug, PartialEq)]
pub struct Gravity {
    pub elements: Vec<u32>,
    pub acceleration: [f64; 3],
}

/// A static load step.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub name: String,
    /// Finite strain and rotation.
    pub nlgeom: bool,
    pub increments: Increments,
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

/// Stress of some elements at the start. Only [`Law::HardeningSoil`] supports it.
#[derive(Clone, Debug, PartialEq)]
pub struct InitialStress {
    pub elements: Vec<u32>,
    pub stress: StressField,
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
    /// Sorted element indices.
    pub elem_sets: BTreeMap<String, Vec<u32>>,
    pub materials: BTreeMap<String, Material>,
    pub sections: Vec<Section>,
    /// `(node, component, value)`, at most one entry per node and component.
    pub constraints: Vec<(u32, usize, f64)>,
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
    /// One block per section and element type, material fields set, and the full load of the
    /// step in `external_force`.
    pub data: GlobalData,
    pub plugins: PluginManager,
    /// Prescribed `(dof, displacement)`, for
    /// [`solver::apply_dirichlet`](crate::solver::apply_dirichlet).
    pub prescribed: Vec<(usize, f64)>,
    /// What acts before the step, from [`Model::geostatic`].
    pub geostatic: Option<Preload>,
    /// Node in `data` of each model node; `None` if no element uses it.
    pub node_map: Vec<Option<u32>>,
    /// Element in `data` of each model element.
    pub elem_map: Vec<u32>,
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

/// The element for a material and formulation. Neo-Hooke is always finite
/// strain. `points` is the length of the hardening curves.
fn solid(
    shape: Shape,
    law: Law,
    plasticity: Option<&Plasticity>,
    voids: bool,
    nlgeom: bool,
    points: usize,
) -> Result<Solid> {
    fn plastic(shape: Shape, flow: impl FlowStress + 'static, nlgeom: bool) -> Result<Solid> {
        match nlgeom {
            false => Ok(Solid::new(shape, MetalPlasticity::small_strain(flow))),
            true => {
                let law = MetalPlasticity::finite_strain(flow);
                Solid::with_kinematics(shape, UpdatedLagrangian, law)
            }
        }
    }
    if voids {
        let matrix = IsotropicHardening::table(points);
        return match nlgeom {
            false => Ok(Solid::new(shape, Gtn::small_strain(matrix))),
            true => Solid::with_kinematics(shape, UpdatedLagrangian, Gtn::finite_strain(matrix)),
        };
    }
    match (law, plasticity, nlgeom) {
        (_, Some(Plasticity::Mises(_)), _) => {
            plastic(shape, IsotropicHardening::table(points), nlgeom)
        }
        (_, Some(Plasticity::JohnsonCook(_)), _) => plastic(shape, JohnsonCook, nlgeom),
        (_, Some(Plasticity::MohrCoulomb(_)), false) => Ok(Solid::new(shape, MohrCoulomb)),
        (_, Some(Plasticity::MohrCoulomb(_)), true) => {
            Solid::with_kinematics(shape, UpdatedLagrangian, FiniteMohrCoulomb)
        }
        (Law::Elastic { .. }, None, false) => Ok(Solid::new(shape, LinearElastic)),
        (Law::Elastic { .. }, None, true) => {
            Solid::with_kinematics(shape, UpdatedLagrangian, StVenantKirchhoff::Spatial)
        }
        (Law::HardeningSoil { .. }, None, _) => match nlgeom {
            false => Ok(Solid::new(shape, HardeningSoil)),
            true => Solid::with_kinematics(shape, UpdatedLagrangian, FiniteHardeningSoil),
        },
        (Law::NeoHooke { .. }, None, _) => {
            Solid::with_kinematics(shape, UpdatedLagrangian, NeoHookean::Spatial)
        }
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
    }
}

/// Add an element, unless it is there already, and return the kernels it needs.
fn add_element(plugins: &mut PluginManager, element: Solid) -> Result<Vec<String>> {
    let plugin = SolidPlugin::from(element);
    let name = plugin.name().to_string();
    if plugins.kernel(&name).is_err() {
        plugins.add(plugin)?;
    }
    let mut kernels = plugins.kernel(&name)?.required_kernels();
    kernels.insert(0, name);
    Ok(kernels)
}

impl Model {
    /// Whether `K` is unsymmetric, so that conjugate gradients cannot be used. See
    /// [`solve_ilu_gmres`](crate::statics::solve_ilu_gmres).
    pub fn is_unsymmetric(&self) -> bool {
        (self.sections.iter())
            .filter_map(|s| self.materials.get(&s.material))
            .any(|m| {
                m.voids.is_some()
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
    /// * Kernels are `hex8_elastic` in small strain, `hex8_ul_svk` or
    ///   `hex8_ul_neo_hooke` with `nlgeom`, and `hex8r_...` for reduced
    ///   integration; `h20_...`, `h20r_...`, `q4i_ps_...` etc. for the other
    ///   elements, see [`solid`](crate::elements::solid). With plasticity they end
    ///   in `_mises`, `_gtn`, `_johnson_cook` or `_mohr_coulomb`, on hardening soil in
    ///   `_hardening_soil`, and come with their `_commit` kernel; the
    ///   caller must run [`COMMIT_STATE`](crate::COMMIT_STATE) between increments.
    ///   `time_increment` is that of [`Increments::count`] increments. `stress` is the Cauchy stress in all of them, and
    ///   `von_mises` runs in the post-processing stage.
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
        let mut warnings = self.warnings.clone();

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
        let mut data = GlobalData::new(dim, dim, coords)?;

        // one block per section and element type
        let mut plugins = PluginManager::new();
        plugins.add(VonMisesPlugin)?;
        let mut elem_map = vec![u32::MAX; self.elements.len()];
        let mut props = Vec::with_capacity(self.elements.len()); // E, nu, density, thickness
        let mut plastic = Vec::new(); // elements and their plasticity
        let mut porous = Vec::new(); // elements and their voids
        let mut soils = Vec::new(); // elements, their formulation and parameters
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
            let Some(law) = mat.law else {
                return err(format!("material '{name}' has no elastic behaviour"));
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
            for ty in types {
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
                let element = solid(
                    ty.shape(),
                    law,
                    plasticity,
                    mat.voids.is_some(),
                    nlgeom,
                    points,
                )?;
                let element = finish_element(element, ty)?;
                let kernels = add_element(&mut plugins, element.clone())?;
                let mut kernels: Vec<&str> = kernels.iter().map(String::as_str).collect();
                kernels.push("von_mises");
                let elems = data.add_block(&s.elem_set, ty.num_nodes(), &conn, &kernels)?;
                porous.extend(mat.voids.map(|v| (elems.clone(), v)));
                if let Law::HardeningSoil { soil, ocr } = law {
                    soils.push((elems.clone(), element, soil, ocr, name));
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
        if dim == 2 && !axisymmetric {
            data.register_field(FieldSpec::element("thickness", 1))?;
            data.field_mut("thickness")?.data = props.iter().map(|p| p.3).collect();
        }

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
        if let Some((&e, _)) = initial.first_key_value() {
            let label = elem_map.iter().position(|&m| m as usize == e);
            return err(format!(
                "element {} has an initial stress, which only hardening soil supports",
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
        for (e, nodes) in self.elements.iter().enumerate() {
            let x: Vec<[f64; 3]> = nodes.iter().map(|&n| self.coords[n as usize]).collect();
            match self.elem_types[e].nodal_volumes(&x) {
                Some(v) => volumes.push(v),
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
                if c >= dim {
                    return err(format!(
                        "node {} carries a load in z, but the model is 2-D",
                        self.node_labels[n as usize]
                    ));
                }
                let Some(m) = node_map[n as usize] else {
                    return err(format!(
                        "node {} carries a load but belongs to no element",
                        self.node_labels[n as usize]
                    ));
                };
                force[dim * m as usize + c] += f;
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
                            2 if !axisymmetric => v * thickness,
                            _ => *v,
                        };
                        for c in 0..dim {
                            force[dim * m + c] += rho * v * g.acceleration[c];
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
                    .filter(|&&(_, c)| c < dim)
                    .filter_map(|&(n, c)| Some(data.dof(node_map[n as usize]? as usize, c)))
                    .collect();
                Some(Preload {
                    external_force: forces(&g.point_loads, &g.gravity)?,
                    fixed: fixed.into_iter().collect(),
                })
            }
        };

        let mut dropped = false;
        let prescribed = (self.constraints.iter())
            .filter(|&&(_, c, v)| {
                dropped |= c >= dim && v != 0.0;
                c < dim
            })
            .filter_map(|&(n, c, v)| node_map[n as usize].map(|m| (data.dof(m as usize, c), v)))
            .collect();
        if dropped {
            return err("a displacement in z is prescribed, but the model is 2-D".into());
        }
        Ok(Analysis {
            data,
            plugins,
            prescribed,
            geostatic,
            node_map,
            elem_map,
            warnings,
        })
    }
}
