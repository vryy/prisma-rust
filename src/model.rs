//! Format-neutral description of an analysis: mesh, sets, materials, sections,
//! constraints and one load step.
//!
//! Input readers such as [`crate::io::abaqus`] fill a [`Model`];
//! [`Model::build`] turns it into [`GlobalData`] and the plugins that run it.
//! All references between entities are 0-based indices into the model's arrays;
//! the numbers used in the input file are kept as labels.

use crate::data::{GlobalData, names};
use crate::elements::{ElasticityPlugin, Hex8Plugin, hex8};
use crate::error::{Error, Result};
use crate::field::FieldSpec;
use crate::kinematics::UpdatedLagrangian;
use crate::materials::NeoHookean;
use crate::plugin::PluginManager;
use crate::plugins::VonMisesPlugin;
use std::collections::BTreeMap;

/// Isotropic material model, by its small-strain constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Law {
    /// [`LinearElastic`](crate::materials::LinearElastic), small strain only.
    Elastic { young: f64, poisson: f64 },
    /// [`NeoHookean`], finite strain only.
    NeoHooke { young: f64, poisson: f64 },
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Material {
    pub law: Option<Law>,
    pub density: Option<f64>,
}

/// Assigns a material to an element set.
#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    pub elem_set: String,
    pub material: String,
}

/// Time incrementation of a static step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Increments {
    pub initial: f64,
    pub period: f64,
    pub min: f64,
    pub max: f64,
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

/// An analysis as described by an input file.
#[derive(Clone, Debug, Default)]
pub struct Model {
    pub title: String,
    pub coords: Vec<[f64; 3]>,
    pub node_labels: Vec<u32>,
    /// Hex8 connectivity (node indices), in the node order of
    /// [`Hex8`](crate::elements::Hex8).
    pub elements: Vec<[u32; 8]>,
    pub elem_labels: Vec<u32>,
    /// Sorted node indices.
    pub node_sets: BTreeMap<String, Vec<u32>>,
    /// Sorted element indices.
    pub elem_sets: BTreeMap<String, Vec<u32>>,
    pub materials: BTreeMap<String, Material>,
    pub sections: Vec<Section>,
    /// `(node, component, value)`, at most one entry per node and component.
    pub constraints: Vec<(u32, usize, f64)>,
    pub step: Option<Step>,
    /// Things the reader accepted but that behave differently from the
    /// program the file was written for. Show them to the user.
    pub warnings: Vec<String>,
}

/// A [`Model`] ready to assemble.
pub struct Analysis {
    /// One block per section, material fields set, and the full load of the
    /// step in `external_force`.
    pub data: GlobalData,
    pub plugins: PluginManager,
    /// Prescribed `(dof, displacement)`, for
    /// [`solver::apply_dirichlet`](crate::solver::apply_dirichlet).
    pub prescribed: Vec<(usize, f64)>,
    /// Node in `data` of each model node; `None` if no element uses it.
    pub node_map: Vec<Option<u32>>,
    /// Element in `data` of each model element.
    pub elem_map: Vec<u32>,
    pub warnings: Vec<String>,
}

fn err<T>(m: String) -> Result<T> {
    Err(Error::Mesh(m))
}

impl Model {
    /// Create the global data, plugins and boundary conditions.
    ///
    /// * Elements are grouped by section, so their order may change
    ///   ([`Analysis::elem_map`]).
    /// * Nodes that no element uses (reference points, construction nodes) are
    ///   left out, as they would make `K` singular ([`Analysis::node_map`]).
    /// * Small strain uses `hex8_elastic`; `nlgeom` uses `hex8_ul_neo_hooke`,
    ///   so `stress` is the Cauchy stress in both cases. `von_mises` runs in
    ///   the post-processing stage.
    /// * Gravity becomes consistent nodal forces in `external_force`. It is a
    ///   dead load on the reference mass, so this is exact for finite strain.
    pub fn build(&self) -> Result<Analysis> {
        let nlgeom = self.step.as_ref().is_some_and(|s| s.nlgeom);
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
        let coords = (self.coords.iter().zip(&used))
            .filter(|(_, u)| **u)
            .flat_map(|(x, _)| *x)
            .collect();
        let mut data = GlobalData::new(3, 3, coords)?;

        // one block per section
        let kernel = if nlgeom {
            "hex8_ul_neo_hooke"
        } else {
            "hex8_elastic"
        };
        let mut elem_map = vec![u32::MAX; self.elements.len()];
        let mut props = Vec::with_capacity(self.elements.len()); // E, nu, density
        for s in &self.sections {
            let name = &s.material;
            let Some(mat) = self.materials.get(name) else {
                return err(format!("material '{name}' is not defined"));
            };
            let (young, poisson) = match (mat.law, nlgeom) {
                (Some(Law::Elastic { young, poisson }), false)
                | (Some(Law::NeoHooke { young, poisson }), true) => (young, poisson),
                (Some(Law::Elastic { .. }), true) => {
                    return err(format!(
                        "material '{name}': linear elasticity is small strain only; \
                         finite strain (NLGEOM) needs a neo-Hookean material"
                    ));
                }
                (Some(Law::NeoHooke { .. }), false) => {
                    return err(format!(
                        "material '{name}': the neo-Hookean material needs finite strain (NLGEOM)"
                    ));
                }
                (None, _) => return err(format!("material '{name}' has no elastic behaviour")),
            };
            let Some(set) = self.elem_sets.get(&s.elem_set) else {
                return err(format!("element set '{}' is not defined", s.elem_set));
            };
            let mut conn = Vec::with_capacity(8 * set.len());
            for &e in set {
                let e = e as usize;
                if elem_map[e] != u32::MAX {
                    return err(format!(
                        "element {} is in more than one section",
                        self.elem_labels[e]
                    ));
                }
                elem_map[e] = props.len() as u32;
                props.push((young, poisson, mat.density));
                conn.extend(self.elements[e].map(|n| node_map[n as usize].expect("node is used")));
            }
            data.add_block(&s.elem_set, 8, &conn, &[kernel, "von_mises"])?;
        }
        if let Some(e) = elem_map.iter().position(|&e| e == u32::MAX) {
            return err(format!("element {} has no section", self.elem_labels[e]));
        }

        // kernels and material fields
        let mut plugins = PluginManager::new();
        plugins.add(VonMisesPlugin)?;
        if nlgeom {
            plugins.add(Hex8Plugin::with_kinematics(
                UpdatedLagrangian,
                NeoHookean::Spatial,
            )?)?;
        } else {
            plugins.add(ElasticityPlugin)?;
        }
        plugins.setup(&mut data)?;
        data.register_field(FieldSpec::element("density", 1))?;
        data.field_mut("youngs_modulus")?.data = props.iter().map(|p| p.0).collect();
        data.field_mut("poisson_ratio")?.data = props.iter().map(|p| p.1).collect();
        data.field_mut("density")?.data = props.iter().map(|p| p.2.unwrap_or(0.0)).collect();

        // loads
        let mut volumes = Vec::with_capacity(self.elements.len());
        for (e, nodes) in self.elements.iter().enumerate() {
            match hex8::nodal_volumes(&nodes.map(|n| self.coords[n as usize])) {
                Some(v) => volumes.push(v),
                None => {
                    return err(format!(
                        "element {} is inverted; check its node order",
                        self.elem_labels[e]
                    ));
                }
            }
        }
        let force = data.field_mut(names::EXTERNAL_FORCE)?;
        if let Some(step) = &self.step {
            for &(n, c, f) in &step.point_loads {
                let Some(m) = node_map[n as usize] else {
                    return err(format!(
                        "node {} carries a load but belongs to no element",
                        self.node_labels[n as usize]
                    ));
                };
                force.data[3 * m as usize + c] += f;
            }
            for g in &step.gravity {
                for &e in &g.elements {
                    let e = e as usize;
                    let Some(rho) = props[elem_map[e] as usize].2 else {
                        return err(format!(
                            "element {} has a gravity load but its material has no density",
                            self.elem_labels[e]
                        ));
                    };
                    for (n, v) in self.elements[e].iter().zip(volumes[e]) {
                        let m = node_map[*n as usize].expect("node is used") as usize;
                        for c in 0..3 {
                            force.data[3 * m + c] += rho * v * g.acceleration[c];
                        }
                    }
                }
            }
        }

        let prescribed = (self.constraints.iter())
            .filter_map(|&(n, c, v)| node_map[n as usize].map(|m| (data.dof(m as usize, c), v)))
            .collect();
        Ok(Analysis {
            data,
            plugins,
            prescribed,
            node_map,
            elem_map,
            warnings,
        })
    }
}
