//! Plugin system.
//!
//! A plugin can
//! * register arbitrary global fields (nodal / elemental / global) via
//!   [`Plugin::register_fields`], and
//! * contribute element kernels via [`Plugin::kernels`]; the fields those
//!   kernels declare are registered automatically.

use crate::data::GlobalData;
use crate::error::{Error, Result};
use crate::kernel::ElementKernel;
use std::collections::HashMap;
use std::sync::Arc;

pub trait Plugin {
    fn name(&self) -> &str;
    /// Register extra fields (and optionally initialise them).
    fn register_fields(&self, _data: &mut GlobalData) -> Result<()> {
        Ok(())
    }
    /// Element kernels this plugin provides.
    fn kernels(&self) -> Vec<Arc<dyn ElementKernel>> {
        Vec::new()
    }
}

#[derive(Default)]
pub struct PluginManager {
    plugins: Vec<Box<dyn Plugin>>,
    kernels: HashMap<String, Arc<dyn ElementKernel>>,
}

impl PluginManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, plugin: impl Plugin + 'static) -> Result<&mut Self> {
        for k in plugin.kernels() {
            crate::error::validate_ident(k.name())?;
            if self.kernels.contains_key(k.name()) {
                return Err(Error::FieldConflict(format!(
                    "kernel '{}' provided by more than one plugin",
                    k.name()
                )));
            }
            self.kernels.insert(k.name().to_string(), k);
        }
        self.plugins.push(Box::new(plugin));
        Ok(self)
    }

    /// Register every plugin's fields (and every kernel's declared fields) in
    /// `data`, and check that blocks reference known, compatible kernels.
    /// Call after the mesh is built and before creating an assembler.
    pub fn setup(&self, data: &mut GlobalData) -> Result<()> {
        for p in &self.plugins {
            p.register_fields(data)?;
        }
        let mut names: Vec<&String> = self.kernels.keys().collect();
        names.sort(); // deterministic field order
        for n in names {
            for spec in self.kernels[n].fields() {
                data.register_field(spec)?;
            }
            self.kernels[n].init_fields(data)?;
        }
        for b in &data.blocks {
            for kn in &b.kernels {
                let k = self.kernel(kn)?;
                let nen_ok = k
                    .nodes_per_element()
                    .is_none_or(|n| n == b.nodes_per_element);
                let dim_ok = k.dim().is_none_or(|d| d == data.dim);
                if !(nen_ok && dim_ok) {
                    return Err(Error::Mesh(format!(
                        "kernel '{kn}' (dim {:?}, nodes {:?}) incompatible with block '{}' ({}D, {} nodes)",
                        k.dim(),
                        k.nodes_per_element(),
                        b.name,
                        data.dim,
                        b.nodes_per_element
                    )));
                }
                for req in k.required_kernels() {
                    if !b.kernels.contains(&req) {
                        return Err(Error::Mesh(format!(
                            "kernel '{kn}' on block '{}' also needs kernel '{req}' on that block",
                            b.name
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn kernel(&self, name: &str) -> Result<&Arc<dyn ElementKernel>> {
        self.kernels
            .get(name)
            .ok_or_else(|| Error::UnknownKernel(name.to_string()))
    }

    pub fn plugin_names(&self) -> Vec<&str> {
        self.plugins.iter().map(|p| p.name()).collect()
    }
}
