//! Plugin-extensible global field storage.
//!
//! Every piece of per-node, per-element or global information (coordinates,
//! displacement, stress, material parameters, anything a plugin invents) is a
//! [`Field`]: one flat, contiguous `Vec<f64>` laid out entity-major,
//! `data[entity * ncomp + component]`.
//!
//! Fields are kept in a [`FieldRegistry`]. Plugins register new fields by name
//! at setup time; the GPU backend packs *all* registered fields into a single
//! device "field arena" and generates typed WGSL accessors for each one
//! (`<name>_get(i, c)` / `<name>_set(i, c, v)`), so adding a field never
//! requires touching the kernel infrastructure or consuming a new GPU binding.

use crate::error::{Error, Result, validate_ident};
use std::collections::HashMap;

/// Which mesh entity a field is attached to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Location {
    /// One tuple per mesh node.
    Node,
    /// One tuple per element (use `ncomp = nqp * k` for quadrature-point data).
    Element,
    /// A single tuple for the whole model (constants, load factors, time ...).
    Global,
}

/// Layout description of a field. Two registrations of the same name must
/// agree on `location` and `ncomp`; this lets independent plugins share fields
/// such as `displacement` without coordinating with each other.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldSpec {
    pub name: String,
    pub location: Location,
    pub ncomp: usize,
    /// Value used to initialise new storage.
    pub default: f64,
    /// Only for the host: it has no copy on the GPU and no accessors in WGSL.
    pub host_only: bool,
}

impl FieldSpec {
    pub fn new(name: impl Into<String>, location: Location, ncomp: usize) -> Self {
        Self {
            name: name.into(),
            location,
            ncomp,
            default: 0.0,
            host_only: false,
        }
    }
    pub fn node(name: impl Into<String>, ncomp: usize) -> Self {
        Self::new(name, Location::Node, ncomp)
    }
    pub fn element(name: impl Into<String>, ncomp: usize) -> Self {
        Self::new(name, Location::Element, ncomp)
    }
    pub fn global(name: impl Into<String>, ncomp: usize) -> Self {
        Self::new(name, Location::Global, ncomp)
    }
    pub fn with_default(mut self, v: f64) -> Self {
        self.default = v;
        self
    }
    pub fn host_only(mut self) -> Self {
        self.host_only = true;
        self
    }
}

/// Handle into a [`FieldRegistry`]; stable for the lifetime of the registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FieldId(pub(crate) usize);

/// A named global array.
#[derive(Clone, Debug)]
pub struct Field {
    pub spec: FieldSpec,
    pub data: Vec<f64>,
}

impl Field {
    #[inline]
    pub fn ncomp(&self) -> usize {
        self.spec.ncomp
    }
    #[inline]
    pub fn len_entities(&self) -> usize {
        self.data.len() / self.spec.ncomp.max(1)
    }
    #[inline]
    pub fn get(&self, entity: usize, comp: usize) -> f64 {
        self.data[entity * self.spec.ncomp + comp]
    }
    #[inline]
    pub fn set(&mut self, entity: usize, comp: usize, v: f64) {
        let n = self.spec.ncomp;
        self.data[entity * n + comp] = v;
    }
    /// All components of one entity.
    #[inline]
    pub fn entity(&self, entity: usize) -> &[f64] {
        let n = self.spec.ncomp;
        &self.data[entity * n..(entity + 1) * n]
    }
    #[inline]
    pub fn entity_mut(&mut self, entity: usize) -> &mut [f64] {
        let n = self.spec.ncomp;
        &mut self.data[entity * n..(entity + 1) * n]
    }
    /// Set every component of every entity to `v`.
    pub fn fill(&mut self, v: f64) {
        self.data.iter_mut().for_each(|x| *x = v);
    }
}

/// Ordered collection of fields; insertion order is preserved (and is the
/// order in which fields are laid out in the GPU arena).
#[derive(Clone, Debug, Default)]
pub struct FieldRegistry {
    fields: Vec<Field>,
    by_name: HashMap<String, FieldId>,
}

impl FieldRegistry {
    /// Register a field sized for `count` entities, or return the existing id
    /// if an identical layout was already registered.
    pub(crate) fn register(&mut self, spec: FieldSpec, count: usize) -> Result<FieldId> {
        validate_ident(&spec.name)?;
        if spec.ncomp == 0 {
            return Err(Error::FieldConflict(format!(
                "field '{}' has ncomp = 0",
                spec.name
            )));
        }
        if let Some(&id) = self.by_name.get(&spec.name) {
            let existing = &self.fields[id.0].spec;
            if existing.location != spec.location || existing.ncomp != spec.ncomp {
                return Err(Error::FieldConflict(format!(
                    "'{}' already registered as {:?}x{} but requested as {:?}x{}",
                    spec.name, existing.location, existing.ncomp, spec.location, spec.ncomp
                )));
            }
            return Ok(id);
        }
        let id = FieldId(self.fields.len());
        self.by_name.insert(spec.name.clone(), id);
        let data = vec![spec.default; count * spec.ncomp];
        self.fields.push(Field { spec, data });
        Ok(id)
    }

    /// Grow all fields at `loc` to hold `count` entities (new entries take the default value).
    pub(crate) fn resize_location(&mut self, loc: Location, count: usize) {
        for f in self.fields.iter_mut().filter(|f| f.spec.location == loc) {
            f.data.resize(count * f.spec.ncomp, f.spec.default);
        }
    }

    pub fn id(&self, name: &str) -> Result<FieldId> {
        self.by_name
            .get(name)
            .copied()
            .ok_or_else(|| Error::UnknownField(name.to_string()))
    }
    pub fn contains(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }
    pub fn get(&self, name: &str) -> Result<&Field> {
        Ok(&self.fields[self.id(name)?.0])
    }
    pub fn get_mut(&mut self, name: &str) -> Result<&mut Field> {
        let id = self.id(name)?;
        Ok(&mut self.fields[id.0])
    }
    pub fn by_id(&self, id: FieldId) -> &Field {
        &self.fields[id.0]
    }
    pub fn by_id_mut(&mut self, id: FieldId) -> &mut Field {
        &mut self.fields[id.0]
    }
    pub fn iter(&self) -> impl Iterator<Item = (FieldId, &Field)> {
        self.fields.iter().enumerate().map(|(i, f)| (FieldId(i), f))
    }
    pub fn len(&self) -> usize {
        self.fields.len()
    }
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }
}
