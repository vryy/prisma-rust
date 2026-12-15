//! The global model state: mesh topology in flat global vectors plus the
//! plugin-extensible field registry.

use crate::error::{Error, Result};
use crate::field::{Field, FieldId, FieldRegistry, FieldSpec, Location};
use crate::memory::{MemSpace, MemoryReport, vec_bytes};
use std::ops::Range;

/// Names of the fields every model owns.
pub mod names {
    /// Nodal coordinates, `ncomp = dim`.
    pub const COORDS: &str = "coords";
    /// Nodal primary unknown, `ncomp = ndof_per_node`.
    pub const DISPLACEMENT: &str = "displacement";
    /// Nodal external load, `ncomp = ndof_per_node`. The assembled residual is
    /// `R = f_int(u) - f_ext`.
    pub const EXTERNAL_FORCE: &str = "external_force";
}

/// A contiguous range of elements that share one node count and one set of
/// element kernels.
#[derive(Clone, Debug)]
pub struct ElementBlock {
    pub name: String,
    pub nodes_per_element: usize,
    /// Global element ids `elems.start .. elems.end`.
    pub elems: Range<usize>,
    /// Names of the [`ElementKernel`](crate::kernel::ElementKernel)s run on this block.
    pub kernels: Vec<String>,
}

/// Global FE data.
///
/// * `connectivity` is one flat global vector; element `e` owns
///   `connectivity[elem_ptr[e] .. elem_ptr[e+1]]` (CSR layout, so blocks with
///   different element types live in the same array).
/// * Coordinates, displacement and every other nodal / elemental / global
///   quantity are [`Field`]s in [`GlobalData::fields`], which plugins extend.
#[derive(Clone, Debug)]
pub struct GlobalData {
    pub dim: usize,
    pub ndof_per_node: usize,
    num_nodes: usize,
    pub connectivity: Vec<u32>,
    pub elem_ptr: Vec<u32>,
    pub blocks: Vec<ElementBlock>,
    pub fields: FieldRegistry,
}

impl GlobalData {
    /// Create a model from flat nodal coordinates (`coords.len() = nnodes * dim`).
    pub fn new(dim: usize, ndof_per_node: usize, coords: Vec<f64>) -> Result<Self> {
        if dim == 0 || !coords.len().is_multiple_of(dim) {
            return Err(Error::Mesh(format!(
                "coords length {} not divisible by dim {dim}",
                coords.len()
            )));
        }
        let num_nodes = coords.len() / dim;
        let mut d = Self {
            dim,
            ndof_per_node,
            num_nodes,
            connectivity: Vec::new(),
            elem_ptr: vec![0],
            blocks: Vec::new(),
            fields: FieldRegistry::default(),
        };
        d.register_field(FieldSpec::node(names::COORDS, dim))?;
        d.field_mut(names::COORDS)?.data = coords;
        d.register_field(FieldSpec::node(names::DISPLACEMENT, ndof_per_node))?;
        d.register_field(FieldSpec::node(names::EXTERNAL_FORCE, ndof_per_node))?;
        Ok(d)
    }

    /// Append an element block. `connectivity.len()` must be a multiple of
    /// `nodes_per_element`. Element fields are grown automatically.
    pub fn add_block(
        &mut self,
        name: impl Into<String>,
        nodes_per_element: usize,
        connectivity: &[u32],
        kernels: &[&str],
    ) -> Result<Range<usize>> {
        let name = name.into();
        if nodes_per_element == 0 || !connectivity.len().is_multiple_of(nodes_per_element) {
            return Err(Error::Mesh(format!(
                "block '{name}': bad connectivity length"
            )));
        }
        if let Some(&bad) = connectivity.iter().find(|&&n| n as usize >= self.num_nodes) {
            return Err(Error::Mesh(format!(
                "block '{name}': node {bad} out of range"
            )));
        }
        let start = self.num_elements();
        for elem in connectivity.chunks(nodes_per_element) {
            self.connectivity.extend_from_slice(elem);
            self.elem_ptr.push(self.connectivity.len() as u32);
        }
        let elems = start..self.num_elements();
        self.blocks.push(ElementBlock {
            name,
            nodes_per_element,
            elems: elems.clone(),
            kernels: kernels.iter().map(|s| s.to_string()).collect(),
        });
        let ne = self.num_elements();
        self.fields.resize_location(Location::Element, ne);
        Ok(elems)
    }

    /// Register (or look up) a field. This is the extension point used by plugins.
    pub fn register_field(&mut self, spec: FieldSpec) -> Result<FieldId> {
        let count = self.count(spec.location);
        self.fields.register(spec, count)
    }

    /// Number of entities at a location.
    pub fn count(&self, loc: Location) -> usize {
        match loc {
            Location::Node => self.num_nodes,
            Location::Element => self.num_elements(),
            Location::Global => 1,
        }
    }

    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }
    pub fn num_elements(&self) -> usize {
        self.elem_ptr.len() - 1
    }
    pub fn num_dofs(&self) -> usize {
        self.num_nodes * self.ndof_per_node
    }
    /// Global dof number of component `c` at `node`.
    #[inline]
    pub fn dof(&self, node: usize, c: usize) -> usize {
        node * self.ndof_per_node + c
    }
    /// Node ids of element `e`.
    #[inline]
    pub fn element_nodes(&self, e: usize) -> &[u32] {
        &self.connectivity[self.elem_ptr[e] as usize..self.elem_ptr[e + 1] as usize]
    }

    pub fn field(&self, name: &str) -> Result<&Field> {
        self.fields.get(name)
    }
    pub fn field_mut(&mut self, name: &str) -> Result<&mut Field> {
        self.fields.get_mut(name)
    }
    /// Host memory of the global arrays: connectivity plus every registered
    /// field (allocated capacity).
    pub fn memory_report(&self) -> MemoryReport {
        let mut m = MemoryReport::new("Global data (host, f64 fields)");
        m.add(
            "connectivity",
            MemSpace::Host,
            vec_bytes(&self.connectivity),
            format!("u32: {} entries", self.connectivity.len()),
        );
        m.add(
            "elem_ptr",
            MemSpace::Host,
            vec_bytes(&self.elem_ptr),
            format!("u32: {} elements + 1", self.num_elements()),
        );
        for (_, f) in self.fields.iter() {
            m.add(
                format!("field {}", f.spec.name),
                MemSpace::Host,
                vec_bytes(&f.data),
                format!("f64: {:?} x {} comp", f.spec.location, f.ncomp()),
            );
        }
        m
    }

    pub fn coords(&self) -> &Field {
        self.fields
            .get(names::COORDS)
            .expect("coords always registered")
    }
}
