//! Shells in input files: which element is which, the keywords, and [`model`] to write a
//! shell as a file.
//!
//! | Shell | In the file | Element | Unknowns at a node |
//! |---|---|---|---|
//! | Reissner-Mindlin, thin to moderately thick | `*ELEMENT, TYPE=S4` | [`Shell`](crate::elements::Shell) | displacement 1-3, rotation 4-6 |
//! | Kirchhoff-Love, thin | `*NURBS SURFACE, TYPE=KIRCHHOFF-LOVE` | [`KirchhoffLove`](crate::elements::KirchhoffLove) | displacement 1-3 |
//!
//! `S4` is a type of Abaqus. Abaqus has no elements on NURBS, so `*NURBS SURFACE` is an
//! extension of this program, in place of `*ELEMENT`. The keyword describes only a surface, by
//! a grid of control points; `TYPE` says which elements are made on it, as on `*ELEMENT`. So
//! far there is one type, `KIRCHHOFF-LOVE`. It must be given all the same, because a surface
//! alone does not tell. Other programs do not read such a file.
//!
//! Both have a `*SHELL SECTION`, take all materials but `*HARDENING SOIL`, and loads as
//! `*CLOAD` and `*DLOAD` with `GRAV`. With `NLGEOM` they have finite strain and any rotation.
//! There is no pressure and no `OFFSET`, there are no layers, and a model has shells of one of
//! the two kinds and no solids.
//!
//! # Section
//!
//! ```text
//! *SHELL SECTION, ELSET=ROOF, MATERIAL=STEEL, SECTION INTEGRATION=GAUSS
//! thickness, points
//! ```
//!
//! The thickness is required. The integration through it is always that of Gauss: without
//! `SECTION INTEGRATION=GAUSS`, a number of points gives a warning, because Abaqus would use
//! the rule of Simpson. The number is 2 to 20, the same in all sections, and by default 2, or
//! 5 for a material with history, as in
//! [`Shell::thickness_points`](crate::elements::Shell::thickness_points).
//!
//! # Reissner-Mindlin: `S4`
//!
//! The nodes go around the element, and neighbours must do so in the same sense. Rotations
//! and moments are the degrees of freedom 4 to 6 in `*BOUNDARY` and `*CLOAD`, in radians.
//! `ENCASTRE`, `XSYMM` and the other names hold rotations as in Abaqus. `S4R` is the same
//! element, with a warning: there is no reduced integration. Triangles (`S3`) are not read.
//!
//! The normals at the nodes are averages over the elements, except at sharp folds. The fifth
//! to seventh value on a line of `*NODE` give the normal instead.
//!
//! A complete file, `examples/decks/strip_reissner_mindlin.inp`:
//!
//! ```text
#![doc = include_str!("../../../examples/decks/strip_reissner_mindlin.inp")]
//! ```
//!
//! # Kirchhoff-Love: `*NURBS SURFACE, TYPE=KIRCHHOFF-LOVE`
//!
//! ```text
//! *NURBS SURFACE, TYPE=KIRCHHOFF-LOVE, ELSET=ROOF, DEGREE=3, POINTS=19, FIRST ELEMENT=1
//! node, node, ...
//! ```
//!
//! | | |
//! |---|---|
//! | data lines | the control points, which are nodes: row by row, up to 16 per line; with `GENERATE`, first, last and increment |
//! | `TYPE` | the elements on the surface, required: `KIRCHHOFF-LOVE` |
//! | `POINTS` | control points in each row, required. The number of rows follows from that of the nodes |
//! | `DEGREE` | 2 to 4 in both directions, by default 3, the best choice |
//! | `ELSET` | set of the elements, for `*SHELL SECTION` |
//! | `FIRST ELEMENT` | the elements are numbered row by row from here, by default from the next free number |
//!
//! There are `POINTS - DEGREE` elements along a row, and as many rows of elements as rows of
//! control points less `DEGREE`. The knots are at equal distances, with `DEGREE + 1` equal ones
//! at both ends, so that the surface begins and ends at the outer control points. In between it
//! does **not** pass through them: a mesh of nodes on the surface is not a grid of control
//! points. [`Patch::refine`](crate::nurbs::Patch::refine) makes the points for a given surface,
//! and [`model`] writes them.
//!
//! Circles, spheres and other conics need weights. They are 1 where none are given. The
//! coordinates on `*NODE` are not multiplied by them.
//!
//! ```text
//! *NURBS WEIGHT
//! node or node set, weight
//! ```
//!
//! **Supports.** There are no rotations, so `ENCASTRE`, `XSYMM` and other names that hold them,
//! and the degrees of freedom 4 to 6, are errors. The slope at an edge is in the difference of
//! the first two rows of control points:
//!
//! | Edge | |
//! |---|---|
//! | simply supported | hold the displacements of the first row |
//! | clamped | hold also the second row, at least along the normal of the surface |
//! | plane of symmetry | hold the first row along the normal of the plane, and tie it to the second in the two other directions |
//!
//! `*EQUATION` ties: two terms with opposite factors are two equal degrees of freedom. Two sets
//! are tied node by node, in ascending order, as in Abaqus. The order of the terms does not
//! matter. Only nodes next to each other can be tied. For the plane x = 0:
//!
//! ```text
//! *BOUNDARY
//! EDGE, 1, 1
//! *EQUATION
//! 2
//! EDGE, 2, 1., NEXT, 2, -1.
//! 2
//! EDGE, 3, 1., NEXT, 3, -1.
//! ```
//!
//! **Results.** The displacements belong to the control points. The program `prisma` writes
//! points of the surface instead, see [`write_vtk_nurbs`](crate::io::write_vtk_nurbs).
//!
//! A complete file, `examples/decks/strip_kirchhoff_love.inp`:
//!
//! ```text
#![doc = include_str!("../../../examples/decks/strip_kirchhoff_love.inp")]
//! ```
//!
//! # Files to start from
//!
//! Besides the two above, `examples/decks/scordelis_lo_roof.inp` has `S4`, and
//! `examples/decks/hemisphere_kirchhoff_love.inp` a surface with weights, symmetry and `NLGEOM`.
//! `cargo run --release --example shell -- --e <file>` writes one of the problems of the
//! example (`--problem`), with `S4` or with `--kirchhoff-love`.

use super::reader::Block;
use super::{Parser, Target, extend_set, generate, target};
use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::model::{ElementType, Increments, Material, Model, NurbsSurface, Section, Step};
use crate::nurbs::NurbsMesh;
use std::collections::BTreeMap;

/// `TYPE` on `*NURBS SURFACE`.
pub(super) const KIRCHHOFF_LOVE: &str = "KIRCHHOFF-LOVE";

/// The shell in `data` as a [`Model`], for [`write`](super::write): a mesh of
/// [`Shell`](crate::elements::Shell) elements with four nodes, whose normals are written, too,
/// or, if `surface` is given, the one surface of
/// [`KirchhoffLove`](crate::elements::KirchhoffLove) elements.
///
/// `prescribed` and `ties` are those of [`Statics`](crate::statics::Statics). The thickness is
/// that of the field, the same everywhere, and `external_force` becomes the load of a linear
/// step in one increment. Title, `NLGEOM` and increments can be changed in the result.
pub fn model(
    data: &GlobalData,
    surface: Option<&NurbsMesh>,
    material: Material,
    prescribed: &[(usize, f64)],
    ties: &[(usize, usize)],
) -> Result<Model> {
    let err = |m: &str| Err(Error::Input(format!("cannot write the shell: {m}")));
    let ndof = data.ndof_per_node;
    let nodes = data.num_nodes() as u32;
    let at = |dof: usize| ((dof / ndof) as u32, dof % ndof);
    let mut m = Model {
        coords: data.coords().data.as_chunks().0.to_vec(),
        node_labels: (1..=nodes).collect(),
        ..Default::default()
    };
    match surface {
        Some(mesh) => {
            if ndof != 3 || mesh.weights.len() != data.num_nodes() {
                return err("the nodes are not the control points of the surface");
            }
            m.add_nurbs_surface(mesh.degree, mesh.size(), (0..nodes).collect(), 1)?;
            let weights = (0..).zip(mesh.weights.iter().copied());
            m.nurbs_weights = weights.filter(|w| w.1 != 1.0).collect();
        }
        None => {
            let directors = data.field("director")?;
            for e in 0..data.num_elements() {
                let nodes = data.element_nodes(e).to_vec();
                if nodes.len() != 4 {
                    return err("input files have only shells with four nodes");
                }
                let normals = directors.entity(e).as_chunks().0;
                (m.normals).extend(nodes.iter().copied().zip(normals.iter().copied()));
                m.elements.push(nodes);
                m.elem_types.push(ElementType::Shell);
                m.elem_labels.push(e as u32 + 1);
            }
        }
    }
    let elements = m.elements.len() as u32;
    m.elem_sets = BTreeMap::from([("SHELL".to_string(), (0..elements).collect())]);
    let thickness = &data.field("thickness")?.data;
    if thickness.iter().any(|t| *t != thickness[0]) {
        return err("the thickness is not the same everywhere");
    }
    m.sections = vec![Section {
        elem_set: "SHELL".into(),
        material: "MATERIAL".into(),
        thickness: thickness[0],
    }];
    m.materials = BTreeMap::from([("MATERIAL".to_string(), material)]);

    for &(dof, value) in prescribed {
        let (n, c) = at(dof);
        m.constraints.push((n, c, value));
        let set = m.node_sets.entry(format!("FIXED-{}", c + 1)).or_default();
        set.push(n);
    }
    m.ties = ties.iter().map(|&(a, b)| (at(a), at(b))).collect();
    let forces = data.field(names::EXTERNAL_FORCE)?.data.iter().enumerate();
    let point_loads = forces.filter(|(_, f)| **f != 0.0).map(|(dof, f)| {
        let (n, c) = at(dof);
        (n, c, *f)
    });
    m.step = Some(Step {
        procedure: crate::model::StepProcedure::Static,
        fixed_increments: false,
        name: "LOAD".into(),
        nlgeom: false,
        increments: Increments {
            initial: 1.0,
            period: 1.0,
            min: 1e-5,
            max: 1.0,
        },
        load_history: None,
        point_loads: point_loads.collect(),
        gravity: vec![],
        ..Default::default()
    });
    Ok(m)
}

/// The keywords.
impl Parser {
    pub(super) fn shell_section(&mut self, b: &Block) -> Result<()> {
        b.allow(&["ELSET", "MATERIAL", "SECTION INTEGRATION"])?;
        let gauss = match b.get("SECTION INTEGRATION")?.as_deref() {
            None | Some("SIMPSON") => false,
            Some("GAUSS") => true,
            Some(v) => return b.err(format!("SECTION INTEGRATION={v} is not supported")),
        };
        let l = b.one_line()?;
        let f = l.fields(2)?;
        let thickness = l.real(&f, 0, 0.0)?;
        if thickness <= 0.0 {
            return l.loc.err("the thickness must be positive");
        }
        let points = match f.get(1) {
            None | Some(&"") => None,
            Some(s) => Some(l.label(s)? as usize),
        };
        if let Some(n) = points {
            if !(2..=20).contains(&n) {
                return (l.loc).err("the number of points through the thickness must be 2 to 20");
            }
            if !gauss {
                self.warn(
                    "*SHELL SECTION: Prisma uses the points of Gauss through the thickness, not \
                     those of Simpson. This changes nothing for elastic shells, and gives small \
                     differences in plastic bending",
                );
            }
        }
        let first = (self.model.sections.iter().zip(&self.shell_sections)).all(|s| !s.1);
        if !first && points != self.model.shell_points {
            return (l.loc).err("all shell sections need the same number of points");
        }
        self.model.shell_points = points;
        self.model.sections.push(Section {
            elem_set: b.require("ELSET")?,
            material: b.require("MATERIAL")?,
            thickness,
        });
        self.section_locs.push(b.loc.clone());
        self.shell_sections.push(true);
        Ok(())
    }

    /// The elements are made at the end, when all nodes and weights are known.
    pub(super) fn nurbs_surface(&mut self, b: &Block) -> Result<()> {
        b.allow(&[
            "TYPE",
            "ELSET",
            "DEGREE",
            "POINTS",
            "FIRST ELEMENT",
            "GENERATE",
        ])?;
        match b.get("TYPE")?.as_deref() {
            Some(KIRCHHOFF_LOVE) => {}
            Some(ty) => {
                return b.err(format!("TYPE={ty} is not supported, only {KIRCHHOFF_LOVE}"));
            }
            None => {
                return b.err(format!(
                    "TYPE is missing, the elements on the surface: {KIRCHHOFF_LOVE}"
                ));
            }
        }
        let number = |key: &str| -> Result<Option<u32>> {
            match b.get(key)? {
                None => Ok(None),
                Some(v) => match v.parse() {
                    Ok(n) if n > 0 => Ok(Some(n)),
                    _ => b.err(format!("{key}={v} is not a positive number")),
                },
            }
        };
        let degree = number("DEGREE")?.unwrap_or(3) as usize;
        if !(2..=4).contains(&degree) {
            return b.err("DEGREE must be 2, 3 or 4");
        }
        let Some(row) = number("POINTS")? else {
            return b.err("POINTS is missing, the number of control points in a row");
        };
        let mut labels = Vec::new();
        for l in &b.data {
            let f = l.fields(if b.has("GENERATE") { 3 } else { 16 })?;
            let v = f.iter().map(|s| l.label(s)).collect::<Result<Vec<_>>>()?;
            match b.has("GENERATE") {
                true => labels.extend(generate(l, &v)?),
                false => labels.extend(v),
            }
        }
        let row = row as usize;
        let size = [row, labels.len() / row];
        if size[0] * size[1] != labels.len() || size.iter().any(|&n| n <= degree) {
            return b.err(format!(
                "{} control points are not at least {} rows of {row}, with at least {} in each",
                labels.len(),
                degree + 1,
                degree + 1
            ));
        }
        let next = self.model.elem_labels.iter().max().map_or(1, |l| l + 1);
        let first = number("FIRST ELEMENT")?.unwrap_or(next);
        // only the numbers count here, the nodes follow in `finish`
        let coords = vec![0.0; 3 * labels.len()];
        let mesh = NurbsMesh::new(degree, size, coords, vec![1.0; labels.len()])?;
        let start = self.elem_nodes.len() as u32;
        let mut elements = Vec::new();
        for (i, c) in mesh.conn.chunks((degree + 1).pow(2)).enumerate() {
            let label = first + i as u32;
            if self.elem_index.insert(label, start + i as u32).is_some() {
                return b.err(format!("element {label} is defined twice"));
            }
            let nodes = c.iter().map(|&n| labels[n as usize]).collect();
            self.elem_nodes.push(nodes);
            (self.model.elem_types).push(ElementType::KirchhoffLove { degree });
            self.elem_locs.push(b.loc.clone());
            self.model.elem_labels.push(label);
            elements.push(label);
        }
        self.model.nurbs.push(NurbsSurface {
            degree,
            size,
            nodes: Vec::new(),
            first_element: start,
        });
        self.nurbs.push((labels, b.loc.clone()));
        if let Some(n) = b.get("ELSET")? {
            extend_set(&mut self.elem_sets, n, elements, &b.loc);
        }
        Ok(())
    }

    pub(super) fn nurbs_weight(&mut self, b: &Block) -> Result<()> {
        b.allow(&[])?;
        for l in &b.data {
            let f = l.fields(2)?;
            let w = l.real(&f, 1, 0.0)?;
            if w <= 0.0 {
                return l.loc.err("the weight must be positive");
            }
            (self.nurbs_weights).push((target(l, f[0])?, w, l.loc.clone()));
        }
        Ok(())
    }

    pub(super) fn equation(&mut self, b: &Block) -> Result<()> {
        b.allow(&[])?;
        let mut lines = b.data.iter();
        if b.data.is_empty() {
            return b.err("the data lines are missing");
        }
        while let Some(count) = lines.next() {
            if count.label(count.fields(1)?[0])? != 2 {
                return (count.loc).err("only equations with two terms are supported");
            }
            let Some(l) = lines.next() else {
                return count.loc.err("the line with the terms is missing");
            };
            let f = l.fields(6)?;
            if f.len() < 6 {
                return (l.loc).err("two terms need node, degree of freedom and factor each");
            }
            let factors = (l.real(&f, 2, 0.0)?, l.real(&f, 5, 0.0)?);
            if factors.0 == 0.0 || factors.0 != -factors.1 {
                return (l.loc).err(
                    "only equal degrees of freedom are supported, with factors such as 1 and -1",
                );
            }
            let term = |i: usize| -> Result<(Target, usize)> {
                let dof = l.label(f[i + 1])? as usize;
                if dof > 6 {
                    return l.loc.err(format!("bad degree of freedom {dof}"));
                }
                Ok((target(l, f[i])?, dof - 1))
            };
            (self.equations).push(([term(0)?, term(3)?], l.loc.clone()));
        }
        Ok(())
    }
}
