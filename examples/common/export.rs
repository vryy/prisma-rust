//! `--e <file>`: export the problem of an example as an Abaqus input file, instead of solving
//! it. The program runs that file with `prisma --i <file>`.
//!
//! Every example takes `--e`. Where input files cannot hold the problem, [`unsupported`] says why.
//! `tests/inp_export_tests.rs` fails for an example without it.

#![allow(dead_code)] // no example uses all of it

use prisma::contact::Surface;
use prisma::elements::{Integration, Shape, StressState};
use prisma::model::{
    Amplitude, ContactPair, ElementType, Increments, LoadCurve, Material, Section, Step,
};
use prisma::*;
use std::ops::Range;

/// The file of `--e`, if given.
pub fn file() -> Result<Option<String>> {
    let mut args = std::env::args().skip_while(|a| a != "--e");
    if args.next().is_none() {
        return Ok(None);
    }
    match args.next().filter(|f| !f.starts_with("--")) {
        Some(file) => Ok(Some(file)),
        None => Err(Error::Input("--e needs a file name".into())),
    }
}

/// A mesh of equal elements and one material, without supports, loads and step. `coords` has
/// `element.dim()` values for each node. `part` and `material` are the name of the element set
/// and of the material.
pub fn model(
    element: ElementType,
    coords: &[f64],
    conn: &[u32],
    part: &str,
    (name, material): (&str, Material),
    thickness: f64,
) -> Model {
    let coords: Vec<[f64; 3]> = coords
        .chunks(element.dim())
        .map(|x| [0, 1, 2].map(|c| x.get(c).copied().unwrap_or(0.0)))
        .collect();
    let elements: Vec<Vec<u32>> = conn
        .chunks(element.num_nodes())
        .map(<[u32]>::to_vec)
        .collect();
    let count = elements.len();
    Model {
        node_labels: (1..=coords.len() as u32).collect(),
        coords,
        elements,
        elem_types: vec![element; count],
        elem_labels: (1..=count as u32).collect(),
        elem_sets: [(part.to_string(), (0..count as u32).collect())].into(),
        materials: [(name.to_string(), material)].into(),
        sections: vec![Section {
            elem_set: part.into(),
            material: name.into(),
            thickness,
        }],
        ..Default::default()
    }
}

/// Prescribe the displacement `value` in direction `c` for these nodes, a new set.
pub fn prescribe(model: &mut Model, set: &str, mut nodes: Vec<u32>, c: usize, value: f64) {
    nodes.sort_unstable();
    model
        .constraints
        .extend(nodes.iter().map(|&n| (n, c, value)));
    model.node_sets.insert(set.into(), nodes);
}

/// For examples whose problem input files cannot hold: an error with the reason if `--e` is given.
pub fn unsupported(why: &str) -> Result<()> {
    match file()? {
        None => Ok(()),
        Some(_) => Err(Error::Input(format!(
            "--e: input files cannot hold this problem: {why}"
        ))),
    }
}

/// The type of a solid, in plane strain if it is 2-D.
pub fn solid_type(shape: Shape, integration: Integration) -> ElementType {
    match (shape, integration) {
        (Shape::H8, Integration::Full) => ElementType::Hex8,
        (Shape::H8, Integration::Reduced) => ElementType::Hex8Reduced,
        _ => ElementType::solid(shape).with_integration(integration),
    }
}
pub fn plane_stress(element: ElementType) -> ElementType {
    element.with_stress_state(StressState::PlaneStress)
}

/// Elements of one type and material, for a model with several of them. The material is named
/// after the body.
pub struct Body<'a> {
    pub name: &'a str,
    pub elems: Range<usize>,
    pub element: ElementType,
    pub material: Material,
}

/// A model with the mesh of `data`, without supports, loads and step. The bodies follow each
/// other as the blocks of `data` do.
pub fn bodies(data: &GlobalData, bodies: Vec<Body>) -> Model {
    let coords: Vec<[f64; 3]> = (data.coords().data.chunks(data.dim))
        .map(|x| [0, 1, 2].map(|c| x.get(c).copied().unwrap_or(0.0)))
        .collect();
    let count = data.num_elements();
    let mut m = Model {
        node_labels: (1..=coords.len() as u32).collect(),
        coords,
        elements: (0..count).map(|e| data.element_nodes(e).to_vec()).collect(),
        elem_labels: (1..=count as u32).collect(),
        ..Default::default()
    };
    for b in bodies {
        assert_eq!(b.elems.start, m.elem_types.len(), "bodies in order");
        m.elem_types.resize(b.elems.end, b.element);
        let elems = b.elems.start as u32..b.elems.end as u32;
        m.elem_sets.insert(b.name.into(), elems.collect());
        m.materials.insert(b.name.into(), b.material);
        m.sections.push(Section {
            elem_set: b.name.into(),
            material: b.name.into(),
            thickness: 1.0,
        });
    }
    m
}

/// Hold these dofs of `data`, one set of nodes for each direction. Those of other values are
/// left out.
pub fn supports(m: &mut Model, data: &GlobalData, fixed: &[(usize, f64)]) {
    let ndof = data.ndof_per_node;
    for c in 0..ndof {
        let held = fixed.iter().filter(|f| f.0 % ndof == c && f.1 == 0.0);
        let mut nodes: Vec<u32> = held.map(|f| (f.0 / ndof) as u32).collect();
        nodes.sort_unstable();
        nodes.dedup();
        if !nodes.is_empty() {
            prescribe(m, &format!("FIX{}", c + 1), nodes, c, 0.0);
        }
    }
}

/// A factor over the time, for a largest value of 1, and that value with its sign. `table` is a
/// displacement or load that is zero at the time 0 and linear between its points.
fn amplitude(table: &[(f64, f64)]) -> (f64, Amplitude) {
    let largest = (table.iter()).fold(0.0f64, |m, t| if t.1.abs() > m.abs() { t.1 } else { m });
    let scale = if largest == 0.0 { 1.0 } else { largest };
    let points = table.iter().map(|&(t, v)| (t, v / scale));
    let points = std::iter::once((0.0, 0.0)).chain(points).collect();
    (largest, Amplitude::Tabular(points))
}

/// Move these nodes in direction `c`: `(time, displacement)`, linear in between, from 0 at the
/// start. The set of nodes and the amplitude are new and both called `name`.
pub fn drive(m: &mut Model, name: &str, nodes: Vec<u32>, c: usize, table: &[(f64, f64)]) {
    let (largest, amplitude) = amplitude(table);
    if largest != 0.0 {
        let keys = nodes.iter().map(|&n| ((n, c), name.to_string()));
        m.constraint_amplitudes.extend(keys);
        m.amplitudes.insert(name.into(), amplitude);
    }
    prescribe(m, name, nodes, c, largest);
}

/// The same for a load, `shares` of which act on `(node, direction)`. For a model with a step.
pub fn load(m: &mut Model, name: &str, shares: &[(u32, usize, f64)], table: &[(f64, f64)]) {
    let (largest, amplitude) = amplitude(table);
    if largest == 0.0 {
        return;
    }
    m.amplitudes.insert(name.into(), amplitude);
    let loads = shares.iter().map(|&(n, c, s)| (n, c, s * largest));
    let step = m.step.as_mut().expect("the model has a step");
    step.load_curves.push(LoadCurve {
        amplitude: name.into(),
        loads: loads.collect(),
    });
}

/// A static step whose increments end at these times.
pub fn step(ends: &[f64], nlgeom: bool) -> Step {
    let period = *ends.last().expect("at least one increment");
    let starts = std::iter::once(0.0).chain(ends.iter().copied());
    let sizes = starts.zip(ends).map(|(a, b)| b - a);
    let (least, most) = sizes.fold((f64::MAX, 0.0f64), |(a, b), s| (a.min(s), b.max(s)));
    Step {
        nlgeom,
        increments: Increments {
            initial: most,
            period,
            min: 1e-3 * least,
            max: most,
        },
        // not needed for increments of the same size
        time_points: match most - least > 1e-9 * most {
            true => ends.to_vec(),
            false => Vec::new(),
        },
        ..Default::default()
    }
}

/// Contact of two surfaces of `data`.
pub fn contact(data: &GlobalData, slave: &Surface, master: &Surface, friction: f64) -> ContactPair {
    let faces = |s: &Surface| {
        let faces = s.faces(data, 0..data.num_elements()).into_iter();
        faces.map(|(e, face)| (e as u32, face)).collect()
    };
    ContactPair {
        slave: faces(slave),
        master: faces(master),
        friction,
        ..Default::default()
    }
}

pub fn write(model: &Model, file: &str) -> Result<()> {
    io::abaqus::write(model, file)?;
    println!(
        "wrote {file}: {} elements, {} nodes",
        model.elements.len(),
        model.coords.len()
    );
    Ok(())
}
