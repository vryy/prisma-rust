//! `--e <file>`: export the problem of an example as an Abaqus input file, instead of solving
//! it. The program runs that file with `prisma --i <file>`.

#![allow(dead_code)] // no example uses all of it

use prisma::model::{ElementType, Material, Section};
use prisma::*;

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

pub fn write(model: &Model, file: &str) -> Result<()> {
    io::abaqus::write(model, file)?;
    println!(
        "wrote {file}: {} elements, {} nodes",
        model.elements.len(),
        model.coords.len()
    );
    Ok(())
}
