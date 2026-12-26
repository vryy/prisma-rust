//! Model input ([`abaqus`]) and legacy-VTK export of the mesh and *every*
//! registered field, including fields added by plugins (open with ParaView /
//! VisIt). [`write_vtk_line`] exports a line, such as a crack.

pub mod abaqus;

use crate::data::GlobalData;
use crate::field::Location;
use std::io::{BufWriter, Write};

pub fn write_vtk(data: &GlobalData, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
    let mut w = BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        w,
        "# vtk DataFile Version 3.0\nprisma\nASCII\nDATASET UNSTRUCTURED_GRID"
    )?;
    writeln!(w, "POINTS {} double", data.num_nodes())?;
    for n in 0..data.num_nodes() {
        let p = data.coords().entity(n);
        let z = if data.dim > 2 { p[2] } else { 0.0 };
        writeln!(w, "{} {} {}", p[0], p.get(1).copied().unwrap_or(0.0), z)?;
    }
    let ne = data.num_elements();
    writeln!(w, "CELLS {ne} {}", ne + data.connectivity.len())?;
    for e in 0..ne {
        let nodes = data.element_nodes(e);
        write!(w, "{}", nodes.len())?;
        for n in nodes {
            write!(w, " {n}")?;
        }
        writeln!(w)?;
    }
    writeln!(w, "CELL_TYPES {ne}")?;
    for e in 0..ne {
        let t = match (data.dim, data.element_nodes(e).len()) {
            (3, 8) => 12,  // hexahedron
            (3, 4) => 10,  // tetra
            (2, 4) => 9,   // quad
            (2, 3) => 5,   // triangle
            (2, 8) => 23,  // quadratic quad
            (2, 9) => 28,  // biquadratic quad
            (3, 10) => 24, // quadratic tetra
            (3, 20) => 25, // quadratic hexahedron
            (3, 27) => 29, // triquadratic hexahedron
            _ => 2,        // poly-vertex fallback
        };
        writeln!(w, "{t}")?;
    }
    for (loc, header) in [
        (Location::Node, "POINT_DATA"),
        (Location::Element, "CELL_DATA"),
    ] {
        writeln!(w, "{header} {}", data.count(loc))?;
        for (_, f) in data.fields.iter().filter(|(_, f)| f.spec.location == loc) {
            writeln!(
                w,
                "FIELD {} 1\n{} {} {} double",
                f.spec.name,
                f.spec.name,
                f.ncomp(),
                f.len_entities()
            )?;
            for chunk in f.data.chunks(f.ncomp()) {
                let s: Vec<String> = chunk.iter().map(|v| format!("{v:e}")).collect();
                writeln!(w, "{}", s.join(" "))?;
            }
        }
    }
    Ok(())
}

/// Values of one field on the segments of a line: name, components per segment, data.
pub type LineField<'a> = (&'a str, usize, Vec<f64>);

/// Legacy-VTK export of a line through `points`, with a cell for each segment. No
/// points make a valid, empty file, so that a series of files has no gaps.
pub fn write_vtk_line(
    points: &[[f64; 3]],
    fields: &[LineField],
    path: impl AsRef<std::path::Path>,
) -> std::io::Result<()> {
    let segments = points.len().saturating_sub(1);
    if let Some((name, ..)) = (fields.iter()).find(|(_, n, v)| v.len() != n * segments) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("field '{name}' does not have a value for each of {segments} segments"),
        ));
    }
    let mut w = BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        w,
        "# vtk DataFile Version 3.0\nprisma\nASCII\nDATASET POLYDATA"
    )?;
    writeln!(w, "POINTS {} double", points.len())?;
    for [x, y, z] in points {
        writeln!(w, "{x} {y} {z}")?;
    }
    writeln!(w, "LINES {segments} {}", 3 * segments)?;
    for i in 0..segments {
        writeln!(w, "2 {i} {}", i + 1)?;
    }
    writeln!(w, "CELL_DATA {segments}")?;
    writeln!(w, "FIELD fields {}", fields.len())?;
    for (name, ncomp, values) in fields {
        writeln!(w, "{name} {ncomp} {segments} double")?;
        for v in values.chunks(*ncomp) {
            let v: Vec<String> = v.iter().map(|v| format!("{v:e}")).collect();
            writeln!(w, "{}", v.join(" "))?;
        }
    }
    w.flush()
}
