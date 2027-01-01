//! Model input and output ([`abaqus`]) and legacy-VTK export of the mesh and *every*
//! registered field, including fields added by plugins (open with ParaView /
//! VisIt). [`write_vtk_line`] exports a line, such as a crack.

pub mod abaqus;

use crate::data::{GlobalData, names};
use crate::field::Location;
use crate::mesh_gen::surface_q4;
use crate::nurbs::NurbsPart;
use std::io::{BufWriter, Write};

/// Mesh and fields. In 2-D, nodal fields with two components, such as the
/// displacement, get a third one, zero: ParaView takes only fields with three
/// components as vectors, to warp the mesh or to draw arrows. For the same reason,
/// the six dofs of shells are written as `displacement` and `rotation`, and their
/// loads as `external_force` and `external_moment`. With [pore
/// water](crate::elements::pore_water) the last dof is written as `pressure` and its load
/// as `external_flow`, with a [nonlocal](crate::elements::implicit_gradient) material as `nonlocal` and
/// `external_nonlocal`. `displacement` is the active vector
/// of the file, so that *Warp By Vector* takes it by default.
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
    let shell = data.dim == 3 && data.ndof_per_node == 6;
    let porous = data.ndof_per_node == data.dim + 1;
    let last = match crate::elements::implicit_gradient::is_nonlocal(data) {
        true => ["nonlocal", "external_nonlocal"],
        false => ["pressure", "external_flow"],
    };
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
            (3, 3) => 5,          // triangle
            (3, 4) if shell => 9, // quad
            (3, 8) => 12,         // hexahedron
            (3, 4) => 10,         // tetra
            (2, 4) => 9,          // quad
            (2, 3) => 5,          // triangle
            (2, 6) => 22,         // quadratic triangle
            (2, 15) => 69,        // Lagrange triangle, here of order 4
            (2, 8) => 23,         // quadratic quad
            (2, 9) => 28,         // biquadratic quad
            (3, 5) => 14,         // pyramid
            (3, 6) => 13,         // wedge
            (3, 10) => 24,        // quadratic tetra
            (3, 13) => 27,        // quadratic pyramid
            (3, 15) => 26,        // quadratic wedge
            (3, 20) => 25,        // quadratic hexahedron
            (3, 27) => 29,        // triquadratic hexahedron
            _ => 2,               // poly-vertex fallback
        };
        writeln!(w, "{t}")?;
    }
    for (loc, header) in [
        (Location::Node, "POINT_DATA"),
        (Location::Element, "CELL_DATA"),
    ] {
        writeln!(w, "{header} {}", data.count(loc))?;
        // the displacement first, as programs offer the first vector for warping
        let (first, others): (Vec<_>, Vec<_>) = (data.fields.iter().map(|(_, f)| f))
            .filter(|f| f.spec.location == loc)
            .partition(|f| f.spec.name == names::DISPLACEMENT);
        for f in first.into_iter().chain(others) {
            let name = f.spec.name.as_str();
            let rotational = match name {
                names::DISPLACEMENT => "rotation",
                names::EXTERNAL_FORCE => "external_moment",
                _ => "",
            };
            if shell && !rotational.is_empty() {
                for (name, first) in [(name, 0), (rotational, 3)] {
                    write_header(&mut w, loc, name, 3, f.len_entities())?;
                    for v in f.data.chunks(6) {
                        let v = &v[first..first + 3];
                        writeln!(w, "{:e} {:e} {:e}", v[0], v[1], v[2])?;
                    }
                }
                continue;
            }
            let scalar = match name {
                names::DISPLACEMENT => last[0],
                names::EXTERNAL_FORCE => last[1],
                _ => "",
            };
            if porous && !scalar.is_empty() {
                write_header(&mut w, loc, name, 3, f.len_entities())?;
                for v in f.data.chunks(data.dim + 1) {
                    let z = if data.dim > 2 { v[2] } else { 0.0 };
                    writeln!(w, "{:e} {:e} {z:e}", v[0], v[1])?;
                }
                write_header(&mut w, loc, scalar, 1, f.len_entities())?;
                for v in f.data.chunks(data.dim + 1) {
                    writeln!(w, "{:e}", v[data.dim])?;
                }
                continue;
            }
            let pad = usize::from(loc == Location::Node && data.dim == 2 && f.ncomp() == 2);
            write_header(&mut w, loc, name, f.ncomp() + pad, f.len_entities())?;
            for chunk in f.data.chunks(f.ncomp()) {
                let values = chunk.iter().chain(&[0.0][..pad]);
                let s: Vec<String> = values.map(|v| format!("{v:e}")).collect();
                writeln!(w, "{}", s.join(" "))?;
            }
        }
    }
    w.flush()
}

/// Header of an array. The displacement of the nodes is the active vector of the file,
/// which VTK's filters use if they are not told another.
fn write_header(
    w: &mut impl Write,
    loc: Location,
    name: &str,
    ncomp: usize,
    count: usize,
) -> std::io::Result<()> {
    if loc == Location::Node && name == names::DISPLACEMENT && ncomp == 3 {
        return writeln!(w, "VECTORS {name} double");
    }
    writeln!(w, "FIELD {name} 1\n{name} {ncomp} {count} double")
}

/// Values of one field of a line or surface: name, components, and data for all
/// points, segments or quadrilaterals. A `displacement` of the points with three
/// components is the active vector, as in [`write_vtk`].
pub type LineField<'a> = (&'a str, usize, Vec<f64>);

/// Legacy-VTK export of a line through `points`, with a cell for each segment. No
/// points make a valid, empty file, so that a series of files has no gaps.
pub fn write_vtk_line(
    points: &[[f64; 3]],
    point_fields: &[LineField],
    segment_fields: &[LineField],
    path: impl AsRef<std::path::Path>,
) -> std::io::Result<()> {
    let segments = points.len().saturating_sub(1);
    let parts = [
        ("POINT_DATA", points.len(), point_fields),
        ("CELL_DATA", segments, segment_fields),
    ];
    check_fields(&parts)?;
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
    write_fields(&mut w, &parts)?;
    w.flush()
}

/// Legacy-VTK export of a surface of quadrilaterals, such as points on a NURBS
/// surface, whose control points [`write_vtk`] would show instead.
pub fn write_vtk_surface(
    points: &[f64],
    quads: &[u32],
    point_fields: &[LineField],
    cell_fields: &[LineField],
    path: impl AsRef<std::path::Path>,
) -> std::io::Result<()> {
    let (np, nq) = (points.len() / 3, quads.len() / 4);
    let parts = [
        ("POINT_DATA", np, point_fields),
        ("CELL_DATA", nq, cell_fields),
    ];
    check_fields(&parts)?;
    let mut w = BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        w,
        "# vtk DataFile Version 3.0\nprisma\nASCII\nDATASET POLYDATA"
    )?;
    writeln!(w, "POINTS {np} double")?;
    for x in points.chunks(3) {
        writeln!(w, "{} {} {}", x[0], x[1], x[2])?;
    }
    writeln!(w, "POLYGONS {nq} {}", 5 * nq)?;
    for q in quads.chunks(4) {
        writeln!(w, "4 {} {} {} {}", q[0], q[1], q[2], q[3])?;
    }
    write_fields(&mut w, &parts)?;
    w.flush()
}

/// Legacy-VTK export of shells on NURBS: points on the surfaces with their displacement, and
/// the results of the elements, each of which is drawn as 2x2 quadrilaterals. [`write_vtk`]
/// would show the control points instead.
pub fn write_vtk_nurbs(
    data: &GlobalData,
    parts: &[NurbsPart],
    path: impl AsRef<std::path::Path>,
) -> std::io::Result<()> {
    const SPLIT: usize = 2;
    let displacement = data
        .field(names::DISPLACEMENT)
        .map_err(std::io::Error::other)?;
    let (mut points, mut quads) = (Vec::new(), Vec::new());
    let (mut u, mut owner) = (Vec::new(), Vec::new());
    for p in parts {
        let (mesh, n) = (&p.mesh, p.mesh.n.map(|n| n * SPLIT));
        let first = (points.len() / 3) as u32;
        let (x, q) = surface_q4(n, |r, s| mesh.eval(&mesh.coords, r, s));
        points.extend(x);
        quads.extend(q.iter().map(|i| first + i));
        let nodal = p
            .nodes
            .iter()
            .flat_map(|&a| displacement.entity(a as usize));
        let nodal: Vec<f64> = nodal.copied().collect();
        for j in 0..=n[1] {
            for i in 0..=n[0] {
                let (r, s) = (i as f64 / n[0] as f64, j as f64 / n[1] as f64);
                u.extend(mesh.eval::<3>(&nodal, r, s));
            }
        }
        let element = |q: usize| q % n[0] / SPLIT + q / n[0] / SPLIT * mesh.n[0];
        owner.extend((0..n[0] * n[1]).map(|q| p.elements[element(q)] as usize));
    }
    let results = data.fields.iter().map(|(_, f)| f).filter(|f| {
        let name = &f.spec.name;
        let internal = ["_extraction", "_state", "_state_old"];
        f.spec.location == Location::Element && !internal.iter().any(|i| name.ends_with(i))
    });
    let cells: Vec<LineField> = results
        .map(|f| {
            let values = owner.iter().flat_map(|&e| f.entity(e)).copied().collect();
            (f.spec.name.as_str(), f.spec.ncomp, values)
        })
        .collect();
    write_vtk_surface(
        &points,
        &quads,
        &[(names::DISPLACEMENT, 3, u)],
        &cells,
        path,
    )
}

type Part<'a> = (&'a str, usize, &'a [LineField<'a>]);

fn check_fields(parts: &[Part]) -> std::io::Result<()> {
    for &(_, count, fields) in parts {
        if let Some((name, n, v)) = fields.iter().find(|(_, n, v)| v.len() != n * count) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("field '{name}' has {} values, not {n} x {count}", v.len()),
            ));
        }
    }
    Ok(())
}

fn write_fields(w: &mut impl Write, parts: &[Part]) -> std::io::Result<()> {
    for &(header, count, fields) in parts {
        writeln!(w, "{header} {count}")?;
        let loc = match header {
            "POINT_DATA" => Location::Node,
            _ => Location::Element,
        };
        for (name, ncomp, values) in fields {
            write_header(w, loc, name, *ncomp, count)?;
            for v in values.chunks(*ncomp) {
                let v: Vec<String> = v.iter().map(|v| format!("{v:e}")).collect();
                writeln!(w, "{}", v.join(" "))?;
            }
        }
    }
    Ok(())
}
