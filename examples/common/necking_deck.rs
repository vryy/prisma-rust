//! The model of the example `necking` as an input file for Abaqus, or for the program
//! `prisma` (`--inp`).

use crate::cylinder::Element;
use crate::steel_bar::*;
use crate::{JC_STEEL, JC_YOUNG, Material, flag, necking_gtn};
use prisma::*;
use std::fmt::Write;

/// Write `file`: `n` cells along the radius, pulled to `elongation` in `steps` increments.
/// `rate` is that of Johnson-Cook.
pub fn write(
    file: &str,
    shape: Element,
    n: usize,
    material: Material,
    [elongation, rate]: [f64; 2],
    steps: usize,
) -> Result<()> {
    let bad = |m: &str| Err(Error::Input(format!("--inp: {m}")));
    let Some(element) = shape.abaqus_type() else {
        return bad("Abaqus has no such element");
    };
    let thermal = material == Material::JohnsonCook && !flag("--isothermal");
    if thermal {
        return bad("input files have no heating; add --isothermal");
    }
    let (rows, dim) = (4 * n, shape.dim());
    let up = dim - 1; // direction of the bar
    let (coords, conn) = shape.mesh(n, rows, |row| height(row / rows as f64), initial_radius);
    let data = GlobalData::new(dim, dim, coords)?;
    let symmetry = shape.symmetry(&data);

    let mut s = String::new();
    // at most 16 entries per line
    let lines = |v: Vec<String>, end: &str| {
        let v: Vec<String> = v.chunks(12).map(|c| c.join(", ")).collect();
        v.join(end)
    };
    let labels = |nodes: Vec<usize>| -> String {
        lines(nodes.iter().map(|i| (i + 1).to_string()).collect(), "\n")
    };
    let at = |x: f64| -> Vec<usize> {
        (0..data.num_nodes())
            .filter(|&i| (data.coords().get(i, up) - x).abs() < 1e-9)
            .collect()
    };
    let (name, option) = match material {
        Material::Mises => ("von Mises plasticity", "--mises"),
        Material::JohnsonCook => ("Johnson-Cook plasticity", "--johnson-cook"),
        Material::Gtn => ("plasticity with voids (GTN)", "--gtn"),
    };
    let mut text = |t: String| writeln!(s, "{t}").expect("writing to a string");
    text(format!(
        "*HEADING\nNecking of a round steel bar, {name} (mm, N, s, MPa)"
    ));
    text(match dim {
        2 => "** Upper half, axisymmetric. The force is the vertical reaction at the end.".into(),
        _ => "** A quarter of the upper half. The force is 4 times the vertical reaction at\n\
              ** the end."
            .to_string(),
    });
    text(format!(
        "** Written by the example necking with {option} --inp. Run with"
    ));
    text("**   cargo run --release -- -i <this file>".into());
    text("*NODE".into());
    for i in 0..data.num_nodes() {
        let x: Vec<String> = (0..dim)
            .map(|c| format!("{:.9}", data.coords().get(i, c)))
            .collect();
        text(format!("{}, {}", i + 1, x.join(", ")));
    }
    text(format!("*ELEMENT, TYPE={element}, ELSET=BAR"));
    for (e, nodes) in conn.chunks(shape.num_nodes()).enumerate() {
        let v = std::iter::once(e as u32).chain(nodes.iter().copied());
        text(lines(v.map(|n| (n + 1).to_string()).collect(), ",\n"));
    }
    for c in 0..up {
        let nodes = symmetry.iter().filter(|&d| d % dim == c).map(|d| d / dim);
        text(format!(
            "*NSET, NSET=SYMMETRY{}\n{}",
            c + 1,
            labels(nodes.collect())
        ));
    }
    text(format!("*NSET, NSET=MIDDLE\n{}", labels(at(0.0))));
    text(format!("*NSET, NSET=END\n{}", labels(at(HALF_LENGTH))));
    text("*SOLID SECTION, ELSET=BAR, MATERIAL=STEEL\n*MATERIAL, NAME=STEEL".into());
    let young = match material {
        Material::JohnsonCook => JC_YOUNG,
        _ => YOUNG,
    };
    text(format!("*ELASTIC\n{young:?}, {POISSON:?}"));
    if material == Material::JohnsonCook {
        let j = JC_STEEL;
        text("** A, B, n, m, melting and transition temperature: no effect of temperature".into());
        text(format!(
            "*PLASTIC, HARDENING=JOHNSON COOK\n{:?}, {:?}, {:?}, 0., 0., 0.",
            j.a, j.b, j.n
        ));
        text(format!(
            "** C, reference strain rate\n*RATE DEPENDENT, TYPE=JOHNSON COOK\n{:?}, {:?}",
            j.c, j.rate0
        ));
    } else {
        text("** yield stress, plastic strain\n*PLASTIC".into());
        let far = 10.0; // the curve is a straight line from the last but one point on
        for (y, p) in curve().into_iter().chain([(yield_stress(far), far)]) {
            text(format!("{y:.9}, {p:.12}"));
        }
    }
    if material == Material::Gtn {
        let v = necking_gtn::voids()?;
        text(format!(
            "** q1, q2, q3\n*POROUS METAL PLASTICITY, RELATIVE DENSITY={:?}\n{:?}, {:?}, {:?}",
            1.0 - v.initial_porosity,
            v.q1,
            v.q2,
            v.q3
        ));
        if v.nucleated_porosity > 0.0 {
            text(format!(
                "** mean strain, standard deviation, volume fraction\n*VOID NUCLEATION\n{:?}, {:?}, {:?}",
                v.nucleation_strain, v.nucleation_deviation, v.nucleated_porosity
            ));
        }
        if let Some((critical, failure)) = v.coalescence {
            text(format!(
                "** porosity at failure, critical porosity. Abaqus/Standard does not have this\n\
                 ** option, only Abaqus/Explicit.\n*POROUS FAILURE CRITERIA\n{failure:?}, {critical:?}"
            ));
        }
    }
    text("*BOUNDARY".into());
    for c in 1..=up {
        text(format!("SYMMETRY{c}, {c}, {c}"));
    }
    text(format!("MIDDLE, {dim}, {dim}"));
    let nlgeom = if shape.small_strain { "NO" } else { "YES" };
    let unsymmetric = if material == Material::Gtn {
        ", UNSYMM=YES"
    } else {
        ""
    };
    text(format!("*STEP, NLGEOM={nlgeom}, INC=10000{unsymmetric}"));
    let period = match material {
        Material::JohnsonCook => elongation / (2.0 * HALF_LENGTH * rate),
        _ => 1.0,
    };
    let size = period / steps as f64;
    text(format!(
        "*STATIC\n{size:.12e}, {period:.12e}, {:.1e}, {size:.12e}",
        1e-3 * size
    ));
    text(format!(
        "** half the elongation\n*BOUNDARY\nEND, {dim}, {dim}, {:?}",
        0.5 * elongation
    ));
    text("*NODE PRINT, NSET=END, TOTALS=YES\nRF".into());
    text("*OUTPUT, FIELD, VARIABLE=PRESELECT\n*END STEP".into());
    std::fs::write(file, s).map_err(|e| Error::Input(format!("cannot write {file}: {e}")))?;
    println!(
        "wrote {file}: {} {element} elements",
        conn.len() / shape.num_nodes()
    );
    Ok(())
}
