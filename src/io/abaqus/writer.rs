//! Writes a [`Model`] as an input file, with the keywords that the reader knows.

use super::shell::KIRCHHOFF_LOVE;
use super::{TYPES, element_type};
use crate::dynamics::LoadHistory;
use crate::error::{Error, Result};
use crate::materials::{CasmFlow, GtnParameters, JohnsonCookParameters};
use crate::model::{
    Amplitude, ElementType, Geostatic, Gravity, Law, Material, Model, Plasticity, Step,
    StepProcedure, StressField,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::Path;

/// Write `model` to a file; see [`to_text`].
pub fn write(model: &Model, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let text = to_text(model)?;
    std::fs::write(path, text)
        .map_err(|e| Error::Input(format!("cannot write {}: {e}", path.display())))
}

/// `model` as an Abaqus input file. [`parse`](super::parse) gives the same model back, up
/// to round-off: numbers have 13 digits, because CalculiX reads at most 20 characters.
///
/// The lines of the title become the heading. Reactions are requested for the nodes that
/// the step moves. Fails if the model has something that the reader does not know, such as
/// an element that Abaqus does not have.
pub fn to_text(model: &Model) -> Result<String> {
    let mut w = Writer {
        model,
        text: String::new(),
    };
    w.heading()?;
    w.mesh()?;
    for s in &model.sections {
        let (set, material) = (name(&s.elem_set)?, name(&s.material)?);
        if model.elem_types.first().is_some_and(|t| t.is_shell()) {
            w.line("** thickness, points through it");
            w.line(format!(
                "*SHELL SECTION, ELSET={set}, MATERIAL={material}, SECTION INTEGRATION=GAUSS"
            ));
            let points = model
                .shell_points
                .map_or(String::new(), |n| format!(" {n}"));
            w.line(format!("{},{points}", number(s.thickness)));
            continue;
        }
        w.line(format!("*SOLID SECTION, ELSET={set}, MATERIAL={material}"));
        if s.thickness != 1.0 {
            w.line(format!("{},", number(s.thickness)));
        }
    }
    for (n, m) in &model.materials {
        w.line(format!("*MATERIAL, NAME={}", name(n)?));
        w.material(m)
            .map_err(|e| Error::Input(format!("material '{n}': {e}")))?;
    }
    w.equations();
    for (n, a) in &model.amplitudes {
        w.amplitude(n, a)?;
    }
    w.contact()?;
    w.contact_pair()?;
    w.times()?;
    w.void_ratio()?;
    w.initial_stress()?;
    let (fixed, moved): (Vec<_>, Vec<_>) = model.constraints.iter().partition(|c| c.2 == 0.0);
    // dofs that only the step holds belong there
    let held = |c: &&(u32, usize, f64)| match &model.geostatic {
        None => true,
        Some(g) => g.fixed.contains(&(c.0, c.1)),
    };
    let (fixed, later): (Vec<_>, Vec<_>) = fixed.into_iter().partition(held);
    w.boundary(&fixed)?;
    if let Some(g) = &model.geostatic {
        w.geostatic(g, &fixed)?;
    }
    match &model.step {
        Some(s) => w.step(s, &moved, &later)?,
        None if moved.is_empty() && model.geostatic.is_none() => {}
        None => return err("a displacement other than zero, or a geostatic state, needs a step"),
    }
    Ok(w.text)
}

fn err<T>(m: impl std::fmt::Display) -> Result<T> {
    Err(Error::Input(format!("cannot write the model: {m}")))
}

/// Rounded to 13 digits, which takes at most 20 characters.
fn number(x: f64) -> String {
    let rounded: f64 = format!("{x:.12e}").parse().expect("just written");
    format!("{rounded:?}")
}
fn numbers<const N: usize>(x: [f64; N]) -> String {
    x.map(number).join(", ")
}
/// In quotes if it is not the same in upper case or has special characters.
fn name(s: &str) -> Result<String> {
    let plain = |c: char| c.is_ascii_uppercase() || c.is_ascii_digit() || "_-.".contains(c);
    if s.starts_with(|c: char| c.is_ascii_uppercase()) && s.chars().all(plain) {
        return Ok(s.to_string());
    }
    if s.is_empty() || s.contains(['"', '\n', '\r']) {
        return err(format!("bad name '{s}'"));
    }
    Ok(format!("\"{s}\""))
}
/// Labels, at most 12 per line; `end` ends a line that goes on.
fn labels(v: impl IntoIterator<Item = u32>, end: &str) -> String {
    let v: Vec<String> = v.into_iter().map(|n| n.to_string()).collect();
    let v: Vec<String> = v.chunks(12).map(|c| c.join(", ")).collect();
    v.join(end)
}

struct Writer<'a> {
    model: &'a Model,
    text: String,
}

impl Writer<'_> {
    fn line(&mut self, s: impl std::fmt::Display) {
        writeln!(self.text, "{s}").expect("writing to a string");
    }
    /// Label of a node.
    fn node(&self, n: u32) -> u32 {
        self.model.node_labels[n as usize]
    }
    fn elem(&self, e: u32) -> u32 {
        self.model.elem_labels[e as usize]
    }
    fn dim(&self) -> usize {
        self.model.elem_types.first().map_or(3, |t| t.dim())
    }

    fn heading(&mut self) -> Result<()> {
        let title = &self.model.title;
        if title.is_empty() {
            return Ok(());
        }
        if title.lines().any(|l| l.trim_start().starts_with('*')) {
            return err("a line of the title starts with '*'");
        }
        self.line(format!("*HEADING\n{title}"));
        Ok(())
    }

    fn mesh(&mut self) -> Result<()> {
        let m = self.model;
        if m.coords.len() != m.node_labels.len()
            || m.elements.len() != m.elem_labels.len()
            || m.elements.len() != m.elem_types.len()
        {
            return err("every node needs a label, and every element a label and a type");
        }
        self.line("*NODE");
        let flat = self.dim() == 2 && m.coords.iter().all(|x| x[2] == 0.0);
        for (n, (x, label)) in m.coords.iter().zip(&m.node_labels).enumerate() {
            if let Some(normal) = m.normals.get(&(n as u32)) {
                self.line(format!("{label}, {}, {}", numbers(*x), numbers(*normal)));
                continue;
            }
            let x = match flat {
                true => numbers([x[0], x[1]]),
                false => numbers(*x),
            };
            self.line(format!("{label}, {x}"));
        }

        // one block for neighbours of the same type, which are often a set
        let mut written = BTreeSet::new();
        let mut start = 0;
        for s in &m.nurbs {
            let elems = s.first_element..s.first_element + s.num_elements() as u32;
            let labels_follow = (elems.clone().zip(self.elem(s.first_element)..))
                .all(|(e, label)| self.elem(e) == label);
            if !labels_follow {
                return err("the labels of the elements of a NURBS surface are not in sequence");
            }
            let mut keyword = format!(
                "*NURBS SURFACE, TYPE={KIRCHHOFF_LOVE}, DEGREE={}, POINTS={}, FIRST ELEMENT={}",
                s.degree,
                s.size[0],
                self.elem(s.first_element)
            );
            let is_set = |n: &&String| m.elem_sets[*n].iter().copied().eq(elems.clone());
            if let Some(set) = m.elem_sets.keys().find(is_set) {
                keyword += &format!(", ELSET={}", name(set)?);
                written.insert(set);
            }
            self.line("** an extension of Prisma: control points, row by row");
            self.line(keyword);
            self.line(labels(s.nodes.iter().map(|&n| self.node(n)), "\n"));
        }
        if !m.nurbs_weights.is_empty() {
            self.line("** of the control points, 1 for all others\n*NURBS WEIGHT");
            for (&n, &w) in &m.nurbs_weights {
                self.line(format!("{}, {}", self.node(n), number(w)));
            }
        }
        for block in m.elem_types.chunk_by(|a, b| a == b) {
            let elems = start as u32..(start + block.len()) as u32;
            start += block.len();
            if let ElementType::KirchhoffLove { .. } = block[0] {
                let on_surfaces: usize = m.nurbs.iter().map(|s| s.num_elements()).sum();
                match on_surfaces == m.elements.len() {
                    true => break, // written above
                    false => return err("a Kirchhoff-Love element belongs to no NURBS surface"),
                }
            }
            let nlgeom = m.step.as_ref().is_some_and(|s| s.nlgeom);
            let mut ty = type_name(block[0], nlgeom)?;
            if m.pore_pressure {
                ty = pore_type(&ty)?;
            }
            let mut keyword = format!("*ELEMENT, TYPE={ty}");
            let is_set = |s: &&String| m.elem_sets[*s].iter().copied().eq(elems.clone());
            if let Some(s) = m.elem_sets.keys().find(is_set) {
                keyword += &format!(", ELSET={}", name(s)?);
                written.insert(s);
            }
            if block[0] == ElementType::Shell {
                self.line("** Reissner-Mindlin shell");
            }
            if block[0].num_nodes() == 15 {
                self.line("** an extension of Prisma: quartic triangles");
            }
            self.line(keyword);
            for e in elems {
                let mut nodes = m.elements[e as usize].clone();
                if nodes.len() != block[0].num_nodes() {
                    return err(format!(
                        "element {} has a wrong number of nodes",
                        self.elem(e)
                    ));
                }
                if nodes.len() == 27 {
                    // the order of the reader, reversed
                    let v = nodes.clone();
                    nodes[20..].copy_from_slice(&[26, 24, 25, 22, 21, 23, 20].map(|k| v[k]));
                }
                let v = std::iter::once(self.elem(e)).chain(nodes.iter().map(|&n| self.node(n)));
                self.line(labels(v, ",\n"));
            }
        }
        for (s, nodes) in &m.node_sets {
            self.set("NSET", s, nodes.iter().map(|&n| self.node(n)).collect())?;
        }
        for (s, elems) in m.elem_sets.iter().filter(|s| !written.contains(s.0)) {
            self.set("ELSET", s, elems.iter().map(|&e| self.elem(e)).collect())?;
        }
        Ok(())
    }
    fn set(&mut self, kind: &str, set: &str, members: Vec<u32>) -> Result<()> {
        self.line(format!("*{kind}, {kind}={}", name(set)?));
        if !members.is_empty() {
            self.line(labels(members, "\n"));
        }
        Ok(())
    }

    fn equations(&mut self) {
        if self.model.ties.is_empty() {
            return;
        }
        self.line("** equal degrees of freedom\n*EQUATION");
        for &((a, i), (b, j)) in &self.model.ties {
            let (a, b) = (self.node(a), self.node(b));
            self.line(format!("2\n{a}, {}, 1.0, {b}, {}, -1.0", i + 1, j + 1));
        }
    }

    fn material(&mut self, m: &Material) -> Result<()> {
        match m.law {
            None => {}
            Some(Law::Elastic { young, poisson }) => {
                self.line(format!("*ELASTIC\n{}", numbers([young, poisson])));
            }
            Some(Law::NeoHooke { young, poisson }) => {
                let mu = young / (2.0 * (1.0 + poisson));
                let k = young / (3.0 * (1.0 - 2.0 * poisson));
                self.line("** C10, D1\n*HYPERELASTIC, NEO HOOKE");
                self.line(numbers([mu / 2.0, 2.0 / k]));
            }
            Some(Law::CamClay { clay: c, ocr }) => {
                self.line("** an extension of Prisma: M, lambda, kappa, e0, nu");
                self.line(format!("*MODIFIED CAM CLAY, OCR={}", number(ocr)));
                self.line(numbers([c.m, c.lambda, c.kappa, c.void_ratio, c.poisson]));
            }
            Some(Law::Casm { soil: s, ocr }) => {
                let (flow, value) = match s.flow {
                    CasmFlow::K0(k0) => ("K0", Some(k0)),
                    CasmFlow::General(m) => ("GENERAL", Some(m)),
                    CasmFlow::Rowe => ("ROWE", None),
                };
                self.line("** an extension of Prisma: M, lambda, kappa, e0, nu, n, r, K0 or m of the flow rule");
                self.line(format!("*CASM, OCR={}, FLOW={flow}", number(ocr)));
                let v = numbers([s.m, s.lambda, s.kappa, s.void_ratio, s.poisson, s.n, s.r]);
                self.line(value.map_or(v.clone(), |x| format!("{v}, {}", number(x))));
            }
            Some(Law::HardeningSoil { soil: s, ocr }) => {
                self.line("** c, phi, psi, E50, Eoed, Eur, nu_ur, m\n** pref, K0, Rf");
                self.line(format!("*HARDENING SOIL, OCR={}", number(ocr)));
                let strength = [s.cohesion, s.friction_angle, s.dilation_angle];
                let stiffness = [s.e50, s.eoed, s.eur, s.poisson_ur, s.power];
                self.line(format!("{}, {}", numbers(strength), numbers(stiffness)));
                self.line(numbers([s.reference_pressure, s.k0_nc, s.failure_ratio]));
            }
        }
        match &m.plasticity {
            None => {}
            Some(Plasticity::Mises(curve)) => {
                self.line("** yield stress, plastic strain\n*PLASTIC");
                for &(stress, strain) in curve {
                    self.line(numbers([stress, strain]));
                }
            }
            Some(Plasticity::JohnsonCook(p)) => self.johnson_cook(p),
            Some(Plasticity::MohrCoulomb(p)) => {
                if p.cohesion.is_nan() {
                    return err("the cohesion is missing");
                }
                self.line("** friction angle, dilation angle\n*MOHR COULOMB");
                self.line(numbers([p.friction_angle, p.dilation_angle]));
                self.line("** cohesion, plastic strain\n*MOHR COULOMB HARDENING");
                self.line(numbers([p.cohesion, 0.0]));
            }
        }
        if let Some(v) = &m.voids {
            self.voids(v)?;
        }
        if let Some(u) = &m.user {
            let unsymm = if u.unsymmetric { ", UNSYMM" } else { "" };
            let count = u.constants.len();
            self.line(format!("*USER MATERIAL, CONSTANTS={count}{unsymm}"));
            for c in u.constants.chunks(8) {
                let c: Vec<String> = c.iter().map(|&c| number(c)).collect();
                self.line(c.join(", "));
            }
            if u.num_state > 0 {
                self.line(format!("*DEPVAR\n{}", u.num_state));
            }
        }
        if let Some(rho) = m.density {
            self.line(format!("*DENSITY\n{},", number(rho)));
        }
        if let Some(w) = &m.water {
            self.line("** hydraulic conductivity");
            self.line(format!(
                "*PERMEABILITY, SPECIFIC={}\n{},",
                number(w.unit_weight),
                number(w.permeability)
            ));
            if w.bulk_modulus.is_finite() {
                self.line("** of the grains (blank: rigid), of the water\n*POROUS BULK MODULI");
                self.line(format!(", {}", number(w.bulk_modulus)));
            }
        }
        Ok(())
    }
    fn johnson_cook(&mut self, p: &JohnsonCookParameters) {
        // all zero: temperature has no effect
        let (melt, transition) = (p.melting_temperature, p.reference_temperature);
        let thermal = match melt > transition {
            true => [p.m, melt, transition],
            false => [0.0; 3],
        };
        self.line("** A, B, n, m, melting and transition temperature");
        self.line("*PLASTIC, HARDENING=JOHNSON COOK");
        self.line(format!(
            "{}, {}",
            numbers([p.a, p.b, p.n]),
            numbers(thermal)
        ));
        let none = JohnsonCookParameters::default();
        if (p.c, p.rate0) != (none.c, none.rate0) {
            self.line("** C, reference strain rate\n*RATE DEPENDENT, TYPE=JOHNSON COOK");
            self.line(numbers([p.c, p.rate0]));
        }
    }
    fn voids(&mut self, v: &GtnParameters) -> Result<()> {
        if v.residual_strength != GtnParameters::default().residual_strength {
            return err("input files have no residual strength of failed material");
        }
        self.line(format!(
            "** q1, q2, q3\n*POROUS METAL PLASTICITY, RELATIVE DENSITY={}",
            number(1.0 - v.initial_porosity)
        ));
        self.line(numbers([v.q1, v.q2, v.q3]));
        if v.nucleated_porosity > 0.0 {
            self.line("** mean strain, standard deviation, volume fraction\n*VOID NUCLEATION");
            let (mean, deviation) = (v.nucleation_strain, v.nucleation_deviation);
            self.line(numbers([mean, deviation, v.nucleated_porosity]));
        }
        if let Some((critical, failure)) = v.coalescence {
            self.line(
                "** porosity at failure, critical porosity. Only Abaqus/Explicit has this option,\n\
                 ** not Abaqus/Standard.\n*POROUS FAILURE CRITERIA",
            );
            self.line(numbers([failure, critical]));
        }
        Ok(())
    }

    fn contact_pair(&mut self) -> Result<()> {
        let Some(c) = &self.model.contact_pair else {
            return Ok(());
        };
        for (n, faces) in [("SLAVE", &c.slave), ("MASTER", &c.master)] {
            self.line(format!("*SURFACE, NAME={n}, TYPE=ELEMENT"));
            for &(e, face) in faces {
                self.line(format!("{}, S{face}", self.elem(e)));
            }
        }
        self.line("*SURFACE INTERACTION, NAME=CONTACT");
        if c.friction > 0.0 {
            let slip = match c.creep {
                0.0 => String::new(),
                v => format!(", ELASTIC SLIP={}", number(v)),
            };
            self.line(format!("*FRICTION{slip}\n{}", number(c.friction)));
        }
        let mut more = String::new();
        if c.small_sliding {
            more += ", SMALL SLIDING";
        }
        if let Some(reach) = c.reach {
            self.line("** REACH is an extension of Prisma: surfaces further apart never touch");
            more += &format!(", REACH={}", number(reach));
        }
        self.line(format!(
            "*CONTACT PAIR, INTERACTION=CONTACT, TYPE=SURFACE TO SURFACE{more}\nSLAVE, MASTER"
        ));
        Ok(())
    }

    fn contact(&mut self) -> Result<()> {
        let Some(c) = &self.model.contact else {
            return Ok(());
        };
        let axes = "XYZ".chars().zip(c.mirrored).filter(|a| a.1).map(|a| a.0);
        let mirror = match axes.collect::<String>() {
            a if a.is_empty() => a,
            a => format!(", MIRROR={a}"),
        };
        self.line(
            "** an extension of Prisma: rigid plates, by node, normal and the side of the shell",
        );
        self.line(format!(
            "*SHELL SELF CONTACT, STIFFNESS={}{mirror}",
            number(c.stiffness)
        ));
        for &((n, axis), positive) in &c.plates {
            let side = if positive { "POSITIVE" } else { "NEGATIVE" };
            self.line(format!("{}, {}, {side}", self.node(n), axis + 1));
        }
        Ok(())
    }
    /// Time points.
    fn times(&mut self) -> Result<()> {
        let Some(s) = &self.model.step else {
            return Ok(());
        };
        if !s.time_points.is_empty() {
            self.line(format!(
                "** ends of the increments\n*TIME POINTS, NAME={INCREMENTS}"
            ));
            for t in s.time_points.chunks(8) {
                let t: Vec<_> = t.iter().map(|&t| number(t)).collect();
                self.line(t.join(", "));
            }
        }
        Ok(())
    }
    fn void_ratio(&mut self) -> Result<()> {
        let Some(e) = self.model.void_ratio else {
            return Ok(());
        };
        self.line("*INITIAL CONDITIONS, TYPE=RATIO");
        let all = self.model.coords.len();
        let set = self.model.node_sets.iter().find(|s| s.1.len() == all);
        let targets = match set {
            Some((s, _)) => vec![name(s)?],
            None => self.model.node_labels.iter().map(u32::to_string).collect(),
        };
        for t in targets {
            self.line(format!("{t}, {}", number(e)));
        }
        Ok(())
    }

    fn initial_stress(&mut self) -> Result<()> {
        for s in &self.model.initial_stress {
            let v = match s.stress {
                StressField::Uniform([xx, yy, zz, xy, yz, xz]) => {
                    self.line("** stresses 11, 22, 33, 12, 13, 23");
                    self.line("*INITIAL CONDITIONS, TYPE=STRESS");
                    numbers([xx, yy, zz, xy, xz, yz])
                }
                StressField::Layered { vertical, lateral } => {
                    self.line("** vertical stress and height at two points, horizontal / vertical");
                    self.line("*INITIAL CONDITIONS, TYPE=STRESS, GEOSTATIC");
                    let [(s1, h1), (s2, h2)] = vertical;
                    numbers([s1, h1, s2, h2, lateral[0], lateral[1]])
                }
            };
            for t in self.elem_targets(&s.elements)? {
                self.line(format!("{t}, {v}"));
            }
        }
        Ok(())
    }
    /// The set with these elements, or their labels.
    fn elem_targets(&self, elements: &[u32]) -> Result<Vec<String>> {
        match self.model.elem_sets.iter().find(|s| s.1 == elements) {
            Some((s, _)) => Ok(vec![name(s)?]),
            None => Ok(elements.iter().map(|&e| self.elem(e).to_string()).collect()),
        }
    }

    fn amplitude(&mut self, n: &str, a: &Amplitude) -> Result<()> {
        let n = name(n)?;
        let pairs = match a {
            Amplitude::Tabular(points) => {
                self.line(format!("** time, factor\n*AMPLITUDE, NAME={n}"));
                points
            }
            Amplitude::Periodic {
                frequency,
                start,
                constant,
                terms,
            } => {
                self.line(format!("*AMPLITUDE, NAME={n}, DEFINITION=PERIODIC"));
                let values = numbers([*frequency, *start, *constant]);
                self.line(format!("{}, {values}", terms.len()));
                terms
            }
        };
        for p in pairs.chunks(4) {
            let p: Vec<String> = p.iter().map(|p| numbers([p.0, p.1])).collect();
            self.line(p.join(", "));
        }
        Ok(())
    }

    /// `*BOUNDARY`, by sets where they have the same nodes. Returns these sets.
    fn boundary(&mut self, constraints: &[&(u32, usize, f64)]) -> Result<Vec<String>> {
        // nodes with the same amplitude, component and value; the bits, as numbers have no order
        type Key<'a> = (Option<&'a String>, usize, u64);
        let model = self.model;
        let mut groups: BTreeMap<Key, Vec<u32>> = BTreeMap::new();
        for &&(n, c, v) in constraints {
            let amplitude = model.constraint_amplitudes.get(&(n, c));
            (groups.entry((amplitude, c, v.to_bits())).or_default()).push(n);
        }
        let mut targets = Vec::new();
        let mut last = None;
        for ((amplitude, c, v), mut nodes) in groups {
            if last != Some(amplitude) {
                self.line(match amplitude {
                    None => "*BOUNDARY".to_string(),
                    Some(a) => format!("*BOUNDARY, AMPLITUDE={}", name(a)?),
                });
                last = Some(amplitude);
            }
            nodes.sort_unstable();
            let set = self.model.node_sets.iter().find(|s| *s.1 == nodes);
            let group = match set {
                Some((s, _)) => vec![name(s)?],
                None => (nodes.iter().map(|&n| self.node(n).to_string())).collect(),
            };
            let value = match f64::from_bits(v) {
                0.0 => String::new(),
                v => format!(", {}", number(v)),
            };
            // the pressure of the water
            let dof = match self.model.pore_pressure && c == self.dim() {
                true => 8,
                false => c + 1,
            };
            for t in &group {
                self.line(format!("{t}, {dof}, {dof}{value}"));
            }
            if let Some((set, _)) = set {
                targets.push(set.clone());
            }
        }
        Ok(targets)
    }

    /// Loads of a step.
    fn loads(
        &mut self,
        point_loads: &[(u32, usize, f64)],
        gravity: &[Gravity],
        op: &str,
    ) -> Result<()> {
        if !point_loads.is_empty() || !op.is_empty() {
            self.line(format!("*CLOAD{op}"));
            for &(n, c, f) in point_loads {
                self.line(format!("{}, {}, {}", self.node(n), c + 1, number(f)));
            }
        }
        if !op.is_empty() {
            self.line("*DLOAD, OP=NEW"); // removes all
        }
        for g in gravity {
            let size = g.acceleration.iter().map(|a| a * a).sum::<f64>().sqrt();
            if size == 0.0 {
                continue;
            }
            self.line("*DLOAD");
            let [x, y, z] = g.acceleration.map(|a| a / size);
            let load = numbers([size, x, y, z]);
            let all = g.elements.len() == self.model.elements.len();
            let targets = match all {
                true => vec![String::new()],
                false => self.elem_targets(&g.elements)?,
            };
            for t in targets {
                self.line(format!("{t}, GRAV, {load}"));
            }
        }
        Ok(())
    }

    /// The step that holds the initial stress. `fixed` is held already.
    fn geostatic(&mut self, g: &Geostatic, fixed: &[&(u32, usize, f64)]) -> Result<()> {
        let nlgeom = self.nlgeom(self.model.step.as_ref().is_some_and(|s| s.nlgeom));
        self.line("** The loads that hold the initial stress");
        self.line(format!("*STEP, NAME=INITIAL{nlgeom}\n*GEOSTATIC"));
        let fixed: BTreeSet<_> = fixed.iter().map(|c| (c.0, c.1)).collect();
        let more = g.fixed.iter().filter(|c| !fixed.contains(c));
        let more: Vec<_> = more.map(|&(n, c)| (n, c, 0.0)).collect();
        self.boundary(&more.iter().collect::<Vec<_>>())?;
        self.loads(&g.point_loads, &g.gravity, "")?;
        self.line("*END STEP");
        Ok(())
    }
    /// Further parameters of `*STEP`.
    fn nlgeom(&self, on: bool) -> String {
        let nlgeom = if on { "YES" } else { "NO" };
        let unsymmetric = match self.model.is_unsymmetric() {
            true => ", UNSYMM=YES",
            false => "",
        };
        let inc = self.model.step.as_ref().and_then(|s| s.max_increments);
        format!(
            ", NLGEOM={nlgeom}, INC={}{unsymmetric}",
            inc.unwrap_or(10000)
        )
    }

    /// `later` are zero displacements that begin with this step.
    fn step(
        &mut self,
        s: &Step,
        moved: &[&(u32, usize, f64)],
        later: &[&(u32, usize, f64)],
    ) -> Result<()> {
        let (step, more) = (name(&s.name)?, self.nlgeom(s.nlgeom));
        let amplitude = match s.load_history {
            None => "",
            Some(LoadHistory::Ramp) => ", AMPLITUDE=RAMP",
            Some(LoadHistory::Step) => ", AMPLITUDE=STEP",
        };
        self.line(format!("*STEP, NAME={step}{more}{amplitude}"));
        let i = s.increments;
        let times = numbers([i.initial, i.period, i.min, i.max]);
        self.line(match s.procedure {
            StepProcedure::Static if s.fixed_increments => format!("*STATIC, DIRECT\n{times}"),
            StepProcedure::Static => format!("*STATIC\n{times}"),
            StepProcedure::Consolidation => format!("*SOILS, CONSOLIDATION\n{times}"),
            // ends when all of the load acts
            StepProcedure::Riks => format!("*STATIC, RIKS\n{times}, 1.0"),
            StepProcedure::DynamicImplicit => format!("*DYNAMIC\n{times}"),
            // the program chooses the other increments
            StepProcedure::DynamicExplicit if i.max < i.period => {
                let (period, max) = (number(i.period), number(i.max));
                format!("*DYNAMIC, EXPLICIT\n, {period}, , {max}")
            }
            StepProcedure::DynamicExplicit => {
                format!("*DYNAMIC, EXPLICIT\n, {}", number(i.period))
            }
        });
        self.boundary(later)?;
        let moved = self.boundary(moved)?;
        // the loads of the geostatic step stay, unless they are removed
        let (mut op, model) = ("", self.model);
        let mut same = false;
        if let Some(g) = &model.geostatic {
            op = ", OP=NEW";
            same = (&g.point_loads, &g.gravity) == (&s.point_loads, &s.gravity);
        }
        if !same {
            self.loads(&s.point_loads, &s.gravity, op)?;
        }
        for curve in &s.load_curves {
            // Abaqus wants the same `OP` everywhere
            let op = if same { "" } else { op };
            self.line(format!("*CLOAD{op}, AMPLITUDE={}", name(&curve.amplitude)?));
            for &(n, c, f) in &curve.loads {
                self.line(format!("{}, {}, {}", self.node(n), c + 1, number(f)));
            }
        }
        let mut reaction_sets: BTreeSet<String> =
            self.model.reaction_force_sets.iter().cloned().collect();
        reaction_sets.extend(moved);
        for set in reaction_sets {
            self.line(format!("*NODE PRINT, NSET={}, TOTALS=YES\nRF", name(&set)?));
        }
        let points = match s.time_points.is_empty() {
            true => String::new(),
            false => format!(", TIME POINTS={INCREMENTS}"),
        };
        self.line(format!(
            "*OUTPUT, FIELD, VARIABLE=PRESELECT{points}\n*END STEP"
        ));
        Ok(())
    }
}

/// Name of the time points that end the increments.
const INCREMENTS: &str = "INCREMENTS";

/// The type with pore pressure.
fn pore_type(ty: &str) -> Result<String> {
    let name = format!("{ty}P");
    match super::without_pressure(&name) {
        Some(_) => Ok(name),
        None => err(format!("Abaqus has no element {name}")),
    }
}

/// The type, and `BBAR` or `FBAR` if the element has the average volume change.
fn type_name(ty: ElementType, nlgeom: bool) -> Result<String> {
    let known = |t: &&&str| element_type(t).is_some_and(|e| e.0 == ty);
    let averaged = |t: &&&str| {
        matches!(**t, "C3D8" | "CPE4" | "CAX4")
            && element_type(t).is_some_and(|e| e.0.mean_dilatation() == ty)
    };
    match (TYPES.iter().find(known), TYPES.iter().find(averaged)) {
        (Some(t), _) => Ok(t.to_string()),
        (_, Some(t)) => Ok(format!("{t}, {}", if nlgeom { "FBAR" } else { "BBAR" })),
        (None, None) => err(format!("Abaqus has no element like {ty:?}")),
    }
}
