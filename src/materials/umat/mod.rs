//! User subroutine UMAT of Abaqus/Standard, in small strain, on the CPU.
//!
//! [`UserLibrary::open`] compiles and loads the Fortran file, and [`Umat`] is a constitutive
//! law that calls it. In the program this is `prisma --i job.inp --umat my_umat.f`.
//!
//! # What the subroutine gets
//!
//! | Argument | |
//! |---|---|
//! | `STRESS`, `STATEV`, `SSE`, `SPD`, `SCD` | at the start of the increment, to be updated |
//! | `STRAN`, `DSTRAN` | strain at the start and its increment, shear as engineering strain |
//! | `DDSDDE` | zero on entry; the tangent on exit |
//! | `NDI`, `NSHR`, `NTENS` | 3, 3, 6 in 3-D; 3, 1, 4 in plane strain and for axisymmetric elements |
//! | `TIME`, `DTIME`, `KINC` | step and total time at the start of the increment; its length and number |
//! | `JSTEP` | number of the step, which is 2 after one with `*GEOSTATIC`; static procedure; small strain |
//! | `CMNAME` | name of the material, upper case, padded with blanks to 80 characters |
//! | `PROPS`, `NPROPS`, `NSTATV` | from `*USER MATERIAL` and `*DEPVAR` |
//! | `COORDS`, `CELENT` | position of the point; cube root of the volume or square root of the area of the element, half of it in quadratic elements |
//! | `NOEL`, `NPT` | label of the element in the input file; number of the point, which follows the order of this program |
//! | `PNEWDT` | 1; a smaller value on exit discards the increment, which is then halved |
//! | `DROT`, `DFGRD0`, `DFGRD1` | the unit matrix, as strains are small |
//! | `TEMP`, `DTEMP`, `PREDEF`, `DPRED` | zero: there is no temperature and no predefined field |
//! | `LAYER`, `KSPT` | 1 |
//!
//! Components are in Abaqus' order 11, 22, 33, 12, 13, 23. `RPL`, `DDSDDT`, `DRPLDE` and
//! `DRPLDT` are ignored.
//!
//! The subroutine must give the same result whenever it is called with the same arguments.
//! It is called several times for each increment, also once after it has converged.
//!
//! # Routines that it can call
//!
//! `SINV`, `SPRINC`, `SPRIND`, `ROTSIG`, `XIT`, `STDB_ABQERR`, `GETJOBNAME` and `GETOUTDIR`,
//! and `ABA_PARAM.INC` can be included. Others, such as `GETVRM`, and other user subroutines,
//! such as `SDVINI`, are not there. State variables are zero at the start.

mod library;
pub use library::UserLibrary;

use crate::constitutive::{ConstitutiveLaw, CpuConstitutiveLaw, MaterialPoint};
use crate::data::GlobalData;
use crate::elements::Solid;
use crate::error::Result;
use crate::field::FieldSpec;
use crate::kernel::ElementKernel;
use library::Call;
use std::ops::Range;
use std::sync::{Arc, RwLock};

/// Global field with the step time and total time at the start of the increment, the number
/// of the increment and that of the step. Set it, and `time_increment`, before each increment.
pub const INCREMENT: &str = "umat_increment";

/// Abaqus' component of each component here, and the other way round.
const ORDER: [usize; 6] = [0, 1, 2, 3, 5, 4];
/// History in front of `STATEV`: stress, strain and three energies.
const OWN_STATE: usize = 15;

/// A material with a user subroutine: `*USER MATERIAL` and `*DEPVAR`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UserMaterial {
    /// `PROPS`
    pub constants: Vec<f64>,
    /// `NSTATV`
    pub num_state: usize,
    /// Whether the tangent is unsymmetric. Otherwise its symmetric part is used.
    pub unsymmetric: bool,
}

/// What the subroutine is told about an element.
#[derive(Clone, Debug, Default)]
struct ElementInfo {
    label: u32,
    length: f64,
    points: Vec<[f64; 3]>,
}

/// Constitutive law that calls a UMAT, see the [module docs](self). Small strain, 3-D, plane
/// strain and axisymmetric, host only.
///
/// The state variables appear as element fields `SDV1`, `SDV2`, ..., averaged over the element.
#[derive(Clone)]
pub struct Umat {
    name: String,
    material_name: String,
    library: Arc<UserLibrary>,
    material: UserMaterial,
    outputs: Vec<String>,
    /// By element; shared, because elements are described after they have got their law.
    elements: Arc<RwLock<Vec<ElementInfo>>>,
}

impl Umat {
    /// `name` is the `CMNAME` that the subroutine gets. The law is called `umat_<name>`, so
    /// use one law for all elements of a material.
    pub fn new(library: Arc<UserLibrary>, name: &str, material: UserMaterial) -> Self {
        let ident = |c: char| match c.is_ascii_alphanumeric() {
            true => c.to_ascii_lowercase(),
            false => '_',
        };
        Self {
            name: format!("umat_{}", name.chars().map(ident).collect::<String>()),
            material_name: name.to_ascii_uppercase(),
            library,
            outputs: (1..=material.num_state)
                .map(|i| format!("SDV{i}"))
                .collect(),
            material,
            elements: Arc::default(),
        }
    }
    /// The same with a number behind the name, if two names differ only in special characters.
    pub(crate) fn with_suffix(mut self, i: usize) -> Self {
        self.name += &format!("_{i}");
        self
    }

    /// Set `NOEL`, `COORDS` and `CELENT` of these elements. Without it they are the index of
    /// the element plus one, the origin and 1.
    pub fn describe_elements(
        &self,
        data: &GlobalData,
        element: &Solid,
        elems: Range<usize>,
        label: impl Fn(usize) -> u32,
    ) {
        let shape = element.shape();
        let quadratic = !matches!(shape.num_nodes(), 3 | 4) && shape.name() != "h8";
        let mut info = self.elements.write().unwrap_or_else(|e| e.into_inner());
        let len = info.len().max(elems.end);
        info.resize(len, ElementInfo::default());
        for e in elems {
            let x: Vec<[f64; 3]> = (data.element_nodes(e).iter())
                .map(|&n| {
                    let x = data.coords().entity(n as usize);
                    [0, 1, 2].map(|c| x.get(c).copied().unwrap_or(0.0))
                })
                .collect();
            let size: f64 = (shape.nodal_volumes(&x, false)).map_or(0.0, |v| v.iter().sum());
            let length = size.powf(1.0 / shape.dim() as f64);
            info[e] = ElementInfo {
                label: label(e),
                length: if quadratic { 0.5 * length } else { length },
                points: element.integration_points(data, e),
            };
        }
    }

    /// Stress of an element at the start, a function of the position, in the order
    /// xx, yy, zz, xy, yz, xz with tension positive.
    pub fn set_initial_stress(
        &self,
        data: &mut GlobalData,
        element: &Solid,
        elem: usize,
        stress: impl Fn([f64; 3]) -> [f64; 6],
    ) -> Result<()> {
        let n = self.num_state();
        let points = element.integration_points(data, elem);
        for field in ["state", "state_old"] {
            let name = format!("{}_{field}", ElementKernel::name(element));
            let state = data.field_mut(&name)?.entity_mut(elem);
            for (state, &x) in state.chunks_mut(n).zip(&points) {
                state[..6].copy_from_slice(&stress(x));
            }
        }
        Ok(())
    }
}

impl ConstitutiveLaw for Umat {
    fn name(&self) -> &str {
        &self.name
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            FieldSpec::global("time_increment", 1),
            FieldSpec::global(INCREMENT, 4),
        ]
    }
    fn num_state(&self) -> usize {
        OWN_STATE + self.material.num_state
    }
    fn averages(&self) -> Vec<(&str, usize)> {
        let names = self.outputs.iter().enumerate();
        names.map(|(i, n)| (n.as_str(), OWN_STATE + i)).collect()
    }
    /// Does not compile; the error names the reason.
    fn wgsl(&self) -> String {
        "fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    (*mp).stress[0] = a_umat_runs_only_on_the_cpu;
}"
        .into()
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        Some(self)
    }
}

impl CpuConstitutiveLaw for Umat {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        let global = |name: &str, c: usize| data.field(name).map_or(0.0, |f| f.get(0, c));
        let nshr = if data.dim == 2 { 1 } else { 3 };
        let ntens = 3 + nshr;
        let to_abaqus = |v: &[f64]| -> [f64; 6] {
            std::array::from_fn(|i| if i < ntens { v[ORDER[i]] } else { 0.0 })
        };
        let old = mp.state.clone();
        let (own, _) = old.split_at(OWN_STATE);
        let (stress, strain) = (&own[..6], &own[6..12]);
        let dstrain: [f64; 6] = std::array::from_fn(|i| mp.strain[i] - strain[i]);

        let elements = self.elements.read().unwrap_or_else(|e| e.into_inner());
        let info = elements.get(mp.elem).filter(|i| !i.points.is_empty());
        let mut call = Call {
            stress: to_abaqus(stress),
            statev: &mut mp.state[OWN_STATE..],
            ddsdde: [0.0; 36],
            energies: [own[12], own[13], own[14]],
            strain: to_abaqus(strain),
            dstrain: to_abaqus(&dstrain),
            time: [global(INCREMENT, 0), global(INCREMENT, 1)],
            dtime: global("time_increment", 0),
            name: &self.material_name,
            nshr,
            props: &self.material.constants,
            coords: info.map_or([0.0; 3], |i| i.points[mp.qp]),
            length: info.map_or(1.0, |i| i.length),
            element: info.map_or(mp.elem + 1, |i| i.label as usize),
            point: mp.qp + 1,
            step: (global(INCREMENT, 3) as usize).max(1),
            increment: (global(INCREMENT, 2) as usize).max(1),
        };
        let accepted = self.library.call(&mut call);
        let (new, d, energies) = (call.stress, call.ddsdde, call.energies);

        for i in 0..ntens {
            mp.stress[ORDER[i]] = new[i];
            for j in 0..ntens {
                let (ij, ji) = (d[i + ntens * j], d[j + ntens * i]);
                mp.tangent[ORDER[i]][ORDER[j]] = match self.material.unsymmetric {
                    true => ij,
                    false => 0.5 * (ij + ji),
                };
            }
        }
        mp.state[..6].copy_from_slice(&mp.stress);
        mp.state[6..12].copy_from_slice(&mp.strain);
        mp.state[12..OWN_STATE].copy_from_slice(&energies);
        if !accepted {
            mp.stress = [f64::NAN; 6]; // Newton's method fails
        }
    }
}
