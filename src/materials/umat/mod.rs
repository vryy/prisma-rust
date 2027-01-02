//! User subroutine UMAT of Abaqus/Standard.
//!
//! [`UserLibrary::open`] compiles and loads the Fortran file, and [`Umat`] is a constitutive
//! law that calls it. In the program this is `prisma --i job.inp --umat my_umat.f`.
//!
//! The subroutine runs on the CPU. For an assembly on the GPU the host evaluates all points
//! first and sends stress and tangent to the device, see [`ConstitutiveLaw::host`]. With
//! `nvfortran` and an NVIDIA GPU it can do this on the GPU, see [`UserLibrary::use_nvidia`].
//!
//! # What the subroutine gets
//!
//! | Argument | |
//! |---|---|
//! | `STRESS`, `STATEV`, `SSE`, `SPD`, `SCD` | at the start of the increment, to be updated |
//! | `STRAN`, `DSTRAN` | strain at the start and its increment, shear as engineering strain; with `NLGEOM` the logarithmic strain, see [below](#finite-strain) |
//! | `DDSDDE` | zero on entry; the tangent on exit |
//! | `NDI`, `NSHR`, `NTENS` | 3, 3, 6 in 3-D; 3, 1, 4 in plane strain and for axisymmetric elements |
//! | `TIME`, `DTIME`, `KINC` | step and total time at the start of the increment; its length and number |
//! | `JSTEP` | number of the step, which is 2 after one with `*GEOSTATIC`; static procedure; 1 with `NLGEOM`, else 0 |
//! | `CMNAME` | name of the material, upper case, padded with blanks to 80 characters |
//! | `PROPS`, `NPROPS`, `NSTATV` | from `*USER MATERIAL` and `*DEPVAR` |
//! | `COORDS`, `CELENT` | position of the point, with `NLGEOM` at the end of the increment; cube root of the volume or square root of the area of the undeformed element, half of it in quadratic elements |
//! | `NOEL`, `NPT` | label of the element in the input file; number of the point, which follows the order of this program |
//! | `PNEWDT` | 1; a smaller value on exit discards the increment, which is then halved |
//! | `DROT`, `DFGRD0`, `DFGRD1` | with `NLGEOM` the rotation of the increment, and the deformation gradient at its start and end; otherwise the unit matrix |
//! | `TEMP`, `DTEMP`, `PREDEF`, `DPRED` | zero: there is no temperature and no predefined field |
//! | `LAYER`, `KSPT` | 1 |
//!
//! Components are in Abaqus' order 11, 22, 33, 12, 13, 23. `RPL`, `DDSDDT`, `DRPLDE` and
//! `DRPLDT` are ignored.
//!
//! The subroutine must give the same result whenever it is called with the same arguments.
//! It is called several times for each increment, also once after it has converged.
//!
//! # Finite strain
//!
//! With `NLGEOM`, [`Umat::finite_strain`], the subroutine works with the Cauchy stress in fixed
//! axes. The deformation of an increment is split as `F1 F0^-1 = V R`. Before the call, `STRESS`
//! and `STRAN` are turned by `R`, which is also `DROT`, and `DSTRAN` is `ln V`. State variables
//! that are tensors have to be turned by the subroutine itself, with `ROTSIG`.
//!
//! So `STRAN` is the logarithmic strain if the principal axes stay the same, and any rotation in
//! a single increment is exact. Abaqus finds `R` by the method of Hughes and Winget, as far as
//! known; the two agree for small increments.
//!
//! `DDSDDE` is that of the Jaumann rate of the Kirchhoff stress, divided by `J`, as in Abaqus:
//! for a law that gives the stress from `DSTRAN`, the derivative of one by the other. The
//! geometric terms are added here. The tangent is exact for a law that gives the stress from
//! `DFGRD1`; for the others the error goes to zero with the increment, and affects only how
//! fast Newton's method converges.
//!
//! # Routines that it can call
//!
//! `SINV`, `SPRINC`, `SPRIND`, `ROTSIG`, `XIT`, `STDB_ABQERR`, `GETJOBNAME` and `GETOUTDIR`,
//! and `ABA_PARAM.INC` can be included. Others, such as `GETVRM`, and other user subroutines,
//! such as `SDVINI`, are not there. State variables are zero at the start.

mod library;
mod nvidia;
pub use library::UserLibrary;

use crate::constitutive::{ConstitutiveLaw, CpuConstitutiveLaw, HostLaw, MaterialPoint};
use crate::data::{GlobalData, names};
use crate::elements::Solid;
use crate::error::Result;
use crate::field::FieldSpec;
use crate::kernel::ElementKernel;
use crate::kinematics::{IDENTITY, StrainMeasure};
use crate::tensor::{Mat3, cofactor, det, eigen_symmetric, mat3, mul, transpose, voigt_strain};
use library::Call;
use rayon::prelude::*;
use std::ops::Range;
use std::sync::{Arc, RwLock};

/// Global field with the step time and total time at the start of the increment, the number
/// of the increment and that of the step. Set it, and `time_increment`, before each increment.
pub const INCREMENT: &str = "umat_increment";

/// Abaqus' component of each component here, and the other way round.
const ORDER: [usize; 6] = [0, 1, 2, 3, 5, 4];
/// History in front of `STATEV`: stress, strain and three energies.
const OWN_STATE: usize = 15;
/// In finite strain `F - I` comes behind them, row by row.
const FINITE_STATE: usize = OWN_STATE + 9;
/// Matrix indices of the components xx, yy, zz, xy, yz, xz.
const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)];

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
    /// Shape functions at the points, the same for all elements of a kind.
    shape: Arc<Vec<Vec<f64>>>,
}

/// Constitutive law that calls a UMAT, see the [module docs](self). 3-D, plane strain
/// and axisymmetric. For small strain, or with [`finite_strain`](Self::finite_strain)
/// for [`UpdatedLagrangian`](crate::UpdatedLagrangian).
///
/// The state variables appear as element fields `SDV1`, `SDV2`, ..., averaged over the element.
#[derive(Clone)]
pub struct Umat {
    name: String,
    material_name: String,
    library: Arc<UserLibrary>,
    material: UserMaterial,
    outputs: Vec<String>,
    finite: bool,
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
            finite: false,
            elements: Arc::default(),
        }
    }
    /// For large strain and rotation, as with `NLGEOM` in Abaqus.
    pub fn finite_strain(mut self) -> Self {
        self.finite = true;
        self
    }
    /// Number of history variables in front of `STATEV`.
    fn own_state(&self) -> usize {
        if self.finite { FINITE_STATE } else { OWN_STATE }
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
        let values = Arc::new(element.shape_values());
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
                shape: values.clone(),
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
    fn accepts(&self, measure: StrainMeasure) -> bool {
        measure
            == match self.finite {
                true => StrainMeasure::Almansi,
                false => StrainMeasure::Small,
            }
    }
    fn fields(&self) -> Vec<FieldSpec> {
        vec![
            FieldSpec::global("time_increment", 1),
            FieldSpec::global(INCREMENT, 4).host_only(),
        ]
    }
    fn num_state(&self) -> usize {
        self.own_state() + self.material.num_state
    }
    fn averages(&self) -> Vec<(&str, usize)> {
        let names = self.outputs.iter().enumerate();
        names
            .map(|(i, n)| (n.as_str(), self.own_state() + i))
            .collect()
    }
    fn host(&self) -> Option<HostLaw> {
        Some(HostLaw {
            parallel: self.library.is_parallel(),
            symmetric: !self.material.unsymmetric,
        })
    }
    /// Only for elements that cannot take the results from the host, see
    /// [`host`](ConstitutiveLaw::host). Does not compile; the error names the reason.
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

/// Deformation of an increment, `F1 F0^-1 = V R`.
struct Increment {
    start: Mat3,
    end: Mat3,
    rotation: Mat3,
    /// `ln V`, engineering shear.
    strain: [f64; 6],
}

impl Increment {
    /// From the committed `F0 - I`. `None` if the point is inverted.
    fn new(old: &[f64], end: &Mat3) -> Option<Self> {
        let start = mat3(|i, j| old[3 * i + j] + IDENTITY[i][j]);
        let j0 = det(&start);
        let inverse = transpose(&cofactor(&start)).map(|r| r.map(|v| v / j0));
        // g = F1 F0^-1 - I, and V^2 - I = g + g^T + g g^T without cancellation
        let g = mul(&mat3(|i, j| end[i][j] - start[i][j]), &inverse);
        let ggt = mul(&g, &transpose(&g));
        let b = mat3(|i, j| g[i][j] + g[j][i] + ggt[i][j]);
        let valid = j0 > 0.0 && det(end) > 0.0 && b.as_flattened().iter().all(|b| b.is_finite());
        if !valid {
            return None;
        }
        let (b, axes) = eigen_symmetric(&b);
        if b.iter().any(|&b| b <= -1.0) {
            return None;
        }
        let tensor =
            |f: [f64; 3]| mat3(|i, j| (0..3).map(|a| f[a] * axes[a][i] * axes[a][j]).sum());
        let inverse_stretch = tensor(b.map(|b| (1.0 + b).sqrt().recip()));
        Some(Self {
            start,
            end: *end,
            rotation: mul(&inverse_stretch, &mat3(|i, j| g[i][j] + IDENTITY[i][j])),
            strain: voigt_strain(&tensor(b.map(|b| 0.5 * b.ln_1p()))),
        })
    }
    /// `R a R^T`; `shear` is 1 for a stress and 2 for a strain with engineering shear.
    fn rotate(&self, a: &[f64], shear: f64) -> [f64; 6] {
        let t = mat3(|i, j| {
            let c = PAIRS.iter().position(|&p| p == (i.min(j), i.max(j)));
            let c = c.expect("every pair is listed");
            a[c] / if c < 3 { 1.0 } else { shear }
        });
        let t = mul(&mul(&self.rotation, &t), &transpose(&self.rotation));
        let mut a = PAIRS.map(|(i, j)| t[i][j]);
        a[3..].iter_mut().for_each(|a| *a *= shear);
        a
    }
}

/// From the moduli of the Jaumann rate to those of the Truesdell rate, which the element
/// needs: `c : d = C : d - d s - s d`.
fn truesdell(tangent: &mut [[f64; 6]; 6], stress: &[f64; 6]) {
    let s = [
        [stress[0], stress[3], stress[5]],
        [stress[3], stress[1], stress[4]],
        [stress[5], stress[4], stress[2]],
    ];
    for (n, &(k, l)) in PAIRS.iter().enumerate() {
        // unit strain of this component
        let d = mat3(|i, j| match (i, j) {
            (i, j) if (i, j) == (k, l) && k == l => 1.0,
            (i, j) if (i, j) == (k, l) || (j, i) == (k, l) => 0.5,
            _ => 0.0,
        });
        let ds = mul(&d, &s);
        for (row, &(i, j)) in tangent.iter_mut().zip(&PAIRS) {
            row[n] -= ds[i][j] + ds[j][i];
        }
    }
}

impl Umat {
    /// The arguments for a point, and the strain at the end of the increment. `None` if the
    /// point is inverted.
    fn prepare(&self, data: &GlobalData, mp: &MaterialPoint) -> Option<(Call<'_>, [f64; 6])> {
        let global = |name: &str, c: usize| data.field(name).map_or(0.0, |f| f.get(0, c));
        let nshr = if data.dim == 2 { 1 } else { 3 };
        let ntens = 3 + nshr;
        let to_abaqus = |v: &[f64]| -> [f64; 6] {
            std::array::from_fn(|i| if i < ntens { v[ORDER[i]] } else { 0.0 })
        };
        let own_state = self.own_state();
        let own = mp.state[..own_state].to_vec();
        let mut stress: [f64; 6] = own[..6].try_into().expect("six components");
        let mut strain: [f64; 6] = own[6..12].try_into().expect("six components");
        let mut dstrain: [f64; 6] = std::array::from_fn(|i| mp.strain[i] - strain[i]);
        let mut deformation = [IDENTITY; 3];
        if self.finite {
            let inc = Increment::new(&own[OWN_STATE..], &mp.def_grad)?;
            stress = inc.rotate(&stress, 1.0);
            strain = inc.rotate(&strain, 2.0);
            dstrain = inc.strain;
            deformation = [inc.rotation, inc.start, inc.end];
        }
        let new_strain: [f64; 6] = std::array::from_fn(|i| strain[i] + dstrain[i]);

        let elements = self.elements.read().unwrap_or_else(|e| e.into_inner());
        let info = elements.get(mp.elem).filter(|i| !i.points.is_empty());
        let mut coords = info.map_or([0.0; 3], |i| i.points[mp.qp]);
        if let (true, Some(info)) = (self.finite, info) {
            let u = data.field(names::DISPLACEMENT).expect("always there");
            for (&n, shape) in data.element_nodes(mp.elem).iter().zip(&info.shape[mp.qp]) {
                for (x, c) in coords.iter_mut().zip(0..data.dim) {
                    *x += shape * u.get(n as usize, c);
                }
            }
        }
        let call = Call {
            stress: to_abaqus(&stress),
            statev: mp.state[own_state..].to_vec(),
            ddsdde: [0.0; 36],
            energies: [own[12], own[13], own[14]],
            strain: to_abaqus(&strain),
            dstrain: to_abaqus(&dstrain),
            time: [global(INCREMENT, 0), global(INCREMENT, 1)],
            dtime: global("time_increment", 0),
            name: &self.material_name,
            nshr,
            props: &self.material.constants,
            coords,
            finite: self.finite,
            // Fortran stores columns
            deformation: deformation.map(|f| transpose(&f)),
            length: info.map_or(1.0, |i| i.length),
            element: info.map_or(mp.elem + 1, |i| i.label as usize),
            point: mp.qp + 1,
            step: (global(INCREMENT, 3) as usize).max(1),
            increment: (global(INCREMENT, 2) as usize).max(1),
        };
        Some((call, new_strain))
    }

    /// Results of a call; `accepted` is what it returned.
    fn finish(&self, mp: &mut MaterialPoint, call: &Call, new_strain: [f64; 6], accepted: bool) {
        let (new, d, energies) = (call.stress, call.ddsdde, call.energies);
        let ntens = 3 + call.nshr;
        mp.state[self.own_state()..].copy_from_slice(&call.statev);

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
        mp.state[6..12].copy_from_slice(&new_strain);
        mp.state[12..OWN_STATE].copy_from_slice(&energies);
        if self.finite {
            truesdell(&mut mp.tangent, &mp.stress);
            for (i, state) in mp.state[OWN_STATE..FINITE_STATE].iter_mut().enumerate() {
                *state = mp.def_grad[i / 3][i % 3] - IDENTITY[i / 3][i % 3];
            }
        }
        if !accepted {
            mp.stress = [f64::NAN; 6]; // Newton's method fails
        }
    }
}

impl CpuConstitutiveLaw for Umat {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        match self.prepare(data, mp) {
            Some((mut call, strain)) => {
                let accepted = self.library.call(&mut call);
                self.finish(mp, &call, strain, accepted);
            }
            None => mp.stress = [f64::NEG_INFINITY; 6],
        }
    }
    fn batches(&self) -> bool {
        self.library.is_on_nvidia()
    }
    fn evaluate_batch(&self, data: &GlobalData, points: &mut [MaterialPoint]) {
        let prepare = |mp: &MaterialPoint| self.prepare(data, mp);
        let mut calls: Vec<_> = points.par_iter().map(prepare).collect();
        let mut valid: Vec<&mut Call> = calls.iter_mut().flatten().map(|c| &mut c.0).collect();
        let mut accepted = self.library.call_all(&mut valid).into_iter();
        for (mp, call) in points.iter_mut().zip(&calls) {
            match call {
                Some((call, strain)) => {
                    let accepted = accepted.next().expect("one for each call");
                    self.finish(mp, call, *strain, accepted);
                }
                None => mp.stress = [f64::NEG_INFINITY; 6],
            }
        }
    }
}
