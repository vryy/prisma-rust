//! Laws of the current configuration for [`TotalLagrangian`](crate::TotalLagrangian).
//!
//! Finite strain plasticity is written for the Cauchy stress `sigma` and its spatial
//! tangent `c`, which is what [`UpdatedLagrangian`](crate::UpdatedLagrangian) needs.
//! [`PullBack`] turns them into the second Piola-Kirchhoff stress and `dS / dE`:
//!
//! ```text
//! S_IJ    = J G_Ii G_Jj sigma_ij                    G = F^-1
//! C_IJKL  = J G_Ii G_Jj G_Kk G_Ll c_ijkl
//! ```
//!
//! Residual, stiffness and history are the same as with `UpdatedLagrangian`; only
//! `stress` differs. It costs a few matrix products more at every point.

use crate::constitutive::{ConstitutiveLaw, CpuConstitutiveLaw, MaterialPoint, NonlocalPoint};
use crate::data::GlobalData;
use crate::field::FieldSpec;
use crate::kinematics::StrainMeasure;
use crate::tensor::{cofactor, det, mul, transpose, voigt_strain};

const WGSL: &str = r#"
fn constitutive_law(mp: ptr<function, MaterialPoint>) {
    let f = (*mp).def_grad;
    let j = dot(f[0], cross(f[1], f[2]));
    // F^-T, so that G_Ii = g[I][i]
    var g = mat3x3<real>(cross(f[1], f[2]), cross(f[2], f[0]), cross(f[0], f[1])) * (1.0 / j);

    // Almansi strain F^-T E F^-1
    let v = (*mp).strain;
    let e = g * mat3x3<real>(vec3<real>(v[0], 0.5 * v[3], 0.5 * v[5]), vec3<real>(0.5 * v[3], v[1], 0.5 * v[4]),
                             vec3<real>(0.5 * v[5], 0.5 * v[4], v[2])) * transpose(g);
    (*mp).strain = array<real, 6>(e[0][0], e[1][1], e[2][2],
        e[1][0] + e[0][1], e[2][1] + e[1][2], e[2][0] + e[0][2]);
    pb_spatial_law(mp);
    (*mp).strain = v;

    // S = J T sigma, C = J T c T^T
    var rows = array<u32, 6>(0u, 1u, 2u, 0u, 1u, 0u);
    var cols = array<u32, 6>(0u, 1u, 2u, 1u, 2u, 2u);
    var t: array<array<real, 6>, 6>;
    for (var s = 0u; s < 6u; s++) {
        for (var a = 0u; a < 6u; a++) {
            t[s][a] = g[rows[s]][rows[a]] * g[cols[s]][cols[a]];
            if (a > 2u) { t[s][a] += g[rows[s]][cols[a]] * g[cols[s]][rows[a]]; }
        }
    }
    let sigma = (*mp).stress;
    var tc: array<array<real, 6>, 6>;
    for (var s = 0u; s < 6u; s++) {
        var sum = real(0.0);
        for (var a = 0u; a < 6u; a++) {
            sum += t[s][a] * sigma[a];
            for (var b = 0u; b < 6u; b++) { tc[s][b] += t[s][a] * (*mp).tangent[6u * a + b]; }
        }
        (*mp).stress[s] = j * sum;
    }
    for (var s = 0u; s < 6u; s++) {
        for (var r = 0u; r < 6u; r++) {
            var sum = real(0.0);
            for (var b = 0u; b < 6u; b++) { sum += tc[s][b] * t[r][b]; }
            (*mp).tangent[6u * s + r] = j * sum;
        }
    }
PULL_BACK_NONLOCAL}
"#;

/// The same for a nonlocal law: `d stress / d value` like a stress, and the derivative of the
/// source by the strain likewise, but it is per undeformed volume already.
const NONLOCAL_WGSL: &str = r#"
    let nl = (*mp).nl;
    for (var s = 0u; s < 6u; s++) {
        var sum = vec2<real>(0.0);
        for (var a = 0u; a < 6u; a++) { sum += t[s][a] * vec2<real>(nl.stress[a], nl.source_strain[a]); }
        (*mp).nl.stress[s] = j * sum.x;
        (*mp).nl.source_strain[s] = sum.y;
    }
"#;

/// A law for [`UpdatedLagrangian`](crate::UpdatedLagrangian), made to work with
/// [`TotalLagrangian`](crate::TotalLagrangian); see the [module docs](self). The same
/// name, parameters and history. `stress` is the second Piola-Kirchhoff stress.
///
/// ```no_run
/// # use prisma::{*, elements::*, materials::*};
/// # fn f(plugins: &mut PluginManager) -> Result<()> {
/// let law = PullBack(MetalPlasticity::finite_strain(JohnsonCook));
/// plugins.add(Hex8Plugin::with_kinematics(TotalLagrangian, law)?)?;          // "h8_tl_johnson_cook"
/// # Ok(()) }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PullBack<L>(pub L);

impl<L: ConstitutiveLaw> ConstitutiveLaw for PullBack<L> {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn accepts(&self, measure: StrainMeasure) -> bool {
        measure == StrainMeasure::GreenLagrange && self.0.accepts(StrainMeasure::Almansi)
    }
    fn fields(&self) -> Vec<FieldSpec> {
        self.0.fields()
    }
    fn num_state(&self) -> usize {
        self.0.num_state()
    }
    fn averages(&self) -> Vec<(&str, usize)> {
        self.0.averages()
    }
    fn nonlocal(&self) -> bool {
        self.0.nonlocal()
    }
    fn wgsl(&self) -> String {
        let law = (self.0.wgsl()).replace("fn constitutive_law(", "fn pb_spatial_law(");
        let nonlocal = if self.nonlocal() { NONLOCAL_WGSL } else { "" };
        format!("{law}{}", WGSL.replace("PULL_BACK_NONLOCAL", nonlocal))
    }
    fn cpu(&self) -> Option<&dyn CpuConstitutiveLaw> {
        self.0.cpu().map(|_| self as &dyn CpuConstitutiveLaw)
    }
}

/// Matrix indices of the Voigt components.
const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)];

impl<L: ConstitutiveLaw> CpuConstitutiveLaw for PullBack<L> {
    fn evaluate(&self, data: &GlobalData, mp: &mut MaterialPoint) {
        self.evaluate_nonlocal(data, mp, &mut NonlocalPoint::default());
    }
    fn evaluate_nonlocal(&self, data: &GlobalData, mp: &mut MaterialPoint, nl: &mut NonlocalPoint) {
        let j = det(&mp.def_grad);
        let g = transpose(&cofactor(&mp.def_grad)).map(|r| r.map(|v| v / j)); // F^-1

        // Almansi strain F^-T E F^-1
        let v = mp.strain;
        let e = [
            [v[0], 0.5 * v[3], 0.5 * v[5]],
            [0.5 * v[3], v[1], 0.5 * v[4]],
            [0.5 * v[5], 0.5 * v[4], v[2]],
        ];
        mp.strain = voigt_strain(&mul(&mul(&transpose(&g), &e), &g));
        let law = self.0.cpu().expect("checked in cpu()");
        match self.nonlocal() {
            true => law.evaluate_nonlocal(data, mp, nl),
            false => law.evaluate(data, mp),
        }
        mp.strain = v;

        // S = J T sigma, C = J T c T^T
        let t = PAIRS.map(|(r, s)| {
            PAIRS.map(|(i, k)| {
                let mixed = if i == k { 0.0 } else { g[r][k] * g[s][i] };
                g[r][i] * g[s][k] + mixed
            })
        });
        let (sigma, c) = (mp.stress, mp.tangent);
        let tc = t.map(|t| {
            std::array::from_fn::<f64, 6, _>(|b| (0..6).map(|a| t[a] * c[a][b]).sum::<f64>())
        });
        mp.stress = t.map(|t| j * (0..6).map(|a| t[a] * sigma[a]).sum::<f64>());
        // per undeformed volume already
        let (stress, strain) = (nl.stress, nl.source_strain);
        nl.stress = t.map(|t| j * (0..6).map(|a| t[a] * stress[a]).sum::<f64>());
        nl.source_strain = t.map(|t| (0..6).map(|a| t[a] * strain[a]).sum::<f64>());
        mp.tangent = tc.map(|tc| t.map(|t| j * (0..6).map(|b| tc[b] * t[b]).sum::<f64>()));
    }
}
