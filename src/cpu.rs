//! Host (f64) assembler using each kernel's [`CpuElementKernel`]
//! implementation. Used to verify GPU kernels and as a fallback.

use crate::data::{GlobalData, names};
use crate::error::{Error, Result};
use crate::kernel::{ElementOutput, Stage};
use crate::plugin::PluginManager;
use crate::sparsity::{CsrMatrix, CsrPattern};

/// Run all kernels of `stage` on the host. For [`Stage::Assemble`] returns
/// `(K, R)` with `R = f_int - f_ext`; elemental field writes go into `data`.
pub fn run_stage(
    data: &mut GlobalData,
    plugins: &PluginManager,
    stage: Stage,
) -> Result<(CsrMatrix, Vec<f64>)> {
    let pattern = CsrPattern::from_mesh(data);
    let mut k = CsrMatrix::zeros(pattern);
    let ndpn = data.ndof_per_node;
    let mut r: Vec<f64> = if stage == Stage::Assemble {
        data.field(names::EXTERNAL_FORCE)?
            .data
            .iter()
            .map(|f| -f)
            .collect()
    } else {
        vec![0.0; data.num_dofs()]
    };

    let mut writes: Vec<(usize, String, Vec<f64>)> = Vec::new();
    for block in &data.blocks {
        for kname in &block.kernels {
            let kernel = plugins.kernel(kname)?;
            if kernel.stage() != stage {
                continue;
            }
            let cpu = kernel
                .cpu()
                .ok_or_else(|| Error::UnknownKernel(format!("{kname} (no CPU implementation)")))?;
            for e in block.elems.clone() {
                let mut out = ElementOutput::default();
                cpu.compute(data, e, &mut out);
                let dofs: Vec<usize> = data
                    .element_nodes(e)
                    .iter()
                    .flat_map(|&n| (0..ndpn).map(move |c| n as usize * ndpn + c))
                    .collect();
                let nd = dofs.len();
                if !out.re.is_empty() {
                    for (i, &gi) in dofs.iter().enumerate() {
                        r[gi] += out.re[i];
                    }
                }
                if !out.ke.is_empty() {
                    for (i, &gi) in dofs.iter().enumerate() {
                        for (j, &gj) in dofs.iter().enumerate() {
                            let slot = k.pattern.find(gi, gj).unwrap();
                            k.values[slot] += out.ke[i * nd + j];
                        }
                    }
                }
                writes.extend(out.field_writes.into_iter().map(|(n, v)| (e, n, v)));
            }
        }
    }
    for (e, name, v) in writes {
        data.field_mut(&name)?.entity_mut(e).copy_from_slice(&v);
    }
    Ok((k, r))
}

/// Host assembly of `K` and `R`.
pub fn assemble(data: &mut GlobalData, plugins: &PluginManager) -> Result<(CsrMatrix, Vec<f64>)> {
    run_stage(data, plugins, Stage::Assemble)
}
