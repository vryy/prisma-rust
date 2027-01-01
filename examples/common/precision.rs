//! The options `--f32` and `--f64`: the precision on the GPU.
//!
//! Without them every example has its own default, [`Default`]. The CPU always computes in
//! f64, so they do nothing with `--cpu`.

#![allow(dead_code)] // no example uses all of it

use prisma::gpu::{GpuContext, Precision};
use prisma::{Error, Result};

pub const FLAGS: [&str; 2] = ["--f32", "--f64"];

/// What an example uses without `--f32` and `--f64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Default {
    /// f32 on every GPU.
    F32,
    /// f64, or f32 if the GPU has no f64.
    F64,
    /// f64, on the CPU if the GPU has none: for problems that need it.
    F64OrCpu,
}

/// The precision on the command line, if there is one. Fails for both.
pub fn wanted() -> std::result::Result<Option<Precision>, String> {
    let given = |name: &str| std::env::args().any(|a| a == name);
    match FLAGS.map(given) {
        [true, true] => Err("choose one of --f32 and --f64".into()),
        [true, false] => Ok(Some(Precision::F32)),
        [false, true] => Ok(Some(Precision::F64)),
        [false, false] => Ok(None),
    }
}

/// The GPU, unless it is not wanted (`cpu`) or there is none, and the precision of the
/// assembly. `None` is the CPU, in f64. Prints a warning if that is not what was asked for.
pub fn device(cpu: bool, default: Default) -> Result<(Option<GpuContext>, Precision)> {
    let wanted = wanted().map_err(Error::Input)?;
    let on_cpu = |why: &str| {
        if !why.is_empty() {
            println!("warning   : {why}");
        }
        Ok((None, Precision::F64))
    };
    if cpu {
        return on_cpu(match wanted {
            Some(Precision::F32) => "--f32 is for the GPU; the CPU computes in f64",
            _ => "",
        });
    }
    let ctx = match GpuContext::new() {
        Ok(ctx) => ctx,
        Err(e) => return on_cpu(&format!("{e}; using the CPU, in f64")),
    };
    let precision = match (wanted, default) {
        (Some(p), _) => p,
        (None, Default::F32) => Precision::F32,
        (None, Default::F64) if !ctx.supports_f64() => Precision::F32,
        (None, _) => Precision::F64,
    };
    if precision == Precision::F64 && !ctx.supports_f64() {
        return on_cpu(&format!("no f64 on {}; using the CPU", ctx.describe()));
    }
    Ok((Some(ctx), precision))
}

/// Warning for thin structures, whose bending stiffness is a small difference of large numbers.
pub fn warn_if_thin(precision: Precision) {
    if precision == Precision::F32 {
        println!(
            "warning   : f32 is inaccurate for thin structures; the result can be wrong, or Newton's \
             method fail. Use --f64, or --cpu if the GPU has no f64"
        );
    }
}

/// The tolerance `f64` of an iteration, or `f32` if that is the precision of the assembly.
pub fn tolerance(precision: Precision, f64: f64, f32: f64) -> f64 {
    match precision {
        Precision::F64 => f64,
        Precision::F32 => f32,
    }
}
