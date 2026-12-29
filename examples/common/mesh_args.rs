//! The options for the mesh, `--cells`, `--refinement` and `--size`.
//!
//! All arguments of the examples are named. A bare number, which used to give the mesh, is an
//! error that says which option to use.

#![allow(dead_code)] // no example uses all of it

use std::iter::Peekable;

fn whole(option: &str, value: &str) -> Result<usize, String> {
    let n = value.parse().ok().filter(|n| *n > 0);
    n.ok_or_else(|| format!("{option} {value}: must be a whole number above 0"))
}

/// The value of an option that takes one whole number above 0.
pub fn count(option: &str, args: &mut impl Iterator<Item = String>) -> Result<usize, String> {
    let value = args.next().ok_or(format!("{option} needs a number"))?;
    whole(option, &value)
}

/// The values of an option that takes several, up to the next option. The caller checks how
/// many there are.
pub fn counts(
    option: &str,
    args: &mut Peekable<impl Iterator<Item = String>>,
) -> Result<Vec<usize>, String> {
    let mut all = Vec::new();
    while let Some(value) = args.next_if(|v| !v.starts_with("--")) {
        all.push(whole(option, &value)?);
    }
    match all.is_empty() {
        true => Err(format!("{option} needs numbers")),
        false => Ok(all),
    }
}

/// The message for an argument that the example does not know. `mesh` is its option for the
/// mesh with the values, as in `--cells <n>`.
pub fn unknown(arg: &str, mesh: &str) -> String {
    match arg.parse::<f64>() {
        Ok(_) => format!("'{arg}' without an option; the mesh is given as {mesh}"),
        Err(_) => format!("unknown argument '{arg}'"),
    }
}
