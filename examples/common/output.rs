//! The folder for the results of an example.

use prisma::{Error, Result};
use std::path::PathBuf;

/// Creates the folder of `--out <folder>`, by default `output/<name>` in the current one.
pub fn folder(name: &str) -> Result<PathBuf> {
    let mut args = std::env::args().skip_while(|a| a != "--out");
    let folder = match args.next() {
        None => PathBuf::from("output").join(name),
        Some(_) => (args.next().filter(|f| !f.starts_with("--")))
            .ok_or_else(|| Error::Input("--out needs a folder".into()))?
            .into(),
    };
    std::fs::create_dir_all(&folder)
        .map_err(|e| Error::Input(format!("{}: {e}", folder.display())))?;
    Ok(folder)
}
