//! A VTK file for every step, as a series that ParaView opens as one.

#![allow(dead_code)] // no example uses all of it

#[path = "output.rs"]
mod output;

use prisma::elements::pore_water::interpolate_pressure;
use prisma::*;
use std::path::PathBuf;

/// Files `step_000.vtk`, `step_001.vtk`, ... in a folder, and `steps.vtk.series`, which tells
/// ParaView the time of each. Open that one.
pub struct Series {
    folder: PathBuf,
    times: Vec<f64>,
}

const INDEX: &str = "steps.vtk.series";

fn cannot_write(e: std::io::Error) -> Error {
    Error::Input(format!("cannot write the VTK series: {e}"))
}

impl Series {
    /// Creates the folder of `--out <folder>`, by default `output/<name>`, and removes the
    /// series of an earlier run from it.
    #[allow(dead_code)] // not every example needs it
    pub fn from_args(name: &str) -> Result<Self> {
        Self::in_subfolder(name, "")
    }
    /// The same in a folder within that one, for examples with several results.
    pub fn in_subfolder(name: &str, sub: &str) -> Result<Self> {
        let folder = output::folder(name)?.join(sub);
        std::fs::create_dir_all(&folder).map_err(cannot_write)?;
        for file in std::fs::read_dir(&folder).map_err(cannot_write)? {
            let path = file.map_err(cannot_write)?.path();
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let number = name
                .strip_prefix("step_")
                .and_then(|n| n.strip_suffix(".vtk"));
            let ours = number.is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit()));
            if ours || name == INDEX {
                std::fs::remove_file(&path).map_err(cannot_write)?;
            }
        }
        Ok(Self {
            folder,
            times: Vec::new(),
        })
    }
    /// Path of another result in the same folder.
    pub fn path(&self, file: &str) -> PathBuf {
        self.folder.join(file)
    }
    /// Write the next file. The index is complete after each, also if the run stops later.
    pub fn write(&mut self, data: &GlobalData, time: f64) -> Result<()> {
        let file = self
            .folder
            .join(format!("step_{:03}.vtk", self.times.len()));
        if data.ndof_per_node == data.dim + 1 {
            // in a copy, because the solution has no pressure at these nodes
            let mut data = data.clone();
            interpolate_pressure(&mut data)?;
            io::write_vtk(&data, file).map_err(cannot_write)?;
        } else {
            io::write_vtk(data, file).map_err(cannot_write)?;
        }
        self.times.push(time);
        let files: Vec<String> = (self.times.iter().enumerate())
            .map(|(i, t)| format!("    {{ \"name\": \"step_{i:03}.vtk\", \"time\": {t:?} }}"))
            .collect();
        let index = format!(
            "{{\n  \"file-series-version\": \"1.0\",\n  \"files\": [\n{}\n  ]\n}}\n",
            files.join(",\n")
        );
        std::fs::write(self.folder.join(INDEX), index).map_err(cannot_write)
    }
    /// Where the series is and what its time means.
    pub fn print(&self, time: &str) {
        println!(
            "series  : {} with {} files, time is {time}",
            self.folder.join(INDEX).display(),
            self.times.len()
        );
    }
}
