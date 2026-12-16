//! Memory footprint accounting.
//!
//! Every major container can describe its own allocation as a
//! [`MemoryReport`]: host arrays ([`GlobalData`](crate::GlobalData),
//! [`CsrMatrix`](crate::CsrMatrix)) report allocated capacity, and the
//! [`GpuAssembler`](crate::gpu::GpuAssembler) reports the size of every
//! device buffer it owns. Reports print as aligned tables.

use std::fmt;

/// Where an allocation lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemSpace {
    Host,
    Device,
}

#[derive(Clone, Debug)]
pub struct MemoryItem {
    pub name: String,
    pub space: MemSpace,
    pub bytes: usize,
    /// Optional short description (layout, element type, ...).
    pub detail: String,
}

/// A titled list of allocations.
#[derive(Clone, Debug, Default)]
pub struct MemoryReport {
    pub title: String,
    pub items: Vec<MemoryItem>,
}

impl MemoryReport {
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            items: Vec::new(),
        }
    }

    pub fn add(
        &mut self,
        name: impl Into<String>,
        space: MemSpace,
        bytes: usize,
        detail: impl Into<String>,
    ) {
        self.items.push(MemoryItem {
            name: name.into(),
            space,
            bytes,
            detail: detail.into(),
        });
    }

    /// Append all items of another report.
    pub fn extend(&mut self, other: MemoryReport) {
        self.items.extend(other.items);
    }

    pub fn total(&self, space: MemSpace) -> usize {
        self.items
            .iter()
            .filter(|i| i.space == space)
            .map(|i| i.bytes)
            .sum()
    }
}

/// Human-readable byte count (binary units).
pub fn fmt_bytes(b: usize) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = b as f64;
    let mut u = 0;
    while v >= 1024.0 && u + 1 < UNITS.len() {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{b} B")
    } else {
        format!("{v:.2} {}", UNITS[u])
    }
}

impl fmt::Display for MemoryReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let wname = self
            .items
            .iter()
            .map(|i| i.name.len())
            .max()
            .unwrap_or(4)
            .max(4);
        let wdet = self.items.iter().map(|i| i.detail.len()).max().unwrap_or(0);
        let rule = "-".repeat(wname + wdet + 30);
        writeln!(f, "{}", self.title)?;
        writeln!(f, "{rule}")?;
        for i in &self.items {
            let sp = match i.space {
                MemSpace::Host => "host",
                MemSpace::Device => "GPU ",
            };
            let line = format!(
                "  {:<wname$}  {sp}  {:>11}  {}",
                i.name,
                fmt_bytes(i.bytes),
                i.detail
            );
            writeln!(f, "{}", line.trim_end())?;
        }
        writeln!(f, "{rule}")?;
        for (space, label) in [(MemSpace::Host, "host"), (MemSpace::Device, "GPU ")] {
            let t = self.total(space);
            if self.items.iter().any(|i| i.space == space) {
                writeln!(f, "  {:<wname$}  {label}  {:>11}", "total", fmt_bytes(t))?;
            }
        }
        Ok(())
    }
}

/// Process memory as seen by the OS: `(current RSS, peak RSS)` in bytes.
/// Linux and Android (reads `/proc/self/status`); `None` elsewhere.
pub fn process_rss() -> Option<(usize, usize)> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb = |key: &str| -> Option<usize> {
        let line = s.lines().find(|l| l.starts_with(key))?;
        line.split_whitespace()
            .nth(1)?
            .parse::<usize>()
            .ok()
            .map(|k| k * 1024)
    };
    Some((kb("VmRSS:")?, kb("VmHWM:")?))
}

/// Bytes allocated by a `Vec<T>` (capacity, not length).
pub(crate) fn vec_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * std::mem::size_of::<T>()
}
