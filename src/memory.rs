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

/// Host memory in bytes that new allocations can use without swapping.
///
/// Linux and Android: `MemAvailable`, or less if a control group (a container or
/// a batch job) allows less. `None` elsewhere.
pub fn available_host() -> Option<usize> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: usize = line.split_whitespace().nth(1)?.parse().ok()?;
    let machine = kb * 1024;
    let groups = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let limits = groups.lines().filter_map(|line| {
        let mut parts = line.splitn(3, ':').skip(1);
        let (controllers, path) = (parts.next()?, parts.next()?);
        if controllers.is_empty() {
            let files = ["memory.max", "memory.current", "inactive_file"];
            group_available("/sys/fs/cgroup", path, files)
        } else if controllers.split(',').any(|c| c == "memory") {
            let files = [
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
                "total_inactive_file",
            ];
            group_available("/sys/fs/cgroup/memory", path, files)
        } else {
            None
        }
    });
    Some(limits.fold(machine, usize::min))
}

/// Memory left in a control group and all groups that contain it. The files are
/// those with the limit and the usage; `cache` is the entry of `memory.stat` for
/// files that the system drops when it needs the memory.
fn group_available(root: &str, path: &str, [limit, usage, cache]: [&str; 3]) -> Option<usize> {
    let root = std::path::Path::new(root);
    let group = root.join(path.trim_start_matches('/'));
    let left = group.ancestors().take_while(|g| g.starts_with(root));
    left.filter_map(|g| {
        let read = |file: &str| std::fs::read_to_string(g.join(file)).ok();
        let number = |file: &str| read(file)?.trim().parse::<usize>().ok();
        let stat = read("memory.stat").unwrap_or_default();
        let cached = stat.lines().find_map(|l| {
            let (name, bytes) = l.split_once(' ')?;
            (name == cache).then(|| bytes.parse::<usize>().ok())?
        });
        let used = number(usage)?.saturating_sub(cached.unwrap_or(0));
        // no number, "max", means no limit
        Some(number(limit)?.saturating_sub(used))
    })
    .min()
}

/// Whether the host has `bytes` of memory available, or `None` if this system
/// does not tell, see [`available_host`].
pub fn host_has(bytes: usize) -> Option<bool> {
    available_host().map(|available| bytes <= available)
}

/// Bytes allocated by a `Vec<T>` (capacity, not length).
pub(crate) fn vec_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * std::mem::size_of::<T>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_memory() {
        if cfg!(any(target_os = "linux", target_os = "android")) {
            assert!(available_host().is_some_and(|b| b > 1 << 20));
            assert_eq!(host_has(1 << 10), Some(true));
            assert_eq!(host_has(usize::MAX), Some(false));
        } else {
            assert_eq!(host_has(1 << 10), None);
        }
    }

    #[test]
    fn control_group_limits() {
        let root = std::env::temp_dir().join(format!("prisma-cgroup-{}", std::process::id()));
        let job = root.join("job");
        std::fs::create_dir_all(job.join("step")).unwrap();
        let write = |file: &str, text: &str| std::fs::write(job.join(file), text).unwrap();
        write("memory.max", "1000\n");
        write("memory.current", "700\n");
        write("memory.stat", "anon 400\ninactive_file 300\n");
        write("step/memory.max", "max\n");
        write("step/memory.current", "600\n");
        let files = ["memory.max", "memory.current", "inactive_file"];
        let left = |path| group_available(root.to_str().unwrap(), path, files);
        assert_eq!(left("/job/step"), Some(600)); // the limit of the job counts
        assert_eq!(left("/"), None);
        std::fs::remove_dir_all(root).unwrap();
    }
}
