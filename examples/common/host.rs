//! The computer that an example or benchmark runs on.

use prisma::memory::fmt_bytes;
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};

/// Name of the processor, with its number of cores and hardware threads, and the operating
/// system with the processor architecture and the installed memory.
pub fn describe() -> (String, String) {
    let what = RefreshKind::nothing()
        .with_cpu(CpuRefreshKind::nothing())
        .with_memory(MemoryRefreshKind::nothing().with_ram());
    let sys = System::new_with_specifics(what).ok();
    let cpus = sys.as_ref().map_or(&[][..], |s| s.cpus());

    // phones and some laptops have several kinds of cores
    let mut kinds: Vec<(&str, usize)> = Vec::new();
    for name in cpus.iter().map(|c| c.brand().trim()) {
        match kinds.iter_mut().find(|k| k.0 == name) {
            Some(kind) => kind.1 += 1,
            None => kinds.push((name, 1)),
        }
    }
    kinds.retain(|k| !k.0.is_empty());
    let mut cpu = match &kinds[..] {
        [] => "unknown processor".to_string(),
        [(name, _)] => name.to_string(),
        _ => {
            let kinds = kinds.iter().map(|(name, n)| format!("{n} x {name}"));
            kinds.collect::<Vec<_>>().join(" + ")
        }
    };
    let cores = System::physical_core_count().unwrap_or(0);
    for (n, what) in [(cores, "core"), (cpus.len(), "thread")] {
        if n > 0 {
            cpu += &format!(", {n} {what}{}", if n == 1 { "" } else { "s" });
        }
    }

    let os = System::long_os_version().unwrap_or_else(|_| std::env::consts::OS.into());
    let ram = match sys.map_or(0, |s| s.total_memory()) {
        0 => "unknown".to_string(),
        bytes => fmt_bytes(bytes as usize),
    };
    let host = format!("{os}, {}, RAM {ram}", std::env::consts::ARCH);
    (cpu, host)
}

/// Prints the processor and the host. `width` is that of the names before the colon in the
/// other lines of the example.
#[allow(dead_code)] // the benchmark has its own format
pub fn print(width: usize) {
    let (mut cpu, host) = describe();
    // fewer than the hardware has in a batch job, or with RAYON_NUM_THREADS
    let used = rayon::current_num_threads();
    if !cpu.ends_with(&format!(", {used} threads")) {
        cpu += &format!(", {used} used");
    }
    println!("{:<width$}: {cpu}", "cpu");
    println!("{:<width$}: {host}", "host");
}
