//! Device arrays that may be larger than one buffer binding.
//!
//! wgpu binds at most 2 GiB of a buffer to a shader, on phones and software
//! renderers often 128 MiB. An array above that limit is split into several
//! buffers of 2ⁿ entries each. Shaders use it through generated functions,
//! `<name>_at(i)` and `<name>_add(i, v)`, which pick the buffer. An array that
//! fits stays in one buffer, and the functions access it directly.

use super::GpuContext;
use crate::error::{Error, Result};
use std::fmt::Write;
use std::ops::Range;

/// Largest buffer that a shader can use as a whole.
pub(crate) fn max_binding(limits: &wgpu::Limits) -> u64 {
    limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
}

/// How an array is divided into buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Split {
    len: usize,
    entry_bytes: usize,
    /// Entries per buffer, a power of two if there are several.
    part_len: usize,
}

impl Split {
    pub fn new(limits: &wgpu::Limits, len: usize, entry_bytes: usize) -> Self {
        let max = (max_binding(limits) / entry_bytes as u64).max(1) as usize;
        let part_len = if len <= max {
            len.max(1)
        } else {
            1 << max.ilog2()
        };
        Self {
            len,
            entry_bytes,
            part_len,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn parts(&self) -> usize {
        self.len.div_ceil(self.part_len).max(1)
    }

    fn range(&self, part: usize) -> Range<usize> {
        let start = part * self.part_len;
        start..(start + self.part_len).min(self.len)
    }

    fn part_bytes(&self, part: usize) -> u64 {
        (self.range(part).len() * self.entry_bytes).max(8) as u64
    }

    /// Size of all buffers.
    pub fn bytes(&self) -> u64 {
        (0..self.parts()).map(|p| self.part_bytes(p)).sum()
    }

    /// Size of the largest buffer.
    pub fn largest(&self) -> u64 {
        self.part_bytes(0)
    }

    /// Declaration of the array and its access functions in WGSL. The first
    /// buffer has the binding `first`, the others follow from `more`.
    pub fn wgsl(&self, name: &str, ty: &str, first: u32, more: u32, writable: bool) -> String {
        let access = if writable { "read_write" } else { "read" };
        let parts = self.parts();
        let mut s = String::new();
        if parts == 1 {
            let _ = write!(
                s,
                "@group(0) @binding({first}) var<storage, {access}> {name}: array<{ty}>;\n\
                 fn {name}_at(i: u32) -> {ty} {{ return {name}[i]; }}\n"
            );
            if writable {
                let _ = writeln!(s, "fn {name}_add(i: u32, v: {ty}) {{ {name}[i] += v; }}");
            }
            return s;
        }
        for (part, binding) in self.bindings(first, more).enumerate() {
            let _ = writeln!(
                s,
                "@group(0) @binding({binding}) var<storage, {access}> {name}_{part}: array<{ty}>;"
            );
        }
        let (shift, mask) = (self.part_len.ilog2(), self.part_len - 1);
        let mut function = |head: &str, body: &dyn Fn(usize) -> String| {
            let _ = writeln!(s, "fn {name}_{head} {{\n    let k = i & {mask}u;");
            let _ = writeln!(s, "    switch (i >> {shift}u) {{");
            for part in 0..parts {
                let case = match part {
                    p if p + 1 == parts => "default".to_string(),
                    p => format!("case {p}u"),
                };
                let _ = writeln!(s, "        {case}: {{ {} }}", body(part));
            }
            s += "    }\n}\n";
        };
        function(&format!("at(i: u32) -> {ty}"), &|p| {
            format!("return {name}_{p}[k];")
        });
        if writable {
            function(&format!("add(i: u32, v: {ty})"), &|p| {
                format!("{name}_{p}[k] += v;")
            });
        }
        s
    }

    /// Layout entries for the bindings of [`wgsl`](Self::wgsl).
    pub fn layout(
        &self,
        first: u32,
        more: u32,
        writable: bool,
        entries: &mut Vec<wgpu::BindGroupLayoutEntry>,
    ) {
        let bindings = self.bindings(first, more);
        entries.extend(bindings.map(|b| super::storage_entry(b, !writable)));
    }

    fn bindings(&self, first: u32, more: u32) -> impl Iterator<Item = u32> + use<> {
        std::iter::once(first).chain((more..).take(self.parts() - 1))
    }
}

/// The buffers of one array. A clone is the same array.
#[derive(Clone)]
pub(crate) struct SplitBuffer {
    pub split: Split,
    pub parts: Vec<wgpu::Buffer>,
}

impl SplitBuffer {
    pub fn new(ctx: &GpuContext, label: &str, split: Split) -> Result<Self> {
        let parts = (0..split.parts()).map(|p| ctx.storage(label, split.part_bytes(p)));
        Ok(Self {
            split,
            parts: parts.collect::<Result<_>>()?,
        })
    }

    pub fn size(&self) -> u64 {
        self.parts.iter().map(|b| b.size()).sum()
    }

    /// Fill the array; `bytes` returns the entries of a range.
    pub fn upload(
        &self,
        up: &mut Uploader<'_>,
        bytes: impl Fn(Range<usize>) -> Vec<u8>,
    ) -> Result<()> {
        for (p, buffer) in self.parts.iter().enumerate() {
            let Range { start, end } = self.split.range(p);
            up.write(buffer, end - start, self.split.entry_bytes, |r| {
                bytes(start + r.start..start + r.end)
            })?;
        }
        Ok(())
    }

    /// Download the array buffer by buffer; `take` gets the bytes in order.
    pub fn download(&self, ctx: &GpuContext, mut take: impl FnMut(&[u8])) -> Result<()> {
        for (p, buffer) in self.parts.iter().enumerate() {
            let bytes = self.split.range(p).len() * self.split.entry_bytes;
            take(&ctx.read_buffer(buffer, 0, bytes as u64)?);
        }
        Ok(())
    }

    /// Bind group entries for the bindings of [`Split::wgsl`].
    pub fn bind<'a>(&'a self, first: u32, more: u32, entries: &mut Vec<wgpu::BindGroupEntry<'a>>) {
        let bindings = self.split.bindings(first, more);
        entries.extend(self.parts.iter().zip(bindings).map(|(buffer, binding)| {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }));
    }
}

/// Error if a shader cannot use this many storage buffers.
pub(crate) fn check_buffer_count(limits: &wgpu::Limits, what: &str, count: usize) -> Result<()> {
    let max = limits.max_storage_buffers_per_shader_stage;
    if count > max as usize {
        return Err(Error::Gpu(format!(
            "{what} needs {count} buffers, above this device's storage buffer limit of {max} per \
             shader; use a smaller mesh"
        )));
    }
    Ok(())
}

/// Fills buffers in portions. wgpu copies the data through temporary buffers,
/// which can be in GPU memory and are only released when the GPU is done. With
/// portions, they never need more than [`PORTION`](Self::PORTION) in total.
pub(crate) struct Uploader<'c> {
    ctx: &'c GpuContext,
    pending: usize,
}

impl<'c> Uploader<'c> {
    pub const PORTION: usize = 64 << 20;

    pub fn new(ctx: &'c GpuContext) -> Self {
        Self { ctx, pending: 0 }
    }

    pub fn write(
        &mut self,
        buffer: &wgpu::Buffer,
        len: usize,
        entry_bytes: usize,
        bytes: impl Fn(Range<usize>) -> Vec<u8>,
    ) -> Result<()> {
        let step = Self::PORTION / entry_bytes;
        for start in (0..len).step_by(step) {
            let data = bytes(start..(start + step).min(len));
            if self.pending + data.len() > Self::PORTION {
                self.ctx.queue.submit([]);
                self.ctx.wait()?;
                self.pending = 0;
            }
            self.pending += data.len();
            let offset = (start * entry_bytes) as u64;
            self.ctx.write(buffer, offset, &data)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_covers_the_array() {
        let mut limits = wgpu::Limits::downlevel_defaults();
        limits.max_storage_buffer_binding_size = (1 << 31) - 1; // Vulkan on a desktop
        limits.max_buffer_size = 1 << 40;
        let one = Split::new(&limits, (1 << 28) - 1, 8);
        assert_eq!((one.parts(), one.part_len), (1, (1 << 28) - 1));
        // the values of K and its AMG hierarchy for 2 million Hex8 in f64: 7 GiB
        let len = 944_000_000;
        let many = Split::new(&limits, len, 8);
        assert_eq!((many.parts(), many.part_len), (8, 1 << 27));
        let ranges: Vec<_> = (0..8).map(|p| many.range(p)).collect();
        assert!(ranges.windows(2).all(|w| w[0].end == w[1].start));
        assert_eq!((ranges[0].start, ranges[7].end), (0, len));
        assert_eq!(Split::new(&limits, 0, 4).parts(), 1);
    }
}
