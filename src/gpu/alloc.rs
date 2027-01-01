//! Buffers of the device, and what happens if its memory is full.
//!
//! Everything a shader uses has to be in the memory of the GPU. The matrix of an
//! assembler, its scatter map and `K`, is usually most of it, but not used while the
//! linear system is solved. If an allocation fails, the matrices that are not needed at
//! the moment are therefore freed, and built again by the next assembly. If that is not
//! enough, the result is [`Error::GpuMemory`].

use super::{GpuContext, SplitBuffer};
use crate::error::{Error, Result};
use crate::memory::fmt_bytes;
use std::sync::{Arc, Mutex, Weak};

/// Scatter map and `K` of an assembler, on the device.
pub(crate) struct Matrix {
    pub k: SplitBuffer,
    /// Holds the scatter map as well.
    pub bind_group: wgpu::BindGroup,
    pub bytes: u64,
    /// Cloned by a solver that uses the buffers of `K`.
    pub user: MatrixUser,
}

/// Counts who uses the buffers of a `K`.
pub(crate) type MatrixUser = Arc<()>;

#[derive(Default)]
pub(crate) struct MatrixState {
    /// `None` after it was freed.
    pub matrix: Option<Matrix>,
    /// `K` was assembled and not downloaded yet.
    pub fresh: bool,
    /// Others use the buffer of `K`, so it must stay.
    pub shared: bool,
    /// `K` was freed, and not assembled since.
    pub lost: bool,
    /// Bytes that were freed, 0 if that never happened.
    pub freed: u64,
    /// The matrix could not be built again. Reported by the next download.
    pub failed: Option<String>,
}

pub(crate) type SharedMatrix = Arc<Mutex<MatrixState>>;

/// All assemblers of a context.
#[derive(Default)]
pub(crate) struct Matrices(Mutex<Vec<Weak<Mutex<MatrixState>>>>);

impl Matrices {
    pub fn register(&self, matrix: &SharedMatrix) {
        let mut all = self.0.lock().unwrap();
        all.retain(|m| m.strong_count() > 0);
        all.push(Arc::downgrade(matrix));
    }

    /// Free what nobody needs at the moment; whether there was anything.
    fn free_unused(&self) -> bool {
        let mut any = false;
        for m in self.0.lock().unwrap().iter().filter_map(Weak::upgrade) {
            // a locked one is being built or downloaded
            let Ok(mut state) = m.try_lock() else {
                continue;
            };
            if state.fresh || state.shared {
                continue;
            }
            if let Some(matrix) = state.matrix.take() {
                // buffers that a solver uses as well stay until it is dropped
                let shared = Arc::strong_count(&matrix.user) > 1;
                state.freed = matrix.bytes - if shared { matrix.k.size() } else { 0 };
                state.lost = true;
                any = true;
            }
        }
        any
    }
}

impl GpuContext {
    /// A storage buffer that can be filled and read.
    pub(crate) fn storage(&self, label: &str, bytes: u64) -> Result<wgpu::Buffer> {
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        self.buffer(label, bytes, usage)
    }

    /// A new buffer. Frees unused matrices if the memory is full.
    pub(crate) fn buffer(
        &self,
        label: &str,
        bytes: u64,
        usage: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer> {
        if let Some(buffer) = self.try_buffer(label, bytes, usage) {
            return Ok(buffer);
        }
        // dropped buffers are only released once the GPU is done with them
        self.wait()?;
        if let Some(buffer) = self.try_buffer(label, bytes, usage) {
            return Ok(buffer);
        }
        if self.matrices.free_unused() {
            self.wait()?;
            if let Some(buffer) = self.try_buffer(label, bytes, usage) {
                return Ok(buffer);
            }
        }
        let used = match self.allocated() {
            Some(used) => format!(" in addition to the {} in use", fmt_bytes(used as usize)),
            None => String::new(),
        };
        Err(Error::GpuMemory(format!(
            "no room for {label} ({}){used}",
            fmt_bytes(bytes as usize)
        )))
    }

    fn try_buffer(
        &self,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
    ) -> Option<wgpu::Buffer> {
        if self.memory_limit < u64::MAX
            && (self.allocated()).is_some_and(|used| used + size > self.memory_limit)
        {
            return None;
        }
        let (buffer, full) = self.catch_full(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        });
        (!full).then_some(buffer)
    }

    /// Write to a buffer, through a temporary one of wgpu.
    pub(crate) fn write(&self, buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]) -> Result<()> {
        let write = || self.queue.write_buffer(buffer, offset, bytes);
        if !self.catch_full(write).1 {
            return Ok(());
        }
        self.queue.submit([]);
        self.wait()?;
        if self.matrices.free_unused() {
            self.wait()?;
        }
        match self.catch_full(write).1 {
            false => Ok(()),
            true => Err(Error::GpuMemory(format!(
                "no room for a transfer of {}",
                fmt_bytes(bytes.len())
            ))),
        }
    }

    /// Run `f`; whether the memory was full.
    fn catch_full<T>(&self, f: impl FnOnce() -> T) -> (T, bool) {
        let scope = (self.device).push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let result = f();
        (result, pollster::block_on(scope.pop()).is_some())
    }

    pub(crate) fn wait(&self) -> Result<()> {
        (self.device.poll(wgpu::PollType::wait_indefinitely()))
            .map(|_| ())
            .map_err(|e| Error::Gpu(format!("poll: {e}")))
    }

    /// Bytes of all buffers on the device, if the backend tells (Vulkan, DirectX 12).
    pub(crate) fn allocated(&self) -> Option<u64> {
        let report = self.device.generate_allocator_report();
        report.map(|r| r.total_allocated_bytes)
    }
}

/// Add to [`Error::GpuMemory`] what `what` needs at the same time.
pub(crate) fn explain<T>(result: Result<T>, what: &str, parts: &[(&str, u64)]) -> Result<T> {
    let Err(Error::GpuMemory(m)) = result else {
        return result;
    };
    let list: Vec<_> = (parts.iter())
        .map(|(name, bytes)| format!("{name} {}", fmt_bytes(*bytes as usize)))
        .collect();
    let total: u64 = parts.iter().map(|p| p.1).sum();
    Err(Error::GpuMemory(format!(
        "{m}. {what} needs {} on the GPU at the same time: {}. Use a smaller mesh, or f32 \
         instead of f64, or the CPU",
        fmt_bytes(total as usize),
        list.join(", ")
    )))
}
