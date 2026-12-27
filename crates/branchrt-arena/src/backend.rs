//! Backend abstraction for device/host allocations (Invariant C4).
//!
//! The arena never touches a raw device pointer; it asks a [`MemoryBackend`]
//! for opaque [`Buffer`]s that are freed exclusively by the backend that
//! created them. `CpuBackend` backs tests and CPU execution; the `cuda`
//! feature will add a `cuMemCreate`/pool-backed backend without changing the
//! arena logic.

use branchrt_core::BranchError;

/// Memory domain a buffer lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// Device-resident memory (or unified DRAM on GB10).
    Device,
    /// Page-locked host staging memory.
    HostPinned,
}

/// Opaque allocation returned by a [`MemoryBackend`].
///
/// `data` is the CPU backend's storage; CUDA backends will carry a VA handle
/// and leave `data` empty. Arena code must treat it as opaque.
#[derive(Debug)]
pub struct Buffer {
    /// Which domain this buffer belongs to.
    pub kind: DeviceKind,
    /// Requested size in bytes.
    pub bytes: usize,
    /// Backend-private storage (heap bytes on CPU backends).
    pub(crate) data: Vec<u8>,
}

impl Buffer {
    /// Shared byte view (CPU backend only; empty for device-resident buffers
    /// on non-CPU backends).
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// Mutable byte view. Callers must respect slab `is_frozen` (Invariant C2);
    /// the arena enforces that before handing this out.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }
}

/// Allocator interface behind the arena.
pub trait MemoryBackend {
    /// Allocates `bytes` of zeroed device memory.
    fn alloc_device(&mut self, bytes: usize) -> Result<Buffer, BranchError>;
    /// Allocates `bytes` of page-locked host staging memory.
    fn alloc_host_pinned(&mut self, bytes: usize) -> Result<Buffer, BranchError>;
    /// Frees a buffer previously returned by this backend.
    ///
    /// Called only after all gating events completed (Invariant C3); backends
    /// with deferred destruction handle ordering internally.
    fn free(&mut self, buffer: Buffer) -> Result<(), BranchError>;
    /// Human-readable backend name for manifests.
    fn name(&self) -> &'static str;
}

/// Heap-backed backend used for tests and CPU execution.
///
/// Tracks outstanding bytes per domain so tests can assert zero-leak drains.
#[derive(Debug, Default)]
pub struct CpuBackend {
    device_outstanding: u64,
    host_outstanding: u64,
}

impl CpuBackend {
    /// Creates an empty backend.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Outstanding device-domain bytes held by live buffers.
    #[must_use]
    pub const fn device_outstanding(&self) -> u64 {
        self.device_outstanding
    }

    /// Outstanding host-pinned bytes held by live buffers.
    #[must_use]
    pub const fn host_outstanding(&self) -> u64 {
        self.host_outstanding
    }
}

impl MemoryBackend for CpuBackend {
    fn alloc_device(&mut self, bytes: usize) -> Result<Buffer, BranchError> {
        let data = vec![0_u8; bytes];
        self.device_outstanding = self
            .device_outstanding
            .checked_add(bytes as u64)
            .ok_or_else(|| BranchError::InvalidConfig {
                detail: "cpu backend device byte counter overflow".into(),
            })?;
        Ok(Buffer {
            kind: DeviceKind::Device,
            bytes,
            data,
        })
    }

    fn alloc_host_pinned(&mut self, bytes: usize) -> Result<Buffer, BranchError> {
        let data = vec![0_u8; bytes];
        self.host_outstanding =
            self.host_outstanding
                .checked_add(bytes as u64)
                .ok_or_else(|| BranchError::InvalidConfig {
                    detail: "cpu backend host byte counter overflow".into(),
                })?;
        Ok(Buffer {
            kind: DeviceKind::HostPinned,
            bytes,
            data,
        })
    }

    fn free(&mut self, buffer: Buffer) -> Result<(), BranchError> {
        let counter = match buffer.kind {
            DeviceKind::Device => &mut self.device_outstanding,
            DeviceKind::HostPinned => &mut self.host_outstanding,
        };
        *counter =
            counter
                .checked_sub(buffer.bytes as u64)
                .ok_or_else(|| BranchError::InvalidConfig {
                    detail: format!(
                        "double free of {}-byte {:?} buffer",
                        buffer.bytes, buffer.kind
                    ),
                })?;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "cpu"
    }
}

/// Stub returned when CUDA buffers are requested without a CUDA backend.
#[cfg(feature = "cuda")]
#[derive(Debug, Default)]
pub struct CudaBackend;

#[cfg(feature = "cuda")]
impl CudaBackend {
    /// Creates the stub; real `cuMemCreate` wiring lands with v0.2 hardware work.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

#[cfg(feature = "cuda")]
impl MemoryBackend for CudaBackend {
    fn alloc_device(&mut self, _bytes: usize) -> Result<Buffer, BranchError> {
        Err(BranchError::BackendUnavailable {
            backend: "cuda".into(),
            fallback: Some("cpu".into()),
        })
    }

    fn alloc_host_pinned(&mut self, _bytes: usize) -> Result<Buffer, BranchError> {
        Err(BranchError::BackendUnavailable {
            backend: "cuda".into(),
            fallback: Some("cpu".into()),
        })
    }

    fn free(&mut self, _buffer: Buffer) -> Result<(), BranchError> {
        Err(BranchError::BackendUnavailable {
            backend: "cuda".into(),
            fallback: Some("cpu".into()),
        })
    }

    fn name(&self) -> &'static str {
        "cuda-stub"
    }
}
