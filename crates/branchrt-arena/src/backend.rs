//! Backend abstraction for device/host allocations (Invariant C4).
//!
//! The arena never touches a raw device pointer; it asks a [`MemoryBackend`]
//! for opaque [`Buffer`]s that are freed exclusively by the backend that
//! created them. `CpuBackend` backs tests and CPU execution; the `cuda`
//! feature will add a `cuMemCreate`/pool-backed backend without changing the
//! arena logic.

use branchrt_core::{BranchError, StreamId};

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
    /// Copies `src` into `dst` inside the device domain (Invariant H1).
    ///
    /// The copy is stream-ordered: callers record a completion event on
    /// `stream` afterwards and must not free `src` before it completes. The
    /// CPU backend performs the copy synchronously; a CUDA backend queues
    /// `cudaMemcpyAsync` on the resolved stream without a host round-trip.
    fn copy_device_to_device(
        &mut self,
        src: &Buffer,
        dst: &mut Buffer,
        stream: StreamId,
    ) -> Result<(), BranchError>;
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

    fn copy_device_to_device(
        &mut self,
        src: &Buffer,
        dst: &mut Buffer,
        _stream: StreamId,
    ) -> Result<(), BranchError> {
        if src.kind != DeviceKind::Device || dst.kind != DeviceKind::Device {
            return Err(BranchError::InvalidConfig {
                detail: "copy_device_to_device requires device-domain buffers".into(),
            });
        }
        if src.bytes != dst.bytes {
            return Err(BranchError::ShapeOrStrideMismatch {
                detail: format!(
                    "device copy size mismatch: src {} B, dst {} B",
                    src.bytes, dst.bytes
                ),
            });
        }
        dst.data.copy_from_slice(&src.data);
        Ok(())
    }

    fn name(&self) -> &'static str {
        "cpu"
    }
}

/// Hardware allocation policy selector for CUDA backends.
///
/// Mirrors `branchrt_cuda_sys::AllocationStrategy` so `branchrt-arena` can
/// describe device dispatch while keeping `unsafe_code = "forbid"` and zero
/// mandatory CUDA dependencies.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CudaAllocationPolicy {
    /// Query `cudaDevAttrIntegrated`: discrete GPUs use VMM (`cuMemCreate`),
    /// integrated GPUs (e.g., GB10) use `cudaMallocManaged`.
    #[default]
    AutoHardwareDispatch,
    /// Force discrete virtual memory management (`cuMemAddressReserve` / `cuMemCreate`).
    ForceDiscreteVmm,
    /// Force unified managed memory (`cudaMallocManaged` + optional read-mostly advice).
    ForceIntegratedManaged,
}

#[cfg(feature = "cuda")]
impl CudaAllocationPolicy {
    /// Resolves the forced policies to `branchrt-cuda-sys`'s
    /// [`branchrt_cuda_sys::AllocationStrategy`].
    ///
    /// `AutoHardwareDispatch` returns `None`: the concrete choice requires
    /// the live `cudaDevAttrIntegrated` device query at backend construction,
    /// which a const mapping cannot express.
    #[must_use]
    pub const fn forced_strategy(self) -> Option<branchrt_cuda_sys::AllocationStrategy> {
        match self {
            Self::ForceDiscreteVmm => Some(branchrt_cuda_sys::AllocationStrategy::DiscreteVmm),
            Self::ForceIntegratedManaged => {
                Some(branchrt_cuda_sys::AllocationStrategy::IntegratedManaged)
            }
            Self::AutoHardwareDispatch => None,
        }
    }
}

/// Configuration for a CUDA-backed arena backend.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaBackendConfig {
    /// CUDA device ordinal.
    pub device_id: i32,
    /// Hard byte cap enforced before issuing any driver/runtime allocation.
    pub budget_bytes: u64,
    /// Hardware allocation path selector.
    pub policy: CudaAllocationPolicy,
    /// Apply `cudaMemAdviseSetReadMostly` to immutable prefix slabs on integrated GPUs.
    pub advise_prefix_read_mostly: bool,
}

#[cfg(feature = "cuda")]
impl Default for CudaBackendConfig {
    fn default() -> Self {
        Self {
            device_id: 0,
            budget_bytes: 0,
            policy: CudaAllocationPolicy::AutoHardwareDispatch,
            advise_prefix_read_mostly: true,
        }
    }
}

/// Stub returned when CUDA buffers are requested.
///
/// `branchrt-cuda-sys` is already linked through the `cuda` feature flag, so
/// the real backend can consume `CudaStream`/`CudaEvent`/`RetirementRing`
/// here without touching `unsafe_code = "forbid"` in this crate. The safe
/// surface lands separately; until then every method fails closed with
/// `BackendUnavailable` rather than pretending a device path exists.
#[cfg(feature = "cuda")]
#[derive(Debug, Default)]
pub struct CudaBackend {
    config: CudaBackendConfig,
}

#[cfg(feature = "cuda")]
impl CudaBackend {
    /// Creates the default stub backend.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a stub backend retaining the requested [`CudaBackendConfig`].
    #[must_use]
    pub fn with_config(config: CudaBackendConfig) -> Self {
        Self { config }
    }

    /// Returns the configured CUDA backend options.
    #[must_use]
    pub const fn config(&self) -> CudaBackendConfig {
        self.config
    }

    /// `true` when `branchrt-cuda-sys` was compiled against a real CUDA
    /// toolchain (`cfg(has_cuda)` set by its build script). `false` means the
    /// FFI leaf is present but built as the unavailable stub.
    #[must_use]
    pub fn cuda_sys_linked(&self) -> bool {
        branchrt_cuda_sys::has_cuda_backend()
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

    fn copy_device_to_device(
        &mut self,
        _src: &Buffer,
        _dst: &mut Buffer,
        _stream: StreamId,
    ) -> Result<(), BranchError> {
        Err(BranchError::BackendUnavailable {
            backend: "cuda".into(),
            fallback: Some("cpu".into()),
        })
    }

    fn name(&self) -> &'static str {
        "cuda-stub"
    }
}
