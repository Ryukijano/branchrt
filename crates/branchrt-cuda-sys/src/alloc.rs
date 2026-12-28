//! Hardware-dispatched CUDA allocation with a strict atomic byte ledger.
//!
//! - Discrete GPU (`integrated == 0`): virtual memory management
//!   (`cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`, `cuMemSetAccess`,
//!   dynamic growth without invalidating base VA pointers).
//! - Integrated GPU (`integrated == 1`, e.g., GB10): `cudaMallocManaged` +
//!   optional `cudaMemAdviseSetReadMostly` for immutable prefix slabs.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::device::{self, AllocationStrategy};
use crate::error::CudaError;
use crate::ffi;
use crate::retire::AllocationId;
use crate::stream::CudaStream;

static NEXT_ALLOC_ID: AtomicU64 = AtomicU64::new(1);

/// Generates a process-unique [`AllocationId`].
#[must_use]
pub fn next_allocation_id() -> AllocationId {
    AllocationId(NEXT_ALLOC_ID.fetch_add(1, Ordering::Relaxed))
}

/// Hard atomic byte-cap ledger guarding every CUDA allocation.
#[derive(Debug)]
pub struct AllocationLedger {
    limit_bytes: u64,
    used_bytes: AtomicU64,
    peak_bytes: AtomicU64,
}

impl AllocationLedger {
    /// Creates a new ledger enforcing `limit_bytes`.
    #[must_use]
    pub const fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes,
            used_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
        }
    }

    /// Configured hard cap in bytes.
    #[must_use]
    pub const fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    /// Currently reserved bytes.
    #[must_use]
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes.load(Ordering::Acquire)
    }

    /// High-water mark observed over the ledger's lifetime.
    #[must_use]
    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes.load(Ordering::Acquire)
    }

    /// Atomically reserves `bytes`, failing closed if `used + bytes > limit`.
    pub fn reserve(&self, bytes: u64) -> Result<(), CudaError> {
        let mut cur = self.used_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(bytes).ok_or(CudaError::Overflow {
                op: "ledger::reserve",
            })?;
            if next > self.limit_bytes {
                return Err(CudaError::BudgetExceeded {
                    requested_bytes: bytes,
                    used_bytes: cur,
                    limit_bytes: self.limit_bytes,
                });
            }
            match self.used_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak_bytes.fetch_max(next, Ordering::AcqRel);
                    return Ok(());
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Returns `bytes` to the ledger (saturating check guarded by debug_assert).
    pub fn release(&self, bytes: u64) {
        let prev = self.used_bytes.fetch_sub(bytes, Ordering::AcqRel);
        debug_assert!(
            prev >= bytes,
            "ledger underflow: prev={prev} < bytes={bytes}"
        );
    }
}

/// One physical segment mapped into a [`VmmAllocation`].
#[derive(Debug)]
#[cfg_attr(not(has_cuda), allow(dead_code))]
struct VmmSegment {
    offset: usize,
    size: usize,
    handle: u64,
}

/// Contiguous virtual address reservation backed by dynamically mapped `cuMemCreate` segments.
///
/// Growing maps additional physical handles at `va_base + mapped_bytes` without
/// ever moving or invalidating `va_base`.
#[derive(Debug)]
pub struct VmmAllocation {
    id: AllocationId,
    device_id: i32,
    va_base: u64,
    reserved_bytes: usize,
    mapped_bytes: usize,
    granularity: usize,
    segments: Vec<VmmSegment>,
    #[cfg_attr(not(has_cuda), allow(dead_code))]
    ledger: Arc<AllocationLedger>,
}

// SAFETY: Driver VA ranges and handles are process-wide within the CUDA context and freed once in Drop.
unsafe impl Send for VmmAllocation {}
// SAFETY: Shared access exposes read-only metadata/pointers; mutation requires `&mut self`.
unsafe impl Sync for VmmAllocation {}

impl VmmAllocation {
    /// Reserves `reserve_bytes` of contiguous VA space (rounded up to allocation
    /// granularity) and maps `initial_bytes` immediately.
    pub fn new(
        device_id: i32,
        initial_bytes: usize,
        reserve_bytes: usize,
        ledger: Arc<AllocationLedger>,
    ) -> Result<Self, CudaError> {
        #[cfg(has_cuda)]
        {
            if reserve_bytes == 0 || initial_bytes > reserve_bytes {
                return Err(CudaError::InvalidArg {
                    detail: format!(
                        "invalid VMM sizes: initial={initial_bytes}, reserve={reserve_bytes}"
                    ),
                });
            }
            let mut gran = 0_usize;
            // SAFETY: `gran` is valid writable storage; shim ensures primary CUDA context exists.
            let rc = unsafe { ffi::brt_cu_mem_get_granularity(device_id, &mut gran) };
            ffi::check_cu("cuMemGetAllocationGranularity", rc)?;
            if gran == 0 {
                return Err(CudaError::InvalidArg {
                    detail: "driver returned zero VMM granularity".into(),
                });
            }
            let aligned_reserve = align_up(reserve_bytes, gran)?;
            let mut va_base = 0_u64;
            // SAFETY: `va_base` is writable; shim passes valid size and granularity alignment.
            let rc =
                unsafe { ffi::brt_cu_mem_address_reserve(&mut va_base, aligned_reserve, gran) };
            ffi::check_cu("cuMemAddressReserve", rc)?;

            let mut alloc = Self {
                id: next_allocation_id(),
                device_id,
                va_base,
                reserved_bytes: aligned_reserve,
                mapped_bytes: 0,
                granularity: gran,
                segments: Vec::new(),
                ledger,
            };
            if initial_bytes > 0 {
                alloc.grow(initial_bytes)?;
            }
            Ok(alloc)
        }
        #[cfg(not(has_cuda))]
        {
            let _ = (device_id, initial_bytes, reserve_bytes, ledger);
            Err(ffi::unavailable())
        }
    }

    /// Maps at least `additional_bytes` (rounded up to granularity) contiguously
    /// after `mapped_bytes` without changing [`Self::as_ptr`].
    pub fn grow(&mut self, additional_bytes: usize) -> Result<usize, CudaError> {
        #[cfg(has_cuda)]
        {
            if additional_bytes == 0 {
                return Ok(0);
            }
            let aligned = align_up(additional_bytes, self.granularity)?;
            let new_total = self
                .mapped_bytes
                .checked_add(aligned)
                .ok_or(CudaError::Overflow {
                    op: "VmmAllocation::grow",
                })?;
            if new_total > self.reserved_bytes {
                return Err(CudaError::InvalidArg {
                    detail: format!(
                        "VMM growth {new_total} B exceeds reserved VA window {} B",
                        self.reserved_bytes
                    ),
                });
            }
            self.ledger.reserve(aligned as u64)?;

            let mut handle = 0_u64;
            // SAFETY: `handle` is writable; `aligned` is a non-zero multiple of granularity.
            let rc = unsafe { ffi::brt_cu_mem_create(self.device_id, aligned, &mut handle) };
            if rc != 0 {
                self.ledger.release(aligned as u64);
                return Err(ffi::check_cu("cuMemCreate", rc).unwrap_err());
            }

            let map_va = self.va_base + self.mapped_bytes as u64;
            // SAFETY: `[map_va, map_va + aligned)` lies within our reserved unmapped VA range.
            let rc = unsafe { ffi::brt_cu_mem_map(map_va, aligned, handle) };
            if rc != 0 {
                // SAFETY: `handle` was just created and not mapped.
                let _ = unsafe { ffi::brt_cu_mem_release(handle) };
                self.ledger.release(aligned as u64);
                return Err(ffi::check_cu("cuMemMap", rc).unwrap_err());
            }

            // SAFETY: `[map_va, map_va + aligned)` is now mapped to valid device memory.
            let rc = unsafe { ffi::brt_cu_mem_set_access_rw(self.device_id, map_va, aligned) };
            if rc != 0 {
                // SAFETY: Unmap and release rollback on access setup failure.
                let _ = unsafe { ffi::brt_cu_mem_unmap(map_va, aligned) };
                let _ = unsafe { ffi::brt_cu_mem_release(handle) };
                self.ledger.release(aligned as u64);
                return Err(ffi::check_cu("cuMemSetAccess", rc).unwrap_err());
            }

            self.segments.push(VmmSegment {
                offset: self.mapped_bytes,
                size: aligned,
                handle,
            });
            self.mapped_bytes = new_total;
            Ok(aligned)
        }
        #[cfg(not(has_cuda))]
        {
            let _ = additional_bytes;
            Err(ffi::unavailable())
        }
    }

    /// Unique allocation id.
    #[must_use]
    pub const fn id(&self) -> AllocationId {
        self.id
    }

    /// Device ordinal owning this allocation.
    #[must_use]
    pub const fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Stable base device pointer (never invalidated by [`Self::grow`]).
    #[must_use]
    pub const fn as_ptr(&self) -> *mut c_void {
        self.va_base as *mut c_void
    }

    /// Driver VA integer address.
    #[must_use]
    pub const fn va_base(&self) -> u64 {
        self.va_base
    }

    /// Reserved virtual address window size in bytes.
    #[must_use]
    pub const fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    /// Currently mapped physical bytes.
    #[must_use]
    pub const fn mapped_bytes(&self) -> usize {
        self.mapped_bytes
    }

    /// Driver allocation granularity in bytes.
    #[must_use]
    pub const fn granularity(&self) -> usize {
        self.granularity
    }

    /// Number of physical segments currently mapped.
    #[must_use]
    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }
}

impl Drop for VmmAllocation {
    fn drop(&mut self) {
        #[cfg(has_cuda)]
        {
            for seg in self.segments.drain(..).rev() {
                let seg_va = self.va_base + seg.offset as u64;
                // SAFETY: Every segment in `self.segments` was successfully mapped and created.
                let _ = unsafe { ffi::brt_cu_mem_unmap(seg_va, seg.size) };
                let _ = unsafe { ffi::brt_cu_mem_release(seg.handle) };
                self.ledger.release(seg.size as u64);
            }
            if self.va_base != 0 && self.reserved_bytes > 0 {
                // SAFETY: All mapped segments were unmapped above before freeing the VA range.
                let _ = unsafe { ffi::brt_cu_mem_address_free(self.va_base, self.reserved_bytes) };
                self.va_base = 0;
            }
        }
    }
}

/// Unified/managed memory allocation (`cudaMallocManaged`) bounded by [`AllocationLedger`].
#[derive(Debug)]
pub struct ManagedAllocation {
    id: AllocationId,
    device_id: i32,
    ptr: *mut c_void,
    bytes: usize,
    read_mostly: bool,
    #[cfg_attr(not(has_cuda), allow(dead_code))]
    ledger: Arc<AllocationLedger>,
}

// SAFETY: Managed memory pointers are device/host-visible process-wide and freed once in Drop.
unsafe impl Send for ManagedAllocation {}
// SAFETY: Shared access only exposes address/metadata; mutation requires exclusive ownership.
unsafe impl Sync for ManagedAllocation {}

impl ManagedAllocation {
    /// Allocates `bytes` via `cudaMallocManaged(..., cudaMemAttachGlobal)` after ledger admission.
    pub fn new(
        device_id: i32,
        bytes: usize,
        ledger: Arc<AllocationLedger>,
    ) -> Result<Self, CudaError> {
        #[cfg(has_cuda)]
        {
            if bytes == 0 {
                return Err(CudaError::InvalidArg {
                    detail: "managed allocation bytes must be > 0".into(),
                });
            }
            ledger.reserve(bytes as u64)?;
            let mut ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: `ptr` is writable; ledger reserved `bytes` before calling CUDA.
            let rc = unsafe { ffi::brt_cuda_malloc_managed(device_id, bytes, &mut ptr) };
            if rc != 0 {
                ledger.release(bytes as u64);
                return Err(ffi::check_rt("cudaMallocManaged", rc).unwrap_err());
            }
            Ok(Self {
                id: next_allocation_id(),
                device_id,
                ptr,
                bytes,
                read_mostly: false,
                ledger,
            })
        }
        #[cfg(not(has_cuda))]
        {
            let _ = (device_id, bytes, ledger);
            Err(ffi::unavailable())
        }
    }

    /// Sets or clears `cudaMemAdviseSetReadMostly` for immutable prefix slabs.
    pub fn set_read_mostly(&mut self, enable: bool) -> Result<(), CudaError> {
        #[cfg(has_cuda)]
        {
            // SAFETY: `self.ptr` is a live managed allocation covering `self.bytes`.
            let rc = unsafe {
                ffi::brt_cuda_mem_advise_read_mostly(
                    self.device_id,
                    self.ptr,
                    self.bytes,
                    i32::from(enable),
                )
            };
            ffi::check_rt("cudaMemAdvise", rc)?;
            self.read_mostly = enable;
            Ok(())
        }
        #[cfg(not(has_cuda))]
        {
            let _ = enable;
            Err(ffi::unavailable())
        }
    }

    /// Asynchronously prefetches the allocation to `self.device_id` on `stream`.
    pub fn prefetch_to_device(&self, stream: &CudaStream) -> Result<(), CudaError> {
        #[cfg(has_cuda)]
        {
            // SAFETY: `self.ptr` is a live managed allocation covering `self.bytes`; `stream` is live/null.
            let rc = unsafe {
                ffi::brt_cuda_mem_prefetch_async(
                    self.device_id,
                    self.ptr,
                    self.bytes,
                    stream.as_raw(),
                )
            };
            ffi::check_rt("cudaMemPrefetchAsync", rc)
        }
        #[cfg(not(has_cuda))]
        {
            let _ = stream;
            Err(ffi::unavailable())
        }
    }

    /// Unique allocation id.
    #[must_use]
    pub const fn id(&self) -> AllocationId {
        self.id
    }

    /// Owning device ordinal.
    #[must_use]
    pub const fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Managed base pointer (valid on both CPU and GPU when concurrent managed access is supported).
    #[must_use]
    pub const fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Allocated size in bytes.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Whether `cudaMemAdviseSetReadMostly` is currently applied.
    #[must_use]
    pub const fn is_read_mostly(&self) -> bool {
        self.read_mostly
    }
}

impl Drop for ManagedAllocation {
    fn drop(&mut self) {
        #[cfg(has_cuda)]
        if !self.ptr.is_null() {
            // SAFETY: Allocation is owned and freed exactly once in Drop.
            let _ = unsafe { ffi::brt_cuda_free(self.device_id, self.ptr) };
            self.ptr = std::ptr::null_mut();
            self.ledger.release(self.bytes as u64);
        }
    }
}

/// Host-backed test allocation used only inside this crate's unit tests.
#[cfg(test)]
#[allow(dead_code)]
#[derive(Debug)]
#[doc(hidden)]
pub struct TestAllocation {
    id: AllocationId,
    device_id: i32,
    backing: Vec<u8>,
    ledger: Arc<AllocationLedger>,
}

#[cfg(test)]
#[allow(dead_code)]
impl TestAllocation {
    pub(crate) fn new(
        device_id: i32,
        bytes: usize,
        ledger: Arc<AllocationLedger>,
    ) -> Result<Self, CudaError> {
        ledger.reserve(bytes as u64)?;
        Ok(Self {
            id: next_allocation_id(),
            device_id,
            backing: vec![0_u8; bytes],
            ledger,
        })
    }
}

#[cfg(test)]
impl Drop for TestAllocation {
    fn drop(&mut self) {
        self.ledger.release(self.backing.len() as u64);
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn test_device_allocation(
    device_id: i32,
    bytes: usize,
    ledger: Arc<AllocationLedger>,
) -> Result<DeviceAllocation, CudaError> {
    Ok(DeviceAllocation::Test(TestAllocation::new(
        device_id, bytes, ledger,
    )?))
}

/// Hardware-dispatched device allocation enum.
#[derive(Debug)]
pub enum DeviceAllocation {
    /// Discrete GPU VMM allocation (`kDLCUDA` = 2).
    Vmm(VmmAllocation),
    /// Integrated GPU managed allocation (`kDLCUDAManaged` = 13).
    Managed(ManagedAllocation),
    /// Host-backed allocation for crate-local unit tests (never built in release).
    #[cfg(test)]
    Test(TestAllocation),
}

impl DeviceAllocation {
    /// Queries `cudaDevAttrIntegrated` and dispatches to [`VmmAllocation`] or [`ManagedAllocation`].
    pub fn allocate_auto(
        device_id: i32,
        bytes: usize,
        read_mostly_prefix: bool,
        ledger: Arc<AllocationLedger>,
    ) -> Result<Self, CudaError> {
        let props = device::query_device(device_id)?;
        match props.allocation_strategy() {
            AllocationStrategy::DiscreteVmm => Ok(Self::Vmm(VmmAllocation::new(
                device_id, bytes, bytes, ledger,
            )?)),
            AllocationStrategy::IntegratedManaged => {
                let mut alloc = ManagedAllocation::new(device_id, bytes, ledger)?;
                if read_mostly_prefix {
                    alloc.set_read_mostly(true)?;
                }
                Ok(Self::Managed(alloc))
            }
        }
    }

    /// Unique allocation id.
    #[must_use]
    pub const fn id(&self) -> AllocationId {
        match self {
            Self::Vmm(a) => a.id(),
            Self::Managed(a) => a.id(),
            #[cfg(test)]
            Self::Test(a) => a.id,
        }
    }

    /// Owning device ordinal.
    #[must_use]
    pub const fn device_id(&self) -> i32 {
        match self {
            Self::Vmm(a) => a.device_id(),
            Self::Managed(a) => a.device_id(),
            #[cfg(test)]
            Self::Test(a) => a.device_id,
        }
    }

    /// Base device pointer.
    #[must_use]
    pub const fn as_ptr(&self) -> *mut c_void {
        match self {
            Self::Vmm(a) => a.as_ptr(),
            Self::Managed(a) => a.as_ptr(),
            #[cfg(test)]
            Self::Test(a) => a.backing.as_ptr() as *mut c_void,
        }
    }

    /// Live usable byte size (`mapped_bytes` for VMM, `bytes` for managed).
    #[must_use]
    pub const fn size_bytes(&self) -> usize {
        match self {
            Self::Vmm(a) => a.mapped_bytes(),
            Self::Managed(a) => a.bytes(),
            #[cfg(test)]
            Self::Test(a) => a.backing.len(),
        }
    }

    /// DLPack device type code (`kDLCUDA = 2` for VMM, `kDLCUDAManaged = 13` for managed).
    #[must_use]
    pub const fn dlpack_device_type(&self) -> i32 {
        match self {
            Self::Vmm(_) => 2,
            Self::Managed(_) => 13,
            #[cfg(test)]
            Self::Test(_) => 2,
        }
    }

    /// Asynchronous memset on `stream`.
    pub fn memset_async(
        &self,
        value: u8,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if bytes > self.size_bytes() {
            return Err(CudaError::InvalidArg {
                detail: format!(
                    "memset {bytes} B exceeds allocation size {} B",
                    self.size_bytes()
                ),
            });
        }
        #[cfg(has_cuda)]
        {
            // SAFETY: Allocation is live and covers at least `bytes`.
            let rc = unsafe {
                ffi::brt_cuda_memset_async(
                    self.device_id(),
                    self.as_ptr(),
                    i32::from(value),
                    bytes,
                    stream.as_raw(),
                )
            };
            ffi::check_rt("cudaMemsetAsync", rc)
        }
        #[cfg(not(has_cuda))]
        {
            let _ = (value, stream);
            Err(ffi::unavailable())
        }
    }
}

/// Page-locked host staging allocation (`cudaHostAlloc`) bounded by [`AllocationLedger`].
#[derive(Debug)]
pub struct PinnedAllocation {
    id: AllocationId,
    #[cfg_attr(not(has_cuda), allow(dead_code))]
    device_id: i32,
    ptr: *mut c_void,
    bytes: usize,
    #[cfg_attr(not(has_cuda), allow(dead_code))]
    ledger: Arc<AllocationLedger>,
}

// SAFETY: Pinned host memory pointer is owned and freed once in Drop.
unsafe impl Send for PinnedAllocation {}
// SAFETY: Shared access exposes pointer/metadata; writes require `&mut self`.
unsafe impl Sync for PinnedAllocation {}

impl PinnedAllocation {
    /// Allocates `bytes` of page-locked host memory after reserving from `ledger`.
    pub fn new(
        device_id: i32,
        bytes: usize,
        ledger: Arc<AllocationLedger>,
    ) -> Result<Self, CudaError> {
        #[cfg(has_cuda)]
        {
            if bytes == 0 {
                return Err(CudaError::InvalidArg {
                    detail: "pinned allocation bytes must be > 0".into(),
                });
            }
            ledger.reserve(bytes as u64)?;
            let mut ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: `ptr` is writable; ledger reserved `bytes`.
            let rc = unsafe { ffi::brt_cuda_host_alloc(device_id, bytes, &mut ptr) };
            if rc != 0 {
                ledger.release(bytes as u64);
                return Err(ffi::check_rt("cudaHostAlloc", rc).unwrap_err());
            }
            Ok(Self {
                id: next_allocation_id(),
                device_id,
                ptr,
                bytes,
                ledger,
            })
        }
        #[cfg(not(has_cuda))]
        {
            let _ = (device_id, bytes, ledger);
            Err(ffi::unavailable())
        }
    }

    /// Unique allocation id.
    #[must_use]
    pub const fn id(&self) -> AllocationId {
        self.id
    }

    /// Raw host pointer.
    #[must_use]
    pub const fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Size in bytes.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Async host-to-device copy into `dst`.
    pub fn copy_to_device_async(
        &self,
        dst: &DeviceAllocation,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if bytes > self.bytes || bytes > dst.size_bytes() {
            return Err(CudaError::InvalidArg {
                detail: format!(
                    "H2D copy {bytes} B out of bounds (src={}, dst={})",
                    self.bytes,
                    dst.size_bytes()
                ),
            });
        }
        #[cfg(has_cuda)]
        {
            // SAFETY: Both buffers are live and cover at least `bytes`.
            let rc = unsafe {
                ffi::brt_cuda_memcpy_async(
                    self.device_id,
                    dst.as_ptr(),
                    self.ptr,
                    bytes,
                    1,
                    stream.as_raw(),
                )
            };
            ffi::check_rt("cudaMemcpyAsync(HtoD)", rc)
        }
        #[cfg(not(has_cuda))]
        {
            let _ = stream;
            Err(ffi::unavailable())
        }
    }

    /// Async device-to-host copy from `src`.
    pub fn copy_from_device_async(
        &mut self,
        src: &DeviceAllocation,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if bytes > self.bytes || bytes > src.size_bytes() {
            return Err(CudaError::InvalidArg {
                detail: format!(
                    "D2H copy {bytes} B out of bounds (src={}, dst={})",
                    src.size_bytes(),
                    self.bytes
                ),
            });
        }
        #[cfg(has_cuda)]
        {
            // SAFETY: Both buffers are live and cover at least `bytes`.
            let rc = unsafe {
                ffi::brt_cuda_memcpy_async(
                    self.device_id,
                    self.ptr,
                    src.as_ptr(),
                    bytes,
                    2,
                    stream.as_raw(),
                )
            };
            ffi::check_rt("cudaMemcpyAsync(DtoH)", rc)
        }
        #[cfg(not(has_cuda))]
        {
            let _ = stream;
            Err(ffi::unavailable())
        }
    }
}

impl Drop for PinnedAllocation {
    fn drop(&mut self) {
        #[cfg(has_cuda)]
        if !self.ptr.is_null() {
            // SAFETY: Owned pinned allocation is freed exactly once in Drop.
            let _ = unsafe { ffi::brt_cuda_free_host(self.device_id, self.ptr) };
            self.ptr = std::ptr::null_mut();
            self.ledger.release(self.bytes as u64);
        }
    }
}

/// Aligns `value` up to a multiple of non-zero `align` with overflow checking.
pub fn align_up(value: usize, align: usize) -> Result<usize, CudaError> {
    if align == 0 {
        return Err(CudaError::InvalidArg {
            detail: "align must be non-zero".into(),
        });
    }
    let rem = value % align;
    if value.is_multiple_of(align) {
        Ok(value)
    } else {
        value
            .checked_add(align - rem)
            .ok_or(CudaError::Overflow { op: "align_up" })
    }
}
