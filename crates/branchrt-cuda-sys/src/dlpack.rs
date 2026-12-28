//! DLPack 1.x (`DLManagedTensorVersioned` / `"dltensor_versioned"`) C-ABI exporter.
//!
//! Layout matches upstream `dlpack.h` (DLPack 1.0..=1.3; verified against
//! PyTorch 2.11's `ATen/dlpack.h` via C++ `static_assert` in `tests/hw/`).
//!
//! # Important stream-ordering caveat
//!
//! DLPack's `deleter(DLManagedTensorVersioned*)` signature carries **no CUDA
//! stream parameter**. A consumer that runs asynchronous kernels on a stream
//! unknown to the producer MUST either synchronize that stream before dropping
//! the capsule or register its completion [`CudaEvent`] on the [`SlabLease`]
//! before releasing the capsule. When events are registered, the deleter
//! defers freeing the backing allocation into the [`RetirementRing`] until
//! `cudaEventQuery` reports [`EventStatus::Complete`].

use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::alloc::DeviceAllocation;
use crate::error::CudaError;
use crate::retire::{AllocationId, RetirementRing};
use crate::stream::{CudaEvent, EventStatus};

/// Upstream `DLPACK_MAJOR_VERSION`.
pub const DLPACK_MAJOR_VERSION: u32 = 1;
/// Upstream `DLPACK_MINOR_VERSION` (PyTorch 2.11 `dlpack.h`).
pub const DLPACK_MINOR_VERSION: u32 = 3;

/// `DLPACK_FLAG_BITMASK_READ_ONLY` (`1UL << 0UL`).
pub const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 1_u64 << 0;
/// `DLPACK_FLAG_BITMASK_IS_COPIED` (`1UL << 1UL`).
pub const DLPACK_FLAG_BITMASK_IS_COPIED: u64 = 1_u64 << 1;
/// `DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED` (`1UL << 2UL`).
pub const DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED: u64 = 1_u64 << 2;

/// `DLDeviceType::kDLCPU`.
pub const K_DL_CPU: i32 = 1;
/// `DLDeviceType::kDLCUDA`.
pub const K_DL_CUDA: i32 = 2;
/// `DLDeviceType::kDLCUDAHost`.
pub const K_DL_CUDA_HOST: i32 = 3;
/// `DLDeviceType::kDLCUDAManaged`.
pub const K_DL_CUDA_MANAGED: i32 = 13;

/// `DLDataTypeCode::kDLInt`.
pub const K_DL_INT: u8 = 0;
/// `DLDataTypeCode::kDLUInt`.
pub const K_DL_UINT: u8 = 1;
/// `DLDataTypeCode::kDLFloat`.
pub const K_DL_FLOAT: u8 = 2;
/// `DLDataTypeCode::kDLBfloat`.
pub const K_DL_BFLOAT: u8 = 4;
/// `DLDataTypeCode::kDLBool`.
pub const K_DL_BOOL: u8 = 6;

/// C-ABI `DLPackVersion`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DlPackVersion {
    /// Major ABI version.
    pub major: u32,
    /// Minor backwards-compatible version.
    pub minor: u32,
}

/// C-ABI `DLDevice`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DlDevice {
    /// `DLDeviceType` integer code.
    pub device_type: i32,
    /// Device ordinal.
    pub device_id: i32,
}

/// C-ABI `DLDataType`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DlDataType {
    /// `DLDataTypeCode` byte.
    pub code: u8,
    /// Bits per lane.
    pub bits: u8,
    /// Vector lanes (usually `1`).
    pub lanes: u16,
}

impl DlDataType {
    /// IEEE 754 `float32`.
    pub const F32: Self = Self {
        code: K_DL_FLOAT,
        bits: 32,
        lanes: 1,
    };
    /// IEEE 754 `float16`.
    pub const F16: Self = Self {
        code: K_DL_FLOAT,
        bits: 16,
        lanes: 1,
    };
    /// Brain float16.
    pub const BF16: Self = Self {
        code: K_DL_BFLOAT,
        bits: 16,
        lanes: 1,
    };
    /// Signed 32-bit int.
    pub const I32: Self = Self {
        code: K_DL_INT,
        bits: 32,
        lanes: 1,
    };
    /// Unsigned 8-bit int.
    pub const U8: Self = Self {
        code: K_DL_UINT,
        bits: 8,
        lanes: 1,
    };
    /// Boolean (`kDLBool = 6`, `bits = 8`, `lanes = 1` per upstream `dlpack.h`).
    pub const BOOL: Self = Self {
        code: K_DL_BOOL,
        bits: 8,
        lanes: 1,
    };

    /// Byte size per element (rounded up for sub-byte types).
    #[must_use]
    pub const fn itemsize_bytes(self) -> usize {
        ((self.bits as usize) * (self.lanes as usize)).div_ceil(8)
    }
}

/// C-ABI `DLTensor`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DlTensor {
    /// Data pointer (device pointer for CUDA/CUDA-managed).
    pub data: *mut c_void,
    /// Device descriptor.
    pub device: DlDevice,
    /// Tensor rank.
    pub ndim: i32,
    /// Element dtype.
    pub dtype: DlDataType,
    /// Pointer to `ndim` shape elements (may be null when `ndim == 0`).
    pub shape: *mut i64,
    /// Pointer to `ndim` stride elements in elements (non-null when `ndim != 0` for DLPack >= 1.2).
    pub strides: *mut i64,
    /// Byte offset from `data`.
    pub byte_offset: u64,
}

/// C-ABI `DLManagedTensorVersioned`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DlManagedTensorVersioned {
    /// DLPack ABI version.
    pub version: DlPackVersion,
    /// Producer-private context pointer.
    pub manager_ctx: *mut c_void,
    /// Idempotent deleter invoked once by the consumer.
    pub deleter: Option<unsafe extern "C" fn(*mut DlManagedTensorVersioned)>,
    /// Bitmask flags (`DLPACK_FLAG_BITMASK_*`).
    pub flags: u64,
    /// Borrowed tensor view.
    pub dl_tensor: DlTensor,
}

/// Atomic telemetry counters for lease/deleter lifecycle verification.
#[derive(Debug, Default)]
pub struct DeleterStats {
    /// Number of times `dlpack_versioned_deleter` ran.
    pub deleter_calls: AtomicU64,
    /// Number of times the final `SlabInner` drop freed immediately (no pending events).
    pub freed_immediately: AtomicU64,
    /// Number of times the final `SlabInner` drop deferred free into the retirement ring.
    pub deferred_to_retirement: AtomicU64,
    /// Number of times the ring was full and fell back to synchronizing before free.
    pub sync_fallback_on_full_ring: AtomicU64,
    /// Number of panics caught at the deleter FFI boundary.
    pub panics_caught: AtomicU64,
}

/// Shared retirement queue used by [`SlabLease`] drops and DLPack deleters.
pub type SharedRetirementQueue = Arc<Mutex<RetirementRing<DeviceAllocation>>>;

struct SlabInner {
    alloc: Option<DeviceAllocation>,
    alloc_id: AllocationId,
    device_id: i32,
    dlpack_device_type: i32,
    size_bytes: usize,
    frozen: AtomicBool,
    last_use_events: Mutex<Vec<CudaEvent>>,
    retirement: SharedRetirementQueue,
    stats: Arc<DeleterStats>,
}

impl Drop for SlabInner {
    fn drop(&mut self) {
        let Some(alloc) = self.alloc.take() else {
            return;
        };
        let events = self
            .last_use_events
            .get_mut()
            .map(std::mem::take)
            .unwrap_or_default();

        let mut pending = Vec::new();
        for ev in events {
            match ev.query() {
                Ok(EventStatus::Complete) => {}
                Ok(EventStatus::Pending) | Err(_) => pending.push(ev),
            }
        }

        if pending.is_empty() {
            drop(alloc);
            self.stats.freed_immediately.fetch_add(1, Ordering::Release);
            return;
        }

        if let Ok(mut ring) = self.retirement.lock() {
            match ring.try_push_multi(self.alloc_id, pending, alloc) {
                Ok(()) => {
                    self.stats
                        .deferred_to_retirement
                        .fetch_add(1, Ordering::Release);
                    return;
                }
                Err(rejection) => {
                    let (_err, returned_events, returned_alloc) = rejection.into_parts();
                    drop(ring);
                    for ev in &returned_events {
                        let _ = ev.synchronize();
                    }
                    self.stats
                        .sync_fallback_on_full_ring
                        .fetch_add(1, Ordering::Release);
                    drop(returned_alloc);
                    return;
                }
            }
        }
        // Mutex poisoned: synchronize every pending event conservatively before dropping.
        for ev in &pending {
            let _ = ev.synchronize();
        }
        self.stats
            .sync_fallback_on_full_ring
            .fetch_add(1, Ordering::Release);
        drop(alloc);
    }
}

/// `Arc`-backed ownership handle for a device slab exported via DLPack.
///
/// Cloning shares ownership (e.g., producer keeps one lease while an exported
/// `DLManagedTensorVersioned` holds another). Mutation via
/// [`Self::try_write_guard`] fails closed whenever the slab is frozen OR
/// shared (`Arc::strong_count > 1`).
#[derive(Clone)]
pub struct SlabLease {
    inner: Arc<SlabInner>,
}

impl std::fmt::Debug for SlabLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlabLease")
            .field("alloc_id", &self.inner.alloc_id)
            .field("device_id", &self.inner.device_id)
            .field("size_bytes", &self.inner.size_bytes)
            .field("frozen", &self.is_frozen())
            .field("strong_count", &self.strong_count())
            .finish()
    }
}

/// Exclusive mutable view of an unfrozen, unshared [`SlabLease`].
pub struct SlabWriteGuard<'a> {
    alloc: &'a mut DeviceAllocation,
}

impl SlabWriteGuard<'_> {
    /// Raw mutable device pointer.
    #[must_use]
    pub const fn as_mut_ptr(&self) -> *mut c_void {
        self.alloc.as_ptr()
    }

    /// Size of the slab in bytes.
    #[must_use]
    pub const fn size_bytes(&self) -> usize {
        self.alloc.size_bytes()
    }

    /// Underlying [`DeviceAllocation`].
    #[must_use]
    pub const fn allocation(&self) -> &DeviceAllocation {
        self.alloc
    }
}

impl SlabLease {
    /// Wraps a [`DeviceAllocation`] with event-gated retirement support.
    #[must_use]
    pub fn new(
        alloc: DeviceAllocation,
        retirement: SharedRetirementQueue,
        stats: Arc<DeleterStats>,
    ) -> Self {
        let alloc_id = alloc.id();
        let device_id = alloc.device_id();
        let dlpack_device_type = alloc.dlpack_device_type();
        let size_bytes = alloc.size_bytes();
        Self {
            inner: Arc::new(SlabInner {
                alloc: Some(alloc),
                alloc_id,
                device_id,
                dlpack_device_type,
                size_bytes,
                frozen: AtomicBool::new(false),
                last_use_events: Mutex::new(Vec::new()),
                retirement,
                stats,
            }),
        }
    }

    /// Unique allocation id.
    #[must_use]
    pub fn alloc_id(&self) -> AllocationId {
        self.inner.alloc_id
    }

    /// Device ordinal.
    #[must_use]
    pub fn device_id(&self) -> i32 {
        self.inner.device_id
    }

    /// DLPack device type (`kDLCUDA = 2` or `kDLCUDAManaged = 13`).
    #[must_use]
    pub fn dlpack_device_type(&self) -> i32 {
        self.inner.dlpack_device_type
    }

    /// Raw device pointer.
    #[must_use]
    pub fn as_ptr(&self) -> *mut c_void {
        self.inner
            .alloc
            .as_ref()
            .map_or(ptr::null_mut(), DeviceAllocation::as_ptr)
    }

    /// Slab size in bytes.
    #[must_use]
    pub fn size_bytes(&self) -> usize {
        self.inner.size_bytes
    }

    /// Current `Arc` strong count (producer + clones + live DLPack exports).
    #[must_use]
    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.inner)
    }

    /// Permanently marks this slab immutable (forces `READ_ONLY` on DLPack exports).
    pub fn freeze(&self) {
        self.inner.frozen.store(true, Ordering::Release);
    }

    /// Whether the slab has been frozen.
    #[must_use]
    pub fn is_frozen(&self) -> bool {
        self.inner.frozen.load(Ordering::Acquire)
    }

    /// Shared access to deleter/reclamation telemetry counters.
    #[must_use]
    pub fn stats(&self) -> Arc<DeleterStats> {
        Arc::clone(&self.inner.stats)
    }

    /// Registers a completion event that must finish before the backing memory may be freed.
    pub fn record_consumer_event(&self, event: CudaEvent) -> Result<(), CudaError> {
        let mut events = self
            .inner
            .last_use_events
            .lock()
            .map_err(|_| CudaError::InvalidArg {
                detail: "last_use_events mutex poisoned".into(),
            })?;
        events.push(event);
        Ok(())
    }

    /// Fails closed if the slab is frozen OR shared (`strong_count > 1`).
    pub fn try_write_guard(&mut self) -> Result<SlabWriteGuard<'_>, CudaError> {
        let alloc_id = self.inner.alloc_id.0;
        let frozen = self.is_frozen();
        if frozen {
            return Err(CudaError::MutatingSharedSlab {
                alloc_id,
                frozen: true,
                strong_count: Arc::strong_count(&self.inner),
            });
        }
        let strong_before = Arc::strong_count(&self.inner);
        let Some(inner) = Arc::get_mut(&mut self.inner) else {
            return Err(CudaError::MutatingSharedSlab {
                alloc_id,
                frozen: false,
                strong_count: strong_before,
            });
        };
        let alloc = inner.alloc.as_mut().ok_or(CudaError::InvalidArg {
            detail: "slab allocation already released".into(),
        })?;
        Ok(SlabWriteGuard { alloc })
    }

    /// Exports a DLPack 1.x `DLManagedTensorVersioned` holding an `Arc` lease clone.
    ///
    /// Always populates explicit row-major `strides` when `shape` is non-empty
    /// (required by DLPack >= 1.2). Forces `DLPACK_FLAG_BITMASK_READ_ONLY` when
    /// the slab is frozen.
    pub fn export_versioned(
        &self,
        shape: Vec<i64>,
        strides_opt: Option<Vec<i64>>,
        dtype: DlDataType,
        byte_offset: u64,
        read_only: bool,
        override_device_type: Option<i32>,
    ) -> Result<ExportedDlTensor, CudaError> {
        let strides = match strides_opt {
            Some(s) => {
                if s.len() != shape.len() {
                    return Err(CudaError::InvalidArg {
                        detail: format!(
                            "strides rank {} does not match shape rank {}",
                            s.len(),
                            shape.len()
                        ),
                    });
                }
                s
            }
            None => compute_row_major_strides(&shape)?,
        };

        let elem_count = checked_numel(&shape)?;
        let data_bytes = elem_count
            .checked_mul(dtype.itemsize_bytes() as u64)
            .ok_or(CudaError::Overflow {
                op: "export_versioned::data_bytes",
            })?;
        let end_bytes = byte_offset
            .checked_add(data_bytes)
            .ok_or(CudaError::Overflow {
                op: "export_versioned::end_bytes",
            })?;
        if end_bytes > self.inner.size_bytes as u64 {
            return Err(CudaError::InvalidArg {
                detail: format!(
                    "DLPack view [{byte_offset}..{end_bytes}) exceeds slab size {} B",
                    self.inner.size_bytes
                ),
            });
        }
        let base_ptr = self.as_ptr();
        let align = dtype.itemsize_bytes().max(1);
        let addr =
            (base_ptr as usize as u64)
                .checked_add(byte_offset)
                .ok_or(CudaError::Overflow {
                    op: "export_versioned::addr",
                })?;
        if !addr.is_multiple_of(align as u64) {
            return Err(CudaError::Alignment {
                required: align,
                address: addr,
            });
        }

        let ndim = i32::try_from(shape.len()).map_err(|_| CudaError::InvalidArg {
            detail: "tensor rank exceeds i32::MAX".into(),
        })?;
        let mut shape_box = shape.into_boxed_slice();
        let mut strides_box = strides.into_boxed_slice();
        let shape_ptr = if ndim == 0 {
            ptr::null_mut()
        } else {
            shape_box.as_mut_ptr()
        };
        let strides_ptr = if ndim == 0 {
            ptr::null_mut()
        } else {
            strides_box.as_mut_ptr()
        };

        let flags = if read_only || self.is_frozen() {
            DLPACK_FLAG_BITMASK_READ_ONLY
        } else {
            0
        };
        let device_type = override_device_type.unwrap_or(self.inner.dlpack_device_type);

        let ctx = Box::new(ManagerCtx {
            _lease: self.clone(),
            _shape: shape_box,
            _strides: strides_box,
            stats: Arc::clone(&self.inner.stats),
            deleted: AtomicBool::new(false),
        });
        let ctx_ptr = Box::into_raw(ctx).cast::<c_void>();

        let managed = Box::new(DlManagedTensorVersioned {
            version: DlPackVersion {
                major: DLPACK_MAJOR_VERSION,
                minor: DLPACK_MINOR_VERSION,
            },
            manager_ctx: ctx_ptr,
            deleter: Some(dlpack_versioned_deleter),
            flags,
            dl_tensor: DlTensor {
                data: if elem_count == 0 {
                    ptr::null_mut()
                } else {
                    base_ptr
                },
                device: DlDevice {
                    device_type,
                    device_id: self.inner.device_id,
                },
                ndim,
                dtype,
                shape: shape_ptr,
                strides: strides_ptr,
                byte_offset,
            },
        });

        Ok(ExportedDlTensor {
            raw: Box::into_raw(managed),
        })
    }
}

struct ManagerCtx {
    _lease: SlabLease,
    _shape: Box<[i64]>,
    _strides: Box<[i64]>,
    stats: Arc<DeleterStats>,
    deleted: AtomicBool,
}

/// Owned handle to an exported [`DlManagedTensorVersioned`] not yet handed to a consumer.
///
/// If dropped in Rust without calling [`Self::into_raw`], invokes the exact same
/// deleter path so zero memory leaks.
pub struct ExportedDlTensor {
    raw: *mut DlManagedTensorVersioned,
}

// SAFETY: Owns heap-allocated `DlManagedTensorVersioned` and `Arc`-backed `SlabLease`.
unsafe impl Send for ExportedDlTensor {}

impl ExportedDlTensor {
    /// Transfers raw ownership to a C/Python consumer (`"dltensor_versioned"` PyCapsule).
    #[must_use]
    pub fn into_raw(mut self) -> *mut DlManagedTensorVersioned {
        let ptr = self.raw;
        self.raw = ptr::null_mut();
        ptr
    }
}

impl AsRef<DlManagedTensorVersioned> for ExportedDlTensor {
    fn as_ref(&self) -> &DlManagedTensorVersioned {
        // SAFETY: `self.raw` is non-null and uniquely owned until `into_raw` or `Drop`.
        unsafe { &*self.raw }
    }
}

impl Drop for ExportedDlTensor {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let ptr = self.raw;
            self.raw = ptr::null_mut();
            // SAFETY: `ptr` was produced by `Box::into_raw` in `export_versioned` and not yet consumed.
            unsafe { dlpack_versioned_deleter(ptr) };
        }
    }
}

/// C-ABI deleter for [`DlManagedTensorVersioned`].
///
/// Strictly idempotent and wrapped in `std::panic::catch_unwind` so panics never
/// unwind across the C FFI boundary.
///
/// # Safety
///
/// `self_ptr` must be null or a valid pointer produced by [`SlabLease::export_versioned`].
pub unsafe extern "C" fn dlpack_versioned_deleter(self_ptr: *mut DlManagedTensorVersioned) {
    if self_ptr.is_null() {
        return;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `self_ptr` came from `Box::into_raw` in `export_versioned`.
        let managed = unsafe { Box::from_raw(self_ptr) };
        let ctx_ptr = managed.manager_ctx.cast::<ManagerCtx>();
        if ctx_ptr.is_null() {
            return;
        }
        // SAFETY: `ctx_ptr` is uniquely owned by `managed` and checked non-null.
        let already = unsafe { (*ctx_ptr).deleted.swap(true, Ordering::AcqRel) };
        if already {
            return;
        }
        // SAFETY: First and only deletion of `ctx_ptr`; reconstruct Box to drop lease, shape, strides.
        let ctx = unsafe { Box::from_raw(ctx_ptr) };
        ctx.stats.deleter_calls.fetch_add(1, Ordering::Release);
        drop(ctx);
    }));
    if result.is_err() {
        // Best-effort abort-free containment; stats cannot safely be touched if ctx panicked mid-drop.
        let _ = std::io::Write::write_all(
            &mut std::io::stderr(),
            b"branchrt-cuda-sys: panic caught in dlpack_versioned_deleter\n",
        );
    }
}

/// Validated summary returned by [`validate_managed_tensor_versioned`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedDlTensor {
    /// Canonical DLPack dtype triple.
    pub dtype: DlDataType,
    /// Product of shape dimensions.
    pub numel: u64,
    /// Total tensor byte size (`numel * itemsize_bytes`).
    pub data_bytes: u64,
    /// Byte offset relative to `dl_tensor.data`.
    pub byte_offset: u64,
    /// Whether `DLPACK_FLAG_BITMASK_READ_ONLY` is set.
    pub read_only: bool,
    /// Whether `DLPACK_FLAG_BITMASK_IS_COPIED` is set.
    pub is_copied: bool,
}

const KNOWN_DLPACK_FLAGS: u64 = DLPACK_FLAG_BITMASK_READ_ONLY
    | DLPACK_FLAG_BITMASK_IS_COPIED
    | DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED;

fn is_canonical_dlpack_dtype(dtype: DlDataType) -> bool {
    if dtype.lanes != 1 {
        return false;
    }
    matches!(
        (dtype.code, dtype.bits),
        (K_DL_INT, 8 | 16 | 32 | 64)
            | (K_DL_UINT, 8)
            | (K_DL_FLOAT, 16 | 32 | 64)
            | (K_DL_BFLOAT, 16)
            | (K_DL_BOOL, 8)
    )
}

/// Validates an incoming `DLManagedTensorVersioned` before zero-copy import.
///
/// Fails closed on major version mismatch, unknown flag bits, device mismatch,
/// non-canonical dtype encodings (including `(kDLBool, 1 bit)`), missing
/// strides when `ndim != 0`, non-contiguous strides, misalignment, or
/// out-of-bounds views relative to `allocation_bytes`.
///
/// # Safety
///
/// `managed` must be null or point to a valid `DlManagedTensorVersioned` whose
/// `shape` and `strides` arrays remain live and readable for `ndim` elements
/// for the duration of this call.
pub unsafe fn validate_managed_tensor_versioned(
    managed: *const DlManagedTensorVersioned,
    expected_device_type: i32,
    expected_device_id: i32,
    allocation_bytes: usize,
    min_alignment: usize,
) -> Result<ValidatedDlTensor, CudaError> {
    if managed.is_null() {
        return Err(CudaError::InvalidArg {
            detail: "managed tensor pointer is null".into(),
        });
    }
    // SAFETY: caller guarantees `managed` points to a readable struct.
    let m = unsafe { &*managed };
    if m.version.major != DLPACK_MAJOR_VERSION {
        return Err(CudaError::InvalidArg {
            detail: format!(
                "unsupported dlpack major version {}.{} (expected {DLPACK_MAJOR_VERSION}.x)",
                m.version.major, m.version.minor
            ),
        });
    }
    if (m.flags & !KNOWN_DLPACK_FLAGS) != 0 {
        return Err(CudaError::InvalidArg {
            detail: format!(
                "unknown dlpack flag bits: {:#x}",
                m.flags & !KNOWN_DLPACK_FLAGS
            ),
        });
    }
    let t = &m.dl_tensor;
    if t.device.device_type != expected_device_type || t.device.device_id != expected_device_id {
        return Err(CudaError::InvalidArg {
            detail: format!(
                "dlpack device mismatch: got ({}, {}), expected ({expected_device_type}, {expected_device_id})",
                t.device.device_type, t.device.device_id
            ),
        });
    }
    if !is_canonical_dlpack_dtype(t.dtype) {
        return Err(CudaError::InvalidArg {
            detail: format!(
                "unsupported or non-canonical dlpack dtype (code={}, bits={}, lanes={})",
                t.dtype.code, t.dtype.bits, t.dtype.lanes
            ),
        });
    }
    if t.ndim < 0 {
        return Err(CudaError::InvalidArg {
            detail: format!("negative dlpack ndim: {}", t.ndim),
        });
    }
    let ndim = t.ndim as usize;
    let shape: &[i64] = if ndim == 0 {
        &[]
    } else {
        if t.shape.is_null() {
            return Err(CudaError::InvalidArg {
                detail: "dlpack shape pointer is null for ndim > 0".into(),
            });
        }
        // SAFETY: caller guarantees `shape` has `ndim` readable elements.
        unsafe { std::slice::from_raw_parts(t.shape, ndim) }
    };
    let numel = checked_numel(shape)?;
    if ndim > 0 {
        if t.strides.is_null() {
            return Err(CudaError::InvalidArg {
                detail: "dlpack strides pointer is null for ndim > 0 (explicit strides required)"
                    .into(),
            });
        }
        // SAFETY: caller guarantees `strides` has `ndim` readable elements.
        let strides = unsafe { std::slice::from_raw_parts(t.strides, ndim) };
        let expected = compute_row_major_strides(shape)?;
        if numel > 0 && strides != expected.as_slice() {
            return Err(CudaError::InvalidArg {
                detail: format!(
                    "non-contiguous dlpack strides {strides:?} (expected row-major {expected:?})"
                ),
            });
        }
    }
    let data_bytes =
        numel
            .checked_mul(t.dtype.itemsize_bytes() as u64)
            .ok_or(CudaError::Overflow {
                op: "validate_managed_tensor_versioned::data_bytes",
            })?;
    let end_bytes = t
        .byte_offset
        .checked_add(data_bytes)
        .ok_or(CudaError::Overflow {
            op: "validate_managed_tensor_versioned::end_bytes",
        })?;
    if end_bytes > allocation_bytes as u64 {
        return Err(CudaError::InvalidArg {
            detail: format!(
                "dlpack view [{}..{end_bytes}) exceeds allocation size {allocation_bytes} B",
                t.byte_offset
            ),
        });
    }
    if numel > 0 && t.data.is_null() {
        return Err(CudaError::InvalidArg {
            detail: "dlpack data pointer is null for non-empty tensor".into(),
        });
    }
    let align = min_alignment.max(t.dtype.itemsize_bytes()).max(1);
    let addr = (t.data as usize as u64)
        .checked_add(t.byte_offset)
        .ok_or(CudaError::Overflow {
            op: "validate_managed_tensor_versioned::addr",
        })?;
    if !addr.is_multiple_of(align as u64) {
        return Err(CudaError::Alignment {
            required: align,
            address: addr,
        });
    }
    Ok(ValidatedDlTensor {
        dtype: t.dtype,
        numel,
        data_bytes,
        byte_offset: t.byte_offset,
        read_only: (m.flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0,
        is_copied: (m.flags & DLPACK_FLAG_BITMASK_IS_COPIED) != 0,
    })
}

fn checked_numel(shape: &[i64]) -> Result<u64, CudaError> {
    let mut total = 1_u64;
    for &d in shape {
        if d < 0 {
            return Err(CudaError::InvalidArg {
                detail: format!("negative dimension {d} in shape {shape:?}"),
            });
        }
        total = total.checked_mul(d as u64).ok_or(CudaError::Overflow {
            op: "checked_numel",
        })?;
    }
    Ok(total)
}

fn compute_row_major_strides(shape: &[i64]) -> Result<Vec<i64>, CudaError> {
    let mut strides = vec![0_i64; shape.len()];
    let mut running = 1_i64;
    for (idx, &d) in shape.iter().enumerate().rev() {
        if d < 0 {
            return Err(CudaError::InvalidArg {
                detail: format!("negative dimension {d} in shape {shape:?}"),
            });
        }
        strides[idx] = running;
        running = running.checked_mul(d).ok_or(CudaError::Overflow {
            op: "compute_row_major_strides",
        })?;
    }
    Ok(strides)
}
