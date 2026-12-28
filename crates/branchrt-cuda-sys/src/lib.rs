//! Zero-external-dependency CUDA driver/runtime FFI leaf crate for BranchRT.
//!
//! Keeps all `unsafe` CUDA FFI isolated inside this leaf crate so upper crates
//! (`branchrt-core`, `branchrt-arena`, `branchrt-sched`, `branchrt-mcp`,
//! `branchrt-py`) retain `unsafe_code = "forbid"`.
//!
//! On hosts without CUDA (or without `--features cuda`), the crate compiles
//! cleanly and returns [`CudaError::Unavailable`].

pub mod alloc;
pub mod device;
pub mod dlpack;
pub mod error;
pub mod ffi;
pub mod retire;
pub mod stream;

pub use alloc::{
    align_up, next_allocation_id, AllocationLedger, DeviceAllocation, ManagedAllocation,
    PinnedAllocation, VmmAllocation,
};
pub use device::{
    device_count, init_driver, mem_info, query_device, AllocationStrategy, DeviceProps, MemInfo,
};
pub use dlpack::{
    dlpack_versioned_deleter, validate_managed_tensor_versioned, DeleterStats, DlDataType,
    DlDevice, DlManagedTensorVersioned, DlPackVersion, DlTensor, ExportedDlTensor,
    SharedRetirementQueue, SlabLease, SlabWriteGuard, ValidatedDlTensor,
    DLPACK_FLAG_BITMASK_IS_COPIED, DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED,
    DLPACK_FLAG_BITMASK_READ_ONLY, DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION, K_DL_BFLOAT,
    K_DL_BOOL, K_DL_CPU, K_DL_CUDA, K_DL_CUDA_HOST, K_DL_CUDA_MANAGED, K_DL_FLOAT, K_DL_INT,
    K_DL_UINT,
};
pub use error::CudaError;
pub use retire::{AllocationId, RetirementRing};
pub use stream::{
    parse_dlpack_cuda_stream, producer_consumer_stream_handoff, CudaEvent, CudaStream, EventStatus,
    StreamHandoff,
};

/// Returns `true` when compiled with CUDA headers/libraries (`cfg(has_cuda)`).
#[must_use]
pub const fn has_cuda_backend() -> bool {
    cfg!(has_cuda)
}
