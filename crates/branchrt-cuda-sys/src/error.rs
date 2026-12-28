//! Error types returned by `branchrt-cuda-sys`.

use std::fmt;

/// Typed error returned by CUDA driver/runtime calls, allocators, and DLPack export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CudaError {
    /// Compiled without `--features cuda` or CUDA runtime/driver libraries were absent.
    Unavailable {
        /// Human-readable reason CUDA is unavailable.
        reason: String,
    },
    /// CUDA Runtime API failure (`cuda*`).
    Runtime {
        /// Operation label.
        op: &'static str,
        /// Raw `cudaError_t` code.
        code: i32,
        /// Message from `cudaGetErrorString`.
        message: String,
    },
    /// CUDA Driver API failure (`cu*`).
    Driver {
        /// Operation label.
        op: &'static str,
        /// Raw `CUresult` code.
        code: i32,
        /// Message from `cuGetErrorString`.
        message: String,
    },
    /// Invalid caller argument or state transition.
    InvalidArg {
        /// Detailed explanation.
        detail: String,
    },
    /// Pre-flight allocation ledger rejected an allocation before touching CUDA.
    BudgetExceeded {
        /// Bytes requested.
        requested_bytes: u64,
        /// Currently reserved bytes.
        used_bytes: u64,
        /// Hard configured ceiling.
        limit_bytes: u64,
    },
    /// Attempted to mutably borrow a frozen or shared (e.g., DLPack-exported) slab.
    MutatingSharedSlab {
        /// Allocation id involved.
        alloc_id: u64,
        /// Whether the slab is permanently frozen.
        frozen: bool,
        /// Active strong reference count at check time.
        strong_count: usize,
    },
    /// Pointer or offset failed required alignment.
    Alignment {
        /// Required alignment in bytes.
        required: usize,
        /// Observed address/offset.
        address: u64,
    },
    /// Checked integer arithmetic overflow.
    Overflow {
        /// Operation context.
        op: &'static str,
    },
    /// Bounded retirement ring is full; caller must poll/drain before pushing more entries.
    RetirementRingFull {
        /// Ring capacity.
        capacity: usize,
    },
    /// A panic occurred inside an FFI boundary callback and was contained.
    PanicCaught {
        /// Boundary label.
        boundary: &'static str,
    },
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable { reason } => write!(f, "CUDA unavailable: {reason}"),
            Self::Runtime { op, code, message } => {
                write!(f, "CUDA runtime error in {op} (code {code}): {message}")
            }
            Self::Driver { op, code, message } => {
                write!(f, "CUDA driver error in {op} (code {code}): {message}")
            }
            Self::InvalidArg { detail } => write!(f, "invalid argument: {detail}"),
            Self::BudgetExceeded {
                requested_bytes,
                used_bytes,
                limit_bytes,
            } => write!(
                f,
                "CUDA ledger budget exceeded: requested {requested_bytes} B + used {used_bytes} B > limit {limit_bytes} B"
            ),
            Self::MutatingSharedSlab {
                alloc_id,
                frozen,
                strong_count,
            } => write!(
                f,
                "refusing mutation of slab {alloc_id} (frozen={frozen}, strong_count={strong_count})"
            ),
            Self::Alignment { required, address } => {
                write!(f, "address 0x{address:x} not aligned to {required} B")
            }
            Self::Overflow { op } => write!(f, "integer overflow in {op}"),
            Self::RetirementRingFull { capacity } => {
                write!(f, "CUDA retirement ring full (capacity={capacity})")
            }
            Self::PanicCaught { boundary } => write!(f, "panic caught at FFI boundary {boundary}"),
        }
    }
}

impl std::error::Error for CudaError {}
