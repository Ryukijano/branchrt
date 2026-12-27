//! Structured, agent-recoverable error taxonomy matching the blueprint control plane.

use std::fmt;

use crate::ids::{ExecId, ModelId};
use crate::ledger::MemoryBucket;
use crate::policy::SnapshotMode;

/// Stable machine-readable error code for MCP, CLI, and gRPC responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorCode {
    /// Pre-flight memory admission failed.
    InsufficientMemoryBudget,
    /// Disallowed host-device transfer attempted.
    UnexpectedHostCopy,
    /// Requested snapshot strategy is unsupported by the adapter.
    SnapshotUnsupported,
    /// Mixed embodiments appeared inside a single batch chunk.
    IncompatibleEmbodiment,
    /// Dtype, shape, alignment, or stride mismatch (zero implicit copy/cast).
    ShapeOrStrideMismatch,
    /// Runtime exceeded wall-time or step-call budget.
    BudgetExceeded,
    /// Candidate backend failed determinism/tolerance comparison.
    DeterminismCheckFailed,
    /// Generation-checked handle is stale or already released.
    HandleExpired,
    /// Execution was cancelled before completion.
    Cancelled,
    /// Requested backend or kernel is unavailable.
    BackendUnavailable,
    /// Invalid configuration or illegal state transition.
    InvalidConfig,
}

impl ErrorCode {
    /// Canonical snake_case identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InsufficientMemoryBudget => "insufficient_memory_budget",
            Self::UnexpectedHostCopy => "unexpected_host_copy",
            Self::SnapshotUnsupported => "snapshot_unsupported",
            Self::IncompatibleEmbodiment => "incompatible_embodiment",
            Self::ShapeOrStrideMismatch => "shape_or_stride_mismatch",
            Self::BudgetExceeded => "budget_exceeded",
            Self::DeterminismCheckFailed => "determinism_check_failed",
            Self::HandleExpired => "handle_expired",
            Self::Cancelled => "cancelled",
            Self::BackendUnavailable => "backend_unavailable",
            Self::InvalidConfig => "invalid_config",
        }
    }
}

/// Typed error returned across BranchRT core boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BranchError {
    /// Allocation request would exceed `budget_bytes - safety_margin_bytes` (or host-pinned cap).
    InsufficientMemoryBudget {
        /// Total bytes required after admission.
        required_bytes: u64,
        /// Effective byte ceiling available for this check.
        available_bytes: u64,
        /// Largest feasible chunk size strictly below the requested batch, when derivable.
        suggested_chunk: Option<usize>,
        /// Bucket that triggered the rejection.
        bucket: MemoryBucket,
        /// True when host-pinned staging shares physical DRAM with device memory.
        unified_memory: bool,
    },
    /// Attempted host-device transfer violated [`crate::policy::TransferPolicy`].
    UnexpectedHostCopy {
        /// Operation name that attempted the transfer.
        op: String,
        /// Transfer size in bytes.
        bytes: u64,
        /// Permitted byte cap (`0` for `DeviceOnly`).
        max_allowed_bytes: u64,
    },
    /// Adapter does not support the requested snapshot strategy.
    SnapshotUnsupported {
        /// Snapshot mode requested by caller.
        requested: SnapshotMode,
        /// Mode supported by the adapter.
        supported: SnapshotMode,
        /// Owning model adapter ID.
        model_id: ModelId,
    },
    /// Batch chunk mixed incompatible robot embodiments.
    IncompatibleEmbodiment {
        /// Embodiment expected by the batch.
        expected: String,
        /// Conflicting embodiment encountered.
        found: String,
    },
    /// Tensor dtype, shape, alignment, or stride contract violated.
    ShapeOrStrideMismatch {
        /// Detailed mismatch explanation.
        detail: String,
    },
    /// Execution hit a caller-supplied compute/time budget.
    BudgetExceeded {
        /// Resource name (e.g., `max_wall_s`, `max_step_calls`).
        resource: String,
        /// Configured ceiling.
        limit: u64,
        /// Observed or requested amount.
        actual: u64,
    },
    /// Backend parity or tie-break determinism verification failed.
    DeterminismCheckFailed {
        /// Detailed failure message.
        detail: String,
    },
    /// Generation-checked handle no longer references a live slot.
    HandleExpired {
        /// Handle kind (e.g., `state`, `slab`, `reservation`).
        kind: &'static str,
        /// Raw slot ID.
        id: u64,
        /// Generation presented by caller.
        expected_gen: u64,
        /// Live generation, or `None` if already removed.
        actual_gen: Option<u64>,
    },
    /// Execution terminated cooperatively due to cancellation.
    Cancelled {
        /// Cancelled execution ID.
        exec_id: ExecId,
        /// Lifecycle stage where cancellation took effect.
        stage: String,
    },
    /// Requested backend/kernel is missing on this host or architecture.
    BackendUnavailable {
        /// Missing backend name.
        backend: String,
        /// Documented fallback, if any.
        fallback: Option<String>,
    },
    /// Invalid configuration, arithmetic overflow, or illegal lifecycle transition.
    InvalidConfig {
        /// Detailed explanation.
        detail: String,
    },
}

impl BranchError {
    /// Returns the stable machine-readable [`ErrorCode`].
    #[must_use]
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::InsufficientMemoryBudget { .. } => ErrorCode::InsufficientMemoryBudget,
            Self::UnexpectedHostCopy { .. } => ErrorCode::UnexpectedHostCopy,
            Self::SnapshotUnsupported { .. } => ErrorCode::SnapshotUnsupported,
            Self::IncompatibleEmbodiment { .. } => ErrorCode::IncompatibleEmbodiment,
            Self::ShapeOrStrideMismatch { .. } => ErrorCode::ShapeOrStrideMismatch,
            Self::BudgetExceeded { .. } => ErrorCode::BudgetExceeded,
            Self::DeterminismCheckFailed { .. } => ErrorCode::DeterminismCheckFailed,
            Self::HandleExpired { .. } => ErrorCode::HandleExpired,
            Self::Cancelled { .. } => ErrorCode::Cancelled,
            Self::BackendUnavailable { .. } => ErrorCode::BackendUnavailable,
            Self::InvalidConfig { .. } => ErrorCode::InvalidConfig,
        }
    }

    /// Indicates whether retrying with adjusted request parameters can succeed.
    #[must_use]
    pub const fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::InsufficientMemoryBudget { .. }
                | Self::SnapshotUnsupported { .. }
                | Self::BudgetExceeded { .. }
                | Self::HandleExpired { .. }
                | Self::BackendUnavailable { .. }
        )
    }

    /// Concise recovery guidance for autonomous callers.
    #[must_use]
    pub const fn suggested_action(&self) -> &'static str {
        match self {
            Self::InsufficientMemoryBudget { .. } => {
                "Retry with suggested_chunk or lower retention/precision"
            }
            Self::UnexpectedHostCopy { .. } => {
                "Use a device-resident kernel/adapter or explicitly opt into AllowStagedCopy"
            }
            Self::SnapshotUnsupported { .. } => {
                "Switch memory_policy to the adapter's supported SnapshotMode"
            }
            Self::IncompatibleEmbodiment { .. } => {
                "Partition rollout batch so every element shares one embodiment"
            }
            Self::ShapeOrStrideMismatch { .. } => {
                "Match declared TensorSpec dtype/shape/stride without implicit casts"
            }
            Self::BudgetExceeded { .. } => "Increase caller budget or reduce candidates/horizon",
            Self::DeterminismCheckFailed { .. } => {
                "Quarantine candidate backend and export trace diff"
            }
            Self::HandleExpired { .. } => "Recreate the state/fork handle and retry",
            Self::Cancelled { .. } => {
                "Confirm pending bytes are reclaimed before starting new work"
            }
            Self::BackendUnavailable { .. } => {
                "Fall back to a listed supported backend from discover_capabilities"
            }
            Self::InvalidConfig { .. } => "Fix configuration parameters or lifecycle call ordering",
        }
    }
}

impl fmt::Display for BranchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientMemoryBudget {
                required_bytes,
                available_bytes,
                suggested_chunk,
                bucket,
                unified_memory,
            } => write!(
                f,
                "insufficient memory budget in {bucket:?} (unified={unified_memory}): required {required_bytes} B > ceiling {available_bytes} B (suggested_chunk={suggested_chunk:?})"
            ),
            Self::UnexpectedHostCopy {
                op,
                bytes,
                max_allowed_bytes,
            } => write!(
                f,
                "unexpected host copy in {op}: {bytes} B exceeds policy cap {max_allowed_bytes} B"
            ),
            Self::SnapshotUnsupported {
                requested,
                supported,
                model_id,
            } => write!(
                f,
                "model {model_id} does not support snapshot mode {}; supported: {}",
                requested.as_str(),
                supported.as_str()
            ),
            Self::IncompatibleEmbodiment { expected, found } => {
                write!(f, "incompatible embodiment: expected {expected}, found {found}")
            }
            Self::ShapeOrStrideMismatch { detail } => write!(f, "shape/stride/dtype mismatch: {detail}"),
            Self::BudgetExceeded {
                resource,
                limit,
                actual,
            } => write!(f, "budget exceeded for {resource}: {actual} > {limit}"),
            Self::DeterminismCheckFailed { detail } => {
                write!(f, "determinism check failed: {detail}")
            }
            Self::HandleExpired {
                kind,
                id,
                expected_gen,
                actual_gen,
            } => write!(
                f,
                "expired {kind} handle id={id} (expected gen {expected_gen}, actual {actual_gen:?})"
            ),
            Self::Cancelled { exec_id, stage } => {
                write!(f, "execution {exec_id} cancelled at stage {stage}")
            }
            Self::BackendUnavailable { backend, fallback } => {
                write!(f, "backend {backend} unavailable (fallback={fallback:?})")
            }
            Self::InvalidConfig { detail } => write!(f, "invalid config: {detail}"),
        }
    }
}

impl std::error::Error for BranchError {}
