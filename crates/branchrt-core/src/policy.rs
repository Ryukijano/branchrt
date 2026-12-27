//! Execution, transfer, snapshot, precision, and tie-breaking policies.

use crate::dtype::DType;
use crate::error::BranchError;

/// Controls whether host-device memory transfers are permitted during execution.
///
/// Defaults to [`TransferPolicy::DeviceOnly`] to enforce Invariants H1–H2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TransferPolicy {
    /// Forbids all implicit or explicit `DtoH`/`HtoD` transfers on hot paths.
    #[default]
    DeviceOnly,
    /// Permits explicit page-locked staging transfers up to `max_bytes`.
    AllowStagedCopy {
        /// Maximum permitted transfer size in bytes.
        max_bytes: u64,
    },
}

impl TransferPolicy {
    /// Validates a host transfer request against this policy.
    pub fn check_host_copy(&self, op: &str, bytes: u64) -> Result<(), BranchError> {
        match *self {
            Self::DeviceOnly => Err(BranchError::UnexpectedHostCopy {
                op: op.to_string(),
                bytes,
                max_allowed_bytes: 0,
            }),
            Self::AllowStagedCopy { max_bytes } if bytes > max_bytes => {
                Err(BranchError::UnexpectedHostCopy {
                    op: op.to_string(),
                    bytes,
                    max_allowed_bytes: max_bytes,
                })
            }
            Self::AllowStagedCopy { .. } => Ok(()),
        }
    }
}

/// Strategy used by a model adapter to snapshot and fork states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SnapshotMode {
    /// Immutable shared prefix slab with copy-on-write deltas.
    ZeroCopySlab,
    /// Explicit deep clone of mutable state tensors/fields.
    FullClone,
    /// Deterministic reset + action-prefix replay when no mid-episode snapshot is verified.
    PrefixReplayFallback,
}

impl SnapshotMode {
    /// Canonical label for manifests and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ZeroCopySlab => "zero_copy_slab",
            Self::FullClone => "full_clone",
            Self::PrefixReplayFallback => "prefix_replay_fallback",
        }
    }
}

/// High-level state representation class for a model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateKind {
    /// Paged or ring-indexed KV cache (e.g., RoboJEPA 22M/1B).
    KvCachePaged,
    /// Fixed-length sliding window without KV cache (e.g., LeWorldModel PushT).
    SlidingWindow,
    /// Geometric belief plus rigid/deformable physics state (e.g., GeoSurg-style planners).
    BeliefAndPhysics,
}

impl StateKind {
    /// Canonical label for manifests and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KvCachePaged => "kv_cache_paged",
            Self::SlidingWindow => "sliding_window",
            Self::BeliefAndPhysics => "belief_and_physics",
        }
    }
}

/// Explicit storage and reduction precision contract (Invariant N1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrecisionPolicy {
    /// Storage dtype for latent/KV state slabs.
    pub storage_dtype: DType,
    /// Accumulation dtype for reductions and trajectory scoring.
    pub accum_dtype: DType,
}

impl PrecisionPolicy {
    /// Builds a policy using FP32 accumulation (default invariant for scoring/reductions).
    #[must_use]
    pub const fn with_fp32_accum(storage_dtype: DType) -> Self {
        Self {
            storage_dtype,
            accum_dtype: DType::F32,
        }
    }

    /// Rejects non-floating or sub-32-bit reduction accumulators.
    pub fn validate(&self) -> Result<(), BranchError> {
        if !self.storage_dtype.is_floating() {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "storage_dtype must be floating-point, found {}",
                    self.storage_dtype
                ),
            });
        }
        if !matches!(self.accum_dtype, DType::F32 | DType::F64) {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "accum_dtype must be f32 or f64 for reduction invariance, found {}",
                    self.accum_dtype
                ),
            });
        }
        Ok(())
    }
}

/// Deterministic tie-breaking rule for elite selection / top-k (Invariant N3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TieBreakPolicy {
    /// Lowest candidate index wins exact score ties.
    #[default]
    LowestIndex,
}

/// Controls how much intermediate rollout state is retained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RetentionPolicy {
    /// Retain only the terminal step state/score.
    #[default]
    FinalOnly,
    /// Stream summary statistics without retaining intermediate latent tensors.
    SummaryStats,
    /// Retain full intermediate trajectory states.
    FullTrajectory,
}
