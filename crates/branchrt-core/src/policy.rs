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

/// Prefix-invariance contract for a state component across rollout steps and forks.
///
/// Governs whether previously written state tokens/units remain valid and immutable
/// when branches diverge or append new units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrefixInvariance {
    /// Every prior token is strictly causal and immutable (e.g., encode-once text KV).
    ExactCausal,
    /// Units of `tokens_per_unit` tokens are causal across committed boundaries,
    /// while tokens inside an uncommitted active unit may attend non-causally.
    BlockCausalCommitted {
        /// Number of logical tokens per committed frame or chunk unit.
        tokens_per_unit: u32,
    },
    /// State mutates globally across steps or mid-chunk and cannot be prefix-shared.
    NonShareable,
}

impl PrefixInvariance {
    /// Canonical snake_case label for manifests and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ExactCausal => "exact_causal",
            Self::BlockCausalCommitted { .. } => "block_causal_committed",
            Self::NonShareable => "non_shareable",
        }
    }

    /// Returns `true` when committed prefix state may be shared read-only across forks.
    #[must_use]
    pub const fn is_shareable(self) -> bool {
        !matches!(self, Self::NonShareable)
    }

    /// Returns the logical tokens per committed unit, when block-causal.
    #[must_use]
    pub const fn tokens_per_unit(self) -> Option<u32> {
        match self {
            Self::BlockCausalCommitted { tokens_per_unit } => Some(tokens_per_unit),
            Self::ExactCausal | Self::NonShareable => None,
        }
    }
}

/// Physical strategy used to fork or maintain a state component per branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ForkSemantics {
    /// Shared immutable prefix pages with copy-on-write append pages of `page_tokens`.
    SharePlusAppendPaged {
        /// Number of tokens per physical KV/state page.
        page_tokens: u32,
    },
    /// Fixed-capacity rolling ring buffer indexed by unit indirection.
    RollingWindowIndirection {
        /// Maximum number of units retained in the sliding window.
        window_units: u32,
    },
    /// Explicit per-branch dense snapshot or private scratch allocation.
    DenseSnapshot {
        /// Materialized byte size reserved per branch.
        bytes_per_branch: u64,
    },
}

impl ForkSemantics {
    /// Canonical snake_case label for manifests and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SharePlusAppendPaged { .. } => "share_plus_append_paged",
            Self::RollingWindowIndirection { .. } => "rolling_window_indirection",
            Self::DenseSnapshot { .. } => "dense_snapshot",
        }
    }

    /// Returns `true` when this strategy shares immutable prefix state across forks.
    #[must_use]
    pub const fn shares_prefix(self) -> bool {
        matches!(self, Self::SharePlusAppendPaged { .. })
    }

    /// Returns the physical page width in tokens, when paged.
    #[must_use]
    pub const fn page_tokens(self) -> Option<u32> {
        match self {
            Self::SharePlusAppendPaged { page_tokens } => Some(page_tokens),
            Self::RollingWindowIndirection { .. } | Self::DenseSnapshot { .. } => None,
        }
    }
}

/// Independent optimization layers supported by BranchRT.
///
/// Each layer is usable on its own without requiring higher layers (e.g., Layer 1
/// single-model acceleration does not require persistent arenas or branching).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OptimizationLayer {
    /// Layer 1: single-model acceleration (fusion, compilation, precision, kernels).
    #[default]
    ModelAcceleration,
    /// Layer 2: persistent state layout, static allocation, and reusable step execution.
    PersistentExecution,
    /// Layer 3: prefix-shared forking, parallel rollouts, ranking, and conformal pruning.
    BranchedPlanning,
}

impl OptimizationLayer {
    /// Canonical snake_case label for manifests and Python API parity.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ModelAcceleration => "model_acceleration",
            Self::PersistentExecution => "persistent_execution",
            Self::BranchedPlanning => "branched_planning",
        }
    }

    /// Returns `true` only for Layer 3 branched planning.
    #[must_use]
    pub const fn requires_branching(self) -> bool {
        matches!(self, Self::BranchedPlanning)
    }
}

/// Semantic category for an individual component in a model's state schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateComponentKind {
    /// Attention key/value cache for committed context or generation units.
    KvCache,
    /// Fixed-length sliding-window latent ring buffer (e.g., LeWorldModel PushT).
    LatentRing,
    /// Robot/camera pose, action history, or extrinsics state.
    PoseActionState,
    /// Encode-once immutable text/conditioning KV cache (e.g., Cosmos3-Nano UND).
    TextConditioningKv,
    /// In-flight uncommitted noisy chunk scratch buffer during AR video denoising.
    ActiveNoisyChunk,
    /// Deterministic PRNG state (e.g., Philox seed and counter offset).
    RngState,
    /// Diffusion/ODE scheduler step index, sigma, or timestep state.
    SchedulerStep,
    /// Causal convolution cache for video VAEs (e.g., `AutoencoderKLWan`).
    VaeConvState,
    /// Adapter-defined custom state component.
    Custom,
}

impl StateComponentKind {
    /// Canonical snake_case label for manifests and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KvCache => "kv_cache",
            Self::LatentRing => "latent_ring",
            Self::PoseActionState => "pose_action_state",
            Self::TextConditioningKv => "text_conditioning_kv",
            Self::ActiveNoisyChunk => "active_noisy_chunk",
            Self::RngState => "rng_state",
            Self::SchedulerStep => "scheduler_step",
            Self::VaeConvState => "vae_conv_state",
            Self::Custom => "custom",
        }
    }

    /// Returns `true` when this component kind is scratch state that must never
    /// be marked prefix-shareable mid-chunk.
    #[must_use]
    pub const fn forbids_prefix_share(self) -> bool {
        matches!(self, Self::ActiveNoisyChunk)
    }
}
