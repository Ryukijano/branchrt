//! Wire-level shared enums and small types for the control-plane schema.
//!
//! All enums serialize to the canonical `snake_case` tags used by
//! `branchrt-core`'s `as_str()` labels so MCP / CLI / gRPC wire formats and
//! the gRPC proto enum names stay in lockstep (parity is test-enforced).

use branchrt_core::{
    BranchError, DType, ModelId, PrecisionPolicy, RetentionPolicy, SnapshotMode, TransferPolicy,
};
use serde::{Deserialize, Serialize};

/// Wire precision tag (`storage_dtype`/`accum_dtype` pair).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    /// fp16 storage with fp32 accumulation (RoboJEPA default).
    Fp16AccumFp32,
    /// bf16 storage with fp32 accumulation.
    Bf16AccumFp32,
    /// fp32 storage and accumulation.
    Fp32,
    /// fp64 storage and accumulation (reference mode).
    Fp64,
}

impl Precision {
    /// Converts to the core [`PrecisionPolicy`].
    #[must_use]
    pub const fn to_policy(self) -> PrecisionPolicy {
        match self {
            Self::Fp16AccumFp32 => PrecisionPolicy::with_fp32_accum(DType::F16),
            Self::Bf16AccumFp32 => PrecisionPolicy::with_fp32_accum(DType::Bf16),
            Self::Fp32 => PrecisionPolicy {
                storage_dtype: DType::F32,
                accum_dtype: DType::F32,
            },
            Self::Fp64 => PrecisionPolicy {
                storage_dtype: DType::F64,
                accum_dtype: DType::F64,
            },
        }
    }
}

/// Wire memory/snapshot policy (maps 1:1 to [`SnapshotMode`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPolicy {
    /// Immutable shared prefix slab + copy-on-write deltas.
    ZeroCopySlab,
    /// Deep clone of mutable state.
    FullClone,
    /// Deterministic reset + action-prefix replay.
    PrefixReplayFallback,
}

impl MemoryPolicy {
    /// Canonical wire tag, identical to [`SnapshotMode::as_str`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.to_mode().as_str()
    }

    /// Converts to the core [`SnapshotMode`].
    #[must_use]
    pub const fn to_mode(self) -> SnapshotMode {
        match self {
            Self::ZeroCopySlab => SnapshotMode::ZeroCopySlab,
            Self::FullClone => SnapshotMode::FullClone,
            Self::PrefixReplayFallback => SnapshotMode::PrefixReplayFallback,
        }
    }
}

/// Wire host-transfer policy (`device_only` or staged copy cap).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum TransferPolicySpec {
    /// Forbid all DtoH/HtoD on hot paths (H1–H2).
    #[default]
    DeviceOnly,
    /// Allow page-locked staging up to `max_bytes`.
    AllowStagedCopy {
        /// Permitted staged-transfer ceiling in bytes.
        max_bytes: u64,
    },
}

impl TransferPolicySpec {
    /// Converts to the core [`TransferPolicy`].
    #[must_use]
    pub const fn to_policy(self) -> TransferPolicy {
        match self {
            Self::DeviceOnly => TransferPolicy::DeviceOnly,
            Self::AllowStagedCopy { max_bytes } => TransferPolicy::AllowStagedCopy { max_bytes },
        }
    }
}

/// Wire retention policy for intermediate rollout state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Retention {
    /// Retain only terminal step state/score.
    #[default]
    FinalOnly,
    /// Stream summary statistics without intermediate latents.
    SummaryStats,
    /// Retain all intermediate trajectory states.
    FullTrajectory,
}

impl Retention {
    /// Converts to the core [`RetentionPolicy`].
    #[must_use]
    pub const fn to_policy(self) -> RetentionPolicy {
        match self {
            Self::FinalOnly => RetentionPolicy::FinalOnly,
            Self::SummaryStats => RetentionPolicy::SummaryStats,
            Self::FullTrajectory => RetentionPolicy::FullTrajectory,
        }
    }
}

/// Caller-supplied execution budget ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    /// VRAM ceiling in bytes for this execution.
    pub max_vram_bytes: u64,
    /// Wall-clock ceiling in seconds.
    pub max_wall_s: u64,
    /// Model forward-call ceiling.
    pub max_step_calls: u64,
}

/// Validated non-empty model identifier (wire form of [`ModelId`]).
pub fn parse_model_id(raw: &str) -> Result<ModelId, BranchError> {
    ModelId::new(raw)
}
