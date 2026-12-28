//! Zero-CUDA core contracts for BranchRT.
//!
//! Defines strongly typed identifiers, dtype/device metadata, transfer and snapshot
//! policies, the five-bucket unified-memory-aware [`MemoryLedger`], minimal
//! [`WorldModelAdapter`] traits, and JSON-serializable [`CapabilityManifest`] /
//! [`TraceEvent`] records with zero external runtime dependencies.

pub mod adapter;
pub mod dtype;
pub mod error;
pub mod ids;
pub mod ledger;
pub mod manifest;
pub mod policy;
pub mod schema;

pub use adapter::{
    ActionSpec, AdapterCapabilities, FootprintEstimate, GoalSpec, ObjectiveSpec, OpaqueStateRef,
    RolloutShape, ScoreOutput, StepContext, StepMetrics, WorldModelAdapter,
};
pub use dtype::{checked_same_dtype, DType, DeviceArch, DeviceSpec, TensorSpec};
pub use error::{BranchError, ErrorCode};
pub use ids::{
    BranchHandle, BranchId, EventId, ExecHandle, ExecId, ModelId, ReservationId, SlabHandle,
    SlabId, StateHandle, StateId, StreamId, VersionedHandle,
};
pub use ledger::{
    suggest_chunk_size, LedgerReservation, MemoryBucket, MemoryBuckets, MemoryLedger,
    MemoryLedgerConfig, ReservationState,
};
pub use manifest::{
    json_escape, CapabilityManifest, DeviceManifest, KernelManifest, TraceEvent, TraceEventKind,
    SCHEMA_VERSION,
};
pub use policy::{
    ForkSemantics, OptimizationLayer, PrecisionPolicy, PrefixInvariance, RetentionPolicy,
    SnapshotMode, StateComponentKind, StateKind, TieBreakPolicy, TransferPolicy,
};
pub use schema::{
    checked_align_up, next_aligned_tokens, vjepa2_ac_tokens_per_unit, BranchSlot,
    CompiledStateLayout, ComponentSlot, StateComponentSpec, StateSchema, LEWM_PUSHT_ACTION_DIM,
    LEWM_PUSHT_HISTORY_SIZE, LEWM_PUSHT_LATENT_DIM, LEWM_PUSHT_TOKENS_PER_FRAME,
    ROBOJEPA_22M_KV_PAGE_TOKENS, ROBOJEPA_22M_PADDED_STRIDE, ROBOJEPA_22M_TOKENS_PER_FRAME,
    VJEPA2_AC_KV_PAGE_TOKENS, VJEPA2_AC_TOKENS_NO_EXTRINSICS, VJEPA2_AC_TOKENS_WITH_EXTRINSICS,
    VJEPA2_AC_VISUAL_PATCHES,
};
