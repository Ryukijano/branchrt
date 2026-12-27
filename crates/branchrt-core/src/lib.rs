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
    PrecisionPolicy, RetentionPolicy, SnapshotMode, StateKind, TieBreakPolicy, TransferPolicy,
};
