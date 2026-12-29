//! Deterministic chunked rollout scheduling for BranchRT.
//!
//! `branchrt-sched` owns the v0.2 scheduler slice: a chunk-size auto-planner
//! backed by the five-bucket [`MemoryLedger`], a cooperative rollout execution
//! loop over [`WorldModelAdapter`] chunks, candidate RNG keyed by
//! `(base_seed, step, candidate_index)` (Invariant N2), deterministic FP32
//! ranking with lowest-index tie-breaks (Invariant N3), boundary cancellation
//! with ledger reclamation (Invariant M4), and Gatekeeper-compatible trace
//! export. It is pure Rust with zero CUDA, tokio, or PyO3 dependencies; arena
//! slabs and kernel dispatch plug in later through the same typed surfaces.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cancel;
pub mod conformal;
pub mod executor;
pub mod mock;
pub mod planner;
pub mod rank;
pub mod rng;
pub mod trace;

pub use cancel::{CancelMode, CancellationToken};
pub use conformal::{
    branch_set_nonconformity, evaluate_numerical_metrics, BranchVerifySummary, CalibrationSet,
    CandidateEnvelope, ConformalCalibrator, DecisionMetrics, NumericalMetrics, PruneAction,
};
pub use executor::{
    Engine, EngineConfig, EventReadyNow, ExecutionRequest, ExecutionResult, ExecutionStatus,
    ReclaimHook,
};
pub use planner::{plan_chunks, ChunkPlan, ResourceEstimate};
pub use rank::{rank_top_k, RankedCandidate};
pub use rng::{candidate_seed, mix64};
pub use trace::{Clock, LogicalClock, TraceLog};
