//! Minimal model-adapter trait covering RoboJEPA, LeWorldModel PushT, and GeoSurg-style planners.

use crate::dtype::{DType, TensorSpec};
use crate::error::BranchError;
use crate::ids::{ExecId, ModelId, StateHandle, StreamId};
use crate::ledger::MemoryBuckets;
use crate::policy::{PrecisionPolicy, SnapshotMode, StateKind, TieBreakPolicy, TransferPolicy};

/// Action layout and embodiment specification declared by a model adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct ActionSpec {
    /// Action vector dimensionality.
    pub dim: usize,
    /// Canonical layout name (e.g., `"droid_7d"`, `"pusht_2d"`, `"surgical_pose_jaw"`).
    pub layout_tag: String,
    /// Optional embodiment constraint (chunks must not mix incompatible embodiments).
    pub embodiment_tag: Option<String>,
    /// Optional element-wise `(low, high)` bounds.
    pub bounds: Option<(Vec<f32>, Vec<f32>)>,
    /// Optional control step period in seconds.
    pub dt_s: Option<f32>,
}

/// Static capability declaration returned by every [`WorldModelAdapter`].
#[derive(Debug, Clone, PartialEq)]
pub struct AdapterCapabilities {
    /// High-level state layout class.
    pub state_kind: StateKind,
    /// Verified snapshot/fork mechanism supported by the adapter.
    pub snapshot_mode: SnapshotMode,
    /// Whether read-only prefix sharing is supported without copying.
    pub supports_prefix_share: bool,
    /// Whether fixed-shape CUDA Graph capture is currently safe.
    pub supports_cuda_graph: bool,
    /// Whether step/score outputs calibrated uncertainty estimates `U_i`.
    pub supports_uncertainty: bool,
    /// Optional upper bound hint for single-chunk batch size.
    pub max_batch_hint: Option<usize>,
    /// Host synchronization operations executed per step (`0` required for strict `DeviceOnly`).
    pub host_sync_ops_per_step: u32,
    /// Supported storage dtypes.
    pub dtypes: Vec<DType>,
    /// Action space contract.
    pub action_spec: ActionSpec,
    /// Single-step latent or state buffer descriptor.
    pub latent_layout: TensorSpec,
}

/// Request shape supplied to [`WorldModelAdapter::estimate_footprint`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RolloutShape {
    /// Total candidate rollouts requested.
    pub num_candidates: usize,
    /// Candidates evaluated per chunk.
    pub chunk_size: usize,
    /// Planning horizon in steps.
    pub horizon: usize,
    /// Number of WM sub-steps per action.
    pub action_repeat: usize,
    /// Storage and accumulation precision contract.
    pub precision: PrecisionPolicy,
    /// Host transfer policy.
    pub transfer_policy: TransferPolicy,
}

/// Pre-flight footprint breakdown produced before allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FootprintEstimate {
    /// Five-bucket byte estimate for the requested chunk shape.
    pub buckets: MemoryBuckets,
    /// Fixed (chunk-independent) bytes charged to the primary ceiling.
    pub fixed_bytes: u64,
    /// Marginal bytes per candidate inside a chunk (including transient spike share).
    pub per_candidate_bytes: u64,
    /// Indicates whether cache-fill / roll transient spikes are included.
    pub includes_transient_spike: bool,
    /// Human-readable warnings (e.g., host sync ops present).
    pub warnings: Vec<String>,
}

/// Opaque handle returned from state encoding (zero raw device pointers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpaqueStateRef {
    /// Generation-checked state handle.
    pub state: StateHandle,
    /// Snapshot mode backing this state.
    pub snapshot_mode: SnapshotMode,
    /// Reserved byte footprint.
    pub byte_len: u64,
    /// True when the underlying prefix slab is immutable.
    pub frozen: bool,
}

/// Goal descriptor passed to [`WorldModelAdapter::score_batch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalSpec {
    /// Logical goal identifier.
    pub goal_id: String,
    /// Optional target step indices for sub-goal scoring (`None` = terminal step).
    pub target_steps: Option<Vec<usize>>,
    /// Goal tensor layout descriptor.
    pub layout: TensorSpec,
}

/// Objective function used to rank imagined trajectories.
#[derive(Debug, Clone, PartialEq)]
pub enum ObjectiveSpec {
    /// View-weighted negative mean L1 distance (RoboJEPA default).
    MeanNegL1 {
        /// Optional per-view weights.
        view_weights: Option<Vec<f32>>,
    },
    /// Terminal negative MSE sum (LeWorldModel PushT default).
    NegMseLastStep,
    /// Counterfactual contrast `ΔX^(A,B) = F(b,B) - F(b,A)` (GeoSurg-style).
    CounterfactualContrast,
    /// Discounted return minus uncertainty penalty `λ * U_i`.
    WeightedReturn {
        /// Discount factor `γ`.
        gamma: f32,
        /// Uncertainty penalty `λ`.
        uncertainty_penalty: f32,
    },
}

/// FP32 scoring output returned by [`WorldModelAdapter::score_batch`].
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreOutput {
    /// Per-candidate scores accumulated in FP32 (higher is better).
    pub scores_fp32: Vec<f32>,
    /// Optional per-candidate uncertainty estimates `U_i` (FP32).
    pub uncertainties: Option<Vec<f32>>,
    /// Tie-breaking rule for elite selection.
    pub tie_break: TieBreakPolicy,
}

/// Execution telemetry recorded by a single chunk step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StepMetrics {
    /// Model forward calls executed.
    pub step_calls: u64,
    /// Host-device copy bytes observed during the call (`0` required in `DeviceOnly`).
    pub host_copy_bytes: u64,
    /// Host synchronization ops observed during the call.
    pub host_sync_ops: u32,
    /// Measured wall/device duration in nanoseconds.
    pub duration_ns: u64,
}

/// Execution context passed into adapter calls (zero tokio/PyO3/CUDA deps).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepContext {
    /// Owning execution ID.
    pub exec_id: ExecId,
    /// Logical stream identifier.
    pub stream_id: StreamId,
    /// Precision contract for this execution.
    pub precision: PrecisionPolicy,
    /// Host transfer policy.
    pub transfer_policy: TransferPolicy,
    /// Deterministic candidate RNG seed decoupled from chunk ordering.
    pub seed: u64,
    /// Cooperative cancellation flag sampled at chunk/step boundaries.
    pub cancelled: bool,
}

/// Minimal zero-CUDA model-adapter contract spanning KV-cache, sliding-window,
/// and belief/physics counterfactual world models.
pub trait WorldModelAdapter: Send + Sync {
    /// Lightweight CPU metadata accompanying each state or branch (position, embodiment, RNG key, solver epoch).
    type StateMeta: Clone + Send + Sync;

    /// Returns the adapter's unique model identifier.
    fn id(&self) -> &ModelId;

    /// Returns static capability and safety declarations.
    fn capabilities(&self) -> &AdapterCapabilities;

    /// Estimates exact five-bucket byte footprint prior to allocation.
    fn estimate_footprint(&self, req: &RolloutShape) -> FootprintEstimate;

    /// Encodes observation descriptors into an initial immutable root state.
    fn encode(
        &self,
        obs_specs: &[TensorSpec],
        ctx: &StepContext,
    ) -> Result<(OpaqueStateRef, Self::StateMeta), BranchError>;

    /// Forks lightweight branch metadata from `parent` without silent tensor copies.
    fn fork_meta(
        &self,
        parent: &Self::StateMeta,
        n_branches: usize,
    ) -> Result<Vec<Self::StateMeta>, BranchError>;

    /// Advances a batch chunk of states by one action step (or `action_repeat` sub-steps).
    fn step_batch(
        &self,
        state_in: &[Self::StateMeta],
        action_spec: &TensorSpec,
        ctx: &StepContext,
    ) -> Result<(Vec<Self::StateMeta>, StepMetrics), BranchError>;

    /// Scores predicted states in FP32 with optional uncertainty output.
    fn score_batch(
        &self,
        states: &[Self::StateMeta],
        goal: &GoalSpec,
        objective: &ObjectiveSpec,
    ) -> Result<ScoreOutput, BranchError>;
}
