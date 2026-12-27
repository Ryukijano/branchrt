//! Typed request/response schema for the 10 control-plane tools (Blueprint §4.1).
//!
//! One schema is shared verbatim by MCP, CLI, and gRPC. Requests use
//! `deny_unknown_fields` so malformed agent payloads fail closed with
//! `invalid_input` instead of being silently misparsed.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::wire::{Budget, MemoryPolicy, Precision, Retention, TransferPolicySpec};

// ---------------------------------------------------------------------------
// Tool names (deterministic contract across transports)
// ---------------------------------------------------------------------------

/// Canonical tool names in declaration order.
pub const TOOL_NAMES: [&str; 10] = [
    "discover_capabilities",
    "estimate_resources",
    "create_state",
    "fork_state",
    "execute_rollouts",
    "rank_trajectories",
    "profile_execution",
    "compare_backends",
    "export_trace",
    "cancel_execution",
];

// ---------------------------------------------------------------------------
// discover_capabilities
// ---------------------------------------------------------------------------

/// Request for `discover_capabilities`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct DiscoverCapabilitiesRequest {
    /// Optional device-arch filter (e.g., `"sm_121"`, `"sm_90"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_filter: Option<String>,
    /// Include kernel listing.
    #[serde(default)]
    pub include_kernels: bool,
    /// Include model-adapter listing.
    #[serde(default)]
    pub include_models: bool,
}

/// One advertised device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceInfo {
    /// Device index.
    pub id: u32,
    /// Architecture tag (`"gb10"`, `"h200"`, `"l40s"`, ...).
    pub arch: String,
    /// Compute-capability tag (`"sm_121"`, ...).
    pub sm: String,
    /// Total VRAM in bytes.
    pub vram_bytes: u64,
    /// Whether device memory is unified with host.
    pub unified_mem: bool,
    /// Nominal memory bandwidth in GB/s, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nominal_bw_gbs: Option<f64>,
}

/// One advertised model adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Model adapter identifier.
    pub id: String,
    /// High-level state layout class.
    pub state_kind: String,
    /// Verified snapshot mechanism.
    pub snapshot_mode: String,
    /// Whether read-only prefix sharing works without copying.
    pub supports_prefix_share: bool,
    /// Whether CUDA-Graph capture is currently safe.
    pub supports_cuda_graph: bool,
    /// Whether calibrated uncertainty `U_i` is emitted.
    pub supports_uncertainty: bool,
    /// Host sync ops per step (0 required for `device_only`).
    pub host_sync_ops_per_step: u32,
    /// Action space dimensionality.
    pub action_dim: usize,
    /// Canonical action layout tag.
    pub action_layout: String,
    /// Supported storage dtypes.
    pub dtypes: Vec<String>,
}

/// One advertised standalone kernel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelInfo {
    /// Canonical kernel name.
    pub name: String,
    /// Implementation track (`cutile-rs`, `cuda-oxide`, `cuda-cpp`, `triton`).
    pub track: String,
    /// Supported architectures.
    pub archs: Vec<String>,
    /// Semantic version.
    pub version: String,
    /// Documented fallback, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback: Option<String>,
}

/// Runtime hard limits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeLimits {
    /// Maximum concurrent executions.
    pub max_concurrent_execs: u32,
    /// Whether host copies are allowed by default policy.
    pub allow_host_copy: bool,
}

/// Response for `discover_capabilities`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoverCapabilitiesResponse {
    /// Visible GPU devices.
    pub devices: Vec<DeviceInfo>,
    /// Registered model adapters.
    pub models: Vec<ModelInfo>,
    /// Available standalone kernels.
    pub kernels: Vec<KernelInfo>,
    /// Runtime limits.
    pub limits: RuntimeLimits,
}

// ---------------------------------------------------------------------------
// estimate_resources
// ---------------------------------------------------------------------------

/// Request for `estimate_resources` (mandatory dry-run planner).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EstimateResourcesRequest {
    /// Target model adapter id.
    pub model_id: String,
    /// Optional existing state to plan against.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_id: Option<String>,
    /// Total candidate rollouts.
    pub num_candidates: u32,
    /// Planning horizon in steps.
    pub horizon: u32,
    /// WM sub-steps per action.
    pub action_repeat: u32,
    /// Storage/accumulation precision contract.
    pub precision: Precision,
    /// Snapshot/memory strategy.
    pub memory_policy: MemoryPolicy,
    /// Optional explicit chunk size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_size: Option<u32>,
}

/// Five-bucket byte estimate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteBreakdown {
    /// Frozen model weights.
    pub weights: u64,
    /// Immutable prefix/state reservation.
    pub prefix: u64,
    /// Copy-on-write deltas.
    pub cow: u64,
    /// Transient peak (e.g., `+1×` KV cache-fill spike).
    pub transient_peak: u64,
    /// Page-locked host staging.
    pub host_pinned: u64,
}

/// Response for `estimate_resources`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EstimateResourcesResponse {
    /// Whether the plan fits caller/policy ceilings.
    pub feasible: bool,
    /// Byte breakdown by bucket.
    pub bytes: ByteBreakdown,
    /// Recommended chunk size.
    pub recommended_chunk: u32,
    /// Estimated model forward calls.
    pub est_step_calls: u64,
    /// Estimated wall-time range `[low, high]` in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub est_wall_s_range: Option<[f64; 2]>,
    /// Roofline classification (`compute_bound`, `memory_bound`, `launch_bound`).
    pub roofline_class: String,
    /// Human-readable warnings (e.g., `host_sync_ops > 0`).
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------
// create_state
// ---------------------------------------------------------------------------

/// Request for `create_state`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CreateStateRequest {
    /// Model adapter id.
    pub model_id: String,
    /// Raw observation reference (exclusive with `latent_ref`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_ref: Option<String>,
    /// Pre-encoded latent reference (exclusive with `observation_ref`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent_ref: Option<String>,
    /// Free-form metadata (embodiment tag, pose, RNG key, ...).
    #[serde(default)]
    pub metadata: Value,
    /// Optional host-transfer policy for the ingest path.
    #[serde(default)]
    pub transfer_policy: TransferPolicySpec,
    /// Time-to-live in seconds (session LRU guard).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_s: Option<u64>,
    /// Idempotency key — same key replays the same response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
}

/// Response for `create_state`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreateStateResponse {
    /// New state identifier (`state-N`).
    pub state_id: String,
    /// Generation counter for ABA-safe handles.
    pub generation: u64,
    /// Owning model adapter id.
    pub model_id: String,
    /// Snapshot mode backing this state.
    pub snapshot_mode: String,
    /// Bytes reserved in the memory ledger.
    pub bytes_reserved: u64,
    /// Owning device index.
    pub device: u32,
    /// Immutable-prefix flag (always `true` on create).
    pub frozen: bool,
}

// ---------------------------------------------------------------------------
// fork_state
// ---------------------------------------------------------------------------

/// Request for `fork_state`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForkStateRequest {
    /// Parent state id.
    pub parent_state_id: String,
    /// Number of branch children.
    pub num_branches: u32,
    /// Snapshot/memory strategy.
    pub memory_policy: MemoryPolicy,
    /// Optional per-branch labels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<String>>,
    /// Idempotency key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
}

/// One forked branch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchRef {
    /// Branch identifier (`branch-N`).
    pub id: String,
    /// Branch generation.
    pub generation: u64,
}

/// Response for `fork_state`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForkStateResponse {
    /// Shared branch-group identifier.
    pub branch_group_id: String,
    /// Forked branches `(id, generation)`.
    pub branch_ids: Vec<BranchRef>,
    /// Net new bytes reserved by the fork.
    pub bytes_delta: u64,
    /// Snapshot mode actually used.
    pub mode_used: String,
    /// Bytes physically copied (`0` for true CoW prefix sharing).
    pub copy_bytes: u64,
}

// ---------------------------------------------------------------------------
// execute_rollouts
// ---------------------------------------------------------------------------

/// Request for `execute_rollouts`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecuteRolloutsRequest {
    /// State to roll (exclusive with `branch_group_id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_id: Option<String>,
    /// Branch group to roll (exclusive with `state_id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_group_id: Option<String>,
    /// Action-sequence reference (exclusive with `inline_actions`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_spec_ref: Option<String>,
    /// Inline action tensor payload (row-major, exclusive with `action_spec_ref`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_actions: Option<Vec<f32>>,
    /// Planning horizon in steps.
    pub horizon: u32,
    /// WM sub-steps per action.
    pub action_repeat: u32,
    /// Optional explicit chunk size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk_size: Option<u32>,
    /// Precision contract.
    pub precision: Precision,
    /// Hard caller budgets (VRAM, wall time, step calls).
    pub budget: Budget,
    /// Host-transfer policy.
    #[serde(default)]
    pub transfer_policy: TransferPolicySpec,
    /// Deterministic candidate seed.
    pub seed: u64,
    /// Intermediate-state retention.
    #[serde(default)]
    pub retention_policy: Retention,
    /// Optional opt-in pruning policy (off by default for invariance).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pruning_policy: Option<Value>,
    /// Run asynchronously and return `exec_id` early.
    #[serde(default)]
    pub async_mode: bool,
}

/// Lifecycle status of an execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecStatus {
    /// Admitted, waiting for GPU slot.
    Queued,
    /// Actively stepping chunks.
    Running,
    /// Finished successfully.
    Completed,
    /// Stopped by `cancel_execution`.
    Cancelled,
    /// Terminated by budget/policy error.
    Failed,
}

/// Response for `execute_rollouts`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecuteRolloutsResponse {
    /// Execution identifier (`exec-N`).
    pub exec_id: String,
    /// Current lifecycle status.
    pub status: ExecStatus,
    /// Candidates that finished.
    pub completed_candidates: u32,
    /// Candidates pruned (opt-in only).
    pub pruned_candidates: u32,
    /// Peak allocated bytes observed.
    pub peak_bytes: u64,
    /// Host-copy bytes observed (must be 0 under `device_only`).
    pub host_copy_bytes: u64,
    /// Elapsed wall seconds.
    pub wall_s: f64,
    /// Opaque result handle for `rank_trajectories`.
    pub result_handle: String,
    /// Trace identifier for `export_trace`.
    pub trace_id: String,
    /// Effective seed used.
    pub seed_used: u64,
}

// ---------------------------------------------------------------------------
// rank_trajectories
// ---------------------------------------------------------------------------

/// Tie-break rule (`lowest_index` is the only supported deterministic mode).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TieBreak {
    /// Lowest candidate index wins exact score ties.
    #[default]
    LowestIndex,
}

/// Request for `rank_trajectories`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RankTrajectoriesRequest {
    /// Result handle from `execute_rollouts`.
    pub result_handle: String,
    /// Goal descriptor reference.
    pub goal_ref: String,
    /// Objective (`mean_neg_l1`, `neg_mse_last_step`, `counterfactual_contrast`, `weighted_return`).
    pub objective: String,
    /// Uncertainty penalty `λ` applied to `U_i`.
    #[serde(default)]
    pub uncertainty_penalty: f32,
    /// Elite count.
    pub top_k: u32,
    /// Deterministic tie-break (always `lowest_index`).
    #[serde(default)]
    pub tie_break: TieBreak,
    /// Return winning action sequences by handle.
    #[serde(default)]
    pub return_actions: bool,
    /// Return per-candidate scores.
    #[serde(default)]
    pub return_scores: bool,
}

/// One ranked candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedCandidate {
    /// Candidate index in the original batch.
    pub candidate_idx: u32,
    /// FP32-accumulated score (higher is better).
    pub score_fp32: f32,
    /// Calibrated uncertainty `U_i`, if supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<f32>,
    /// Optional per-view score breakdown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view_scores: Option<Vec<f32>>,
    /// Action-sequence reference (large tensors by handle, never inlined).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_seq_ref: Option<String>,
}

/// Response for `rank_trajectories`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankTrajectoriesResponse {
    /// Ranked elites in deterministic order.
    pub ranked: Vec<RankedCandidate>,
    /// Score dtype (always `fp32`).
    pub score_dtype: String,
    /// Total candidates evaluated.
    pub num_evaluated: u32,
    /// Candidates tied exactly at the top-k cutoff.
    pub num_tied_at_cutoff: u32,
}

// ---------------------------------------------------------------------------
// profile_execution
// ---------------------------------------------------------------------------

/// Profiling mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileMode {
    /// In-process NVTX-style range timing (no external tools).
    LightweightNvtx,
    /// CUPTI activity trace (isolated re-run).
    Cupti,
    /// Emit `nsys` command recipe (never runs silently).
    NsysCmd,
    /// Emit `ncu` command recipe (never runs silently).
    NcuCmd,
}

/// Request for `profile_execution`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileExecutionRequest {
    /// Finished or live execution id (exclusive with `target_spec`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exec_id: Option<String>,
    /// Inline target spec (exclusive with `exec_id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_spec: Option<Value>,
    /// Profiling mode.
    pub mode: ProfileMode,
    /// Warmup repetitions.
    #[serde(default)]
    pub repeat_warmup: u32,
    /// Measured repetitions.
    pub repeat_measure: u32,
}

/// Time breakdown in seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileBreakdown {
    /// Device-to-host time.
    pub dtoh_s: f64,
    /// Host-to-device time.
    pub htod_s: f64,
    /// Device-to-device copy time.
    pub d2d_s: f64,
    /// Kernel execution time.
    pub kernel_s: f64,
    /// Allocation time.
    pub alloc_s: f64,
    /// Host-synchronization time.
    pub host_sync_s: f64,
}

/// Response for `profile_execution` (Gatekeeper-compatible).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileExecutionResponse {
    /// Time breakdown separating host mistakes from GPU compute.
    pub breakdown: ProfileBreakdown,
    /// Peak allocated bytes.
    pub peak_alloc_bytes: u64,
    /// Peak reserved bytes.
    pub peak_resv_bytes: u64,
    /// Host sync operations counted.
    pub host_sync_ops: u32,
    /// Achieved bandwidth in GB/s, if measurable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub achieved_bw_gbs: Option<f64>,
    /// Roofline bound classification, if computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roofline_bound: Option<String>,
    /// Artifact references (`nsys`/`ncu` recipes, JSON dumps).
    pub artifact_refs: Vec<String>,
}

// ---------------------------------------------------------------------------
// compare_backends
// ---------------------------------------------------------------------------

/// Numeric/determinism tolerance for backend comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tolerance {
    /// Maximum absolute score error.
    pub max_abs_err: f64,
    /// Maximum relative score error.
    pub max_rel_err: f64,
    /// Require zero top-1 flips.
    pub require_top1_match: bool,
    /// Optional elite-k overlap requirement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elite_k: Option<u32>,
}

/// Request for `compare_backends` (invariant-first: same seed + fixed actions).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompareBackendsRequest {
    /// Workload descriptor reference.
    pub workload_ref: String,
    /// Reference backend name.
    pub baseline_backend: String,
    /// Candidate backend name.
    pub candidate_backend: String,
    /// Numeric/determinism tolerances.
    pub tolerance: Tolerance,
    /// Deterministic seed (identical on both backends).
    pub seed: u64,
    /// Optional device index pin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_id: Option<u32>,
}

/// Response for `compare_backends`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompareBackendsResponse {
    /// Whether all tolerances held (fails closed on breach).
    pub passed: bool,
    /// Median speedup (candidate vs baseline).
    pub speedup_median: f64,
    /// p95 speedup.
    pub speedup_p95: f64,
    /// VRAM delta in bytes (candidate − baseline).
    pub vram_delta_bytes: i64,
    /// Maximum absolute diff observed.
    pub max_abs_diff: f64,
    /// Maximum relative diff observed.
    pub max_rel_diff: f64,
    /// Top-1 ranking flips.
    pub top1_flips: u32,
    /// Elite-k overlap count, if requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elite_overlap: Option<u32>,
    /// Sanitizer status, if run (`"clean"`, `"memcheck_fail"`, ...).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sanitizer_status: Option<String>,
    /// Evidence artifact reference (diff JSON).
    pub evidence_ref: String,
}

// ---------------------------------------------------------------------------
// export_trace
// ---------------------------------------------------------------------------

/// Trace export format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceFormat {
    /// Newline-delimited JSON events.
    Jsonl,
    /// Chrome `chrome://tracing` format.
    ChromeTrace,
    /// Parquet columnar export.
    Parquet,
    /// Gatekeeper evidence JSON.
    GatekeeperJson,
}

/// Immutable execution provenance (Blueprint §4.3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    /// Git commit of the runtime build.
    pub git_rev: String,
    /// Rust toolchain string.
    pub toolchain: String,
    /// CUDA toolkit version, if applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_ver: Option<String>,
    /// GPU architecture tag.
    pub arch: String,
    /// Execution seed.
    pub seed: u64,
    /// Model adapter id.
    pub model_id: String,
}

/// Request for `export_trace`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportTraceRequest {
    /// Execution id (exclusive with `trace_id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exec_id: Option<String>,
    /// Trace id (exclusive with `exec_id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trace_id: Option<String>,
    /// Export format.
    pub format: TraceFormat,
    /// Include environment manifest block.
    #[serde(default)]
    pub include_env_manifest: bool,
    /// Output path — must stay inside the configured trace root
    /// (path traversal is rejected with `invalid_input`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_path: Option<String>,
}

/// Response for `export_trace`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportTraceResponse {
    /// Artifact URI inside the trace root.
    pub artifact_uri: String,
    /// SHA-256 of the exported artifact.
    pub sha256: String,
    /// Artifact size in bytes.
    pub bytes: u64,
    /// Trace schema version.
    pub schema_version: String,
    /// Immutable provenance block.
    pub provenance: Provenance,
}

// ---------------------------------------------------------------------------
// cancel_execution
// ---------------------------------------------------------------------------

/// Cancellation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelMode {
    /// Finish the in-flight chunk, then stop cooperatively.
    GracefulChunk,
    /// Abort the stream immediately (drain event before reclaim).
    AbortStream,
}

/// Request for `cancel_execution`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CancelExecutionRequest {
    /// Execution to cancel.
    pub exec_id: String,
    /// Cancellation mode.
    #[serde(default)]
    pub mode: Option<CancelMode>,
    /// Also release retained state handles.
    #[serde(default)]
    pub release_state_handles: bool,
}

/// Terminal cancel outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelOutcome {
    /// Execution was live and is now cancelled.
    Cancelled,
    /// Execution had already finished.
    AlreadyDone,
    /// No such execution exists.
    NotFound,
}

/// Response for `cancel_execution` (idempotent — safe to repeat).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CancelExecutionResponse {
    /// Execution identifier.
    pub exec_id: String,
    /// Status before this call.
    pub prior_status: ExecStatus,
    /// Terminal outcome.
    pub final_status: CancelOutcome,
    /// Bytes still pinned by in-flight stream events.
    pub freed_bytes_pending: u64,
    /// Bytes already reclaimed into the ledger.
    pub freed_bytes_reclaimed: u64,
    /// Wall seconds elapsed before cancel took effect.
    pub wall_s_elapsed: f64,
}
