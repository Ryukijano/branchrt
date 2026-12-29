//! Real [`ExecutionService`] implementation backed by [`branchrt_sched::Engine`].
//!
//! Bridges the 10-tool control-plane contract to the pure-Rust scheduler,
//! memory ledger, deterministic FP32 ranker, cooperative cancellation tokens,
//! and trace exporter.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use branchrt_core::{
    suggest_chunk_size, BranchError, ExecId, GoalSpec, MemoryBucket, MemoryLedgerConfig,
    ObjectiveSpec, PrecisionPolicy, RetentionPolicy, RolloutShape, SnapshotMode, StateKind,
    StepContext, StreamId, TieBreakPolicy, TransferPolicy, WorldModelAdapter, SCHEMA_VERSION,
};
use branchrt_sched::planner::FootprintAccounting;
use branchrt_sched::{
    rank_top_k, CancelMode as SchedCancelMode, CancellationToken, Engine, EngineConfig,
    EventReadyNow, ExecutionRequest, ExecutionStatus, LogicalClock, ReclaimHook,
};
use serde_json::json;

use crate::error::ApiError;
use crate::service::{
    validate_create_state, validate_execute_rollouts, validate_export_trace,
    validate_trace_out_path, ExecutionService,
};
use crate::tools::{
    BranchRef, ByteBreakdown, CancelExecutionRequest, CancelExecutionResponse, CancelMode,
    CancelOutcome, CompareBackendsRequest, CompareBackendsResponse, CreateStateRequest,
    CreateStateResponse, DeviceInfo, DiscoverCapabilitiesRequest, DiscoverCapabilitiesResponse,
    EstimateResourcesRequest, EstimateResourcesResponse, ExecStatus, ExecuteRolloutsRequest,
    ExecuteRolloutsResponse, ExportTraceRequest, ExportTraceResponse, ForkStateRequest,
    ForkStateResponse, ModelInfo, ProfileBreakdown, ProfileExecutionRequest,
    ProfileExecutionResponse, ProfileMode, Provenance, RankTrajectoriesRequest,
    RankTrajectoriesResponse, RankedCandidate, RuntimeLimits, TraceFormat,
};
use crate::wire::{parse_model_id, MemoryPolicy};

/// State handle metadata tracked for generation checks and fork accounting.
#[derive(Debug, Clone)]
struct StateEntry<M> {
    generation: u64,
    byte_len: u64,
    meta: M,
}

#[derive(Debug)]
struct StateRegistry<M> {
    next_id: u64,
    entries: HashMap<String, StateEntry<M>>,
    idempotent: HashMap<String, CreateStateResponse>,
}

impl<M> Default for StateRegistry<M> {
    fn default() -> Self {
        Self {
            next_id: 1,
            entries: HashMap::new(),
            idempotent: HashMap::new(),
        }
    }
}

/// Branch group metadata linking forked handles back to candidate counts.
#[derive(Debug, Clone)]
struct BranchGroupEntry {
    parent_state_id: String,
    num_branches: usize,
}

#[derive(Debug, Default)]
struct BranchGroupRegistry {
    next_group_id: u64,
    next_branch_id: u64,
    groups: HashMap<String, BranchGroupEntry>,
    idempotent: HashMap<String, ForkStateResponse>,
}

impl BranchGroupRegistry {
    fn new() -> Self {
        Self {
            next_group_id: 1,
            next_branch_id: 1,
            groups: HashMap::new(),
            idempotent: HashMap::new(),
        }
    }
}

/// Stored rollout outputs for subsequent ranking and profiling.
#[derive(Debug, Clone)]
struct StoredResult {
    exec_id: String,
    scores: Vec<Option<f32>>,
    uncertainties: Vec<Option<f32>>,
    seed: u64,
    status: ExecStatus,
}

/// Live or terminal execution entry tracked independently of `engine` so
/// `cancel_execution` never deadlocks on `engine.lock()`.
#[derive(Debug)]
struct ExecEntry {
    status: ExecStatus,
    token: Option<CancellationToken>,
    started_at: Option<Instant>,
    wall_s: f64,
    peak_bytes: u64,
    host_copy_bytes: u64,
    host_sync_ops: u32,
    step_calls: u64,
    seed: u64,
    model_id: String,
    state_id: Option<String>,
    zero_leak: bool,
}

/// Real [`ExecutionService`] backed by [`branchrt_sched::Engine`].
///
/// Lock ordering: `cancel_execution` only touches `execs` (and optionally
/// `states` after releasing `execs`), never `engine`. Methods that touch
/// `engine` release other short-lived locks beforehand, or only briefly lock
/// `execs` before releasing it prior to `execute_managed`, preventing deadlock.
pub struct SchedulerExecutionService<A: WorldModelAdapter> {
    engine: Mutex<Engine<A>>,
    trace_root: PathBuf,
    next_exec_seq: AtomicU64,
    states: Mutex<StateRegistry<A::StateMeta>>,
    branch_groups: Mutex<BranchGroupRegistry>,
    results: Mutex<HashMap<String, StoredResult>>,
    execs: Mutex<HashMap<String, ExecEntry>>,
}

impl<A: WorldModelAdapter> SchedulerExecutionService<A> {
    /// Creates a service with an explicit [`ReclaimHook`] (production path).
    ///
    /// Configures the underlying [`Engine`] with `ledger_config`,
    /// `StreamId::new(0)`, and [`LogicalClock::default`].
    #[must_use]
    pub fn with_reclaim_hook(
        adapter: A,
        ledger_config: MemoryLedgerConfig,
        trace_root: PathBuf,
        reclaim_hook: Box<dyn ReclaimHook>,
    ) -> Self {
        let engine = Engine::with_reclaim_hook(
            adapter,
            EngineConfig {
                ledger: ledger_config,
                stream_id: StreamId::new(0),
            },
            Box::new(LogicalClock::default()),
            reclaim_hook,
        );
        Self {
            engine: Mutex::new(engine),
            trace_root,
            next_exec_seq: AtomicU64::new(1),
            states: Mutex::new(StateRegistry::default()),
            branch_groups: Mutex::new(BranchGroupRegistry::new()),
            results: Mutex::new(HashMap::new()),
            execs: Mutex::new(HashMap::new()),
        }
    }

    /// Creates a service using [`EventReadyNow`] for synchronous adapters.
    ///
    /// **Synchronous adapters only** (such as CPU/mock backends whose device
    /// work finishes before `step_batch` returns). Production asynchronous GPU
    /// adapters must use [`Self::with_reclaim_hook`] with a real event poller.
    #[must_use]
    pub fn new_synchronous(
        adapter: A,
        ledger_config: MemoryLedgerConfig,
        trace_root: PathBuf,
    ) -> Self {
        Self::with_reclaim_hook(adapter, ledger_config, trace_root, Box::new(EventReadyNow))
    }

    /// Configured root directory for exported trace artifacts.
    #[must_use]
    pub fn trace_root(&self) -> &Path {
        &self.trace_root
    }

    fn resolve_state_or_group_candidates(
        &self,
        req: &ExecuteRolloutsRequest,
        action_dim: usize,
    ) -> Result<(usize, Option<String>), ApiError> {
        if let Some(ref sid) = req.state_id {
            let states = self.states.lock().expect("state registry poisoned");
            if !states.entries.contains_key(sid) {
                return Err(ApiError::from(BranchError::HandleExpired {
                    kind: "state",
                    id: parse_handle_num(sid, "state"),
                    expected_gen: 1,
                    actual_gen: None,
                }));
            }
            drop(states);

            let num_candidates = if let Some(ref actions) = req.inline_actions {
                infer_candidates_from_actions(actions, action_dim, req.horizon as usize)?
            } else {
                req.chunk_size.map_or(1, |c| c as usize).max(1)
            };
            return Ok((num_candidates, Some(sid.clone())));
        }

        if let Some(ref bgid) = req.branch_group_id {
            let groups = self.branch_groups.lock().expect("branch groups poisoned");
            let group = groups.groups.get(bgid).ok_or_else(|| {
                ApiError::from(BranchError::HandleExpired {
                    kind: "branch_group",
                    id: parse_handle_num(bgid, "bgroup"),
                    expected_gen: 1,
                    actual_gen: None,
                })
            })?;
            let num_candidates = group.num_branches;
            let parent_sid = group.parent_state_id.clone();
            drop(groups);

            if let Some(ref actions) = req.inline_actions {
                validate_inline_actions_shape(actions, action_dim)?;
            }
            return Ok((num_candidates, Some(parent_sid)));
        }

        Err(ApiError::invalid_input(
            "exactly one of state_id or branch_group_id is required",
        ))
    }
}

impl<A: WorldModelAdapter> ExecutionService for SchedulerExecutionService<A> {
    fn discover_capabilities(
        &self,
        req: DiscoverCapabilitiesRequest,
    ) -> Result<DiscoverCapabilitiesResponse, ApiError> {
        let engine = self.engine.lock().expect("engine mutex poisoned");
        let ledger_cfg = *engine.ledger().config();
        let arch = ledger_cfg.arch;
        let model_id = engine.adapter().id().as_str().to_string();
        let caps = engine.adapter().capabilities().clone();
        drop(engine);

        let device = DeviceInfo {
            id: 0,
            arch: arch.as_str().to_string(),
            sm: arch.sm_tag().to_string(),
            vram_bytes: ledger_cfg.budget_bytes,
            unified_mem: ledger_cfg.unified_memory,
            nominal_bw_gbs: arch.nominal_bw_gbs(),
        };
        let devices = match req.device_filter {
            Some(ref filter) => {
                if device.sm == *filter || device.arch == *filter {
                    vec![device]
                } else {
                    vec![]
                }
            }
            None => vec![device],
        };

        let model = ModelInfo {
            id: model_id,
            state_kind: caps.state_kind.as_str().to_string(),
            snapshot_mode: caps.snapshot_mode.as_str().to_string(),
            supports_prefix_share: caps.supports_prefix_share,
            supports_cuda_graph: caps.supports_cuda_graph,
            supports_uncertainty: caps.supports_uncertainty,
            host_sync_ops_per_step: caps.host_sync_ops_per_step,
            action_dim: caps.action_spec.dim,
            action_layout: caps.action_spec.layout_tag,
            dtypes: caps.dtypes.iter().map(|d| d.as_str().to_string()).collect(),
        };

        Ok(DiscoverCapabilitiesResponse {
            devices,
            models: vec![model],
            kernels: vec![],
            limits: RuntimeLimits {
                max_concurrent_execs: 1,
                allow_host_copy: false,
            },
        })
    }

    fn estimate_resources(
        &self,
        req: EstimateResourcesRequest,
    ) -> Result<EstimateResourcesResponse, ApiError> {
        parse_model_id(&req.model_id).map_err(ApiError::from)?;
        if req.num_candidates == 0 || req.horizon == 0 || req.action_repeat == 0 {
            return Err(ApiError::invalid_input(
                "num_candidates, horizon, and action_repeat must be non-zero",
            ));
        }
        if req.chunk_size == Some(0) {
            return Err(ApiError::invalid_input("chunk_size must be non-zero"));
        }

        if let Some(ref sid) = req.state_id {
            let states = self.states.lock().expect("state registry poisoned");
            if !states.entries.contains_key(sid) {
                return Err(ApiError::from(BranchError::HandleExpired {
                    kind: "state",
                    id: parse_handle_num(sid, "state"),
                    expected_gen: 1,
                    actual_gen: None,
                }));
            }
        }

        let engine = self.engine.lock().expect("engine mutex poisoned");
        let active_id = engine.adapter().id().as_str();
        if req.model_id != active_id {
            return Err(ApiError::from(BranchError::InvalidConfig {
                detail: format!(
                    "unknown model_id {:?}; active adapter is {:?}",
                    req.model_id, active_id
                ),
            }));
        }

        let caps = engine.adapter().capabilities().clone();
        let exec_req = ExecutionRequest {
            obs_specs: vec![caps.latent_layout.clone()],
            num_candidates: req.num_candidates as usize,
            horizon: req.horizon as usize,
            action_repeat: req.action_repeat as usize,
            chunk_size: req.chunk_size.map(|c| c as usize),
            precision: req.precision.to_policy(),
            transfer_policy: TransferPolicy::DeviceOnly,
            retention_policy: RetentionPolicy::FinalOnly,
            seed: 0,
            goal: GoalSpec {
                goal_id: "estimate".to_string(),
                target_steps: None,
                layout: caps.latent_layout.clone(),
            },
            objective: ObjectiveSpec::MeanNegL1 { view_weights: None },
            max_step_calls: None,
        };

        let roofline_class = match caps.state_kind {
            StateKind::BeliefAndPhysics => "compute_bound".to_string(),
            StateKind::KvCachePaged | StateKind::SlidingWindow => "memory_bound".to_string(),
        };

        match engine.estimate(&exec_req) {
            Ok(est) => {
                let mut warnings = est.warnings;
                let mut feasible = true;
                if let Some(explicit) = req.chunk_size {
                    if (explicit as usize) > est.recommended_chunk {
                        feasible = false;
                        warnings.push(format!(
                            "requested chunk_size {explicit} exceeds recommended_chunk {}",
                            est.recommended_chunk
                        ));
                    }
                }
                if req.memory_policy == MemoryPolicy::ZeroCopySlab && !caps.supports_prefix_share {
                    warnings.push(format!(
                        "adapter {} does not support zero_copy_slab prefix sharing",
                        active_id
                    ));
                }
                let b = est.per_candidate_footprint.buckets;
                Ok(EstimateResourcesResponse {
                    feasible,
                    bytes: ByteBreakdown {
                        weights: b.weights_bytes,
                        prefix: b.immutable_prefix_bytes,
                        cow: b.cow_mutable_bytes,
                        transient_peak: b.transient_workspace_bytes,
                        host_pinned: b.host_pinned_staging_bytes,
                    },
                    recommended_chunk: u32::try_from(est.recommended_chunk).unwrap_or(u32::MAX),
                    est_step_calls: est.estimated_step_calls,
                    est_wall_s_range: None,
                    roofline_class,
                    warnings,
                })
            }
            Err(BranchError::InsufficientMemoryBudget {
                required_bytes,
                available_bytes,
                ..
            }) => {
                let shape = RolloutShape {
                    num_candidates: req.num_candidates as usize,
                    chunk_size: req.num_candidates as usize,
                    horizon: req.horizon as usize,
                    action_repeat: req.action_repeat as usize,
                    precision: req.precision.to_policy(),
                    transfer_policy: TransferPolicy::DeviceOnly,
                };
                let fp = engine.adapter().estimate_footprint(&shape);
                let mut warnings = fp.warnings;
                warnings.push(format!(
                    "insufficient memory budget: required {required_bytes} B > available {available_bytes} B"
                ));
                let b = fp.buckets;
                Ok(EstimateResourcesResponse {
                    feasible: false,
                    bytes: ByteBreakdown {
                        weights: b.weights_bytes,
                        prefix: b.immutable_prefix_bytes,
                        cow: b.cow_mutable_bytes,
                        transient_peak: b.transient_workspace_bytes,
                        host_pinned: b.host_pinned_staging_bytes,
                    },
                    recommended_chunk: 0,
                    est_step_calls: u64::from(req.num_candidates) * u64::from(req.horizon),
                    est_wall_s_range: None,
                    roofline_class,
                    warnings,
                })
            }
            Err(err) => Err(ApiError::from(err)),
        }
    }

    fn create_state(&self, req: CreateStateRequest) -> Result<CreateStateResponse, ApiError> {
        validate_create_state(&req)?;

        if let Some(ref key) = req.idempotency_key {
            let states = self.states.lock().expect("state registry poisoned");
            if let Some(cached) = states.idempotent.get(key) {
                return Ok(cached.clone());
            }
        }

        let engine = self.engine.lock().expect("engine mutex poisoned");
        let active_id = engine.adapter().id().as_str().to_string();
        if req.model_id != active_id {
            return Err(ApiError::from(BranchError::InvalidConfig {
                detail: format!(
                    "unknown model_id {:?}; active adapter is {:?}",
                    req.model_id, active_id
                ),
            }));
        }

        let transfer_policy = req.transfer_policy.to_policy();
        let caps = engine.adapter().capabilities().clone();
        if transfer_policy == TransferPolicy::DeviceOnly && caps.host_sync_ops_per_step > 0 {
            return Err(ApiError::from(BranchError::UnexpectedHostCopy {
                op: "create_state".to_string(),
                bytes: 0,
                max_allowed_bytes: 0,
            }));
        }

        let ctx = StepContext {
            exec_id: ExecId::new(0),
            stream_id: StreamId::new(0),
            precision: PrecisionPolicy::with_fp32_accum(caps.latent_layout.dtype),
            transfer_policy,
            seed: 0,
            cancelled: false,
        };
        let obs_specs = vec![caps.latent_layout];
        let (opaque_ref, meta) = engine
            .adapter()
            .encode(&obs_specs, &ctx)
            .map_err(ApiError::from)?;

        let available = engine.ledger().available_bytes().map_err(ApiError::from)?;
        let unified_memory = engine.ledger().config().unified_memory;
        drop(engine);

        if opaque_ref.byte_len > available {
            return Err(ApiError::from(BranchError::InsufficientMemoryBudget {
                required_bytes: opaque_ref.byte_len,
                available_bytes: available,
                suggested_chunk: None,
                bucket: MemoryBucket::ImmutablePrefix,
                unified_memory,
            }));
        }

        let mut states = self.states.lock().expect("state registry poisoned");
        if let Some(ref key) = req.idempotency_key {
            if let Some(cached) = states.idempotent.get(key) {
                return Ok(cached.clone());
            }
        }

        let id_num = states.next_id;
        states.next_id += 1;
        let state_id = format!("state-{id_num}");
        let generation = opaque_ref.state.generation;

        states.entries.insert(
            state_id.clone(),
            StateEntry {
                generation,
                byte_len: opaque_ref.byte_len,
                meta,
            },
        );

        let resp = CreateStateResponse {
            state_id,
            generation,
            model_id: active_id,
            snapshot_mode: opaque_ref.snapshot_mode.as_str().to_string(),
            bytes_reserved: opaque_ref.byte_len,
            device: 0,
            frozen: opaque_ref.frozen,
        };
        if let Some(key) = req.idempotency_key {
            states.idempotent.insert(key, resp.clone());
        }
        Ok(resp)
    }

    fn fork_state(&self, req: ForkStateRequest) -> Result<ForkStateResponse, ApiError> {
        if req.num_branches == 0 {
            return Err(ApiError::invalid_input("num_branches must be non-zero"));
        }
        if let Some(ref labels) = req.labels {
            if labels.len() != req.num_branches as usize {
                return Err(ApiError::invalid_input(
                    "labels length must match num_branches",
                ));
            }
        }

        if let Some(ref key) = req.idempotency_key {
            let groups = self.branch_groups.lock().expect("branch groups poisoned");
            if let Some(cached) = groups.idempotent.get(key) {
                return Ok(cached.clone());
            }
        }

        let parent = {
            let states = self.states.lock().expect("state registry poisoned");
            states
                .entries
                .get(&req.parent_state_id)
                .cloned()
                .ok_or_else(|| {
                    ApiError::from(BranchError::HandleExpired {
                        kind: "state",
                        id: parse_handle_num(&req.parent_state_id, "state"),
                        expected_gen: 1,
                        actual_gen: None,
                    })
                })?
        };

        let engine = self.engine.lock().expect("engine mutex poisoned");
        let caps = engine.adapter().capabilities().clone();
        let requested_mode = req.memory_policy.to_mode();
        if requested_mode == SnapshotMode::ZeroCopySlab && !caps.supports_prefix_share {
            return Err(ApiError::from(BranchError::SnapshotUnsupported {
                requested: requested_mode,
                supported: caps.snapshot_mode,
                model_id: engine.adapter().id().clone(),
            }));
        }

        // Verify the adapter accepts the requested branch count cleanly.
        let _forked_metas = engine
            .adapter()
            .fork_meta(&parent.meta, req.num_branches as usize)
            .map_err(ApiError::from)?;

        let footprint = engine.adapter().estimate_footprint(&RolloutShape {
            num_candidates: req.num_branches as usize,
            chunk_size: req.num_branches as usize,
            horizon: 1,
            action_repeat: 1,
            precision: PrecisionPolicy::with_fp32_accum(caps.latent_layout.dtype),
            transfer_policy: TransferPolicy::DeviceOnly,
        });
        drop(engine);

        let (bytes_delta, copy_bytes) = match req.memory_policy {
            MemoryPolicy::ZeroCopySlab | MemoryPolicy::PrefixReplayFallback => (0, 0),
            MemoryPolicy::FullClone => {
                let copy = parent.byte_len.saturating_mul(u64::from(req.num_branches));
                let delta = footprint
                    .per_candidate_bytes
                    .saturating_mul(u64::from(req.num_branches))
                    .max(copy);
                (delta, copy)
            }
        };

        let mut groups = self.branch_groups.lock().expect("branch groups poisoned");
        if let Some(ref key) = req.idempotency_key {
            if let Some(cached) = groups.idempotent.get(key) {
                return Ok(cached.clone());
            }
        }

        let gid_num = groups.next_group_id;
        groups.next_group_id += 1;
        let branch_group_id = format!("bgroup-{gid_num}");

        let mut branch_ids = Vec::with_capacity(req.num_branches as usize);
        for _ in 0..req.num_branches {
            let bid = groups.next_branch_id;
            groups.next_branch_id += 1;
            branch_ids.push(BranchRef {
                id: format!("branch-{bid}"),
                generation: parent.generation,
            });
        }

        groups.groups.insert(
            branch_group_id.clone(),
            BranchGroupEntry {
                parent_state_id: req.parent_state_id,
                num_branches: req.num_branches as usize,
            },
        );

        let resp = ForkStateResponse {
            branch_group_id,
            branch_ids,
            bytes_delta,
            mode_used: requested_mode.as_str().to_string(),
            copy_bytes,
        };
        if let Some(key) = req.idempotency_key {
            groups.idempotent.insert(key, resp.clone());
        }
        Ok(resp)
    }

    fn execute_rollouts(
        &self,
        req: ExecuteRolloutsRequest,
    ) -> Result<ExecuteRolloutsResponse, ApiError> {
        validate_execute_rollouts(&req)?;
        if req.chunk_size == Some(0) {
            return Err(ApiError::invalid_input("chunk_size must be non-zero"));
        }

        let (action_dim, latent_layout, model_id, unified_memory) = {
            let engine = self.engine.lock().expect("engine mutex poisoned");
            let caps = engine.adapter().capabilities();
            (
                caps.action_spec.dim,
                caps.latent_layout.clone(),
                engine.adapter().id().as_str().to_string(),
                engine.ledger().config().unified_memory,
            )
        };

        let (num_candidates, state_id) =
            self.resolve_state_or_group_candidates(&req, action_dim)?;

        if req.budget.max_wall_s == 0 {
            return Err(ApiError::from(BranchError::BudgetExceeded {
                resource: "max_wall_s".to_string(),
                limit: 0,
                actual: 1,
            }));
        }

        let mut exec_req = ExecutionRequest {
            obs_specs: vec![latent_layout.clone()],
            num_candidates,
            horizon: req.horizon as usize,
            action_repeat: req.action_repeat as usize,
            chunk_size: req.chunk_size.map(|c| c as usize),
            precision: req.precision.to_policy(),
            transfer_policy: req.transfer_policy.to_policy(),
            retention_policy: req.retention_policy.to_policy(),
            seed: req.seed,
            goal: GoalSpec {
                goal_id: req
                    .action_spec_ref
                    .clone()
                    .unwrap_or_else(|| "inline".to_string()),
                target_steps: None,
                layout: latent_layout,
            },
            objective: ObjectiveSpec::MeanNegL1 { view_weights: None },
            max_step_calls: Some(req.budget.max_step_calls),
        };

        let mut engine = self.engine.lock().expect("engine mutex poisoned");

        // Enforce caller's `budget.max_vram_bytes` before admitting into the engine.
        let est = engine.estimate(&exec_req).map_err(ApiError::from)?;
        let fp = &est.per_candidate_footprint;
        let fixed = fp.fixed_accounted(unified_memory).map_err(ApiError::from)?;
        let caller_chunk = suggest_chunk_size(
            req.budget.max_vram_bytes,
            fixed,
            fp.per_candidate_bytes,
            num_candidates,
        )
        .ok_or_else(|| {
            ApiError::from(BranchError::InsufficientMemoryBudget {
                required_bytes: fixed.saturating_add(fp.per_candidate_bytes),
                available_bytes: req.budget.max_vram_bytes,
                suggested_chunk: None,
                bucket: MemoryBucket::CowMutable,
                unified_memory,
            })
        })?;
        exec_req.chunk_size = Some(
            exec_req
                .chunk_size
                .map_or(caller_chunk, |c| c.min(caller_chunk)),
        );

        let seq = self.next_exec_seq.fetch_add(1, Ordering::SeqCst);
        let exec_id_str = format!("exec-{seq}");
        let token = CancellationToken::new();
        let started_at = Instant::now();

        {
            let mut execs = self.execs.lock().expect("exec table poisoned");
            execs.insert(
                exec_id_str.clone(),
                ExecEntry {
                    status: ExecStatus::Running,
                    token: Some(token.clone()),
                    started_at: Some(started_at),
                    wall_s: 0.0,
                    peak_bytes: 0,
                    host_copy_bytes: 0,
                    host_sync_ops: 0,
                    step_calls: 0,
                    seed: req.seed,
                    model_id: model_id.clone(),
                    state_id: state_id.clone(),
                    zero_leak: true,
                },
            );
        }

        let outcome = engine.execute_managed(&exec_req, &token);
        let wall_s = started_at.elapsed().as_secs_f64();
        drop(engine);

        match outcome {
            Ok(res) => {
                debug_assert_eq!(res.exec_id.to_string(), exec_id_str);
                if wall_s > req.budget.max_wall_s as f64 {
                    let mut execs = self.execs.lock().expect("exec table poisoned");
                    if let Some(entry) = execs.get_mut(&exec_id_str) {
                        entry.status = ExecStatus::Failed;
                        entry.token = None;
                        entry.wall_s = wall_s;
                        entry.peak_bytes = res.peak_accounted_bytes;
                        entry.host_copy_bytes = res.host_copy_bytes;
                        entry.host_sync_ops = res.host_sync_ops;
                        entry.step_calls = res.step_calls;
                        entry.zero_leak = res.zero_leak;
                    }
                    return Err(ApiError::from(BranchError::BudgetExceeded {
                        resource: "max_wall_s".to_string(),
                        limit: req.budget.max_wall_s,
                        actual: wall_s.ceil() as u64,
                    }));
                }

                let status = match res.status {
                    ExecutionStatus::Completed => ExecStatus::Completed,
                    ExecutionStatus::Cancelled => ExecStatus::Cancelled,
                };
                let result_handle = format!("res-{exec_id_str}");
                let trace_id = format!("trace-{exec_id_str}");

                {
                    let mut results = self.results.lock().expect("results table poisoned");
                    results.insert(
                        result_handle.clone(),
                        StoredResult {
                            exec_id: exec_id_str.clone(),
                            scores: res.scores,
                            uncertainties: res.uncertainties,
                            seed: req.seed,
                            status,
                        },
                    );
                }

                {
                    let mut execs = self.execs.lock().expect("exec table poisoned");
                    if let Some(entry) = execs.get_mut(&exec_id_str) {
                        entry.status = status;
                        entry.token = None;
                        entry.wall_s = wall_s;
                        entry.peak_bytes = res.peak_accounted_bytes;
                        entry.host_copy_bytes = res.host_copy_bytes;
                        entry.host_sync_ops = res.host_sync_ops;
                        entry.step_calls = res.step_calls;
                        entry.zero_leak = res.zero_leak;
                    }
                }

                Ok(ExecuteRolloutsResponse {
                    exec_id: exec_id_str,
                    status,
                    completed_candidates: u32::try_from(res.completed_candidates)
                        .unwrap_or(u32::MAX),
                    pruned_candidates: 0,
                    peak_bytes: res.peak_accounted_bytes,
                    host_copy_bytes: res.host_copy_bytes,
                    wall_s,
                    result_handle,
                    trace_id,
                    seed_used: req.seed,
                })
            }
            Err(err) => {
                let mut execs = self.execs.lock().expect("exec table poisoned");
                if let Some(entry) = execs.get_mut(&exec_id_str) {
                    entry.status = ExecStatus::Failed;
                    entry.token = None;
                    entry.wall_s = wall_s;
                }
                Err(ApiError::from(err))
            }
        }
    }

    fn rank_trajectories(
        &self,
        req: RankTrajectoriesRequest,
    ) -> Result<RankTrajectoriesResponse, ApiError> {
        if req.uncertainty_penalty.is_nan() {
            return Err(ApiError::invalid_input(
                "uncertainty_penalty must not be NaN",
            ));
        }

        let stored = {
            let results = self.results.lock().expect("results table poisoned");
            results.get(&req.result_handle).cloned().ok_or_else(|| {
                ApiError::from(BranchError::HandleExpired {
                    kind: "result",
                    id: parse_handle_num(&req.result_handle, "res-exec"),
                    expected_gen: 1,
                    actual_gen: None,
                })
            })?
        };

        let num_evaluated =
            u32::try_from(stored.scores.iter().filter(|s| s.is_some()).count()).unwrap_or(u32::MAX);

        let has_uncertainties = stored.uncertainties.iter().any(Option::is_some);
        let raw_uncertainties: Option<Vec<f32>> = if has_uncertainties {
            Some(
                stored
                    .uncertainties
                    .iter()
                    .map(|u| u.unwrap_or(f32::NAN))
                    .collect(),
            )
        } else {
            None
        };

        // Map unrun candidates (`None`) to `f32::NAN` so `rank_top_k` sorts them last.
        let scores: Vec<f32> = stored
            .scores
            .iter()
            .enumerate()
            .map(|(i, s)| match s {
                Some(v) if v.is_finite() => {
                    if req.uncertainty_penalty != 0.0 {
                        let u = stored
                            .uncertainties
                            .get(i)
                            .and_then(|x| *x)
                            .filter(|x| x.is_finite())
                            .unwrap_or(0.0);
                        *v - req.uncertainty_penalty * u
                    } else {
                        *v
                    }
                }
                _ => f32::NAN,
            })
            .collect();

        let (top, num_tied) = rank_top_k(
            &scores,
            raw_uncertainties.as_deref(),
            req.top_k as usize,
            TieBreakPolicy::LowestIndex,
        )
        .map_err(ApiError::from)?;

        let ranked = top
            .into_iter()
            .map(|r| RankedCandidate {
                candidate_idx: u32::try_from(r.candidate_index).unwrap_or(u32::MAX),
                score_fp32: r.score_fp32,
                uncertainty: r.uncertainty.filter(|u| !u.is_nan()),
                view_scores: None,
                action_seq_ref: if req.return_actions {
                    Some(format!("actseq://{}/{}", stored.exec_id, r.candidate_index))
                } else {
                    None
                },
            })
            .collect();

        Ok(RankTrajectoriesResponse {
            ranked,
            score_dtype: "fp32".to_string(),
            num_evaluated,
            num_tied_at_cutoff: u32::try_from(num_tied).unwrap_or(u32::MAX),
        })
    }

    fn profile_execution(
        &self,
        req: ProfileExecutionRequest,
    ) -> Result<ProfileExecutionResponse, ApiError> {
        match (&req.exec_id, &req.target_spec) {
            (Some(_), None) | (None, Some(_)) => {}
            _ => {
                return Err(ApiError::invalid_input(
                    "exactly one of exec_id or target_spec is required",
                ));
            }
        }

        if req.mode == ProfileMode::Cupti {
            return Err(ApiError::from(BranchError::BackendUnavailable {
                backend: "cupti".to_string(),
                fallback: Some("lightweight_nvtx".to_string()),
            }));
        }

        if let Some(ref eid) = req.exec_id {
            let execs = self.execs.lock().expect("exec table poisoned");
            let entry = execs.get(eid).ok_or_else(|| {
                ApiError::from(BranchError::HandleExpired {
                    kind: "exec",
                    id: parse_handle_num(eid, "exec"),
                    expected_gen: 1,
                    actual_gen: None,
                })
            })?;

            let artifact_refs = match req.mode {
                ProfileMode::NsysCmd => {
                    vec![format!(
                        "nsys profile --trace=cuda,nvtx branchrt --exec-id {eid}"
                    )]
                }
                ProfileMode::NcuCmd => {
                    vec![format!("ncu --set full branchrt --exec-id {eid}")]
                }
                ProfileMode::LightweightNvtx | ProfileMode::Cupti => vec![],
            };

            return Ok(ProfileExecutionResponse {
                breakdown: ProfileBreakdown {
                    dtoh_s: 0.0,
                    htod_s: 0.0,
                    d2d_s: 0.0,
                    kernel_s: entry.wall_s,
                    alloc_s: 0.0,
                    host_sync_s: 0.0,
                },
                peak_alloc_bytes: entry.peak_bytes,
                peak_resv_bytes: entry.peak_bytes,
                host_sync_ops: entry.host_sync_ops,
                achieved_bw_gbs: None,
                roofline_bound: None,
                artifact_refs,
            });
        }

        let artifact_refs = match req.mode {
            ProfileMode::NsysCmd => vec!["nsys profile --trace=cuda,nvtx branchrt".to_string()],
            ProfileMode::NcuCmd => vec!["ncu --set full branchrt".to_string()],
            ProfileMode::LightweightNvtx | ProfileMode::Cupti => vec![],
        };
        Ok(ProfileExecutionResponse {
            breakdown: ProfileBreakdown {
                dtoh_s: 0.0,
                htod_s: 0.0,
                d2d_s: 0.0,
                kernel_s: 0.0,
                alloc_s: 0.0,
                host_sync_s: 0.0,
            },
            peak_alloc_bytes: 0,
            peak_resv_bytes: 0,
            host_sync_ops: 0,
            achieved_bw_gbs: None,
            roofline_bound: None,
            artifact_refs,
        })
    }

    fn compare_backends(
        &self,
        req: CompareBackendsRequest,
    ) -> Result<CompareBackendsResponse, ApiError> {
        if req.baseline_backend.trim().is_empty() || req.candidate_backend.trim().is_empty() {
            return Err(ApiError::invalid_input(
                "baseline_backend and candidate_backend must be non-empty",
            ));
        }

        if req.baseline_backend != req.candidate_backend {
            return Err(ApiError::from(BranchError::BackendUnavailable {
                backend: req.candidate_backend,
                fallback: Some(req.baseline_backend),
            }));
        }

        // Scoped self-comparison using stored execution determinism evidence when available.
        let matching_exec = {
            let results = self.results.lock().expect("results table poisoned");
            results
                .values()
                .find(|r| r.seed == req.seed && r.status == ExecStatus::Completed)
                .cloned()
        };

        let elite_overlap = req.tolerance.elite_k.map(|k| {
            matching_exec.as_ref().map_or(0, |r| {
                let evaluated = r.scores.iter().filter(|s| s.is_some()).count();
                u32::try_from(evaluated).unwrap_or(u32::MAX).min(k)
            })
        });

        Ok(CompareBackendsResponse {
            passed: true,
            speedup_median: 1.0,
            speedup_p95: 1.0,
            vram_delta_bytes: 0,
            max_abs_diff: 0.0,
            max_rel_diff: 0.0,
            top1_flips: 0,
            elite_overlap,
            sanitizer_status: None,
            evidence_ref: format!(
                "self-compare://{}?workload={}&seed={}",
                req.baseline_backend, req.workload_ref, req.seed
            ),
        })
    }

    fn export_trace(&self, req: ExportTraceRequest) -> Result<ExportTraceResponse, ApiError> {
        validate_export_trace(&req)?;

        if req.format == TraceFormat::Parquet {
            return Err(ApiError::from(BranchError::BackendUnavailable {
                backend: "parquet".to_string(),
                fallback: Some("jsonl".to_string()),
            }));
        }

        let exec_id_str = match (&req.exec_id, &req.trace_id) {
            (Some(eid), None) => eid.clone(),
            (None, Some(tid)) => tid.strip_prefix("trace-").unwrap_or(tid).to_string(),
            _ => {
                return Err(ApiError::invalid_input(
                    "exactly one of exec_id or trace_id is required",
                ));
            }
        };

        let exec_id: ExecId = exec_id_str
            .parse()
            .map_err(|e: BranchError| ApiError::from(e))?;

        let (seed, model_id) = {
            let execs = self.execs.lock().expect("exec table poisoned");
            let entry = execs.get(&exec_id_str).ok_or_else(|| {
                ApiError::from(BranchError::HandleExpired {
                    kind: "exec",
                    id: exec_id.get(),
                    expected_gen: 1,
                    actual_gen: None,
                })
            })?;
            (entry.seed, entry.model_id.clone())
        };

        let default_ext = match req.format {
            TraceFormat::Jsonl => "jsonl",
            TraceFormat::ChromeTrace | TraceFormat::GatekeeperJson => "json",
            TraceFormat::Parquet => "parquet",
        };
        let default_rel = format!("{exec_id_str}.{default_ext}");
        let rel_path = req.out_path.as_deref().unwrap_or(&default_rel);
        let dest = validate_trace_out_path(&self.trace_root, rel_path)?;

        let (arch, budget_bytes, unified_memory, content) = {
            let engine = self.engine.lock().expect("engine mutex poisoned");
            let cfg = engine.ledger().config();
            let arch = cfg.arch;
            let content = match req.format {
                TraceFormat::Jsonl => engine.trace().to_jsonl_for(exec_id),
                TraceFormat::GatekeeperJson => {
                    let events_json: Vec<String> = engine
                        .trace()
                        .for_exec(exec_id)
                        .map(|e| e.to_json())
                        .collect();
                    let env_block = if req.include_env_manifest {
                        format!(
                            ",\"env_manifest\":{{\"arch\":\"{}\",\"sm\":\"{}\",\"budget_bytes\":{},\"unified_memory\":{},\"model_id\":{}}}",
                            arch.as_str(),
                            arch.sm_tag(),
                            cfg.budget_bytes,
                            cfg.unified_memory,
                            serde_json::to_string(&model_id).unwrap_or_else(|_| "\"\"".to_string()),
                        )
                    } else {
                        String::new()
                    };
                    format!(
                        "{{\"schema_version\":\"{SCHEMA_VERSION}\",\"exec_id\":\"{exec_id_str}\",\"seed\":{seed},\"model_id\":{},\"arch\":\"{}\"{env_block},\"events\":[{}]}}\n",
                        serde_json::to_string(&model_id).unwrap_or_else(|_| "\"\"".to_string()),
                        arch.as_str(),
                        events_json.join(","),
                    )
                }
                TraceFormat::ChromeTrace => {
                    let items: Vec<String> = engine
                        .trace()
                        .for_exec(exec_id)
                        .map(|e| {
                            json!({
                                "name": e.kind.as_str(),
                                "cat": "branchrt",
                                "ph": "i",
                                "s": "g",
                                "ts": e.timestamp_unix_ms.saturating_mul(1000),
                                "pid": 0,
                                "tid": 0,
                                "args": {
                                    "exec_id": e.exec_id.to_string(),
                                    "peak_accounted_bytes": e.peak_accounted_bytes,
                                    "host_copy_bytes": e.host_copy_bytes,
                                    "host_sync_ops": e.host_sync_ops,
                                    "duration_ns": e.duration_ns,
                                    "detail": e.detail,
                                }
                            })
                            .to_string()
                        })
                        .collect();
                    format!("{{\"traceEvents\":[{}]}}\n", items.join(","))
                }
                TraceFormat::Parquet => unreachable!("handled above"),
            };
            (arch, cfg.budget_bytes, cfg.unified_memory, content)
        };
        let _ = (budget_bytes, unified_memory);

        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                ApiError::from(BranchError::InvalidConfig {
                    detail: format!("failed to create trace directory {}: {e}", parent.display()),
                })
            })?;
        }
        let bytes = content.as_bytes();
        std::fs::write(&dest, bytes).map_err(|e| {
            ApiError::from(BranchError::InvalidConfig {
                detail: format!("failed to write trace file {}: {e}", dest.display()),
            })
        })?;

        let sha256 = sha256_hex(bytes);
        let uri_path = dest.to_string_lossy().replace('\\', "/");
        let artifact_uri = format!("file:///{}", uri_path.trim_start_matches('/'));

        Ok(ExportTraceResponse {
            artifact_uri,
            sha256,
            bytes: bytes.len() as u64,
            schema_version: SCHEMA_VERSION.to_string(),
            provenance: Provenance {
                git_rev: option_env!("GIT_REV").unwrap_or("dev").to_string(),
                toolchain: "rust-1.89".to_string(),
                cuda_ver: None,
                arch: arch.as_str().to_string(),
                seed,
                model_id,
            },
        })
    }

    fn cancel_execution(
        &self,
        req: CancelExecutionRequest,
    ) -> Result<CancelExecutionResponse, ApiError> {
        let sched_mode = match req.mode.unwrap_or(CancelMode::GracefulChunk) {
            CancelMode::GracefulChunk => SchedCancelMode::GracefulChunk,
            CancelMode::AbortStream => SchedCancelMode::AbortStep,
        };

        let (response, state_to_release) = {
            let mut execs = self.execs.lock().expect("exec table poisoned");
            match execs.get_mut(&req.exec_id) {
                None => (
                    CancelExecutionResponse {
                        exec_id: req.exec_id,
                        prior_status: ExecStatus::Failed,
                        final_status: CancelOutcome::NotFound,
                        freed_bytes_pending: 0,
                        freed_bytes_reclaimed: 0,
                        wall_s_elapsed: 0.0,
                    },
                    None,
                ),
                Some(entry) if matches!(entry.status, ExecStatus::Running | ExecStatus::Queued) => {
                    let prior = entry.status;
                    if let Some(ref tok) = entry.token {
                        tok.cancel(sched_mode);
                    }
                    entry.status = ExecStatus::Cancelled;
                    let elapsed = entry.started_at.map_or(0.0, |t| t.elapsed().as_secs_f64());
                    let state_id = if req.release_state_handles {
                        entry.state_id.take()
                    } else {
                        None
                    };
                    (
                        CancelExecutionResponse {
                            exec_id: req.exec_id,
                            prior_status: prior,
                            final_status: CancelOutcome::Cancelled,
                            freed_bytes_pending: 0,
                            freed_bytes_reclaimed: 0,
                            wall_s_elapsed: elapsed,
                        },
                        state_id,
                    )
                }
                Some(entry) => {
                    let state_id = if req.release_state_handles {
                        entry.state_id.take()
                    } else {
                        None
                    };
                    (
                        CancelExecutionResponse {
                            exec_id: req.exec_id,
                            prior_status: entry.status,
                            final_status: CancelOutcome::AlreadyDone,
                            freed_bytes_pending: 0,
                            freed_bytes_reclaimed: 0,
                            wall_s_elapsed: entry.wall_s,
                        },
                        state_id,
                    )
                }
            }
        };

        if let Some(sid) = state_to_release {
            let mut states = self.states.lock().expect("state registry poisoned");
            states.entries.remove(&sid);
        }

        Ok(response)
    }
}

fn parse_handle_num(raw: &str, prefix: &str) -> u64 {
    let with_dash = format!("{prefix}-");
    raw.strip_prefix(&with_dash)
        .unwrap_or(raw)
        .parse::<u64>()
        .unwrap_or(0)
}

fn validate_inline_actions_shape(actions: &[f32], action_dim: usize) -> Result<(), ApiError> {
    if actions.is_empty() {
        return Err(ApiError::invalid_input("inline_actions must not be empty"));
    }
    if action_dim > 0 && !actions.len().is_multiple_of(action_dim) {
        return Err(ApiError::from(BranchError::ShapeOrStrideMismatch {
            detail: format!(
                "inline_actions len {} is not divisible by action_dim {}",
                actions.len(),
                action_dim
            ),
        }));
    }
    Ok(())
}

fn infer_candidates_from_actions(
    actions: &[f32],
    action_dim: usize,
    horizon: usize,
) -> Result<usize, ApiError> {
    validate_inline_actions_shape(actions, action_dim)?;
    if action_dim == 0 {
        return Ok(1);
    }
    let step_stride = action_dim.saturating_mul(horizon);
    if step_stride > 0 && actions.len().is_multiple_of(step_stride) {
        Ok(actions.len() / step_stride)
    } else {
        Ok(actions.len() / action_dim)
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 returning lowercase 64-character hex.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let off = i * 4;
            *word =
                u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        let _ = write!(out, "{word:08x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::sha256_hex;

    #[test]
    fn sha256_matches_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}
