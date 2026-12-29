//! Chunked rollout execution engine with admission, cancellation, and
//! reclamation hooks (Invariants H1–H3, M1–M4, N2–N3).
//!
//! The engine is a pure-Rust orchestrator: it plans chunks via
//! [`crate::planner`], admits the worst-case footprint into the
//! [`MemoryLedger`], drives the adapter's `encode → fork_meta → step_batch →
//! score_batch` contract chunk by chunk, enforces the [`TransferPolicy`] on
//! reported [`StepMetrics`], samples a [`CancellationToken`] at chunk and step
//! boundaries, and releases reservations only through the
//! [`ReclaimHook`]-gated deferred path (mirroring `cudaEventQuery` gating of
//! `cudaFree`). Real CUDA event plumbing plugs in via [`ReclaimHook`]; the
//! accounting contract is exercised here without it.

use std::collections::BTreeMap;

use branchrt_core::dtype::TensorSpec;
use branchrt_core::ids::{EventId, ExecId, ReservationId, StreamId};
use branchrt_core::ledger::{MemoryBuckets, MemoryLedger, MemoryLedgerConfig};
use branchrt_core::manifest::TraceEventKind;
use branchrt_core::policy::{PrecisionPolicy, RetentionPolicy, TransferPolicy};
use branchrt_core::{
    BranchError, GoalSpec, ObjectiveSpec, RolloutShape, StepContext, WorldModelAdapter,
};

use crate::cancel::{CancelMode, CancellationToken};
use crate::planner::{plan_chunks, ResourceEstimate};
use crate::trace::{Clock, TraceLog};

/// Decides when a release-guarding completion event has finished.
///
/// Production implementations wrap `cudaEventQuery`; tests inject
/// [`EventReadyNow`] (instant drain) or `EventNeverReady` (verify that bytes
/// stay in `pending_release` — Invariant M4). `Send` is required so an engine
/// may own its hook behind a mutex or across async boundaries.
pub trait ReclaimHook: Send {
    /// Returns `true` once `event` has completed on its stream.
    fn event_complete(&mut self, event: EventId) -> bool;
}

/// Reclaim hook whose events complete immediately (synchronous execution).
///
/// **Mock/test utility** — correct only for adapters whose device work is
/// synchronous by construction (the mock/CPU backend). Production engines
/// must inject a real poller via [`Engine::with_reclaim_hook`],
/// [`Engine::set_reclaim_hook`], or the `reclaim` argument of
/// [`Engine::execute`]; wiring real CUDA streams to `EventReadyNow` would free
/// buffers while kernels are still in flight.
#[derive(Debug, Clone, Copy, Default)]
pub struct EventReadyNow;

impl ReclaimHook for EventReadyNow {
    fn event_complete(&mut self, _event: EventId) -> bool {
        true
    }
}

/// Engine construction parameters.
#[derive(Debug)]
pub struct EngineConfig {
    /// Memory budget enforced for every admission.
    pub ledger: MemoryLedgerConfig,
    /// Stream all logical work is issued on (single-stream v0.2).
    pub stream_id: StreamId,
}

/// Typed rollout execution request — the internal operation backing the
/// future `execute_rollouts` MCP/CLI/gRPC tool.
#[derive(Debug, Clone)]
pub struct ExecutionRequest {
    /// Observation tensor descriptors handed to `encode`.
    pub obs_specs: Vec<TensorSpec>,
    /// Total candidate rollouts.
    pub num_candidates: usize,
    /// Planning horizon in steps.
    pub horizon: usize,
    /// WM sub-steps per action (adapter contract).
    pub action_repeat: usize,
    /// Explicit chunk size; `None` triggers auto-planning.
    pub chunk_size: Option<usize>,
    /// Storage/accumulation precision contract.
    pub precision: PrecisionPolicy,
    /// Host transfer policy (`DeviceOnly` default).
    pub transfer_policy: TransferPolicy,
    /// Intermediate-state retention policy.
    pub retention_policy: RetentionPolicy,
    /// Base seed for index-keyed candidate RNG.
    pub seed: u64,
    /// Goal descriptor for `score_batch`.
    pub goal: GoalSpec,
    /// Ranking objective.
    pub objective: ObjectiveSpec,
    /// Optional hard cap on total per-candidate step calls.
    pub max_step_calls: Option<u64>,
}

/// Terminal status of an execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionStatus {
    /// All chunks completed and scored.
    Completed,
    /// Cooperative cancellation at a boundary; ledger fully drained or
    /// left pending per the [`ReclaimHook`].
    Cancelled,
}

/// Result of an execution (success or cooperative cancel).
#[derive(Debug)]
pub struct ExecutionResult<M> {
    /// Owning execution identifier.
    pub exec_id: ExecId,
    /// Terminal status.
    pub status: ExecutionStatus,
    /// Chunk size actually used.
    pub chunk_size: usize,
    /// Candidates whose rollout completed and were scored.
    pub completed_candidates: usize,
    /// FP32 score per candidate index (`None` if the candidate never ran).
    pub scores: Vec<Option<f32>>,
    /// Optional uncertainty per candidate index.
    pub uncertainties: Vec<Option<f32>>,
    /// Final per-candidate adapter metadata (empty slots for unrun candidates
    /// are omitted — indices correspond to `completed` prefix order).
    pub final_metas: Vec<M>,
    /// Peak accounted bytes observed during the execution.
    pub peak_accounted_bytes: u64,
    /// Cumulative host-copy bytes reported by adapters.
    pub host_copy_bytes: u64,
    /// Cumulative host syncs reported by adapters.
    pub host_sync_ops: u32,
    /// Total per-candidate step calls issued.
    pub step_calls: u64,
    /// `true` when every reserved byte returned to the pre-exec baseline.
    pub zero_leak: bool,
}

/// Single-adapter rollout engine: planner + executor + ledger + trace.
pub struct Engine<A: WorldModelAdapter> {
    adapter: A,
    ledger: MemoryLedger,
    trace: TraceLog,
    clock: Box<dyn Clock>,
    stream_id: StreamId,
    next_exec: u64,
    next_event: u64,
    tokens: BTreeMap<ExecId, CancellationToken>,
    baseline: MemoryBuckets,
    /// Engine-owned reclamation hook for [`Self::execute_managed`]; `None`
    /// leaves each call's gating to the `reclaim` argument.
    reclaim_hook: Option<Box<dyn ReclaimHook>>,
}

impl<A: WorldModelAdapter> Engine<A> {
    /// Creates an engine around `adapter` with its own ledger and trace.
    pub fn new(adapter: A, config: EngineConfig, clock: Box<dyn Clock>) -> Self {
        Self {
            adapter,
            ledger: MemoryLedger::new(config.ledger),
            trace: TraceLog::new(),
            clock,
            stream_id: config.stream_id,
            next_exec: 1,
            next_event: 1,
            tokens: BTreeMap::new(),
            baseline: MemoryBuckets::zero(),
            reclaim_hook: None,
        }
    }

    /// Creates an engine that owns `hook` for [`Self::execute_managed`].
    ///
    /// This is the production construction: reclamation policy is a property
    /// of the engine's deployment (e.g., a `cudaEventQuery` bridge), not a
    /// detail each call site should choose.
    pub fn with_reclaim_hook(
        adapter: A,
        config: EngineConfig,
        clock: Box<dyn Clock>,
        hook: Box<dyn ReclaimHook>,
    ) -> Self {
        let mut engine = Self::new(adapter, config, clock);
        engine.reclaim_hook = Some(hook);
        engine
    }

    /// Installs (or replaces) the engine-owned reclamation hook.
    pub fn set_reclaim_hook(&mut self, hook: Box<dyn ReclaimHook>) {
        self.reclaim_hook = Some(hook);
    }

    /// Immutable adapter reference.
    #[must_use]
    pub fn adapter(&self) -> &A {
        &self.adapter
    }

    /// Immutable ledger reference (admission diagnostics).
    #[must_use]
    pub fn ledger(&self) -> &MemoryLedger {
        &self.ledger
    }

    /// Immutable trace log.
    #[must_use]
    pub fn trace(&self) -> &TraceLog {
        &self.trace
    }

    /// Dry-run resource estimation — the internal operation backing
    /// `estimate_resources`.
    pub fn estimate(&self, req: &ExecutionRequest) -> Result<ResourceEstimate, BranchError> {
        let shape = self.shape_for(req, req.num_candidates);
        let (est, _plan) = plan_chunks(&self.adapter, &self.ledger, &shape)?;
        Ok(est)
    }

    /// Registers a cancellation request for `exec_id` — the internal
    /// operation backing `cancel_execution`. Idempotent; returns `false` for
    /// unknown or completed executions.
    pub fn cancel_execution(&self, exec_id: ExecId, mode: CancelMode) -> bool {
        match self.tokens.get(&exec_id) {
            Some(t) => {
                t.cancel(mode);
                true
            }
            None => false,
        }
    }

    fn shape_for(&self, req: &ExecutionRequest, chunk: usize) -> RolloutShape {
        RolloutShape {
            num_candidates: req.num_candidates,
            chunk_size: chunk,
            horizon: req.horizon,
            action_repeat: req.action_repeat,
            precision: req.precision,
            transfer_policy: req.transfer_policy,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        exec_id: ExecId,
        seed: Option<u64>,
        kind: TraceEventKind,
        host_copy_bytes: u64,
        host_sync_ops: u32,
        duration_ns: u64,
        detail: impl Into<String>,
    ) {
        let peak = self.ledger.peak_accounted_bytes();
        self.trace.emit(
            &*self.clock,
            exec_id,
            Some(self.adapter.id().clone()),
            Some(self.ledger.config().arch),
            seed,
            kind,
            peak,
            host_copy_bytes,
            host_sync_ops,
            duration_ns,
            detail,
        );
    }

    fn next_exec_id(&mut self) -> ExecId {
        let id = ExecId::new(self.next_exec);
        self.next_exec += 1;
        id
    }

    fn next_event_id(&mut self) -> EventId {
        let id = EventId::new(self.next_event);
        self.next_event += 1;
        id
    }

    /// Moves every reservation of `exec_id` to `PendingRelease`, then reclaims
    /// those whose guarding event reports completion via `reclaim`.
    fn release_exec(
        &mut self,
        exec_id: ExecId,
        reclaim: &mut dyn ReclaimHook,
    ) -> Result<(), BranchError> {
        let ids: Vec<ReservationId> = self
            .ledger
            .reservations_for_exec(exec_id)
            .iter()
            .map(|r| r.id)
            .collect();
        for id in ids {
            let event = self.next_event_id();
            self.ledger.begin_release(id, event)?;
            if reclaim.event_complete(event) {
                let freed = self.ledger.mark_reclaimed(id, event)?;
                self.emit(
                    exec_id,
                    None,
                    TraceEventKind::SlabReclaimed,
                    0,
                    0,
                    0,
                    format!("reservation {id} reclaimed {freed:?}"),
                );
            }
        }
        Ok(())
    }

    /// Executes a chunked rollout against the configured budget.
    ///
    /// Returns [`ExecutionResult`] for both `Completed` and cooperatively
    /// `Cancelled` executions; hard failures surface as typed [`BranchError`]s
    /// (admission, transfer-policy violation, or step-call budget).
    ///
    /// # Errors
    ///
    /// * [`BranchError::UnexpectedHostCopy`] — adapter reported host traffic
    ///   the request's [`TransferPolicy`] forbids, or declares host syncs
    ///   under `DeviceOnly`.
    /// * [`BranchError::InsufficientMemoryBudget`] — admission rejection.
    /// * [`BranchError::BudgetExceeded`] — `max_step_calls` crossed.
    pub fn execute(
        &mut self,
        req: &ExecutionRequest,
        token: &CancellationToken,
        reclaim: &mut dyn ReclaimHook,
    ) -> Result<ExecutionResult<A::StateMeta>, BranchError> {
        let exec_id = self.next_exec_id();
        self.tokens.insert(exec_id, token.clone());
        let seed = req.seed;

        // H3: an adapter declaring host syncs cannot run under DeviceOnly.
        if req.transfer_policy == TransferPolicy::DeviceOnly
            && self.adapter.capabilities().host_sync_ops_per_step > 0
        {
            self.emit(
                exec_id,
                Some(seed),
                TraceEventKind::HostCopyBlocked,
                0,
                self.adapter.capabilities().host_sync_ops_per_step,
                0,
                "adapter declares host_sync_ops_per_step > 0 under DeviceOnly",
            );
            self.tokens.remove(&exec_id);
            return Err(BranchError::UnexpectedHostCopy {
                op: "adapter_declared_host_sync".to_string(),
                bytes: 0,
                max_allowed_bytes: 0,
            });
        }

        // Plan + admission.
        let shape = self.shape_for(req, req.chunk_size.unwrap_or(req.num_candidates));
        let (_estimate, mut plan) = match plan_chunks(&self.adapter, &self.ledger, &shape) {
            Ok(v) => v,
            Err(e) => {
                self.emit(
                    exec_id,
                    Some(seed),
                    TraceEventKind::BudgetRejected,
                    0,
                    0,
                    0,
                    format!("admission failed: {e}"),
                );
                self.tokens.remove(&exec_id);
                return Err(e);
            }
        };
        if let Some(explicit) = req.chunk_size {
            plan.chunk_size = explicit.min(plan.chunk_size);
            plan.num_chunks = plan.num_candidates.div_ceil(plan.chunk_size);
        }

        // Reserve the worst-case chunk footprint once for the whole exec
        // (chunk slabs are reused across chunks in v0.2).
        let mut chunk_shape = shape.clone();
        chunk_shape.chunk_size = plan.chunk_size;
        let chunk_footprint = self.adapter.estimate_footprint(&chunk_shape);
        let resv = match self.ledger.reserve(
            exec_id,
            None,
            chunk_footprint.buckets,
            Some(chunk_footprint.per_candidate_bytes),
            Some(req.num_candidates),
        ) {
            Ok(r) => r,
            Err(e) => {
                self.emit(
                    exec_id,
                    Some(seed),
                    TraceEventKind::BudgetRejected,
                    0,
                    0,
                    0,
                    format!("reserve failed: {e}"),
                );
                self.tokens.remove(&exec_id);
                return Err(e);
            }
        };
        debug_assert!(resv.get() > 0);

        self.emit(
            exec_id,
            Some(seed),
            TraceEventKind::RolloutStarted,
            0,
            0,
            0,
            format!(
                "candidates={} chunk={} chunks={} horizon={}",
                req.num_candidates, plan.chunk_size, plan.num_chunks, req.horizon
            ),
        );

        let mut ctx = StepContext {
            exec_id,
            stream_id: self.stream_id,
            precision: req.precision,
            transfer_policy: req.transfer_policy,
            seed,
            cancelled: false,
        };

        let run = self.run_chunks(req, &plan, &mut ctx, token);
        let (result, mut exec_err) = match run {
            Ok(r) => (Some(r), None),
            Err(e) => (None, Some(e)),
        };

        // Reclamation path is identical for success, cancellation, and hard
        // failure: release, then reclaim only what the hook says is drained.
        self.release_exec(exec_id, reclaim)?;
        let zero_leak = self.ledger.is_zero_leak(&self.baseline)?;
        self.tokens.remove(&exec_id);

        match (result, exec_err.take()) {
            (Some(mut r), None) => {
                r.zero_leak = zero_leak;
                Ok(r)
            }
            (_, Some(e)) => Err(e),
            (None, None) => unreachable!("run_chunks returns result or error"),
        }
    }

    /// Executes using the engine-owned [`ReclaimHook`] (production path).
    ///
    /// Identical to [`Self::execute`] except the event gate comes from the
    /// engine's configured hook rather than a per-call argument — reclamation
    /// policy is a deployment property. Fails closed when no hook is
    /// configured; [`EventReadyNow`] is never silently substituted.
    pub fn execute_managed(
        &mut self,
        req: &ExecutionRequest,
        token: &CancellationToken,
    ) -> Result<ExecutionResult<A::StateMeta>, BranchError> {
        let mut hook = match self.reclaim_hook.take() {
            Some(h) => h,
            None => {
                return Err(BranchError::InvalidConfig {
                    detail: "engine has no reclaim hook; construct with \
                             with_reclaim_hook/set_reclaim_hook or call \
                             execute(.., &mut hook) explicitly"
                        .to_string(),
                });
            }
        };
        let out = self.execute(req, token, &mut *hook);
        self.reclaim_hook = Some(hook);
        out
    }

    /// Inner loop: fork, step each chunk through the horizon, then score it.
    /// Cancellation returns `Ok` with a partial `status = Cancelled` result.
    fn run_chunks(
        &mut self,
        req: &ExecutionRequest,
        plan: &crate::planner::ChunkPlan,
        ctx: &mut StepContext,
        token: &CancellationToken,
    ) -> Result<ExecutionResult<A::StateMeta>, BranchError> {
        let exec_id = ctx.exec_id;
        let seed = req.seed;
        let mut host_copy_bytes = 0u64;
        let mut host_sync_ops = 0u32;
        let mut step_calls = 0u64;
        let mut duration_ns = 0u64;
        let mut completed = 0usize;
        let mut status = ExecutionStatus::Completed;
        let mut scores: Vec<Option<f32>> = vec![None; req.num_candidates];
        let mut uncertainties: Vec<Option<f32>> = vec![None; req.num_candidates];
        let mut metas: Vec<Option<A::StateMeta>> = (0..req.num_candidates).map(|_| None).collect();

        // Encode root state.
        let (_root_ref, root_meta) = self.adapter.encode(&req.obs_specs, ctx)?;
        self.emit(
            exec_id,
            Some(seed),
            TraceEventKind::StateCreated,
            0,
            0,
            0,
            "root state encoded",
        );

        // Fork one meta per candidate (index-keyed, chunk-order independent).
        let all = self.adapter.fork_meta(&root_meta, req.num_candidates)?;
        if all.len() != req.num_candidates {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "fork_meta returned {} metas for {} candidates",
                    all.len(),
                    req.num_candidates
                ),
            });
        }
        for (i, m) in all.into_iter().enumerate() {
            metas[i] = Some(m);
        }
        self.emit(
            exec_id,
            Some(seed),
            TraceEventKind::StateForked,
            0,
            0,
            0,
            format!("{} branches forked", req.num_candidates),
        );

        'chunks: for c in 0..plan.num_chunks {
            // Graceful-chunk boundary cancellation.
            if token.is_cancelled() {
                status = ExecutionStatus::Cancelled;
                self.emit(
                    exec_id,
                    Some(seed),
                    TraceEventKind::CancelRequested,
                    host_copy_bytes,
                    host_sync_ops,
                    duration_ns,
                    format!(
                        "cancelled at chunk boundary {} ({})",
                        c,
                        token.mode().as_str()
                    ),
                );
                break 'chunks;
            }

            let (lo, hi) = plan.chunk_range(c).expect("c < num_chunks");
            for _step in 0..req.horizon {
                // Abort-step boundary cancellation: flag the adapter too.
                if token.is_cancelled() && token.mode() == CancelMode::AbortStep {
                    ctx.cancelled = true;
                    status = ExecutionStatus::Cancelled;
                    self.emit(
                        exec_id,
                        Some(seed),
                        TraceEventKind::CancelRequested,
                        host_copy_bytes,
                        host_sync_ops,
                        duration_ns,
                        "cancelled at step boundary (abort_stream)",
                    );
                    break 'chunks;
                }
                ctx.cancelled = token.is_cancelled();

                if let Some(cap) = req.max_step_calls {
                    let next = step_calls.saturating_add((hi - lo) as u64);
                    if next > cap {
                        self.emit(
                            exec_id,
                            Some(seed),
                            TraceEventKind::BudgetRejected,
                            host_copy_bytes,
                            host_sync_ops,
                            duration_ns,
                            format!("max_step_calls {cap} would be exceeded"),
                        );
                        return Err(BranchError::BudgetExceeded {
                            resource: "max_step_calls".to_string(),
                            limit: cap,
                            actual: next,
                        });
                    }
                }

                let action_spec = TensorSpec::new(
                    "actions",
                    ctx.precision.storage_dtype,
                    vec![hi - lo, self.adapter.capabilities().action_spec.dim],
                );

                let in_slice: Vec<A::StateMeta> = metas[lo..hi]
                    .iter()
                    .map(|m| m.clone().expect("metas initialized for all candidates"))
                    .collect();
                let (out, metrics) = self.adapter.step_batch(&in_slice, &action_spec, ctx)?;

                // H1/H2 enforcement on reported telemetry.
                host_copy_bytes = host_copy_bytes.saturating_add(metrics.host_copy_bytes);
                host_sync_ops = host_sync_ops.saturating_add(metrics.host_sync_ops);
                step_calls = step_calls.saturating_add(metrics.step_calls);
                duration_ns = duration_ns.saturating_add(metrics.duration_ns);
                if metrics.host_copy_bytes > 0 || metrics.host_sync_ops > 0 {
                    if let Err(e) = req
                        .transfer_policy
                        .check_host_copy("step_batch", metrics.host_copy_bytes.max(1))
                    {
                        self.emit(
                            exec_id,
                            Some(seed),
                            TraceEventKind::HostCopyBlocked,
                            host_copy_bytes,
                            host_sync_ops,
                            duration_ns,
                            format!("{e}"),
                        );
                        return Err(e);
                    }
                }

                for (i, m) in out.into_iter().enumerate() {
                    metas[lo + i] = Some(m);
                }
            }

            // Score the chunk immediately so partial results survive a later
            // cancellation.
            let final_slice: Vec<A::StateMeta> = metas[lo..hi]
                .iter()
                .map(|m| m.clone().expect("chunk metas present"))
                .collect();
            let scored = self
                .adapter
                .score_batch(&final_slice, &req.goal, &req.objective)?;
            for (i, s) in scored.scores_fp32.iter().enumerate() {
                scores[lo + i] = Some(*s);
            }
            if let Some(u) = &scored.uncertainties {
                for (i, v) in u.iter().enumerate() {
                    uncertainties[lo + i] = Some(*v);
                }
            }
            completed += hi - lo;
            self.emit(
                exec_id,
                Some(seed),
                TraceEventKind::ChunkCompleted,
                host_copy_bytes,
                host_sync_ops,
                duration_ns,
                format!("chunk {c} scored candidates [{lo}, {hi})"),
            );
        }

        let final_metas: Vec<A::StateMeta> = metas.into_iter().flatten().collect();
        Ok(ExecutionResult {
            exec_id,
            status,
            chunk_size: plan.chunk_size,
            completed_candidates: completed,
            scores,
            uncertainties,
            final_metas,
            peak_accounted_bytes: self.ledger.peak_accounted_bytes(),
            host_copy_bytes,
            host_sync_ops,
            step_calls,
            zero_leak: false, // filled in by caller after reclamation
        })
    }
}
