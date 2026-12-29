//! In-process engine: typed wrapper over `branchrt-sched`'s executor plus the
//! adapter seam that real (CUDA / Python-callback) backends plug into.
//!
//! The v0.2 backend is [`MockAdapter`] — deterministic, host-only, seeded by
//! `(base_seed, step, candidate_index)` — selected through
//! [`AdapterFactory`] so the binding layer never names a concrete model.
//!
//! # GIL contract (D4)
//!
//! Every method on [`EngineInner`] is synchronous and may block. The Python
//! layer (`python` feature) is the *only* caller allowed to invoke them, and
//! it must do so inside `py.allow_threads(...)`. Nothing in this module
//! touches Python types, so this rule is enforced by construction rather than
//! by convention: GIL handling cannot be forgotten inside the engine because
//! the GIL does not exist here.

use std::collections::BTreeMap;

use branchrt_core::dtype::TensorSpec;
use branchrt_core::ids::{ExecId, ModelId, StateHandle};
use branchrt_core::ledger::MemoryLedgerConfig;
use branchrt_core::{AdapterCapabilities, BranchError, OpaqueStateRef, StepContext};
use branchrt_sched::executor::{
    Engine, EngineConfig, EventReadyNow, ExecutionRequest, ExecutionResult, ReclaimHook,
};
use branchrt_sched::mock::MockAdapter;
use branchrt_sched::{CancelMode, CancellationToken, LogicalClock};

use crate::handles::HandleRegistry;

/// Seam between the binding layer and a concrete model adapter.
///
/// Implementations build an adapter for `model_id` — a mock for tests, a
/// Python-callback shim for research PyTorch models (v0.2/v0.3 transitional),
/// or a native CUDA adapter (v0.3+). The engine itself is backend-agnostic.
pub trait AdapterFactory {
    /// Adapter type produced by this factory.
    type Adapter: branchrt_core::WorldModelAdapter;

    /// Builds the adapter for `model_id`, failing closed on unknown ids.
    fn build(&self, model_id: &str) -> Result<Self::Adapter, BranchError>;
}

/// Factory producing the deterministic [`MockAdapter`].
#[derive(Debug, Clone, Copy)]
pub struct MockAdapterFactory {
    /// Fixed bytes reported by `estimate_footprint` (weights bucket).
    pub fixed_bytes: u64,
    /// Marginal bytes per candidate.
    pub per_candidate_bytes: u64,
}

impl Default for MockAdapterFactory {
    fn default() -> Self {
        Self {
            fixed_bytes: 1 << 20,
            per_candidate_bytes: 64 << 10,
        }
    }
}

impl AdapterFactory for MockAdapterFactory {
    type Adapter = MockAdapter;

    fn build(&self, _model_id: &str) -> Result<MockAdapter, BranchError> {
        Ok(MockAdapter::new(self.fixed_bytes, self.per_candidate_bytes))
    }
}

/// Generic engine inner, parameterized over the adapter so a future
/// `PyCallbackAdapter` (python feature) and the native CUDA adapter reuse the
/// same handle/execute/cancel surface.
pub struct EngineInner<A: branchrt_core::WorldModelAdapter> {
    engine: Engine<A>,
    states: HandleRegistry<(OpaqueStateRef, A::StateMeta)>,
    /// Cancellation tokens for executions this wrapper issued, keyed by the
    /// ExecId `engine` will assign (predicted by `issued_execs`; see below).
    tokens: BTreeMap<ExecId, CancellationToken>,
    /// Count of `execute` calls issued; mirrors `engine`'s internal
    /// `next_exec` counter, which starts at 1 and increments once per call.
    issued_execs: u64,
    /// Reclamation event gate applied to every execution (Invariant M4).
    reclaim: Box<dyn ReclaimHook>,
}

impl<A: branchrt_core::WorldModelAdapter> EngineInner<A> {
    /// Creates an engine around `adapter` with the given ledger budget.
    ///
    /// **Explicit CPU/mock construction**: reclamation gates on
    /// [`EventReadyNow`], which is correct only while the bound adapter's work
    /// is synchronous by construction (e.g., [`MockAdapter`]). Engines driving
    /// asynchronous device work must be built with
    /// [`Self::with_reclaim_hook`] instead so `PendingRelease` bytes drain on
    /// real event completion (audit F10d).
    #[must_use]
    pub fn new(adapter: A, ledger: MemoryLedgerConfig) -> Self {
        Self::with_reclaim_hook(adapter, ledger, Box::new(EventReadyNow))
    }

    /// Creates an engine whose executions reclaim through `hook`.
    ///
    /// This is the production construction: the hook is the engine's bridge
    /// to real completion events (`cudaEventQuery` semantics), injected at
    /// build time so no call site can silently hardcode instant drain.
    #[must_use]
    pub fn with_reclaim_hook(
        adapter: A,
        ledger: MemoryLedgerConfig,
        hook: Box<dyn ReclaimHook>,
    ) -> Self {
        Self {
            engine: Engine::new(
                adapter,
                EngineConfig {
                    ledger,
                    stream_id: branchrt_core::StreamId::new(0),
                },
                Box::new(LogicalClock::default()),
            ),
            states: HandleRegistry::new(),
            tokens: BTreeMap::new(),
            issued_execs: 0,
            reclaim: hook,
        }
    }

    /// Installs (or replaces) the reclamation event gate.
    ///
    /// Takes effect on the next [`Self::execute`]; reservations already in
    /// `PendingRelease` keep their recorded event ids (Invariant M4 — bytes
    /// stay charged until *their* guarding event completes).
    pub fn set_reclaim_hook(&mut self, hook: Box<dyn ReclaimHook>) {
        self.reclaim = hook;
    }

    /// Immutable ledger view (admission + pending-release diagnostics).
    #[must_use]
    pub fn ledger(&self) -> &branchrt_core::ledger::MemoryLedger {
        self.engine.ledger()
    }

    /// Static capability manifest of the bound adapter.
    #[must_use]
    pub fn capabilities(&self) -> &AdapterCapabilities {
        self.engine.adapter().capabilities()
    }

    /// Model identifier of the bound adapter.
    #[must_use]
    pub fn model_id(&self) -> &ModelId {
        self.engine.adapter().id()
    }

    /// `ExecId` the next [`Self::execute`] call will be assigned.
    ///
    /// Valid because `EngineInner` is the sole caller of `engine.execute`,
    /// which allocates ids sequentially from 1 — including calls that fail
    /// admission (the id is consumed before planning).
    #[must_use]
    pub fn next_exec_id(&self) -> ExecId {
        ExecId::new(self.issued_execs + 1)
    }

    /// Encodes an observation into an immutable root state (adapter
    /// `encode`), registers it, and returns its generation-checked handle.
    pub fn create_state(&mut self, obs: &[TensorSpec]) -> Result<StateHandle, BranchError> {
        let ctx = StepContext {
            exec_id: ExecId::new(0),
            stream_id: branchrt_core::StreamId::new(0),
            precision: branchrt_core::PrecisionPolicy::with_fp32_accum(branchrt_core::DType::F32),
            transfer_policy: branchrt_core::TransferPolicy::DeviceOnly,
            seed: 0,
            cancelled: false,
        };
        let (state_ref, meta) = self.engine.adapter().encode(obs, &ctx)?;
        Ok(self.states.insert((state_ref, meta)))
    }

    /// Forks `parent` into `n_branches` child states via adapter
    /// `fork_meta`; each child gets its own generation-checked handle.
    pub fn fork_state(
        &mut self,
        parent: &StateHandle,
        n_branches: usize,
    ) -> Result<Vec<StateHandle>, BranchError> {
        if n_branches == 0 {
            return Err(BranchError::InvalidConfig {
                detail: "n_branches must be >= 1".to_string(),
            });
        }
        let (parent_ref, parent_meta) = self.states.get(parent)?.clone();
        let children = self.engine.adapter().fork_meta(&parent_meta, n_branches)?;
        if children.len() != n_branches {
            return Err(BranchError::InvalidConfig {
                detail: format!(
                    "fork_meta returned {} metas for {n_branches} branches",
                    children.len()
                ),
            });
        }
        let mut out = Vec::with_capacity(n_branches);
        for meta in children {
            // Children inherit the parent's snapshot contract but are mutable
            // branch state, not frozen prefix.
            let child_ref = OpaqueStateRef {
                snapshot_mode: parent_ref.snapshot_mode,
                byte_len: parent_ref.byte_len,
                frozen: false,
                ..parent_ref
            };
            out.push(self.states.insert((child_ref, meta)));
        }
        Ok(out)
    }

    /// Releases a state handle. Stale handles fail closed.
    pub fn release_state(&mut self, handle: &StateHandle) -> Result<(), BranchError> {
        self.states.release(handle).map(|_| ())
    }

    /// Runs a chunked rollout to completion (or cooperative cancellation).
    ///
    /// This blocks the calling thread for the whole execution — the Python
    /// wrapper must call it under `py.allow_threads` (D4). `token` is cloned
    /// into the engine's registry so [`Self::cancel`] can reach it while this
    /// call is in flight.
    pub fn execute(
        &mut self,
        req: &ExecutionRequest,
        token: &CancellationToken,
    ) -> Result<ExecutionResult<A::StateMeta>, BranchError> {
        let predicted = self.next_exec_id();
        self.tokens.insert(predicted, token.clone());
        let result = self.engine.execute(req, token, &mut *self.reclaim);
        self.issued_execs += 1;
        // Execution is terminal: drop our token copy so `cancel` reports
        // `false` for finished ids (engine removes its own copy too).
        self.tokens.remove(&predicted);
        result
    }

    /// Requests cancellation of `exec_id`. Idempotent; `false` for unknown or
    /// already-finished executions.
    #[must_use]
    pub fn cancel(&self, exec_id: ExecId, mode: CancelMode) -> bool {
        match self.tokens.get(&exec_id) {
            Some(t) => {
                t.cancel(mode);
                true
            }
            None => self.engine.cancel_execution(exec_id, mode),
        }
    }

    /// A fresh caller-held token (cancel path without an exec id).
    #[must_use]
    pub fn new_token(&self) -> CancellationToken {
        CancellationToken::new()
    }

    /// Dry-run resource estimate for `req` (no allocation, no execution).
    pub fn estimate(
        &self,
        req: &ExecutionRequest,
    ) -> Result<branchrt_sched::planner::ResourceEstimate, BranchError> {
        self.engine.estimate(req)
    }
}
