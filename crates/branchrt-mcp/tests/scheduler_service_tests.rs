//! Integration tests for [`SchedulerExecutionService`] backed by
//! `branchrt_sched::Engine` and `branchrt_sched::mock::MockAdapter`.

use std::path::PathBuf;
use std::sync::{Arc, Barrier};

use branchrt_core::{
    AdapterCapabilities, BranchError, DeviceArch, FootprintEstimate, GoalSpec, MemoryLedgerConfig,
    ModelId, ObjectiveSpec, OpaqueStateRef, RolloutShape, ScoreOutput, StepContext, StepMetrics,
    TensorSpec, WorldModelAdapter,
};
use branchrt_mcp::tools::*;
use branchrt_mcp::{
    Budget, ExecutionService, MemoryPolicy, Precision, Retention, SchedulerExecutionService,
    TransferPolicySpec,
};
use branchrt_sched::mock::{MockAdapter, MockMeta};
use serde_json::json;

fn temp_trace_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "branchrt-mcp-sched-tests-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn default_service(
    fixed_bytes: u64,
    per_candidate_bytes: u64,
    budget_bytes: u64,
    tag: &str,
) -> (SchedulerExecutionService<MockAdapter>, PathBuf) {
    let trace_root = temp_trace_dir(tag);
    let adapter = MockAdapter::new(fixed_bytes, per_candidate_bytes);
    let ledger = MemoryLedgerConfig::new(DeviceArch::H200Sm90, budget_bytes, 0, None).unwrap();
    let svc = SchedulerExecutionService::new_synchronous(adapter, ledger, trace_root.clone());
    (svc, trace_root)
}

#[test]
fn full_lifecycle_with_mock_adapter() {
    let (svc, trace_root) = default_service(1024, 256, 16 * 1024 * 1024, "lifecycle");

    // 1. discover_capabilities
    let caps = svc
        .discover_capabilities(DiscoverCapabilitiesRequest {
            device_filter: None,
            include_kernels: true,
            include_models: true,
        })
        .unwrap();
    assert_eq!(caps.devices.len(), 1);
    assert_eq!(caps.devices[0].arch, "h200_sm90");
    assert_eq!(caps.devices[0].sm, "sm_90");
    assert_eq!(caps.devices[0].vram_bytes, 16 * 1024 * 1024);
    assert_eq!(caps.models.len(), 1);
    assert_eq!(caps.models[0].id, "mock-v0");
    assert_eq!(caps.models[0].action_dim, 7);

    // 2. estimate_resources
    let est = svc
        .estimate_resources(EstimateResourcesRequest {
            model_id: "mock-v0".to_string(),
            state_id: None,
            num_candidates: 8,
            horizon: 4,
            action_repeat: 1,
            precision: Precision::Fp16AccumFp32,
            memory_policy: MemoryPolicy::ZeroCopySlab,
            chunk_size: None,
        })
        .unwrap();
    assert!(est.feasible);
    assert_eq!(est.recommended_chunk, 8);
    assert_eq!(est.bytes.weights, 1024);
    assert_eq!(est.bytes.cow, 8 * 256);
    assert_eq!(est.est_step_calls, 32);

    // 3. create_state
    let st = svc
        .create_state(CreateStateRequest {
            model_id: "mock-v0".to_string(),
            observation_ref: Some("obs://frame0".to_string()),
            latent_ref: None,
            metadata: json!({"embodiment": "mock_arm"}),
            transfer_policy: TransferPolicySpec::DeviceOnly,
            ttl_s: None,
            idempotency_key: Some("idem-1".to_string()),
        })
        .unwrap();
    assert_eq!(st.model_id, "mock-v0");
    assert_eq!(st.bytes_reserved, 1024);
    assert!(st.frozen);

    // Idempotency replay returns identical handle.
    let st_replay = svc
        .create_state(CreateStateRequest {
            model_id: "mock-v0".to_string(),
            observation_ref: Some("obs://frame0".to_string()),
            latent_ref: None,
            metadata: json!({}),
            transfer_policy: TransferPolicySpec::DeviceOnly,
            ttl_s: None,
            idempotency_key: Some("idem-1".to_string()),
        })
        .unwrap();
    assert_eq!(st_replay, st);

    // 4. fork_state
    let forked = svc
        .fork_state(ForkStateRequest {
            parent_state_id: st.state_id.clone(),
            num_branches: 8,
            memory_policy: MemoryPolicy::ZeroCopySlab,
            labels: None,
            idempotency_key: None,
        })
        .unwrap();
    assert_eq!(forked.branch_ids.len(), 8);
    assert_eq!(forked.bytes_delta, 0);
    assert_eq!(forked.copy_bytes, 0);
    assert_eq!(forked.mode_used, "zero_copy_slab");

    // 5. execute_rollouts using branch_group_id (resolves exact 8 candidates)
    let exec = svc
        .execute_rollouts(ExecuteRolloutsRequest {
            state_id: None,
            branch_group_id: Some(forked.branch_group_id.clone()),
            action_spec_ref: Some("actions://test".to_string()),
            inline_actions: None,
            horizon: 4,
            action_repeat: 1,
            chunk_size: Some(4),
            precision: Precision::Fp16AccumFp32,
            budget: Budget {
                max_vram_bytes: 16 * 1024 * 1024,
                max_wall_s: 60,
                max_step_calls: 1000,
            },
            transfer_policy: TransferPolicySpec::DeviceOnly,
            seed: 42,
            retention_policy: Retention::FinalOnly,
            pruning_policy: None,
            async_mode: false,
        })
        .unwrap();
    assert_eq!(exec.status, ExecStatus::Completed);
    assert_eq!(exec.completed_candidates, 8);
    assert_eq!(exec.host_copy_bytes, 0);
    assert_eq!(exec.seed_used, 42);
    assert!(exec.peak_bytes >= 1024 + 4 * 256);

    // 6. rank_trajectories
    let ranked = svc
        .rank_trajectories(RankTrajectoriesRequest {
            result_handle: exec.result_handle.clone(),
            goal_ref: "goal://target".to_string(),
            objective: "mean_neg_l1".to_string(),
            uncertainty_penalty: 0.0,
            top_k: 3,
            tie_break: TieBreak::LowestIndex,
            return_actions: true,
            return_scores: true,
        })
        .unwrap();
    assert_eq!(ranked.score_dtype, "fp32");
    assert_eq!(ranked.num_evaluated, 8);
    assert_eq!(ranked.ranked.len(), 3);
    assert!(ranked.ranked[0].score_fp32 >= ranked.ranked[1].score_fp32);
    assert!(ranked.ranked[1].score_fp32 >= ranked.ranked[2].score_fp32);
    assert!(ranked.ranked[0].action_seq_ref.is_some());

    // 7. profile_execution
    let prof = svc
        .profile_execution(ProfileExecutionRequest {
            exec_id: Some(exec.exec_id.clone()),
            target_spec: None,
            mode: ProfileMode::LightweightNvtx,
            repeat_warmup: 0,
            repeat_measure: 1,
        })
        .unwrap();
    assert_eq!(prof.peak_alloc_bytes, exec.peak_bytes);
    assert_eq!(prof.achieved_bw_gbs, None);

    // 8. export_trace (GatekeeperJson & Jsonl)
    let exported = svc
        .export_trace(ExportTraceRequest {
            exec_id: Some(exec.exec_id.clone()),
            trace_id: None,
            format: TraceFormat::GatekeeperJson,
            include_env_manifest: true,
            out_path: Some("runs/lifecycle.json".to_string()),
        })
        .unwrap();
    assert!(exported.bytes > 0);
    assert_eq!(exported.sha256.len(), 64);
    assert_eq!(exported.provenance.model_id, "mock-v0");
    assert_eq!(exported.provenance.seed, 42);
    let disk_path = trace_root.join("runs/lifecycle.json");
    assert!(disk_path.exists());
    let raw = std::fs::read_to_string(&disk_path).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(parsed["exec_id"], exec.exec_id);
    assert!(parsed["events"].as_array().unwrap().len() >= 3);
    assert_eq!(parsed["env_manifest"]["model_id"], "mock-v0");

    // 9. cancel_execution on completed exec -> AlreadyDone, unknown -> NotFound
    let cancel_done = svc
        .cancel_execution(CancelExecutionRequest {
            exec_id: exec.exec_id.clone(),
            mode: Some(CancelMode::GracefulChunk),
            release_state_handles: false,
        })
        .unwrap();
    assert_eq!(cancel_done.final_status, CancelOutcome::AlreadyDone);
    assert_eq!(cancel_done.prior_status, ExecStatus::Completed);

    let cancel_missing = svc
        .cancel_execution(CancelExecutionRequest {
            exec_id: "exec-9999".to_string(),
            mode: None,
            release_state_handles: false,
        })
        .unwrap();
    assert_eq!(cancel_missing.final_status, CancelOutcome::NotFound);

    let _ = std::fs::remove_dir_all(&trace_root);
}

#[test]
fn unknown_handles_fail_closed_with_handle_expired() {
    let (svc, trace_root) = default_service(1024, 256, 1024 * 1024, "handles");

    let fork_err = svc
        .fork_state(ForkStateRequest {
            parent_state_id: "state-404".to_string(),
            num_branches: 2,
            memory_policy: MemoryPolicy::ZeroCopySlab,
            labels: None,
            idempotency_key: None,
        })
        .unwrap_err();
    assert_eq!(fork_err.code, "handle_expired");

    let exec_state_err = svc
        .execute_rollouts(ExecuteRolloutsRequest {
            state_id: Some("state-404".to_string()),
            branch_group_id: None,
            action_spec_ref: Some("act://1".to_string()),
            inline_actions: None,
            horizon: 2,
            action_repeat: 1,
            chunk_size: None,
            precision: Precision::Fp16AccumFp32,
            budget: Budget {
                max_vram_bytes: 1024 * 1024,
                max_wall_s: 10,
                max_step_calls: 100,
            },
            transfer_policy: TransferPolicySpec::DeviceOnly,
            seed: 1,
            retention_policy: Retention::FinalOnly,
            pruning_policy: None,
            async_mode: false,
        })
        .unwrap_err();
    assert_eq!(exec_state_err.code, "handle_expired");

    let exec_bg_err = svc
        .execute_rollouts(ExecuteRolloutsRequest {
            state_id: None,
            branch_group_id: Some("bgroup-404".to_string()),
            action_spec_ref: Some("act://1".to_string()),
            inline_actions: None,
            horizon: 2,
            action_repeat: 1,
            chunk_size: None,
            precision: Precision::Fp16AccumFp32,
            budget: Budget {
                max_vram_bytes: 1024 * 1024,
                max_wall_s: 10,
                max_step_calls: 100,
            },
            transfer_policy: TransferPolicySpec::DeviceOnly,
            seed: 1,
            retention_policy: Retention::FinalOnly,
            pruning_policy: None,
            async_mode: false,
        })
        .unwrap_err();
    assert_eq!(exec_bg_err.code, "handle_expired");

    let rank_err = svc
        .rank_trajectories(RankTrajectoriesRequest {
            result_handle: "res-exec-404".to_string(),
            goal_ref: "g".to_string(),
            objective: "mean_neg_l1".to_string(),
            uncertainty_penalty: 0.0,
            top_k: 2,
            tie_break: TieBreak::LowestIndex,
            return_actions: false,
            return_scores: true,
        })
        .unwrap_err();
    assert_eq!(rank_err.code, "handle_expired");

    let _ = std::fs::remove_dir_all(&trace_root);
}

#[test]
fn export_trace_rejects_path_traversal() {
    let (svc, trace_root) = default_service(1024, 256, 1024 * 1024, "traversal");
    let st = svc
        .create_state(CreateStateRequest {
            model_id: "mock-v0".to_string(),
            observation_ref: Some("obs://0".to_string()),
            latent_ref: None,
            metadata: json!({}),
            transfer_policy: TransferPolicySpec::DeviceOnly,
            ttl_s: None,
            idempotency_key: None,
        })
        .unwrap();
    let exec = svc
        .execute_rollouts(ExecuteRolloutsRequest {
            state_id: Some(st.state_id),
            branch_group_id: None,
            action_spec_ref: None,
            inline_actions: Some(vec![0.0; 7]),
            horizon: 2,
            action_repeat: 1,
            chunk_size: None,
            precision: Precision::Fp16AccumFp32,
            budget: Budget {
                max_vram_bytes: 1024 * 1024,
                max_wall_s: 10,
                max_step_calls: 100,
            },
            transfer_policy: TransferPolicySpec::DeviceOnly,
            seed: 9,
            retention_policy: Retention::FinalOnly,
            pruning_policy: None,
            async_mode: false,
        })
        .unwrap();

    for evil in [
        "../escape.json",
        "/abs/escape.json",
        "..\\win.json",
        "C:/x.json",
    ] {
        let err = svc
            .export_trace(ExportTraceRequest {
                exec_id: Some(exec.exec_id.clone()),
                trace_id: None,
                format: TraceFormat::Jsonl,
                include_env_manifest: false,
                out_path: Some(evil.to_string()),
            })
            .unwrap_err();
        assert_eq!(err.code, "invalid_input", "expected rejection for {evil}");
    }

    let _ = std::fs::remove_dir_all(&trace_root);
}

#[test]
fn device_only_rejects_host_syncing_adapter_and_small_budget_fails_closed() {
    // 1. Host-syncing adapter rejected under DeviceOnly.
    let trace_root_sync = temp_trace_dir("hostsync");
    let mut adapter = MockAdapter::new(1024, 256);
    adapter.capabilities.host_sync_ops_per_step = 1;
    let ledger = MemoryLedgerConfig::new(DeviceArch::H200Sm90, 1024 * 1024, 0, None).unwrap();
    let svc_sync =
        SchedulerExecutionService::new_synchronous(adapter, ledger, trace_root_sync.clone());

    let err_create = svc_sync
        .create_state(CreateStateRequest {
            model_id: "mock-v0".to_string(),
            observation_ref: Some("obs://0".to_string()),
            latent_ref: None,
            metadata: json!({}),
            transfer_policy: TransferPolicySpec::DeviceOnly,
            ttl_s: None,
            idempotency_key: None,
        })
        .unwrap_err();
    assert_eq!(err_create.code, "unexpected_host_copy");

    // With AllowStagedCopy on create_state, state is created, then DeviceOnly rollout fails.
    let st = svc_sync
        .create_state(CreateStateRequest {
            model_id: "mock-v0".to_string(),
            observation_ref: Some("obs://0".to_string()),
            latent_ref: None,
            metadata: json!({}),
            transfer_policy: TransferPolicySpec::AllowStagedCopy { max_bytes: 64 },
            ttl_s: None,
            idempotency_key: None,
        })
        .unwrap();
    let err_exec = svc_sync
        .execute_rollouts(ExecuteRolloutsRequest {
            state_id: Some(st.state_id),
            branch_group_id: None,
            action_spec_ref: None,
            inline_actions: Some(vec![0.0; 7]),
            horizon: 2,
            action_repeat: 1,
            chunk_size: None,
            precision: Precision::Fp16AccumFp32,
            budget: Budget {
                max_vram_bytes: 1024 * 1024,
                max_wall_s: 10,
                max_step_calls: 100,
            },
            transfer_policy: TransferPolicySpec::DeviceOnly,
            seed: 1,
            retention_policy: Retention::FinalOnly,
            pruning_policy: None,
            async_mode: false,
        })
        .unwrap_err();
    assert_eq!(err_exec.code, "unexpected_host_copy");
    let _ = std::fs::remove_dir_all(&trace_root_sync);

    // 2. Small budget fails closed in estimate_resources and execute_rollouts.
    let (svc_small, trace_root_small) = default_service(4096, 1024, 2048, "small-budget");
    let est = svc_small
        .estimate_resources(EstimateResourcesRequest {
            model_id: "mock-v0".to_string(),
            state_id: None,
            num_candidates: 4,
            horizon: 2,
            action_repeat: 1,
            precision: Precision::Fp16AccumFp32,
            memory_policy: MemoryPolicy::ZeroCopySlab,
            chunk_size: None,
        })
        .unwrap();
    assert!(!est.feasible);
    assert_eq!(est.recommended_chunk, 0);

    let err_budget = svc_small
        .create_state(CreateStateRequest {
            model_id: "mock-v0".to_string(),
            observation_ref: Some("obs://0".to_string()),
            latent_ref: None,
            metadata: json!({}),
            transfer_policy: TransferPolicySpec::DeviceOnly,
            ttl_s: None,
            idempotency_key: None,
        })
        .unwrap_err();
    assert_eq!(err_budget.code, "insufficient_memory_budget");
    let _ = std::fs::remove_dir_all(&trace_root_small);
}

/// Adapter that yields exact identical scores for all candidates so lowest-index
/// tie-breaking is deterministic and verifiable end-to-end.
struct TiedScoreAdapter {
    inner: MockAdapter,
}

impl WorldModelAdapter for TiedScoreAdapter {
    type StateMeta = MockMeta;

    fn id(&self) -> &ModelId {
        self.inner.id()
    }

    fn capabilities(&self) -> &AdapterCapabilities {
        self.inner.capabilities()
    }

    fn estimate_footprint(&self, req: &RolloutShape) -> FootprintEstimate {
        self.inner.estimate_footprint(req)
    }

    fn encode(
        &self,
        obs_specs: &[TensorSpec],
        ctx: &StepContext,
    ) -> Result<(OpaqueStateRef, Self::StateMeta), BranchError> {
        self.inner.encode(obs_specs, ctx)
    }

    fn fork_meta(
        &self,
        parent: &Self::StateMeta,
        n_branches: usize,
    ) -> Result<Vec<Self::StateMeta>, BranchError> {
        self.inner.fork_meta(parent, n_branches)
    }

    fn step_batch(
        &self,
        state_in: &[Self::StateMeta],
        action_spec: &TensorSpec,
        ctx: &StepContext,
    ) -> Result<(Vec<Self::StateMeta>, StepMetrics), BranchError> {
        self.inner.step_batch(state_in, action_spec, ctx)
    }

    fn score_batch(
        &self,
        states: &[Self::StateMeta],
        _goal: &GoalSpec,
        _objective: &ObjectiveSpec,
    ) -> Result<ScoreOutput, BranchError> {
        // Every candidate receives identical score 0.75 -> lowest index must win.
        Ok(ScoreOutput {
            scores_fp32: vec![0.75; states.len()],
            uncertainties: None,
            tie_break: branchrt_core::TieBreakPolicy::LowestIndex,
        })
    }
}

#[test]
fn rank_trajectories_tie_breaks_by_lowest_index() {
    let trace_root = temp_trace_dir("tiebreak");
    let adapter = TiedScoreAdapter {
        inner: MockAdapter::new(512, 128),
    };
    let ledger = MemoryLedgerConfig::new(DeviceArch::H200Sm90, 1024 * 1024, 0, None).unwrap();
    let svc = SchedulerExecutionService::new_synchronous(adapter, ledger, trace_root.clone());

    let st = svc
        .create_state(CreateStateRequest {
            model_id: "mock-v0".to_string(),
            observation_ref: Some("obs://0".to_string()),
            latent_ref: None,
            metadata: json!({}),
            transfer_policy: TransferPolicySpec::DeviceOnly,
            ttl_s: None,
            idempotency_key: None,
        })
        .unwrap();
    let forked = svc
        .fork_state(ForkStateRequest {
            parent_state_id: st.state_id,
            num_branches: 5,
            memory_policy: MemoryPolicy::ZeroCopySlab,
            labels: None,
            idempotency_key: None,
        })
        .unwrap();
    let exec = svc
        .execute_rollouts(ExecuteRolloutsRequest {
            state_id: None,
            branch_group_id: Some(forked.branch_group_id),
            action_spec_ref: Some("actions://tied".to_string()),
            inline_actions: None,
            horizon: 2,
            action_repeat: 1,
            chunk_size: None,
            precision: Precision::Fp16AccumFp32,
            budget: Budget {
                max_vram_bytes: 1024 * 1024,
                max_wall_s: 10,
                max_step_calls: 100,
            },
            transfer_policy: TransferPolicySpec::DeviceOnly,
            seed: 7,
            retention_policy: Retention::FinalOnly,
            pruning_policy: None,
            async_mode: false,
        })
        .unwrap();

    let ranked = svc
        .rank_trajectories(RankTrajectoriesRequest {
            result_handle: exec.result_handle,
            goal_ref: "goal".to_string(),
            objective: "mean_neg_l1".to_string(),
            uncertainty_penalty: 0.0,
            top_k: 3,
            tie_break: TieBreak::LowestIndex,
            return_actions: false,
            return_scores: true,
        })
        .unwrap();
    let idxs: Vec<u32> = ranked.ranked.iter().map(|r| r.candidate_idx).collect();
    assert_eq!(idxs, vec![0, 1, 2]);
    assert_eq!(ranked.num_tied_at_cutoff, 5);

    let _ = std::fs::remove_dir_all(&trace_root);
}

/// Adapter that synchronizes on a barrier during chunk 0 so another thread can
/// invoke `cancel_execution` mid-flight without deadlocking on `engine.lock()`.
struct BarrierAdapter {
    inner: MockAdapter,
    barrier: Arc<Barrier>,
}

impl WorldModelAdapter for BarrierAdapter {
    type StateMeta = MockMeta;

    fn id(&self) -> &ModelId {
        self.inner.id()
    }

    fn capabilities(&self) -> &AdapterCapabilities {
        self.inner.capabilities()
    }

    fn estimate_footprint(&self, req: &RolloutShape) -> FootprintEstimate {
        self.inner.estimate_footprint(req)
    }

    fn encode(
        &self,
        obs_specs: &[TensorSpec],
        ctx: &StepContext,
    ) -> Result<(OpaqueStateRef, Self::StateMeta), BranchError> {
        self.inner.encode(obs_specs, ctx)
    }

    fn fork_meta(
        &self,
        parent: &Self::StateMeta,
        n_branches: usize,
    ) -> Result<Vec<Self::StateMeta>, BranchError> {
        self.inner.fork_meta(parent, n_branches)
    }

    fn step_batch(
        &self,
        state_in: &[Self::StateMeta],
        action_spec: &TensorSpec,
        ctx: &StepContext,
    ) -> Result<(Vec<Self::StateMeta>, StepMetrics), BranchError> {
        // Sync once on the very first step of chunk 0 so the main thread can cancel
        // before chunk 1 begins.
        if state_in
            .first()
            .is_some_and(|m| m.candidate_index == 0 && m.steps == 0)
        {
            self.barrier.wait();
            // Give the cancel thread a moment to flip the token before next chunk.
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        self.inner.step_batch(state_in, action_spec, ctx)
    }

    fn score_batch(
        &self,
        states: &[Self::StateMeta],
        goal: &GoalSpec,
        objective: &ObjectiveSpec,
    ) -> Result<ScoreOutput, BranchError> {
        self.inner.score_batch(states, goal, objective)
    }
}

#[test]
fn cancel_execution_mid_rollout_does_not_deadlock_and_is_idempotent() {
    let trace_root = temp_trace_dir("cancel-live");
    let barrier = Arc::new(Barrier::new(2));
    let adapter = BarrierAdapter {
        inner: MockAdapter::new(512, 128),
        barrier: Arc::clone(&barrier),
    };
    let ledger = MemoryLedgerConfig::new(DeviceArch::H200Sm90, 1024 * 1024, 0, None).unwrap();
    let svc = Arc::new(SchedulerExecutionService::new_synchronous(
        adapter,
        ledger,
        trace_root.clone(),
    ));

    let st = svc
        .create_state(CreateStateRequest {
            model_id: "mock-v0".to_string(),
            observation_ref: Some("obs://0".to_string()),
            latent_ref: None,
            metadata: json!({}),
            transfer_policy: TransferPolicySpec::DeviceOnly,
            ttl_s: None,
            idempotency_key: None,
        })
        .unwrap();
    let forked = svc
        .fork_state(ForkStateRequest {
            parent_state_id: st.state_id,
            num_branches: 4,
            memory_policy: MemoryPolicy::ZeroCopySlab,
            labels: None,
            idempotency_key: None,
        })
        .unwrap();

    let svc_bg = Arc::clone(&svc);
    let bg_id = forked.branch_group_id;
    let handle = std::thread::spawn(move || {
        svc_bg
            .execute_rollouts(ExecuteRolloutsRequest {
                state_id: None,
                branch_group_id: Some(bg_id),
                action_spec_ref: Some("actions://cancel".to_string()),
                inline_actions: None,
                horizon: 2,
                action_repeat: 1,
                chunk_size: Some(2),
                precision: Precision::Fp16AccumFp32,
                budget: Budget {
                    max_vram_bytes: 1024 * 1024,
                    max_wall_s: 30,
                    max_step_calls: 1000,
                },
                transfer_policy: TransferPolicySpec::DeviceOnly,
                seed: 123,
                retention_policy: Retention::FinalOnly,
                pruning_policy: None,
                async_mode: false,
            })
            .unwrap()
    });

    // Wait until chunk 0 is inside `step_batch` (so `engine` lock is held!).
    barrier.wait();

    // First cancel must succeed without deadlocking on `engine`.
    let c1 = svc
        .cancel_execution(CancelExecutionRequest {
            exec_id: "exec-1".to_string(),
            mode: Some(CancelMode::GracefulChunk),
            release_state_handles: false,
        })
        .unwrap();
    assert_eq!(c1.final_status, CancelOutcome::Cancelled);
    assert_eq!(c1.prior_status, ExecStatus::Running);

    // Second cancel is idempotent (AlreadyDone).
    let c2 = svc
        .cancel_execution(CancelExecutionRequest {
            exec_id: "exec-1".to_string(),
            mode: Some(CancelMode::GracefulChunk),
            release_state_handles: false,
        })
        .unwrap();
    assert_eq!(c2.final_status, CancelOutcome::AlreadyDone);

    let exec = handle.join().unwrap();
    assert_eq!(exec.status, ExecStatus::Cancelled);
    assert_eq!(exec.completed_candidates, 2);

    // Ranking a partially completed cancelled rollout still works and puts unrun
    // candidates last (`num_evaluated == 2`).
    let ranked = svc
        .rank_trajectories(RankTrajectoriesRequest {
            result_handle: exec.result_handle,
            goal_ref: "goal".to_string(),
            objective: "mean_neg_l1".to_string(),
            uncertainty_penalty: 0.0,
            top_k: 4,
            tie_break: TieBreak::LowestIndex,
            return_actions: false,
            return_scores: true,
        })
        .unwrap();
    assert_eq!(ranked.num_evaluated, 2);
    assert!(ranked.ranked[0].score_fp32.is_finite());
    assert!(ranked.ranked[1].score_fp32.is_finite());
    assert!(ranked.ranked[2].score_fp32.is_nan());
    assert!(ranked.ranked[3].score_fp32.is_nan());

    let _ = std::fs::remove_dir_all(&trace_root);
}

#[test]
fn compare_backends_rejects_unrun_cross_backend_and_supports_self_compare() {
    let (svc, trace_root) = default_service(512, 128, 1024 * 1024, "compare");

    let err = svc
        .compare_backends(CompareBackendsRequest {
            workload_ref: "wl://0".to_string(),
            baseline_backend: "torch_eager".to_string(),
            candidate_backend: "branchrt".to_string(),
            tolerance: Tolerance {
                max_abs_err: 1e-6,
                max_rel_err: 1e-5,
                require_top1_match: true,
                elite_k: Some(4),
            },
            seed: 42,
            device_id: None,
        })
        .unwrap_err();
    assert_eq!(err.code, "backend_unavailable");

    let ok = svc
        .compare_backends(CompareBackendsRequest {
            workload_ref: "wl://0".to_string(),
            baseline_backend: "branchrt".to_string(),
            candidate_backend: "branchrt".to_string(),
            tolerance: Tolerance {
                max_abs_err: 1e-6,
                max_rel_err: 1e-5,
                require_top1_match: true,
                elite_k: Some(4),
            },
            seed: 42,
            device_id: None,
        })
        .unwrap();
    assert!(ok.passed);
    assert_eq!(ok.speedup_median, 1.0);
    assert_eq!(ok.top1_flips, 0);

    let _ = std::fs::remove_dir_all(&trace_root);
}
