//! Deterministic, CUDA-free end-to-end tests for the scheduler slice.

use branchrt_core::{
    BranchError, DType, DeviceArch, ErrorCode, EventId, GoalSpec, MemoryLedgerConfig,
    ObjectiveSpec, PrecisionPolicy, StreamId, TensorSpec, TieBreakPolicy, TransferPolicy,
};
use branchrt_sched::mock::MockAdapter;
use branchrt_sched::{
    rank_top_k, CancelMode, CancellationToken, Engine, EngineConfig, EventReadyNow,
    ExecutionRequest, ExecutionStatus, LogicalClock, ReclaimHook,
};

fn config(budget: u64) -> EngineConfig {
    EngineConfig {
        ledger: MemoryLedgerConfig::new(DeviceArch::H200Sm90, budget, 0, None).unwrap(),
        stream_id: StreamId::new(0),
    }
}

fn request(n: usize, chunk: Option<usize>, budget_steps: Option<u64>) -> ExecutionRequest {
    ExecutionRequest {
        obs_specs: vec![TensorSpec::new("obs", DType::F16, vec![256])],
        num_candidates: n,
        horizon: 5,
        action_repeat: 1,
        chunk_size: chunk,
        precision: PrecisionPolicy::with_fp32_accum(DType::F16),
        transfer_policy: TransferPolicy::DeviceOnly,
        retention_policy: Default::default(),
        seed: 0xDEAD_BEEF,
        goal: GoalSpec {
            goal_id: "g0".to_string(),
            target_steps: None,
            layout: TensorSpec::new("goal", DType::F16, vec![256]),
        },
        objective: ObjectiveSpec::MeanNegL1 { view_weights: None },
        max_step_calls: budget_steps,
    }
}

fn engine(budget: u64, per_cand: u64) -> Engine<MockAdapter> {
    Engine::new(
        MockAdapter::new(128, per_cand),
        config(budget),
        Box::new(LogicalClock::new(0)),
    )
}

#[test]
fn budget_admission_auto_chunks_oversized_batch() {
    // fixed=128 + 10/cand * 64 = 768 > 500 budget, but the planner must
    // auto-chunk to (500-128)/10 = 37 per chunk rather than reject.
    let mut e = engine(500, 10);
    let res = e
        .execute(
            &request(64, None, None),
            &CancellationToken::new(),
            &mut EventReadyNow,
        )
        .unwrap();
    assert_eq!(res.status, ExecutionStatus::Completed);
    assert_eq!(res.chunk_size, 37);
    assert_eq!(res.completed_candidates, 64);
    assert!(res.zero_leak);
}

#[test]
fn budget_admission_rejects_when_one_candidate_cannot_fit() {
    // fixed=128 + 10/cand vs budget 130: even a single candidate is over.
    let mut e = engine(130, 10);
    let err = e
        .execute(
            &request(64, None, None),
            &CancellationToken::new(),
            &mut EventReadyNow,
        )
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::InsufficientMemoryBudget);
    match err {
        BranchError::InsufficientMemoryBudget {
            suggested_chunk, ..
        } => assert_eq!(suggested_chunk, None),
        _ => panic!("wrong error variant"),
    }
    // Rejection must be traced.
    assert!(e.trace().to_jsonl().contains("budget_rejected"));
}

#[test]
fn suggested_chunk_sizes_rollout() {
    // fixed=128 + 10/cand; budget 388 -> 26 per chunk; 64 cand -> 3 chunks.
    let mut e = engine(388, 10);
    let est = e.estimate(&request(64, None, None)).unwrap();
    assert_eq!(est.recommended_chunk, 26);
    assert_eq!(est.estimated_chunks, 3);
    assert_eq!(est.estimated_step_calls, 320);

    let res = e
        .execute(
            &request(64, None, None),
            &CancellationToken::new(),
            &mut EventReadyNow,
        )
        .unwrap();
    assert_eq!(res.status, ExecutionStatus::Completed);
    assert_eq!(res.chunk_size, 26);
    assert_eq!(res.completed_candidates, 64);
    assert!(res.scores.iter().all(Option::is_some));
}

#[test]
fn results_are_invariant_under_chunk_size() {
    // Same exec, chunk 64 vs chunk 13: identical scores and final metas.
    let run = |chunk: Option<usize>| {
        let mut e = engine(1 << 30, 8);
        e.execute(
            &request(64, chunk, None),
            &CancellationToken::new(),
            &mut EventReadyNow,
        )
        .unwrap()
    };
    let big = run(None);
    let small = run(Some(13));
    let odd = run(Some(1));
    assert_eq!(big.scores, small.scores);
    assert_eq!(big.scores, odd.scores);
    let meta_val = |r: &branchrt_sched::ExecutionResult<branchrt_sched::mock::MockMeta>| {
        r.final_metas
            .iter()
            .map(|m| (m.candidate_index, m.accum))
            .collect::<Vec<_>>()
    };
    assert_eq!(meta_val(&big), meta_val(&small));
    assert_eq!(meta_val(&big), meta_val(&odd));
    assert_eq!(big.step_calls, small.step_calls);
}

#[test]
fn deterministic_tie_break_lowest_index() {
    let (top, tied) =
        rank_top_k(&[0.7, 0.7, 0.7, 0.2], None, 2, TieBreakPolicy::LowestIndex).unwrap();
    assert_eq!(top[0].candidate_index, 0);
    assert_eq!(top[1].candidate_index, 1);
    assert_eq!(tied, 3);
}

#[test]
fn cancellation_reclaims_all_bytes() {
    let mut e = engine(1 << 30, 8);
    let token = CancellationToken::new();
    token.cancel(CancelMode::GracefulChunk); // cancelled before first chunk
    let res = e
        .execute(&request(64, Some(16), None), &token, &mut EventReadyNow)
        .unwrap();
    assert_eq!(res.status, ExecutionStatus::Cancelled);
    assert_eq!(res.completed_candidates, 0);
    assert!(res.zero_leak, "all reserved bytes must be reclaimed");
    assert_eq!(e.ledger().occupied_accounted_bytes().unwrap(), 0);
    // Trace must show cancellation + reclamation.
    let jsonl = e.trace().to_jsonl_for(res.exec_id);
    assert!(jsonl.contains("cancel_requested"));
    assert!(jsonl.contains("slab_reclaimed"));
}

/// Hook that never reports event completion: bytes must stay pending (M4).
struct EventNeverReady;
impl ReclaimHook for EventNeverReady {
    fn event_complete(&mut self, _e: EventId) -> bool {
        false
    }
}

#[test]
fn pending_release_counts_until_event_completes() {
    let mut e = engine(1 << 30, 8);
    let res = e
        .execute(
            &request(8, Some(4), None),
            &CancellationToken::new(),
            &mut EventNeverReady,
        )
        .unwrap();
    assert_eq!(res.status, ExecutionStatus::Completed);
    assert!(
        !res.zero_leak,
        "bytes must remain pending until event completes"
    );
    assert!(e.ledger().pending_release_buckets().cow_mutable_bytes > 0);
}

#[test]
fn device_only_blocks_adapter_host_syncs() {
    let mut adapter = MockAdapter::new(0, 8);
    adapter.capabilities.host_sync_ops_per_step = 2;
    let mut e = Engine::new(adapter, config(1 << 30), Box::new(LogicalClock::new(0)));
    let err = e
        .execute(
            &request(4, Some(2), None),
            &CancellationToken::new(),
            &mut EventReadyNow,
        )
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::UnexpectedHostCopy);
}

#[test]
fn device_only_blocks_runtime_host_copies() {
    let mut adapter = MockAdapter::new(0, 8);
    adapter.host_copy_bytes_per_step = 4096; // adapter lies about clean path
    let mut e = Engine::new(adapter, config(1 << 30), Box::new(LogicalClock::new(0)));
    let err = e
        .execute(
            &request(4, Some(2), None),
            &CancellationToken::new(),
            &mut EventReadyNow,
        )
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::UnexpectedHostCopy);
    // Ledger still drained after the hard failure.
    assert_eq!(e.ledger().occupied_accounted_bytes().unwrap(), 0);
}

#[test]
fn staged_copy_policy_permits_bounded_transfer() {
    let mut adapter = MockAdapter::new(0, 8);
    adapter.host_copy_bytes_per_step = 256;
    let mut e = Engine::new(adapter, config(1 << 30), Box::new(LogicalClock::new(0)));
    let mut req = request(4, Some(2), None);
    req.transfer_policy = TransferPolicy::AllowStagedCopy { max_bytes: 1024 };
    let res = e
        .execute(&req, &CancellationToken::new(), &mut EventReadyNow)
        .unwrap();
    assert_eq!(res.status, ExecutionStatus::Completed);
    assert!(res.host_copy_bytes > 0);
}

#[test]
fn step_call_budget_is_enforced() {
    let mut e = engine(1 << 30, 8);
    // 8 candidates, horizon 5 -> 40 step calls; cap at 20 -> BudgetExceeded.
    let err = e
        .execute(
            &request(8, Some(4), Some(20)),
            &CancellationToken::new(),
            &mut EventReadyNow,
        )
        .unwrap_err();
    assert_eq!(err.code(), ErrorCode::BudgetExceeded);
}

#[test]
fn trace_is_serialized_and_scoped() {
    let mut e = engine(1 << 30, 8);
    let res = e
        .execute(
            &request(8, Some(4), None),
            &CancellationToken::new(),
            &mut EventReadyNow,
        )
        .unwrap();
    let jsonl = e.trace().to_jsonl_for(res.exec_id);
    for line in jsonl.lines() {
        assert!(line.starts_with('{'));
        assert!(line.contains("\"schema_version\":\"branchrt.core.v0.1\""));
        assert!(line.contains("\"exec_id\":\"exec-1\""));
    }
    assert!(jsonl.contains("rollout_started"));
    assert!(jsonl.contains("state_created"));
    assert!(jsonl.contains("state_forked"));
    assert!(jsonl.contains("chunk_completed"));
    assert!(jsonl.contains("slab_reclaimed"));
}

#[test]
fn cancel_execution_lookup() {
    let mut e = engine(1 << 30, 8);
    // Unknown exec id -> false, no panic.
    assert!(!e.cancel_execution(branchrt_core::ExecId::new(999), CancelMode::AbortStep));
    let res = e
        .execute(
            &request(4, Some(2), None),
            &CancellationToken::new(),
            &mut EventReadyNow,
        )
        .unwrap();
    assert_eq!(res.status, ExecutionStatus::Completed);
}
